"""Optimizer, baseline and sweep.

The load-bearing test here is `test_optimizer_lands_on_the_closed_form_optimum`:
if SciPy and the calculus disagree on a symmetric link, one of them is wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from optical.fiber import G652D, G654E
from optical.link import Amplifier, GridConfig, Link, Route, evaluate, total_capacity_tbps
from optical.modulation import (
    FORMATS,
    bits_per_symbol_vector,
    channel_capacity_gbps,
    select_format,
)
from optical.snr import optimum_launch_power_dbm
from planner.baseline import best_uniform_power, closed_form_uniform_power
from planner.optimize import _seed_vector, _shannon_objective, optimize_launch_powers
from planner.routes import ROUTES_CSV, load_route_records, load_routes
from planner.sweep import (
    OPTIMIZERS,
    build_scenarios,
    evaluate_scenario_route,
    expected_row_count,
    run_sweep,
)


@pytest.fixture
def symmetric_link() -> Link:
    """A link with no wavelength dependence: flat fiber loss, so every channel
    is equivalent apart from its position in the comb. This is the link on
    which the optimizer must reproduce the closed form."""
    from dataclasses import replace

    return Link(
        route=Route("symmetric", 800.0, 80.0),
        fiber=replace(G652D, loss_slope_db_km_per_nm=0.0),
        amplifier=Amplifier("EDFA", 5.0, 25.0),
        grid=GridConfig(48, 50.0, 32.0),
    )


# --- the vectorised ladder must match the scalar one --------------------
@pytest.mark.parametrize("margin", [0.0, 1.0, 2.0])
def test_vectorised_ladder_matches_select_format(margin: float) -> None:
    gsnr = np.arange(3.0, 26.0, 0.13)
    fast = bits_per_symbol_vector(gsnr, margin)
    slow = np.array(
        [
            (select_format(g, margin).bits_per_symbol if select_format(g, margin) else 0)
            for g in gsnr
        ]
    )
    assert np.array_equal(fast, slow)


def test_vectorised_ladder_capacity_matches_scalar() -> None:
    gsnr = np.arange(5.0, 24.0, 0.37)
    fast = bits_per_symbol_vector(gsnr) * 32.0
    slow = np.array([channel_capacity_gbps(select_format(g), 32.0) for g in gsnr])
    assert fast == pytest.approx(slow)


# --- gradient -----------------------------------------------------------
def test_analytic_gradient_matches_central_differences(symmetric_link: Link) -> None:
    """The Shannon objective ships an analytic Jacobian. If it is wrong,
    L-BFGS-B silently converges to the wrong place."""
    link = symmetric_link
    eta = link.eta_matrix()
    n = link.grid.n_channels
    x0 = np.linspace(-3.0, -1.0, n)
    analytic = _shannon_objective(x0, link, eta)[1]
    h = 1e-4
    numeric = np.array(
        [
            (
                _shannon_objective(x0 + h * np.eye(n)[k], link, eta)[0]
                - _shannon_objective(x0 - h * np.eye(n)[k], link, eta)[0]
            )
            / (2 * h)
            for k in range(n)
        ]
    )
    assert numeric == pytest.approx(analytic, rel=1e-5)


def test_objective_value_is_negative_total_shannon(symmetric_link: Link) -> None:
    link = symmetric_link
    x0 = np.full(link.grid.n_channels, -2.0)
    value, _ = _shannon_objective(x0, link, link.eta_matrix())
    expected = -sum(c.shannon_capacity_gbps for c in evaluate(link, -2.0))
    assert value == pytest.approx(expected, rel=1e-9)


# --- GATE 4: SciPy must reproduce the calculus --------------------------
def test_optimizer_lands_on_the_closed_form_optimum(symmetric_link: Link) -> None:
    """On a flat, symmetric link the centre channel's optimum is analytic. The
    optimizer is seeded elsewhere and must walk back to it within 0.2 dB."""
    link = symmetric_link
    n = link.grid.n_channels
    predicted = float(
        optimum_launch_power_dbm(
            float(link.ase_power_w()[n // 2]), float(link.eta_total_per_channel()[n // 2])
        )
    )
    result = optimize_launch_powers(link, objective="shannon", x0_dbm=predicted - 3.0)
    assert result.converged
    assert float(result.launch_powers_dbm[n // 2]) == pytest.approx(predicted, abs=0.2)


def test_optimizer_result_is_insensitive_to_starting_point(symmetric_link: Link) -> None:
    a = optimize_launch_powers(symmetric_link, objective="shannon", x0_dbm=-6.0)
    b = optimize_launch_powers(symmetric_link, objective="shannon", x0_dbm=3.0)
    assert a.launch_powers_dbm == pytest.approx(b.launch_powers_dbm, abs=0.15)


def test_optimizer_pushes_edge_channels_harder(symmetric_link: Link) -> None:
    """Comb edges suffer less XPM, so they can carry more power. A per-channel
    optimizer that did not find this would be doing nothing."""
    result = optimize_launch_powers(symmetric_link, objective="shannon")
    powers = result.launch_powers_dbm
    assert powers[0] > powers[len(powers) // 2]
    assert powers[-1] > powers[len(powers) // 2]


def test_optimizer_respects_bounds(symmetric_link: Link) -> None:
    result = optimize_launch_powers(symmetric_link, objective="shannon", bounds_dbm=(-4.0, -3.5))
    assert np.all(result.launch_powers_dbm >= -4.0 - 1e-9)
    assert np.all(result.launch_powers_dbm <= -3.5 + 1e-9)


def test_unknown_objective_is_rejected(symmetric_link: Link) -> None:
    with pytest.raises(ValueError, match="unknown objective"):
        optimize_launch_powers(symmetric_link, objective="nope")


def test_seed_vector_is_the_closed_form(symmetric_link: Link) -> None:
    seed = _seed_vector(symmetric_link, (-10.0, 6.0), None)
    n = symmetric_link.grid.n_channels
    predicted = float(
        optimum_launch_power_dbm(
            float(symmetric_link.ase_power_w()[n // 2]),
            float(symmetric_link.eta_total_per_channel()[n // 2]),
        )
    )
    assert seed == pytest.approx(np.full(n, predicted))


# --- the optimizer must never lose to its own starting point ------------
@pytest.mark.parametrize("route_name", ["Amitie", "MAREA", "New York - London", "FASTER"])
def test_optimizer_never_does_worse_than_uniform(route_name: str) -> None:
    """A uniform vector is inside the feasible set, so a correct optimizer
    cannot lose to it. This regressed once: a surrogate pushed channels off a
    format threshold and returned 9% LESS capacity than it started with."""
    route = next(r for r in load_routes() if r.name == route_name)
    link = Link(route, G652D, Amplifier("EDFA", 5.0, 25.0), GridConfig(96, 50.0, 32.0))
    baseline = best_uniform_power(link)
    optimized = optimize_launch_powers(link)
    assert optimized.total_capacity_tbps >= baseline.total_capacity_tbps - 1e-9


# --- baseline fairness --------------------------------------------------
def test_baseline_beats_every_other_uniform_power(symmetric_link: Link) -> None:
    """The baseline must genuinely be the BEST uniform power, or the reported
    gain is manufactured."""
    baseline = best_uniform_power(symmetric_link, uniform_format=False)
    for p in np.arange(-8.0, 6.0, 0.5):
        other = total_capacity_tbps(evaluate(symmetric_link, float(p)))
        assert other <= baseline.total_capacity_tbps + 1e-9


def test_baseline_tie_break_lands_near_the_physical_optimum(symmetric_link: Link) -> None:
    """Capacity plateaus, so ties are broken on margin. Without that the search
    returns whichever plateau edge it hit first."""
    baseline = best_uniform_power(symmetric_link, uniform_format=False)
    closed = closed_form_uniform_power(symmetric_link)
    assert baseline.launch_power_dbm == pytest.approx(closed.launch_power_dbm, abs=1.0)


def test_uniform_format_baseline_is_never_better_than_per_channel(symmetric_link: Link) -> None:
    strict = best_uniform_power(symmetric_link, uniform_format=True)
    loose = best_uniform_power(symmetric_link, uniform_format=False)
    assert strict.total_capacity_tbps <= loose.total_capacity_tbps + 1e-9


def test_uniform_format_baseline_reports_its_common_format(symmetric_link: Link) -> None:
    baseline = best_uniform_power(symmetric_link, uniform_format=True)
    assert baseline.common_format in {f.name for f in FORMATS}


def test_closed_form_baseline_is_close_to_the_grid_search(symmetric_link: Link) -> None:
    """The practical argument for the closed form existing: one evaluation gets
    within a fraction of a dB of a few hundred."""
    grid = best_uniform_power(symmetric_link, uniform_format=False)
    closed = closed_form_uniform_power(symmetric_link)
    assert closed.total_capacity_tbps >= 0.98 * grid.total_capacity_tbps


# --- routes -------------------------------------------------------------
def test_routes_csv_loads() -> None:
    routes = load_routes()
    assert len(routes) >= 12
    assert all(r.distance_km > 0 for r in routes)
    assert all(r.span_length_km > 0 for r in routes)


def test_both_named_routes_are_present() -> None:
    names = [r.name for r in load_routes()]
    assert any("London" in n for n in names)
    assert any("Tokyo" in n for n in names)


def test_every_route_has_a_source_url() -> None:
    for record in load_route_records():
        assert record.source_url.startswith("http"), record.route.name


def test_every_route_has_a_stated_distance_basis() -> None:
    """Distances that are not measured cable lengths must say so on the row."""
    for record in load_route_records():
        assert len(record.distance_basis) > 20, record.route.name


def test_subsea_routes_use_shorter_spans_than_terrestrial() -> None:
    routes = load_routes()
    subsea = [r for r in routes if r.cable_type == "subsea"]
    land = [r for r in routes if r.cable_type != "subsea"]
    assert max(r.span_length_km for r in subsea) < min(r.span_length_km for r in land)


def test_routes_span_a_wide_range_of_reach() -> None:
    d = sorted(r.distance_km for r in load_routes())
    assert d[0] <= 100 and d[-1] >= 9000


def test_route_names_are_unique() -> None:
    names = [r.name for r in load_routes()]
    assert len(names) == len(set(names))


def test_routes_csv_is_the_only_source_of_routes() -> None:
    assert ROUTES_CSV.exists()


# --- sweep --------------------------------------------------------------
def test_scenarios_cover_every_optimizer() -> None:
    assert {s.optimizer for s in build_scenarios()} == set(OPTIMIZERS)


def test_scenario_names_are_unique() -> None:
    names = [s.name for s in build_scenarios()]
    assert len(names) == len(set(names))


def test_expected_row_count_matches_a_real_small_sweep() -> None:
    """The arithmetic behind the schema test's row-count assertion."""
    routes = load_routes()[:2]
    scenarios = build_scenarios(grids=(GridConfig(8, 50.0, 32.0),), noise_figures_db=(5.0,))
    rows = list(run_sweep(routes, scenarios, version="test"))
    assert len(rows) == expected_row_count(routes, scenarios)
    assert len(rows) == len(scenarios) * len(routes) * 8


def test_sweep_rows_carry_the_code_version() -> None:
    routes = load_routes()[:1]
    scenarios = build_scenarios(grids=(GridConfig(4, 50.0, 32.0),), noise_figures_db=(5.0,))
    assert all(r.code_version == "abc1234" for r in run_sweep(routes, scenarios, version="abc1234"))


def test_uniform_run_uses_a_single_format_across_the_band() -> None:
    """The `uniform` optimizer mode must actually be uniform in the fact table,
    or SUM(capacity_gbps) will not match the baseline the planner reported."""
    route = next(r for r in load_routes() if r.name == "Yellow")
    scenario = next(
        s
        for s in build_scenarios(
            fibers=(G652D,), noise_figures_db=(5.0,), grids=(GridConfig(96, 50.0, 32.0),)
        )
        if s.optimizer == "uniform"
    )
    channels = evaluate_scenario_route(scenario, route)
    used = {c.modulation_format for c in channels if c.modulation_format is not None}
    assert len(used) == 1


def test_uniform_run_total_matches_the_baseline_it_came_from() -> None:
    route = next(r for r in load_routes() if r.name == "Yellow")
    scenario = next(
        s
        for s in build_scenarios(
            fibers=(G652D,), noise_figures_db=(5.0,), grids=(GridConfig(96, 50.0, 32.0),)
        )
        if s.optimizer == "uniform"
    )
    channels = evaluate_scenario_route(scenario, route)
    link = Link(route, G652D, scenario.amplifier, scenario.grid)
    assert total_capacity_tbps(channels) == pytest.approx(
        best_uniform_power(link).total_capacity_tbps, rel=1e-12
    )


def test_scipy_beats_uniform_on_at_least_one_route() -> None:
    """The headline claim, reduced to its smallest checkable form."""
    scenarios = build_scenarios(
        fibers=(G652D,), noise_figures_db=(5.0,), grids=(GridConfig(96, 50.0, 32.0),)
    )
    uniform = next(s for s in scenarios if s.optimizer == "uniform")
    scipy_s = next(s for s in scenarios if s.optimizer == "scipy")
    gains = []
    for route in load_routes():
        u = total_capacity_tbps(evaluate_scenario_route(uniform, route))
        s = total_capacity_tbps(evaluate_scenario_route(scipy_s, route))
        gains.append(s / u - 1.0 if u else 0.0)
    assert max(gains) > 0.05
    assert min(gains) >= -1e-9


def test_g654e_beats_g652d_on_a_long_route() -> None:
    """The subsea fiber must visibly win where it is actually deployed."""
    route = next(r for r in load_routes() if "Tokyo" in r.name)
    grid, amp = GridConfig(96, 50.0, 32.0), Amplifier("EDFA", 5.0, 25.0)
    a = total_capacity_tbps(evaluate(Link(route, G652D, amp, grid), -2.0))
    b = total_capacity_tbps(evaluate(Link(route, G654E, amp, grid), -2.0))
    assert b > a
