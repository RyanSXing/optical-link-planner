"""Scenario generation: the cartesian product that fills the fact table.

A *scenario* is everything except the route: a fiber, an amplifier noise
figure, a grid configuration and an optimizer mode. One scenario becomes one
`dim_run` row. Crossing scenarios with routes and then with channels gives the
fact-table grain -- one row per run x route x channel.

The three optimizer modes are deliberately comparable:

  uniform            best single launch power, single format for the whole
                     band (see planner.baseline for why that is the fair
                     definition of "uniform")
  logo_closed_form   the analytic optimum applied uniformly, per-channel
                     formats -- one evaluation, no search
  scipy              per-channel launch powers from L-BFGS-B, per-channel
                     formats

Comparing `scipy` against `uniform` is the headline capacity gain. Comparing
`logo_closed_form` against `uniform` separates how much of that gain came from
per-channel format assignment alone.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from dataclasses import dataclass

from optical.fiber import G652D, G654E, Fiber
from optical.link import Amplifier, ChannelResult, GridConfig, Link, Route
from optical.modulation import FORMATS_BY_NAME
from planner.baseline import best_uniform_power, closed_form_uniform_power
from planner.optimize import optimize_launch_powers

OPTIMIZERS = ("uniform", "logo_closed_form", "scipy")

# Seven noise figures spanning good-to-mediocre EDFAs, five grid configurations
# spanning today's 50 GHz/32 GBd through wider-carrier and denser-comb designs.
# Sized so the fact table lands in the high hundreds of thousands of rows,
# which is what makes the index comparison in Phase 4 an honest one.
NOISE_FIGURES_DB = (4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0)

GRIDS = (
    GridConfig(n_channels=96, spacing_ghz=50.0, symbol_rate_gbd=32.0),
    GridConfig(n_channels=96, spacing_ghz=50.0, symbol_rate_gbd=40.0),
    GridConfig(n_channels=80, spacing_ghz=62.5, symbol_rate_gbd=50.0),
    GridConfig(n_channels=64, spacing_ghz=75.0, symbol_rate_gbd=64.0),
    GridConfig(n_channels=120, spacing_ghz=37.5, symbol_rate_gbd=32.0),
)

FIBERS = (G652D, G654E)


def code_version() -> str:
    """Git short SHA, stamped onto every run so any row traces to its code."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip() or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


@dataclass(frozen=True)
class Scenario:
    name: str
    fiber: Fiber
    amplifier: Amplifier
    grid: GridConfig
    optimizer: str


def build_scenarios(
    fibers: tuple[Fiber, ...] = FIBERS,
    noise_figures_db: tuple[float, ...] = NOISE_FIGURES_DB,
    grids: tuple[GridConfig, ...] = GRIDS,
    optimizers: tuple[str, ...] = OPTIMIZERS,
) -> list[Scenario]:
    scenarios = []
    for fiber in fibers:
        for nf in noise_figures_db:
            for grid in grids:
                for optimizer in optimizers:
                    scenarios.append(
                        Scenario(
                            name=(
                                f"{fiber.itu_grade}|NF{nf:g}dB|"
                                f"{grid.n_channels}ch@{grid.spacing_ghz:g}GHz|"
                                f"{grid.symbol_rate_gbd:g}GBd|{optimizer}"
                            ),
                            fiber=fiber,
                            amplifier=Amplifier("EDFA", nf, 25.0),
                            grid=grid,
                            optimizer=optimizer,
                        )
                    )
    return scenarios


def _force_common_format(
    channels: list[ChannelResult], common_format: str | None, symbol_rate_gbd: float
) -> list[ChannelResult]:
    """Rewrite per-channel results so every usable channel runs `common_format`.

    Needed so that the `uniform` run's rows sum to the uniform baseline total.
    A fact table whose SUM(capacity_gbps) disagreed with the number the planner
    reported would be worse than useless.
    """
    from dataclasses import replace

    if common_format is None:
        return [
            replace(c, modulation_format=None, capacity_gbps=0.0, margin_db=None) for c in channels
        ]
    fmt = FORMATS_BY_NAME[common_format]
    out = []
    for c in channels:
        if c.modulation_format is None:
            out.append(replace(c, capacity_gbps=0.0, margin_db=None))
        else:
            out.append(
                replace(
                    c,
                    modulation_format=fmt.name,
                    capacity_gbps=fmt.bits_per_symbol * symbol_rate_gbd,
                    margin_db=c.gsnr_db - fmt.required_snr_db,
                )
            )
    return out


def evaluate_scenario_route(scenario: Scenario, route: Route) -> list[ChannelResult]:
    """Run one (scenario, route) pair and return its per-channel records."""
    link = Link(route=route, fiber=scenario.fiber, amplifier=scenario.amplifier, grid=scenario.grid)

    if scenario.optimizer == "uniform":
        result = best_uniform_power(link)
        return _force_common_format(
            result.channels, result.common_format, scenario.grid.symbol_rate_gbd
        )
    if scenario.optimizer == "logo_closed_form":
        return closed_form_uniform_power(link).channels
    if scenario.optimizer == "scipy":
        return optimize_launch_powers(link).channels
    raise ValueError(f"unknown optimizer {scenario.optimizer!r}")


@dataclass(frozen=True)
class SweepRow:
    """One fact row, carrying the natural keys of every dimension it points at."""

    scenario_name: str
    optimizer: str
    code_version: str
    route_name: str
    fiber_grade: str
    amplifier_technology: str
    amplifier_nf_db: float
    amplifier_max_gain_db: float
    modulation_name: str | None
    channel_index: int
    frequency_thz: float
    wavelength_nm: float
    band: str
    grid_spacing_ghz: float
    symbol_rate_gbd: float
    launch_power_dbm: float
    osnr_db: float
    nli_db: float
    gsnr_db: float
    margin_db: float | None
    capacity_gbps: float
    shannon_capacity_gbps: float


def run_sweep(
    routes: list[Route],
    scenarios: list[Scenario] | None = None,
    version: str | None = None,
) -> Iterator[SweepRow]:
    """Yield one SweepRow per run x route x channel. Streams, so the loader can
    batch without the whole sweep sitting in memory."""
    scenarios = build_scenarios() if scenarios is None else scenarios
    version = code_version() if version is None else version

    for scenario in scenarios:
        for route in routes:
            for channel in evaluate_scenario_route(scenario, route):
                yield SweepRow(
                    scenario_name=scenario.name,
                    optimizer=scenario.optimizer,
                    code_version=version,
                    route_name=route.name,
                    fiber_grade=scenario.fiber.itu_grade,
                    amplifier_technology=scenario.amplifier.technology,
                    amplifier_nf_db=scenario.amplifier.noise_figure_db,
                    amplifier_max_gain_db=scenario.amplifier.max_gain_db,
                    modulation_name=channel.modulation_format,
                    channel_index=channel.channel_index,
                    frequency_thz=channel.frequency_thz,
                    wavelength_nm=channel.wavelength_nm,
                    band=channel.band,
                    grid_spacing_ghz=scenario.grid.spacing_ghz,
                    symbol_rate_gbd=scenario.grid.symbol_rate_gbd,
                    launch_power_dbm=channel.launch_power_dbm,
                    osnr_db=channel.osnr_db,
                    nli_db=channel.nli_db,
                    gsnr_db=channel.gsnr_db,
                    margin_db=channel.margin_db,
                    capacity_gbps=channel.capacity_gbps,
                    shannon_capacity_gbps=channel.shannon_capacity_gbps,
                )


def expected_row_count(routes: list[Route], scenarios: list[Scenario] | None = None) -> int:
    """runs x routes x channels, computed without running the sweep. The schema
    test asserts the loaded row count equals this."""
    scenarios = build_scenarios() if scenarios is None else scenarios
    return sum(s.grid.n_channels for s in scenarios) * len(routes)
