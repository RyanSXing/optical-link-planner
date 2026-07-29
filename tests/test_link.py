"""End-to-end link evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from optical.constants import dbm_to_w, lin_to_db
from optical.fiber import G652D
from optical.link import GridConfig, Link, Route, evaluate, total_capacity_tbps
from optical.snr import optimum_launch_power_dbm


# --- route geometry ------------------------------------------------------
def test_span_count_rounds_to_nearest() -> None:
    assert Route("a", 800.0, 80.0).span_count == 10
    assert Route("b", 5600.0, 65.0).span_count == 86


def test_actual_span_length_preserves_total_distance() -> None:
    r = Route("ny-ldn", 5600.0, 65.0)
    assert r.actual_span_length_km * r.span_count == pytest.approx(5600.0, rel=1e-12)


def test_span_count_is_at_least_one() -> None:
    assert Route("metro", 40.0, 80.0).span_count == 1


# --- grid geometry -------------------------------------------------------
def test_grid_frequencies_are_evenly_spaced() -> None:
    g = GridConfig(n_channels=96, spacing_ghz=50.0)
    assert np.allclose(np.diff(g.frequencies_thz), 0.05)
    assert len(g.frequencies_thz) == 96


def test_grid_wavelengths_are_in_the_c_band() -> None:
    g = GridConfig(n_channels=96, spacing_ghz=50.0)
    assert 1520.0 < g.wavelengths_nm.min() < 1570.0
    assert 1520.0 < g.wavelengths_nm.max() < 1570.0


def test_grid_wavelength_falls_as_frequency_rises() -> None:
    g = GridConfig(n_channels=96, spacing_ghz=50.0)
    assert np.all(np.diff(g.wavelengths_nm) < 0)


def test_occupied_bandwidth() -> None:
    assert GridConfig(96, 50.0).occupied_bandwidth_thz() == pytest.approx(4.8)


# --- evaluation ----------------------------------------------------------
def test_evaluate_returns_one_record_per_channel(reference_link: Link) -> None:
    res = evaluate(reference_link, 0.0)
    assert len(res) == reference_link.grid.n_channels
    assert [r.channel_index for r in res] == list(range(96))


def test_gsnr_composition_identity_holds_per_channel(reference_link: Link) -> None:
    """1/GSNR = 1/OSNR + 1/SNR_NLI, with every term in the same bandwidth.
    This is the invariant the warehouse re-checks on loaded rows."""
    for r in evaluate(reference_link, -1.0):
        recomposed = 1.0 / (10 ** (-r.osnr_db / 10) + 10 ** (-r.nli_db / 10))
        assert lin_to_db(recomposed) == pytest.approx(r.gsnr_db, abs=1e-9)


def test_osnr_at_0p1nm_is_higher_than_at_the_symbol_rate(reference_link: Link) -> None:
    """Less noise bandwidth, better number. The offset is 10*log10(R_s/B_ref)."""
    r = evaluate(reference_link, 0.0)[48]
    offset = 10.0 * np.log10(32.0e9 / 12.5e9)
    assert r.osnr_0p1nm_db - r.osnr_db == pytest.approx(offset, abs=1e-9)


def test_evaluate_accepts_a_per_channel_power_vector(reference_link: Link) -> None:
    powers = np.linspace(-3.0, 1.0, 96)
    res = evaluate(reference_link, powers)
    assert [r.launch_power_dbm for r in res] == pytest.approx(list(powers))


def test_higher_launch_power_raises_osnr_and_lowers_nli_ratio(reference_link: Link) -> None:
    low = evaluate(reference_link, -4.0)[48]
    high = evaluate(reference_link, 2.0)[48]
    assert high.osnr_db > low.osnr_db
    assert high.nli_db < low.nli_db


def test_gsnr_peaks_near_the_closed_form_optimum(reference_link: Link) -> None:
    """Sweep the uniform power and confirm the peak lands where snr.py says."""
    p_ase = float(reference_link.ase_power_w()[48])
    eta = float(reference_link.eta_total_per_channel()[48])
    predicted = float(optimum_launch_power_dbm(p_ase, eta))
    sweep = np.arange(-8.0, 4.0, 0.05)
    gsnrs = [evaluate(reference_link, p)[48].gsnr_db for p in sweep]
    assert sweep[int(np.argmax(gsnrs))] == pytest.approx(predicted, abs=0.06)


def test_edge_channels_beat_the_centre_channel(reference_link: Link) -> None:
    """Fewer XPM contributors at the comb edge means more GSNR there."""
    res = evaluate(reference_link, 0.0)
    assert res[0].gsnr_db > res[48].gsnr_db


def test_reference_link_lands_in_the_expected_gsnr_window(reference_link: Link) -> None:
    res = evaluate(reference_link, -2.15)
    centre = res[48]
    assert 16.0 < centre.gsnr_db < 20.0
    assert centre.modulation_format in {"DP-16QAM", "DP-32QAM"}


def test_capacity_is_additive(reference_link: Link) -> None:
    res = evaluate(reference_link, -2.0)
    assert total_capacity_tbps(res) == pytest.approx(
        sum(r.capacity_gbps for r in res) / 1000.0, rel=1e-12
    )
    assert total_capacity_tbps(res) > 10.0


def test_unusable_channels_report_no_format_and_no_capacity() -> None:
    """A very long link starves every channel. Formats go None, capacity to 0,
    which is exactly why fact_channel_performance.modulation_key is nullable."""
    hopeless = Link(
        route=Route("too-far", 40_000.0, 80.0),
        fiber=G652D,
        grid=GridConfig(n_channels=8, spacing_ghz=50.0),
    )
    res = evaluate(hopeless, -2.0)
    assert all(r.modulation_format is None for r in res)
    assert all(r.capacity_gbps == 0.0 for r in res)
    assert all(r.margin_db is None for r in res)
    assert total_capacity_tbps(res) == 0.0


def test_longer_route_has_lower_gsnr(reference_link: Link) -> None:
    longer = Link(
        route=Route("longer", 3200.0, 80.0),
        fiber=reference_link.fiber,
        amplifier=reference_link.amplifier,
        grid=reference_link.grid,
    )
    a = evaluate(reference_link, -2.0)[48].gsnr_db
    b = evaluate(longer, -2.0)[48].gsnr_db
    assert b < a


def test_quadrupling_reach_costs_about_six_db(reference_link: Link) -> None:
    """GSNR ~ 1/n_spans at fixed launch power near the optimum."""
    longer = Link(
        route=Route("4x", 3200.0, 80.0),
        fiber=reference_link.fiber,
        amplifier=reference_link.amplifier,
        grid=reference_link.grid,
    )
    a = evaluate(reference_link, -2.15)[48].gsnr_db
    b = evaluate(longer, -2.15)[48].gsnr_db
    assert a - b == pytest.approx(6.0, abs=0.6)


def test_worse_noise_figure_lowers_capacity(reference_link: Link) -> None:
    from dataclasses import replace

    noisy = replace(
        reference_link, amplifier=replace(reference_link.amplifier, noise_figure_db=9.0)
    )
    assert total_capacity_tbps(evaluate(noisy, -2.0)) < total_capacity_tbps(
        evaluate(reference_link, -2.0)
    )


def test_subsea_link_uses_shorter_spans(subsea_link: Link) -> None:
    assert subsea_link.route.actual_span_length_km == pytest.approx(65.0, abs=1.0)
    assert subsea_link.route.span_count == 20


def test_shannon_bound_exceeds_delivered_capacity(reference_link: Link) -> None:
    for r in evaluate(reference_link, -2.0):
        assert r.shannon_capacity_gbps > r.capacity_gbps


def test_link_span_loss_matches_fiber_and_geometry(reference_link: Link) -> None:
    assert reference_link.span_loss_db == pytest.approx(16.0, rel=1e-12)
    assert reference_link.n_spans == 10


def test_evaluate_is_deterministic(reference_link: Link) -> None:
    a = evaluate(reference_link, -2.0)
    b = evaluate(reference_link, -2.0)
    assert [r.gsnr_db for r in a] == [r.gsnr_db for r in b]


def test_launch_power_is_reported_back_unchanged(reference_link: Link) -> None:
    res = evaluate(reference_link, -1.75)
    assert all(r.launch_power_dbm == pytest.approx(-1.75) for r in res)
    assert dbm_to_w(-1.75) == pytest.approx(10 ** (-0.175) * 1e-3, rel=1e-12)
