"""GN model: unit sanity on the loss algebra, and the two eta forms agreeing.

The tests in this file are the ones that catch the classic factor-of-two and
factor-of-length errors. If they pass, the rest of the project is standing on
solid ground; if they fail, nothing downstream means anything.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from optical.constants import DB_PER_NEPER
from optical.fiber import G652D, G654E, Fiber, dispersion_to_beta2
from optical.nli import (
    SPM_WEIGHT,
    XPM_WEIGHT,
    eta_matrix_span,
    eta_span_closed_form,
    eta_span_per_channel,
    nli_power_w,
    psi,
)


# --- §3.2 unit discipline ------------------------------------------------
def test_db_per_neper_is_the_power_convention() -> None:
    """4.3429, not 8.686. 10**(-a_db*z/10) must equal exp(-a_np*z)."""
    assert pytest.approx(4.342944819032518, rel=1e-14) == DB_PER_NEPER
    a_db, z = 0.2, 80.0
    a_np = a_db / DB_PER_NEPER
    assert 10.0 ** (-a_db * z / 10.0) == pytest.approx(math.exp(-a_np * z), rel=1e-12)


def test_alpha_np_for_point_two_db_per_km() -> None:
    assert G652D.alpha_np_km == pytest.approx(0.04605, abs=1e-5)


def test_effective_length_of_an_80km_span() -> None:
    """The §3.2 sanity value: 20.9 km (to one decimal, 21.2)."""
    l_eff = G652D.effective_length_km(80.0)
    assert 20.5 < l_eff < 21.5


def test_effective_length_tends_to_asymptotic_length() -> None:
    """L_eff -> 1/alpha_np ~ 21.7 km as L -> infinity."""
    assert G652D.asymptotic_length_km == pytest.approx(21.714, abs=1e-3)
    assert G652D.effective_length_km(10_000.0) == pytest.approx(
        G652D.asymptotic_length_km, rel=1e-9
    )
    assert G652D.effective_length_km(80.0) < G652D.asymptotic_length_km


def test_effective_length_tends_to_span_length_for_short_spans() -> None:
    """A lossless-ish span is its own effective length. The residual is the
    leading truncation term, alpha*L/2, so the tolerance tracks it."""
    assert G652D.effective_length_km(0.01) == pytest.approx(0.01, rel=1e-3)
    assert G652D.effective_length_km(0.001) == pytest.approx(0.001, rel=1e-4)


def test_effective_length_is_monotonic() -> None:
    lengths = np.arange(5.0, 400.0, 5.0)
    l_eff = np.array([G652D.effective_length_km(x) for x in lengths])
    assert np.all(np.diff(l_eff) > 0)


# --- §3.2 dispersion conversion ------------------------------------------
def test_dispersion_to_beta2_reference_value() -> None:
    """D = 16.5 ps/(nm*km) at 1550 nm -> |beta2| ~ 21 ps^2/km."""
    assert abs(dispersion_to_beta2(16.5)) == pytest.approx(21.0, abs=0.15)


def test_beta2_sign_is_negative_for_anomalous_dispersion() -> None:
    assert dispersion_to_beta2(16.5) < 0
    assert G652D.beta2_ps2_km < 0 and G654E.beta2_ps2_km < 0


def test_beta2_scales_with_dispersion() -> None:
    assert dispersion_to_beta2(33.0) == pytest.approx(2.0 * dispersion_to_beta2(16.5), rel=1e-12)


def test_beta2_si_conversion() -> None:
    assert G652D.beta2_s2_km == pytest.approx(G652D.beta2_ps2_km * 1e-24, rel=1e-15)


def test_g654e_has_lower_loss_and_lower_gamma_than_g652d() -> None:
    """The whole reason subsea uses it."""
    assert G654E.alpha_db_km < G652D.alpha_db_km
    assert G654E.gamma_w_km < G652D.gamma_w_km
    assert G654E.a_eff_um2 > G652D.a_eff_um2


# --- psi and the weights -------------------------------------------------
def test_gn_weights_match_the_reference_implementation() -> None:
    assert pytest.approx(16.0 / 27.0) == SPM_WEIGHT
    assert pytest.approx(32.0 / 27.0) == XPM_WEIGHT


def test_psi_is_even_in_frequency_offset() -> None:
    args = (32e9, G652D.beta2_s2_km, G652D.effective_length_km(80.0), G652D.asymptotic_length_km)
    assert psi(50e9, *args) == pytest.approx(psi(-50e9, *args), rel=1e-12)


def test_psi_decays_with_channel_separation() -> None:
    args = (32e9, G652D.beta2_s2_km, G652D.effective_length_km(80.0), G652D.asymptotic_length_km)
    vals = [float(psi(k * 50e9, *args)) for k in range(0, 20)]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))


def test_psi_spm_term_is_a_single_asinh() -> None:
    """psi(0) = asinh(x) * L_eff^2/(2 pi |b2| L_a) -- the odd part collapses."""
    r_s, l_eff, l_a = 32e9, G652D.effective_length_km(80.0), G652D.asymptotic_length_km
    b2 = abs(G652D.beta2_s2_km)
    expected = (
        math.asinh(math.pi**2 / 2.0 * l_a * b2 * r_s**2) * l_eff**2 / (2.0 * math.pi * b2 * l_a)
    )
    assert float(psi(0.0, r_s, G652D.beta2_s2_km, l_eff, l_a)) == pytest.approx(expected, rel=1e-12)


# --- eta: units, shape, scaling -----------------------------------------
def test_eta_has_units_of_inverse_watt_squared() -> None:
    """Dimensional gate. If L_eff_asymptotic were dropped from the denominator
    eta would be ~21x too large here; this pins the magnitude."""
    eta = eta_span_closed_form(G652D, 80.0, 32e9, 50e9, 96)
    assert 100.0 < eta < 10_000.0


def test_eta_scales_with_gamma_squared() -> None:
    doubled = replace(G652D, gamma_w_km=2.6)
    a = eta_span_closed_form(G652D, 80.0, 32e9, 50e9, 96)
    b = eta_span_closed_form(doubled, 80.0, 32e9, 50e9, 96)
    assert b / a == pytest.approx(4.0, rel=1e-12)


def test_eta_falls_with_dispersion() -> None:
    """More dispersion walks channels off each other faster -> less NLI."""
    high_d = replace(G652D, beta2_ps2_km=G652D.beta2_ps2_km * 4)
    assert eta_span_closed_form(high_d, 80.0, 32e9, 50e9, 96) < eta_span_closed_form(
        G652D, 80.0, 32e9, 50e9, 96
    )


def test_eta_grows_with_channel_count() -> None:
    small = eta_span_closed_form(G652D, 80.0, 32e9, 50e9, 8)
    big = eta_span_closed_form(G652D, 80.0, 32e9, 50e9, 96)
    assert big > small


def test_g654e_has_lower_eta_than_g652d() -> None:
    """Large effective area plus higher dispersion. This is the physical reason
    the fiber-comparison query shows G.654.E winning on long routes."""
    assert eta_span_closed_form(G654E, 65.0, 32e9, 50e9, 96) < eta_span_closed_form(
        G652D, 80.0, 32e9, 50e9, 96
    )


# --- the two eta forms must agree ---------------------------------------
def test_closed_form_matches_pairwise_sum_at_the_comb_centre() -> None:
    """The single-asinh closed form of [1] against the pairwise SPM+XPM sum of
    [2]/[3]. Two independent formulations of the same physics; agreement to a
    couple of percent is the strongest internal check in the project."""
    per_ch = eta_span_per_channel(G652D, 80.0, 32e9, 50e9, 96)
    centre = float(per_ch[48])
    closed = eta_span_closed_form(G652D, 80.0, 32e9, 50e9, 96)
    assert closed == pytest.approx(centre, rel=0.02)


@pytest.mark.parametrize(
    ("fiber", "span_km", "n_ch", "spacing"),
    [
        (G652D, 80.0, 96, 50e9),
        (G652D, 100.0, 64, 75e9),
        (G654E, 65.0, 96, 50e9),
        (G654E, 60.0, 40, 100e9),
    ],
)
def test_closed_form_matches_pairwise_sum_across_configs(
    fiber: Fiber, span_km: float, n_ch: int, spacing: float
) -> None:
    per_ch = eta_span_per_channel(fiber, span_km, 32e9, spacing, n_ch)
    closed = eta_span_closed_form(fiber, span_km, 32e9, spacing, n_ch)
    assert closed == pytest.approx(float(per_ch[n_ch // 2]), rel=0.12)


def test_edge_channels_see_less_nli_than_the_centre() -> None:
    """Comb edges have fewer XPM contributors. This asymmetry is what
    per-channel launch-power optimization exploits."""
    per_ch = eta_span_per_channel(G652D, 80.0, 32e9, 50e9, 96)
    assert per_ch[0] < per_ch[48]
    assert per_ch[-1] < per_ch[48]
    assert per_ch[0] == pytest.approx(per_ch[-1], rel=1e-12)


def test_eta_profile_is_symmetric_and_peaks_at_the_centre() -> None:
    per_ch = eta_span_per_channel(G652D, 80.0, 32e9, 50e9, 96)
    assert np.argmax(per_ch) in (47, 48)
    assert per_ch == pytest.approx(per_ch[::-1], rel=1e-12)


# --- the matrix form -----------------------------------------------------
def test_eta_matrix_row_sums_equal_per_channel_eta() -> None:
    mat = eta_matrix_span(G652D, 80.0, 32e9, 50e9, 24)
    per_ch = eta_span_per_channel(G652D, 80.0, 32e9, 50e9, 24)
    assert mat.sum(axis=1) == pytest.approx(per_ch, rel=1e-12)


def test_nli_power_is_cubic_in_uniform_launch_power() -> None:
    mat = eta_matrix_span(G652D, 80.0, 32e9, 50e9, 16)
    p = np.full(16, 1e-3)
    a = nli_power_w(mat, p, 10)
    b = nli_power_w(mat, 2.0 * p, 10)
    assert b == pytest.approx(8.0 * a, rel=1e-12)


def test_nli_power_accumulates_linearly_across_spans() -> None:
    """Incoherent accumulation: powers add, fields do not."""
    mat = eta_matrix_span(G652D, 80.0, 32e9, 50e9, 16)
    p = np.full(16, 1e-3)
    assert nli_power_w(mat, p, 20) == pytest.approx(2.0 * nli_power_w(mat, p, 10), rel=1e-12)


def test_nli_power_matches_eta_times_p_cubed_for_uniform_power() -> None:
    mat = eta_matrix_span(G652D, 80.0, 32e9, 50e9, 32)
    per_ch = eta_span_per_channel(G652D, 80.0, 32e9, 50e9, 32)
    p0 = 8e-4
    p = np.full(32, p0)
    assert nli_power_w(mat, p, 7) == pytest.approx(7 * per_ch * p0**3, rel=1e-12)
