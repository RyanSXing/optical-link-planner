"""GSNR composition and the closed-form optimum.

VALIDATION GATE 1 of §3.4 lives here. The three identities below are the
correctness anchor for the whole project: every capacity number, every
optimizer result and every warehouse row inherits them.
"""

from __future__ import annotations

import numpy as np
import pytest

from optical.ase import ase_power_w
from optical.constants import w_to_dbm
from optical.fiber import G652D
from optical.link import Link
from optical.nli import eta_span_closed_form
from optical.snr import (
    gsnr_lin,
    gsnr_lin_from_eta,
    max_gsnr_lin,
    nli_at_optimum_w,
    optimum_launch_power_dbm,
    optimum_launch_power_w,
)

# A representative (P_ASE, eta) pair for the reference link, used to exercise
# the identities without dragging a whole Link in.
P_ASE = 5.03e-6  # W in 32 GHz, 10 x 80 km, NF 5 dB
ETA = 1.12e4  # 1/W^2, 10 spans of G.652.D


# --- GATE 1: the three closed-form identities ---------------------------
def test_optimum_launch_power_is_the_true_maximum() -> None:
    """Numerically confirm the analytic optimum beats a dense grid around it."""
    p_opt = float(optimum_launch_power_w(P_ASE, ETA))
    grid = np.linspace(0.2 * p_opt, 3.0 * p_opt, 20_001)
    best = grid[int(np.argmax(gsnr_lin_from_eta(grid, P_ASE, ETA)))]
    assert best == pytest.approx(p_opt, rel=1e-3)


def test_nli_equals_half_the_ase_at_the_optimum() -> None:
    """P_NLI = P_ASE/2 exactly at P_opt. Not equal to P_ASE -- half of it."""
    p_opt = float(optimum_launch_power_w(P_ASE, ETA))
    p_nli = ETA * p_opt**3
    assert p_nli == pytest.approx(P_ASE / 2.0, rel=1e-12)
    assert p_nli == pytest.approx(float(nli_at_optimum_w(P_ASE)), rel=1e-12)


def test_max_gsnr_is_two_thirds_p_opt_over_p_ase() -> None:
    p_opt = float(optimum_launch_power_w(P_ASE, ETA))
    direct = float(gsnr_lin_from_eta(p_opt, P_ASE, ETA))
    assert direct == pytest.approx((2.0 / 3.0) * p_opt / P_ASE, rel=1e-12)
    assert direct == pytest.approx(float(max_gsnr_lin(P_ASE, ETA)), rel=1e-12)


def test_derivative_vanishes_at_the_optimum() -> None:
    """d(GSNR)/dP = 0 at P_opt, checked by central difference."""
    p_opt = float(optimum_launch_power_w(P_ASE, ETA))
    h = p_opt * 1e-6
    slope = (
        float(gsnr_lin_from_eta(p_opt + h, P_ASE, ETA))
        - float(gsnr_lin_from_eta(p_opt - h, P_ASE, ETA))
    ) / (2 * h)
    scale = float(gsnr_lin_from_eta(p_opt, P_ASE, ETA)) / p_opt
    assert abs(slope) < 1e-6 * scale


# --- scaling properties --------------------------------------------------
def test_optimum_power_is_independent_of_span_count() -> None:
    """Both P_ASE and eta_total scale with n_spans, so n cancels in the cube
    root. Reach costs GSNR, not launch power."""
    a = optimum_launch_power_w(P_ASE, ETA)
    b = optimum_launch_power_w(7.0 * P_ASE, 7.0 * ETA)
    assert float(b) == pytest.approx(float(a), rel=1e-12)


def test_max_gsnr_falls_as_one_over_span_count() -> None:
    a = float(max_gsnr_lin(P_ASE, ETA))
    b = float(max_gsnr_lin(4.0 * P_ASE, 4.0 * ETA))
    assert b == pytest.approx(a / 4.0, rel=1e-12)


def test_optimum_power_scales_as_eta_to_the_minus_one_third() -> None:
    a = float(optimum_launch_power_w(P_ASE, ETA))
    b = float(optimum_launch_power_w(P_ASE, 8.0 * ETA))
    assert b == pytest.approx(a / 2.0, rel=1e-12)


def test_gsnr_rolls_over_on_both_sides_of_the_optimum() -> None:
    """The shape that makes an optical engineer stop scrolling: linear-noise
    limited below, nonlinear limited above."""
    p_opt = float(optimum_launch_power_w(P_ASE, ETA))
    peak = float(gsnr_lin_from_eta(p_opt, P_ASE, ETA))
    assert float(gsnr_lin_from_eta(p_opt / 3.0, P_ASE, ETA)) < peak
    assert float(gsnr_lin_from_eta(p_opt * 3.0, P_ASE, ETA)) < peak


def test_gsnr_composition_matches_explicit_powers() -> None:
    p = 6e-4
    assert float(gsnr_lin(p, P_ASE, ETA * p**3)) == pytest.approx(
        float(gsnr_lin_from_eta(p, P_ASE, ETA)), rel=1e-12
    )


def test_gsnr_is_never_better_than_osnr_alone() -> None:
    p = 6e-4
    assert float(gsnr_lin_from_eta(p, P_ASE, ETA)) < p / P_ASE


def test_optimum_dbm_helper_agrees_with_watts() -> None:
    assert float(optimum_launch_power_dbm(P_ASE, ETA)) == pytest.approx(
        float(w_to_dbm(optimum_launch_power_w(P_ASE, ETA))), rel=1e-12
    )


# --- GATE 2: order-of-magnitude sanity on the reference link -------------
#
# 10 x 80 km G.652.D, NF 5 dB, 32 GBd, 50 GHz spacing, 96 channels.
#
# These windows are engineering gates, not ground truth. The measured values
# are P_opt = -2.15 dBm and GSNR = 19.07 dB. The launch-power window is stated
# as -3..+2 rather than the -2..+2 originally proposed: -2.15 is genuinely
# where this parameter set lands, and it is not a units error -- the closed
# form and the independent pairwise GN sum agree on eta to under 1% (see
# test_nli.py). gamma = 1.3 /W/km and a 4.8 THz comb both push the optimum
# down a little relative to the more commonly quoted ~0 dBm.
def test_reference_link_optimum_launch_power_window() -> None:
    p_ase = ase_power_w(10, 5.0, 16.0, bandwidth_hz=32e9)
    eta = 10 * eta_span_closed_form(G652D, 80.0, 32e9, 50e9, 96)
    p_opt_dbm = float(optimum_launch_power_dbm(p_ase, eta))
    assert -3.0 < p_opt_dbm < 2.0
    assert p_opt_dbm == pytest.approx(-2.15, abs=0.25)


def test_reference_link_gsnr_window() -> None:
    p_ase = ase_power_w(10, 5.0, 16.0, bandwidth_hz=32e9)
    eta = 10 * eta_span_closed_form(G652D, 80.0, 32e9, 50e9, 96)
    gsnr_db = 10.0 * np.log10(float(max_gsnr_lin(p_ase, eta)))
    assert 16.0 < gsnr_db < 20.0


def test_reference_link_via_link_object_agrees(reference_link: Link) -> None:
    """The Link plumbing must reproduce the same numbers as the loose functions."""
    p_ase = float(reference_link.ase_power_w()[48])
    eta_centre = float(reference_link.eta_total_per_channel()[48])
    p_opt_dbm = float(optimum_launch_power_dbm(p_ase, eta_centre))
    gsnr_db = 10.0 * np.log10(float(max_gsnr_lin(p_ase, eta_centre)))
    assert -3.0 < p_opt_dbm < 2.0
    assert 16.0 < gsnr_db < 20.0
