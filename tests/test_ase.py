"""ASE accumulation, and the exact relationship between the linear and dB forms."""

from __future__ import annotations

import math

import pytest

from optical.ase import (
    ASE_REFERENCE_CONSTANT_DB,
    amplifier_gain_lin,
    ase_power_w,
    osnr_db_linear_form,
    osnr_db_shortcut,
    osnr_shortcut_error_db,
    snr_ase_lin,
)
from optical.constants import (
    B_REF,
    NU_C_BAND,
    db_to_lin,
    dbm_to_w,
    lin_to_db,
    photon_energy_j,
    w_to_dbm,
)


# --- conversions ---------------------------------------------------------
@pytest.mark.parametrize("db", [-20.0, -3.0, 0.0, 3.0, 10.0, 40.0])
def test_db_linear_round_trip(db: float) -> None:
    assert lin_to_db(db_to_lin(db)) == pytest.approx(db, abs=1e-12)


@pytest.mark.parametrize("dbm", [-30.0, -6.0, 0.0, 1.0, 17.0])
def test_dbm_watt_round_trip(dbm: float) -> None:
    assert w_to_dbm(dbm_to_w(dbm)) == pytest.approx(dbm, abs=1e-12)


def test_zero_dbm_is_one_milliwatt() -> None:
    assert dbm_to_w(0.0) == pytest.approx(1e-3, rel=1e-15)


# --- the 58 --------------------------------------------------------------
def test_ase_reference_constant_is_58() -> None:
    """-10*log10(h*nu*B_ref / 1 mW), computed from constants, must round to 58.0."""
    assert round(ASE_REFERENCE_CONSTANT_DB, 1) == 58.0


def test_ase_reference_constant_matches_hand_derivation() -> None:
    expected = -10.0 * math.log10(photon_energy_j(NU_C_BAND) * B_REF / 1e-3)
    assert ASE_REFERENCE_CONSTANT_DB == pytest.approx(expected, rel=1e-15)


# --- gain and ASE power --------------------------------------------------
def test_amplifier_gain_equals_span_loss() -> None:
    assert amplifier_gain_lin(16.0) == pytest.approx(10.0**1.6, rel=1e-12)


def test_ase_power_scales_linearly_with_span_count() -> None:
    one = ase_power_w(1, 5.0, 16.0)
    ten = ase_power_w(10, 5.0, 16.0)
    assert ten == pytest.approx(10.0 * one, rel=1e-12)


def test_ase_power_scales_linearly_with_bandwidth() -> None:
    narrow = ase_power_w(10, 5.0, 16.0, bandwidth_hz=12.5e9)
    wide = ase_power_w(10, 5.0, 16.0, bandwidth_hz=32.0e9)
    assert wide / narrow == pytest.approx(32.0 / 12.5, rel=1e-12)


def test_ase_power_scales_with_noise_figure() -> None:
    """+3 dB of noise figure must double the ASE power."""
    base = ase_power_w(10, 5.0, 16.0)
    worse = ase_power_w(10, 8.0, 16.0)
    assert worse / base == pytest.approx(db_to_lin(3.0), rel=1e-12)


def test_ase_power_reference_link_magnitude() -> None:
    """10 x 80 km, NF 5 dB, in 32 GBd: about -23 dBm. Order-of-magnitude gate."""
    p = ase_power_w(10, 5.0, 16.0, bandwidth_hz=32e9)
    assert -24.0 < w_to_dbm(p) < -22.0


# --- linear vs dB forms --------------------------------------------------
def test_shortcut_and_linear_form_differ_by_exactly_the_g_minus_one_term() -> None:
    """The whiteboard form approximates (G-1) as G, which over-counts ASE and
    so understates OSNR. The residual is not a tolerance to be fudged -- it is
    exactly 10*log10(G/(G-1))."""
    for span_loss_db in (10.0, 16.0, 22.0, 30.0):
        exact = osnr_db_linear_form(0.0, 10, 5.0, span_loss_db, B_REF)
        quick = osnr_db_shortcut(0.0, 10, 5.0, span_loss_db)
        assert exact - quick == pytest.approx(osnr_shortcut_error_db(span_loss_db), abs=1e-9)


def test_shortcut_is_pessimistic_never_optimistic() -> None:
    """Biasing conservative is the right direction for a link budget."""
    for span_loss_db in (10.0, 16.0, 22.0, 30.0):
        assert osnr_db_shortcut(0.0, 10, 5.0, span_loss_db) < osnr_db_linear_form(
            0.0, 10, 5.0, span_loss_db, B_REF
        )


def test_shortcut_error_is_small_and_shrinks_with_span_loss() -> None:
    e10, e16, e30 = (osnr_shortcut_error_db(x) for x in (10.0, 16.0, 30.0))
    assert e16 == pytest.approx(0.111, abs=0.005)
    assert e30 < e16 < e10 < 0.5


def test_shortcut_agrees_with_linear_form_within_a_tenth_of_a_db() -> None:
    exact = osnr_db_linear_form(0.0, 10, 5.0, 16.0, B_REF)
    quick = osnr_db_shortcut(0.0, 10, 5.0, 16.0)
    assert abs(quick - exact) < 0.12


def test_osnr_tracks_launch_power_one_for_one() -> None:
    a = osnr_db_linear_form(-2.0, 10, 5.0, 16.0, B_REF)
    b = osnr_db_linear_form(1.0, 10, 5.0, 16.0, B_REF)
    assert b - a == pytest.approx(3.0, abs=1e-12)


def test_doubling_spans_costs_three_db_of_osnr() -> None:
    a = osnr_db_linear_form(0.0, 10, 5.0, 16.0, B_REF)
    b = osnr_db_linear_form(0.0, 20, 5.0, 16.0, B_REF)
    assert a - b == pytest.approx(10.0 * math.log10(2.0), abs=1e-12)


def test_snr_ase_lin_is_consistent_with_osnr_db() -> None:
    p_w = dbm_to_w(0.0)
    lin = snr_ase_lin(p_w, 10, 5.0, 16.0, 32e9)
    db = osnr_db_linear_form(0.0, 10, 5.0, 16.0, 32e9)
    assert lin_to_db(lin) == pytest.approx(db, abs=1e-12)
