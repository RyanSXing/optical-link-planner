"""VALIDATION GATE 3 of §3.4: independent cross-check against oopt-gnpy.

oopt-gnpy is the Telecom Infra Project's open-source reference implementation of
optical-transport physics. It is an entirely separate codebase with its own
parameter handling, so agreement is evidence that this project's GN model is
transcribed correctly rather than merely self-consistent.

Scope of the comparison, stated honestly: we compare the *nonlinear* part --
the NLI coefficient eta for one span of a fully-loaded comb -- because that is
the only piece where a transcription error is plausible. The ASE side is closed
form and is already pinned two independent ways in test_ase.py.

gnpy is a dev-only dependency. If it is not installed these tests skip rather
than fail, so the physics core keeps its numpy/scipy-only footprint.
"""

from __future__ import annotations

import numpy as np
import pytest

from optical.ase import ase_power_w
from optical.fiber import G652D
from optical.nli import eta_span_closed_form, eta_span_per_channel
from optical.snr import max_gsnr_lin

gnpy_elements = pytest.importorskip("gnpy.core.elements")
gnpy_info = pytest.importorskip("gnpy.core.info")
gnpy_science = pytest.importorskip("gnpy.core.science_utils")

N_CH, SPACING_HZ, SYMBOL_RATE_BD, SPAN_KM = 96, 50e9, 32e9, 80.0
START_HZ = 191.6e12


def _gnpy_fiber(uid: str = "reference-span"):
    """The same span, built with oopt-gnpy's own parameter handling."""
    fiber = gnpy_elements.Fiber(
        uid=uid,
        params={
            "type_variety": "SSMF",
            "length": SPAN_KM,
            "length_units": "km",
            "loss_coef": G652D.alpha_db_km,
            "dispersion": G652D.dispersion_ps_nm_km * 1e-6,  # ps/(nm*km) -> s/m^2
            "gamma": G652D.gamma_w_km * 1e-3,  # 1/(W*km) -> 1/(W*m)
            "con_in": 0,
            "con_out": 0,
            "att_in": 0,
            "pmd_coef": 0,
        },
    )
    fiber.ref_frequency = 193.5e12
    return fiber


@pytest.fixture(scope="module")
def gnpy_eta_centre() -> float:
    """eta for the centre channel of the reference span, per oopt-gnpy."""
    freqs = START_HZ + np.arange(N_CH) * SPACING_HZ
    si = gnpy_info.create_arbitrary_spectral_information(
        frequency=freqs,
        pch=1e-3,
        baud_rate=SYMBOL_RATE_BD,
        tx_osnr=40.0,
        slot_width=SPACING_HZ,
    )
    fiber = _gnpy_fiber()
    return float(gnpy_science.NliSolver._gn_analytic(si, fiber).sum(axis=1)[N_CH // 2])


def test_alpha_matches_gnpy() -> None:
    """Our power attenuation coefficient must equal gnpy's alpha exactly. This
    is the dB-vs-neper factor, checked against a second implementation."""
    fiber = _gnpy_fiber("a")
    gnpy_alpha_per_km = float(np.atleast_1d(fiber.alpha(np.array([193.5e12])))[0]) * 1e3
    assert gnpy_alpha_per_km == pytest.approx(G652D.alpha_np_km, rel=1e-9)


def test_beta2_matches_gnpy() -> None:
    """Our D -> beta2 conversion against gnpy's."""
    fiber = _gnpy_fiber("b")
    gnpy_beta2_ps2_km = float(np.atleast_1d(fiber.beta2(np.array([193.5e12])))[0]) * 1e24 * 1e3
    assert gnpy_beta2_ps2_km == pytest.approx(G652D.beta2_ps2_km, rel=1e-3)


def test_pairwise_eta_agrees_with_gnpy_within_a_tenth_of_a_db(gnpy_eta_centre: float) -> None:
    mine = float(eta_span_per_channel(G652D, SPAN_KM, SYMBOL_RATE_BD, SPACING_HZ, N_CH)[N_CH // 2])
    delta_db = 10.0 * np.log10(mine / gnpy_eta_centre)
    assert abs(delta_db) < 0.1, f"eta differs from gnpy by {delta_db:+.4f} dB"


def test_closed_form_eta_agrees_with_gnpy_within_a_tenth_of_a_db(gnpy_eta_centre: float) -> None:
    mine = eta_span_closed_form(G652D, SPAN_KM, SYMBOL_RATE_BD, SPACING_HZ, N_CH)
    delta_db = 10.0 * np.log10(mine / gnpy_eta_centre)
    assert abs(delta_db) < 0.1, f"eta differs from gnpy by {delta_db:+.4f} dB"


def test_resulting_gsnr_agrees_with_gnpy_within_a_tenth_of_a_db(gnpy_eta_centre: float) -> None:
    """The number that actually matters: feed both etas through the same ASE
    and optimum-power machinery and compare peak GSNR on the reference link."""
    p_ase = ase_power_w(10, 5.0, 16.0, bandwidth_hz=SYMBOL_RATE_BD)
    mine = 10 * eta_span_closed_form(G652D, SPAN_KM, SYMBOL_RATE_BD, SPACING_HZ, N_CH)
    theirs = 10 * gnpy_eta_centre
    gsnr_mine = 10 * np.log10(float(max_gsnr_lin(p_ase, mine)))
    gsnr_theirs = 10 * np.log10(float(max_gsnr_lin(p_ase, theirs)))
    assert abs(gsnr_mine - gsnr_theirs) < 0.1, (
        f"GSNR {gsnr_mine:.3f} vs gnpy-derived {gsnr_theirs:.3f} dB"
    )
