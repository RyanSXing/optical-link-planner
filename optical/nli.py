"""Nonlinear interference (NLI) via the incoherent Gaussian Noise model.

REFERENCES
----------
[1] P. Poggiolini, G. Bosco, A. Carena, V. Curri, Y. Jiang, F. Forghieri,
    "The GN-Model of Fiber Non-Linear Propagation and its Applications,"
    J. Lightwave Technol., vol. 32, no. 4, pp. 694-721, Feb. 2014.
    doi:10.1109/JLT.2013.2295208
[2] P. Poggiolini, "The GN Model of Non-Linear Propagation in Uncompensated
    Coherent Optical Systems," J. Lightwave Technol., vol. 30, no. 24,
    pp. 3857-3879, Dec. 2012. Extended preprint: arXiv:1209.0394.
    Equations (120) and (123) are the two transcribed below.
[3] Telecom Infra Project, oopt-gnpy, `gnpy/core/science_utils.py`,
    `NliSolver._gn_analytic` and `NliSolver._psi`.
    https://github.com/Telecominfraproject/oopt-gnpy
    Used as the transcription source, since it is a maintained reference
    implementation that cites [2] equation-by-equation. Its module constants
    are SPM_WEIGHT = 16/27 and XPM_WEIGHT = 2 * 16/27 = 32/27.

WHAT IS IMPLEMENTED
-------------------
Two forms, which must agree; the test suite asserts they do to within 2%.

1. `eta_span_per_channel` -- the pairwise (SPM + XPM) sum, eq. (120)+(123)
   of [2] as implemented by [3], specialised to a uniform WDM comb. This
   gives a *different* eta per channel: the comb edges see fewer XPM
   contributors than the centre, so they tolerate more launch power. This is
   what makes per-channel launch-power optimization a real optimization
   rather than a no-op, so it is the default.

2. `eta_span_closed_form` -- the single-asinh centre-channel closed form of
   [1]. Cheap, analytic, and the thing the closed-form optimum in `snr.py` is
   reasoned about with.

MODEL AND ITS UNITS
-------------------
NLI is treated as additive Gaussian noise whose power in the channel bandwidth
is cubic in launch power, and which accumulates *incoherently* (power-wise,
not field-wise) across identical spans:

    P_NLI = eta_total * P_ch**3,    eta_total = n_spans * eta_span

so eta has units of 1/W^2. Incoherent accumulation ignores the correlation of
NLI generated in successive spans; it is the standard engineering
simplification and is optimistic by a fraction of a dB on long links. Noted in
the README under Limitations.

Symbol units used throughout this module:
    gamma      1/(W*km)      nonlinear coefficient
    beta2      s^2/km        group-velocity dispersion (magnitude used)
    L_eff      km            effective length of one span
    L_a        km            asymptotic effective length, 1/alpha_np
    R_s        Hz (baud)     symbol rate
    df         Hz            channel spacing offset between two channels
    eta        1/W^2         NLI coefficient
"""

from __future__ import annotations

import numpy as np

from optical.fiber import Fiber

# Transcribed from [3]; derived in [2] eq. (120). The SPM term carries 16/27,
# each XPM (cross-channel) term twice that.
SPM_WEIGHT = 16.0 / 27.0
XPM_WEIGHT = 2.0 * (16.0 / 27.0)


def psi(
    df_hz: np.ndarray | float,
    symbol_rate_bd: float,
    beta2_s2_km: float,
    l_eff_km: float,
    l_a_km: float,
) -> np.ndarray:
    """Eq. (123) of [2] -- the frequency-domain overlap factor, units km^2/s^2.

    Transcribed from [3] `NliSolver._psi`, specialised to a comb in which every
    channel has the same symbol rate and the same beta2:

        psi = [ asinh(pi^2 * L_a * |b2| * R_s * (df + R_s/2))
              - asinh(pi^2 * L_a * |b2| * R_s * (df - R_s/2)) ] / 2
              * L_eff^2 / (2*pi*|b2|*L_a)

    `df` is the frequency offset of the interfering ("pump") channel from the
    channel under test; df = 0 recovers the SPM term. psi is even in df.
    """
    b2 = abs(beta2_s2_km)
    df = np.asarray(df_hz, dtype=float)
    k = np.pi**2 * l_a_km * b2 * symbol_rate_bd
    out = (
        np.arcsinh(k * (df + symbol_rate_bd / 2.0))
        - np.arcsinh(k * (df - symbol_rate_bd / 2.0))
    ) / 2.0
    return out * l_eff_km**2 / (2.0 * np.pi * b2 * l_a_km)


def eta_span_per_channel(
    fiber: Fiber,
    span_length_km: float,
    symbol_rate_bd: float,
    spacing_hz: float,
    n_channels: int,
) -> np.ndarray:
    """Per-channel NLI coefficient for one span, shape (n_channels,), units 1/W^2.

    From [2] eq. (120) as implemented in [3]:

        eta[i] = gamma^2 * sum_j ( w_ij * psi(f_j - f_i) ) / R_s^2

    with w_ij = SPM_WEIGHT for j == i and XPM_WEIGHT otherwise. (In [3] the
    generic form divides by R_cut * R_pump^2 and multiplies back by R_cut; with
    one common symbol rate that collapses to the 1/R_s^2 written here.)

    Note this is the coefficient for *uniform* launch power, i.e.
    P_NLI[i] = eta[i] * P^3. The per-channel generalisation for a non-uniform
    power vector is `nli_power_w`, which keeps the P_i * P_j^2 structure.
    """
    idx = np.arange(n_channels, dtype=float)
    df = (idx[np.newaxis, :] - idx[:, np.newaxis]) * spacing_hz  # [cut, pump]
    p = psi(
        df,
        symbol_rate_bd,
        fiber.beta2_s2_km,
        fiber.effective_length_km(span_length_km),
        fiber.asymptotic_length_km,
    )
    weight = np.where(df == 0.0, SPM_WEIGHT, XPM_WEIGHT)
    return fiber.gamma_w_km**2 * (weight * p).sum(axis=1) / symbol_rate_bd**2


def eta_matrix_span(
    fiber: Fiber,
    span_length_km: float,
    symbol_rate_bd: float,
    spacing_hz: float,
    n_channels: int,
) -> np.ndarray:
    """The (n_channels, n_channels) matrix behind `eta_span_per_channel`.

    Row i, column j is the 1/W^2 coefficient with which channel j's power
    squared beats on channel i:  P_NLI[i] = sum_j eta[i, j] * P[i] * P[j]^2.
    Needed once launch powers stop being uniform (Phase 2).
    """
    idx = np.arange(n_channels, dtype=float)
    df = (idx[np.newaxis, :] - idx[:, np.newaxis]) * spacing_hz
    p = psi(
        df,
        symbol_rate_bd,
        fiber.beta2_s2_km,
        fiber.effective_length_km(span_length_km),
        fiber.asymptotic_length_km,
    )
    weight = np.where(df == 0.0, SPM_WEIGHT, XPM_WEIGHT)
    return fiber.gamma_w_km**2 * weight * p / symbol_rate_bd**2


def eta_span_closed_form(
    fiber: Fiber,
    span_length_km: float,
    symbol_rate_bd: float,
    spacing_hz: float,
    n_channels: int,
) -> float:
    """Centre-channel single-asinh closed form of [1], units 1/W^2.

        eta_span = (8/27) * gamma^2 * L_eff^2 / (pi * |b2| * L_a * R_s^2)
                   * asinh( (pi^2/2) * |b2| * L_a * R_s^2 * N_ch^(2*R_s/df) )

    Provenance of each piece:
      * The prefactor is SPM_WEIGHT/2 = 8/27. The halving is not a fudge: the
        SPM term of `psi` is [asinh(x) - asinh(-x)]/2 = asinh(x), and folding
        that 1/2 into 16/27 gives 8/27.
      * L_eff^2 in the numerator and L_a in the denominator -- note they are
        NOT the same length. L_eff = (1-exp(-alpha*L))/alpha depends on the
        span; L_a = 1/alpha does not.
      * N_ch^(2*R_s/spacing) extends the single-channel asinh argument to the
        full comb. It is exact in the Nyquist limit (spacing == R_s, where it
        becomes N_ch^2 and the asinh argument is (pi^2/2)|b2| L_a B_WDM^2 with
        B_WDM = N_ch*R_s) and interpolates for wider grids.

    Sanity check on units: gamma^2 [1/(W^2 km^2)] * L_eff^2 [km^2]
    / (|b2| [s^2/km] * L_a [km] * R_s^2 [1/s^2]) = 1/W^2. If L_a is left out of
    the denominator -- an easy slip -- the result is km/W^2 and everything
    downstream is wrong by a length.
    """
    b2 = abs(fiber.beta2_s2_km)
    l_eff = fiber.effective_length_km(span_length_km)
    l_a = fiber.asymptotic_length_km
    prefactor = (
        (8.0 / 27.0)
        * fiber.gamma_w_km**2
        * l_eff**2
        / (np.pi * b2 * l_a * symbol_rate_bd**2)
    )
    comb = float(n_channels) ** (2.0 * symbol_rate_bd / spacing_hz)
    arg = (np.pi**2 / 2.0) * b2 * l_a * symbol_rate_bd**2 * comb
    return float(prefactor * np.arcsinh(arg))


def nli_power_w(
    eta_matrix: np.ndarray, launch_powers_w: np.ndarray, n_spans: int
) -> np.ndarray:
    """P_NLI[i] = n_spans * sum_j eta[i, j] * P[i] * P[j]^2, watts.

    Cubic in power overall, but only *linear* in the channel's own power once
    the interferers are held fixed -- which is exactly why the per-channel
    optimum is not simply the uniform optimum.
    """
    p = np.asarray(launch_powers_w, dtype=float)
    return n_spans * p * (eta_matrix @ (p**2))
