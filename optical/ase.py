"""Amplified spontaneous emission (ASE) accumulation over an amplified line.

Model: a chain of `n_spans` identical spans, each followed by an EDFA whose
gain exactly compensates the span loss (transparent line). Each amplifier adds

    P_ASE,span = NF_lin * (G - 1) * h * nu * B          [watts in bandwidth B]

and, because ASE from different amplifiers is incoherent, the powers add:

    P_ASE = n_spans * NF_lin * (G - 1) * h * nu * B

DERIVATION OF THE "58" IN THE dB SHORTCUT
-----------------------------------------
Divide P_ch by P_ASE and take 10*log10 of both sides, with G = 10**(L_dB/10):

    OSNR_dB = P_ch_dBm - NF_dB - 10*log10(G - 1) - 10*log10(n_spans)
              - 10*log10(h*nu*B_ref / 1 mW)

The last term is a pure constant. At nu = 193.4 THz and B_ref = 12.5 GHz:

    h*nu*B_ref = 6.626e-34 * 193.4e12 * 12.5e9 = 1.602e-9 W = 1.602e-6 mW
    -10*log10(1.602e-6) = 57.95 dB  ->  "58"

and if you further approximate (G - 1) ~ G, then 10*log10(G-1) -> L_dB and you
get the form every link-budget spreadsheet uses:

    OSNR_dB ~ 58 + P_ch_dBm - NF_dB - L_span_dB - 10*log10(n_spans)

That last approximation is NOT free. Replacing (G-1) with G inflates the
assumed ASE power, so the shortcut is *pessimistic*: it understates OSNR by
exactly 10*log10(G/(G-1)) -- 0.46 dB at 10 dB span loss, 0.11 dB at 16 dB, and
shrinking as spans get longer. Erring conservative is the right direction for a
link budget, but the gap is a real bias, not a rounding tolerance.
`osnr_shortcut_error_db` returns it in closed form and the test suite asserts
the two forms differ by precisely that much.
"""

from __future__ import annotations

import numpy as np

from optical.constants import B_REF, NU_C_BAND, db_to_lin, lin_to_db, photon_energy_j

# -10*log10(h*nu*B_ref / 1 mW). Computed, never hardcoded. Rounds to 58.0.
ASE_REFERENCE_CONSTANT_DB: float = float(
    -lin_to_db(photon_energy_j(NU_C_BAND) * B_REF / 1e-3)
)


def amplifier_gain_lin(span_loss_db: float) -> float:
    """Transparent-line amplifier gain (linear) = span loss."""
    return float(db_to_lin(span_loss_db))


def ase_power_w(
    n_spans: int,
    noise_figure_db: float,
    span_loss_db: float,
    bandwidth_hz: float = B_REF,
    nu_hz: float = NU_C_BAND,
) -> float:
    """Total accumulated ASE power in `bandwidth_hz`, watts.

    `bandwidth_hz` matters and is not cosmetic:
      * B_REF (12.5 GHz) gives the OSNR you would read on an OSA (0.1 nm).
      * the symbol rate gives the noise the receiver actually integrates, which
        is what belongs in GSNR.
    Mixing the two is the second most common bug in this kind of model, after
    the dB/neper factor, so the bandwidth is always explicit.
    """
    g = amplifier_gain_lin(span_loss_db)
    return float(
        n_spans * db_to_lin(noise_figure_db) * (g - 1.0) * photon_energy_j(nu_hz) * bandwidth_hz
    )


def osnr_db_linear_form(
    p_ch_dbm: float | np.ndarray,
    n_spans: int,
    noise_figure_db: float,
    span_loss_db: float,
    bandwidth_hz: float = B_REF,
) -> float | np.ndarray:
    """OSNR in dB, computed from the exact linear ASE power."""
    p_ase = ase_power_w(n_spans, noise_figure_db, span_loss_db, bandwidth_hz)
    return np.asarray(p_ch_dbm, dtype=float) - lin_to_db(p_ase / 1e-3)


def osnr_db_shortcut(
    p_ch_dbm: float | np.ndarray,
    n_spans: int,
    noise_figure_db: float,
    span_loss_db: float,
) -> float | np.ndarray:
    """The whiteboard form: 58 + P_ch - NF - L_span - 10*log10(N_spans).

    Reference bandwidth is fixed at B_REF because the 58 is derived for it.
    """
    return (
        ASE_REFERENCE_CONSTANT_DB
        + np.asarray(p_ch_dbm, dtype=float)
        - noise_figure_db
        - span_loss_db
        - 10.0 * np.log10(n_spans)
    )


def osnr_shortcut_error_db(span_loss_db: float) -> float:
    """How much `osnr_db_shortcut` UNDERSTATES OSNR: 10*log10(G / (G-1)) dB.

    Entirely due to approximating the amplifier's noise term (G-1) as G, which
    over-counts ASE and so biases the shortcut pessimistic.
    """
    g = amplifier_gain_lin(span_loss_db)
    return float(lin_to_db(g / (g - 1.0)))


def snr_ase_lin(
    p_ch_w: float | np.ndarray,
    n_spans: int,
    noise_figure_db: float,
    span_loss_db: float,
    bandwidth_hz: float,
) -> float | np.ndarray:
    """Linear signal-to-ASE ratio in `bandwidth_hz`. Used to build GSNR."""
    p_ase = ase_power_w(n_spans, noise_figure_db, span_loss_db, bandwidth_hz)
    return np.asarray(p_ch_w, dtype=float) / p_ase
