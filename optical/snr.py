"""GSNR composition and the closed-form optimum launch power.

GSNR ("generalised SNR") folds linear amplifier noise and nonlinear
interference into a single effective SNR, which is what the receiver sees:

    GSNR = P_ch / (P_ASE + P_NLI)  =  P / (P_ASE + eta * P^3)

both noise terms measured in the same bandwidth -- here the symbol rate, since
that is what the receiver integrates. (OSNR quoted in 0.1 nm is a different,
reporting-only quantity; see `ase.py`.)

THE CLOSED-FORM OPTIMUM
-----------------------
Maximise GSNR(P) = P / (P_ASE + eta*P^3). Setting d(GSNR)/dP = 0:

    (P_ASE + eta*P^3) - P*(3*eta*P^2) = 0
    P_ASE - 2*eta*P^3 = 0
    P_opt = (P_ASE / (2*eta))**(1/3)

Three consequences worth knowing cold, all asserted in tests/test_snr.py:

  1. At the optimum, P_NLI = eta*P_opt^3 = P_ASE/2 exactly. The optimum is
     where nonlinear noise is *half* the linear noise -- not where they are
     equal, which is the common wrong answer.
  2. GSNR_max = P_opt / (P_ASE + P_ASE/2) = (2/3) * P_opt / P_ASE.
  3. P_opt is independent of span count. Both P_ASE and eta_total scale
     linearly with n_spans, so n cancels inside the cube root. Reach costs you
     GSNR (which falls as 1/n) but does not move the optimum power.
"""

from __future__ import annotations

import numpy as np

from optical.constants import dbm_to_w, w_to_dbm


def gsnr_lin(
    p_ch_w: float | np.ndarray, p_ase_w: float | np.ndarray, p_nli_w: float | np.ndarray
) -> np.ndarray:
    """GSNR (linear) from explicit noise powers, all in the same bandwidth."""
    return np.asarray(p_ch_w, dtype=float) / (
        np.asarray(p_ase_w, dtype=float) + np.asarray(p_nli_w, dtype=float)
    )


def gsnr_lin_from_eta(
    p_ch_w: float | np.ndarray, p_ase_w: float | np.ndarray, eta_total: float | np.ndarray
) -> np.ndarray:
    """GSNR (linear) for the uniform-power case, where P_NLI = eta * P^3."""
    p = np.asarray(p_ch_w, dtype=float)
    return p / (np.asarray(p_ase_w, dtype=float) + np.asarray(eta_total, dtype=float) * p**3)


def optimum_launch_power_w(
    p_ase_w: float | np.ndarray, eta_total: float | np.ndarray
) -> np.ndarray:
    """P_opt = (P_ASE / (2*eta))**(1/3), watts."""
    return (np.asarray(p_ase_w, dtype=float) / (2.0 * np.asarray(eta_total, dtype=float))) ** (
        1.0 / 3.0
    )


def optimum_launch_power_dbm(
    p_ase_w: float | np.ndarray, eta_total: float | np.ndarray
) -> np.ndarray:
    """P_opt in dBm."""
    return w_to_dbm(optimum_launch_power_w(p_ase_w, eta_total))


def max_gsnr_lin(p_ase_w: float | np.ndarray, eta_total: float | np.ndarray) -> np.ndarray:
    """GSNR at the optimum = (2/3) * P_opt / P_ASE, linear."""
    p_ase = np.asarray(p_ase_w, dtype=float)
    return (2.0 / 3.0) * optimum_launch_power_w(p_ase, eta_total) / p_ase


def nli_at_optimum_w(p_ase_w: float | np.ndarray) -> np.ndarray:
    """P_NLI at the optimum launch power. Exactly half the ASE power."""
    return np.asarray(p_ase_w, dtype=float) / 2.0


def gsnr_db_sweep(
    launch_powers_dbm: np.ndarray, p_ase_w: float, eta_total: float
) -> np.ndarray:
    """GSNR in dB over a vector of launch powers. Used for the README figure
    showing the nonlinear rollover."""
    p_w = dbm_to_w(np.asarray(launch_powers_dbm, dtype=float))
    return 10.0 * np.log10(gsnr_lin_from_eta(p_w, p_ase_w, eta_total))
