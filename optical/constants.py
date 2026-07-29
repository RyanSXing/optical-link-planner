"""Physical constants and dB/linear conversions.

Everything downstream works in SI watts internally; dB only appears at the
boundaries (inputs from datasheets, outputs for humans).
"""

from __future__ import annotations

import math

import numpy as np

# --- fundamental ---------------------------------------------------------
H_PLANCK = 6.62607015e-34  # J*s   (exact, SI 2019 definition)
C_LIGHT = 299792458.0  # m/s   (exact, SI definition)

# --- optical reference points --------------------------------------------
NU_C_BAND = 193.4e12  # Hz, ~1550.1 nm, mid C-band
B_REF = 12.5e9  # Hz, 0.1 nm at 1550 nm -- the OSNR reference bandwidth
LAMBDA_C_BAND_NM = 1550.0  # nm, used for the D -> beta2 conversion

# 10/ln(10). Converts a power attenuation in dB/km to nepers/km:
#   10**(-a_db * z / 10) == exp(-a_np * z)  =>  a_np = a_db / DB_PER_NEPER
# Getting this factor wrong (using 8.686, the *field* convention) is the single
# most common bug in GN-model implementations, so it is named and tested.
DB_PER_NEPER = 10.0 / math.log(10.0)  # 4.342944819032518


def db_to_lin(db: float | np.ndarray) -> float | np.ndarray:
    """Power ratio in dB -> linear."""
    return 10.0 ** (np.asarray(db, dtype=float) / 10.0)


def lin_to_db(lin: float | np.ndarray) -> float | np.ndarray:
    """Linear power ratio -> dB."""
    return 10.0 * np.log10(np.asarray(lin, dtype=float))


def dbm_to_w(dbm: float | np.ndarray) -> float | np.ndarray:
    """dBm -> watts."""
    return 10.0 ** (np.asarray(dbm, dtype=float) / 10.0) * 1e-3


def w_to_dbm(w: float | np.ndarray) -> float | np.ndarray:
    """Watts -> dBm."""
    return 10.0 * np.log10(np.asarray(w, dtype=float) / 1e-3)


def photon_energy_j(nu_hz: float = NU_C_BAND) -> float:
    """h*nu, the energy of one photon at `nu_hz`. Joules."""
    return H_PLANCK * nu_hz
