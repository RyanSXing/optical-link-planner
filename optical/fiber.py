"""Fiber parameters and the loss/effective-length algebra the GN model needs.

Fiber parameters are published values taken from ITU-T Recommendations; the
recommendation number is carried on each instance in `source_ref` so any number
in the warehouse can be traced back to its source. No vendor-specific or
proprietary data is used anywhere in this project.

UNIT DISCIPLINE
---------------
`alpha_db_km` is a *power* attenuation in dB/km. The GN model wants it in
nepers/km, also as a power coefficient:

    P(z) = P(0) * 10**(-alpha_db_km * z / 10) = P(0) * exp(-alpha_np_km * z)
    =>  alpha_np_km = alpha_db_km / (10/ln 10) = alpha_db_km / 4.342944819

Some of the literature (including Poggiolini's papers) writes the fiber loss as
`exp(-2*alpha*z)` where that `alpha` is the *field* coefficient, i.e. half of
ours. Wherever this project says `alpha_np_km` it means the power coefficient,
so Poggiolini's `2*alpha` is our `alpha_np_km`, and his asymptotic length
`1/(2*alpha)` is our `1/alpha_np_km`. This matches the convention used by
oopt-gnpy (`gnpy.core.science_utils`), which is what we cross-check against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from optical.constants import C_LIGHT, DB_PER_NEPER, LAMBDA_C_BAND_NM

# c expressed in nm/ps, so the D -> beta2 conversion stays in practical units.
C_NM_PER_PS = C_LIGHT * 1e9 / 1e12  # 299792.458 nm/ps


def dispersion_to_beta2(
    dispersion_ps_nm_km: float, wavelength_nm: float = LAMBDA_C_BAND_NM
) -> float:
    """Chromatic dispersion D [ps/(nm*km)] -> group-velocity dispersion beta2 [ps^2/km].

        beta2 = -D * lambda^2 / (2*pi*c)

    The sign is negative in the anomalous-dispersion regime (D > 0), which is
    where every fiber in this project operates. The GN model only ever uses
    |beta2|, but we keep the sign so the value is physically honest.

    Sanity: D = 16.5 ps/(nm*km) at 1550 nm -> beta2 ~ -21.04 ps^2/km.
    """
    return -dispersion_ps_nm_km * wavelength_nm**2 / (2.0 * math.pi * C_NM_PER_PS)


@dataclass(frozen=True)
class Fiber:
    """A fiber type. Immutable so it can be shared across a sweep safely."""

    itu_grade: str
    alpha_db_km: float  # power attenuation, dB/km
    beta2_ps2_km: float  # GVD, ps^2/km (negative for anomalous dispersion)
    gamma_w_km: float  # nonlinear coefficient, 1/(W*km)
    a_eff_um2: float  # effective area, um^2
    dispersion_ps_nm_km: float  # D, ps/(nm*km) -- kept for reporting
    source_ref: str  # the ITU-T Recommendation this came from

    # -- loss algebra -----------------------------------------------------
    @property
    def alpha_np_km(self) -> float:
        """Power attenuation coefficient, nepers/km."""
        return self.alpha_db_km / DB_PER_NEPER

    def effective_length_km(self, span_length_km: float) -> float:
        """L_eff = (1 - exp(-alpha_np * L)) / alpha_np.

        The length of lossless fiber that would produce the same accumulated
        nonlinear phase as the real, lossy span.
        """
        a = self.alpha_np_km
        return (1.0 - math.exp(-a * span_length_km)) / a

    @property
    def asymptotic_length_km(self) -> float:
        """L_eff as span length -> infinity, i.e. 1/alpha_np."""
        return 1.0 / self.alpha_np_km

    def span_loss_db(self, span_length_km: float) -> float:
        """Total fiber loss of one span, dB. This is also the gain the
        amplifier at the end of the span must supply to restore the level."""
        return self.alpha_db_km * span_length_km

    # -- derived ----------------------------------------------------------
    @property
    def beta2_s2_km(self) -> float:
        """|beta2| in SI-per-km: s^2/km. (1 ps^2 = 1e-24 s^2.)"""
        return self.beta2_ps2_km * 1e-24


# ---------------------------------------------------------------------------
# Published fiber types.
#
# Values are the typical/representative numbers from the cited ITU-T
# Recommendations and their appendices. They are *published nominal* values,
# not measurements of any particular cable.
# ---------------------------------------------------------------------------

G652D = Fiber(
    itu_grade="G.652.D",
    alpha_db_km=0.20,
    beta2_ps2_km=dispersion_to_beta2(16.5),
    gamma_w_km=1.3,
    a_eff_um2=80.0,
    dispersion_ps_nm_km=16.5,
    source_ref="ITU-T G.652 (11/2016), single-mode fiber, terrestrial",
)

G654E = Fiber(
    itu_grade="G.654.E",
    alpha_db_km=0.16,
    beta2_ps2_km=dispersion_to_beta2(20.5),
    gamma_w_km=0.8,
    a_eff_um2=125.0,
    dispersion_ps_nm_km=20.5,
    source_ref="ITU-T G.654 (03/2020), cut-off shifted / large-Aeff, subsea",
)

FIBERS: dict[str, Fiber] = {f.itu_grade: f for f in (G652D, G654E)}
