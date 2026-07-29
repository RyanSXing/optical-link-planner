"""Route / amplifier / grid definitions and end-to-end link evaluation.

`evaluate` is the single entry point the rest of the project uses: hand it a
`Link` and a launch-power vector, get back one record per channel. The records
are per-channel even where the physics is currently channel-flat, because that
is the grain of the fact table and because per-channel launch-power
optimization (Phase 2) drops straight in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from optical.ase import ase_power_w
from optical.constants import B_REF, C_LIGHT, dbm_to_w, lin_to_db
from optical.fiber import Fiber
from optical.modulation import (
    ModulationFormat,
    channel_capacity_gbps,
    select_format,
    shannon_capacity_gbps,
)
from optical.nli import eta_matrix_span, nli_power_w
from optical.snr import gsnr_lin

# ITU-T G.694.1 puts the C-band lower edge near 191.6 THz (1565 nm).
C_BAND_LOWER_EDGE_THZ = 191.6


@dataclass(frozen=True)
class Route:
    """A physical path. `span_length_km` is the *target* span length; the actual
    span length is distance/span_count so that total distance is preserved
    exactly rather than being rounded away."""

    name: str
    distance_km: float
    span_length_km: float
    cable_type: str = "terrestrial_lh"  # subsea | terrestrial_lh | metro_dci
    landing_a: str = ""
    landing_b: str = ""
    city_a: str = ""
    city_b: str = ""
    country_a: str = ""
    country_b: str = ""
    region: str = ""
    source_url: str = ""

    @property
    def span_count(self) -> int:
        return max(1, round(self.distance_km / self.span_length_km))

    @property
    def actual_span_length_km(self) -> float:
        return self.distance_km / self.span_count


@dataclass(frozen=True)
class Amplifier:
    technology: str = "EDFA"  # EDFA | Raman
    noise_figure_db: float = 5.0
    max_gain_db: float = 25.0


@dataclass(frozen=True)
class GridConfig:
    """A WDM comb: how many channels, how far apart, how fast."""

    n_channels: int = 96
    spacing_ghz: float = 50.0
    symbol_rate_gbd: float = 32.0
    start_frequency_thz: float = C_BAND_LOWER_EDGE_THZ

    @property
    def spacing_hz(self) -> float:
        return self.spacing_ghz * 1e9

    @property
    def symbol_rate_bd(self) -> float:
        return self.symbol_rate_gbd * 1e9

    @cached_property
    def frequencies_thz(self) -> np.ndarray:
        return self.start_frequency_thz + np.arange(self.n_channels) * self.spacing_ghz * 1e-3

    @cached_property
    def wavelengths_nm(self) -> np.ndarray:
        return C_LIGHT / (self.frequencies_thz * 1e12) * 1e9

    @cached_property
    def bands(self) -> list[str]:
        return ["C" if f >= C_BAND_LOWER_EDGE_THZ else "L" for f in self.frequencies_thz]

    def occupied_bandwidth_thz(self) -> float:
        return self.n_channels * self.spacing_ghz * 1e-3


@dataclass(frozen=True)
class Link:
    route: Route
    fiber: Fiber
    amplifier: Amplifier = field(default_factory=Amplifier)
    grid: GridConfig = field(default_factory=GridConfig)
    margin_db: float = 1.0

    @property
    def span_loss_db(self) -> float:
        """Span loss at 1550 nm. Band-average figure, used for reporting and
        for the NLI model; see `span_loss_db_per_channel` for the real thing."""
        return self.fiber.span_loss_db(self.route.actual_span_length_km)

    def span_loss_db_per_channel(self) -> np.ndarray:
        """Span loss at each channel's own wavelength, dB.

        The amplifier is assumed to restore each channel exactly, so a channel
        at the lossy end of the band pays its extra loss in ASE on every span.
        """
        return np.asarray(
            self.fiber.span_loss_db_at(self.route.actual_span_length_km, self.grid.wavelengths_nm),
            dtype=float,
        )

    @property
    def n_spans(self) -> int:
        return self.route.span_count

    def ase_power_w(self, bandwidth_hz: float | None = None) -> np.ndarray:
        """Accumulated ASE per channel, watts. Defaults to the symbol-rate
        bandwidth, which is what belongs in GSNR."""
        bw = self.grid.symbol_rate_bd if bandwidth_hz is None else bandwidth_hz
        return np.asarray(
            [
                ase_power_w(self.n_spans, self.amplifier.noise_figure_db, float(loss), bw)
                for loss in self.span_loss_db_per_channel()
            ],
            dtype=float,
        )

    def eta_matrix(self) -> np.ndarray:
        """Per-span NLI coupling matrix, 1/W^2. Cached by the caller if hot.

        Uses the band-average (1550 nm) attenuation rather than each channel's
        own. The wavelength dependence of loss reaches NLI only through L_eff,
        where a 10% swing in alpha moves eta by well under a dB -- an order of
        magnitude smaller than its effect on ASE, which is exact here. Stated
        in the README under Limitations.
        """
        return eta_matrix_span(
            self.fiber,
            self.route.actual_span_length_km,
            self.grid.symbol_rate_bd,
            self.grid.spacing_hz,
            self.grid.n_channels,
        )

    def eta_total_per_channel(self) -> np.ndarray:
        """Row sums x n_spans: the scalar eta each channel sees under uniform
        power, so that P_NLI = eta * P^3. This is the quantity the closed-form
        optimum is taken against."""
        return self.n_spans * self.eta_matrix().sum(axis=1)


@dataclass(frozen=True)
class ChannelResult:
    channel_index: int
    frequency_thz: float
    wavelength_nm: float
    band: str
    launch_power_dbm: float
    osnr_db: float  # signal-to-ASE ratio IN THE SYMBOL-RATE BANDWIDTH
    osnr_0p1nm_db: float  # the same thing referenced to 0.1 nm, OSA convention
    nli_db: float  # signal-to-NLI ratio, same bandwidth as osnr_db
    gsnr_db: float
    margin_db: float | None
    modulation_format: str | None
    capacity_gbps: float
    shannon_capacity_gbps: float


def evaluate(link: Link, launch_powers_dbm: np.ndarray | float) -> list[ChannelResult]:
    """Evaluate every channel of `link` at the given launch powers.

    `launch_powers_dbm` may be a scalar (uniform) or a vector of length
    n_channels. Noise powers are referenced to the symbol rate throughout, so
    that 1/GSNR = 1/OSNR + 1/SNR_NLI holds exactly -- an identity the warehouse
    tests re-check on the loaded rows.
    """
    grid = link.grid
    n = grid.n_channels
    p_dbm = np.broadcast_to(np.asarray(launch_powers_dbm, dtype=float), (n,)).astype(float)
    p_w = dbm_to_w(p_dbm)

    p_ase = link.ase_power_w()
    p_nli = nli_power_w(link.eta_matrix(), p_w, link.n_spans)

    snr_ase_db = lin_to_db(p_w / p_ase)
    snr_nli_db = lin_to_db(p_w / p_nli)
    gsnr = gsnr_lin(p_w, p_ase, p_nli)
    gsnr_db = lin_to_db(gsnr)
    osnr_0p1nm_db = lin_to_db(p_w / link.ase_power_w(B_REF))

    out: list[ChannelResult] = []
    for i in range(n):
        fmt: ModulationFormat | None = select_format(float(gsnr_db[i]), link.margin_db)
        out.append(
            ChannelResult(
                channel_index=i,
                frequency_thz=float(grid.frequencies_thz[i]),
                wavelength_nm=float(grid.wavelengths_nm[i]),
                band=grid.bands[i],
                launch_power_dbm=float(p_dbm[i]),
                osnr_db=float(snr_ase_db[i]),
                osnr_0p1nm_db=float(osnr_0p1nm_db[i]),
                nli_db=float(snr_nli_db[i]),
                gsnr_db=float(gsnr_db[i]),
                margin_db=(None if fmt is None else float(gsnr_db[i]) - fmt.required_snr_db),
                modulation_format=(None if fmt is None else fmt.name),
                capacity_gbps=channel_capacity_gbps(fmt, grid.symbol_rate_gbd),
                shannon_capacity_gbps=float(
                    shannon_capacity_gbps(float(gsnr[i]), grid.symbol_rate_gbd)
                ),
            )
        )
    return out


def total_capacity_tbps(results: list[ChannelResult]) -> float:
    """Sum of channel capacities, Tb/s. Additive by construction -- this is why
    `capacity_gbps` is the fact table's headline measure."""
    return sum(r.capacity_gbps for r in results) / 1000.0
