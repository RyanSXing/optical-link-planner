"""Modulation format ladder, FEC thresholds and capacity.

The required-SNR column holds APPROXIMATE PUBLISHED VALUES for dual-polarisation
coherent formats with a soft-decision FEC of roughly 20% overhead, back-to-back,
at a post-FEC BER of 1e-15. They are representative of the open literature, not
a measurement and not any vendor's datasheet. Real thresholds move by 1-2 dB
with FEC choice, DSP implementation and transmitter/receiver penalties, so
every capacity number in this project inherits that uncertainty.

The ladder is held as *data* rather than as branches, because it is loaded
verbatim into `dim_modulation` in the warehouse -- one row per entry, same
columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModulationFormat:
    name: str
    bits_per_symbol: int  # dual-polarisation, so DP-QPSK is 4 not 2
    required_snr_db: float
    fec_type: str


# Ordered from most robust to most spectrally efficient.
FORMATS: tuple[ModulationFormat, ...] = (
    ModulationFormat("DP-QPSK", 4, 6.5, "SD-FEC 20%"),
    ModulationFormat("DP-8QAM", 6, 10.0, "SD-FEC 20%"),
    ModulationFormat("DP-16QAM", 8, 13.0, "SD-FEC 20%"),
    ModulationFormat("DP-32QAM", 10, 16.0, "SD-FEC 20%"),
    ModulationFormat("DP-64QAM", 12, 19.0, "SD-FEC 20%"),
)

FORMATS_BY_NAME: dict[str, ModulationFormat] = {f.name: f for f in FORMATS}

DEFAULT_MARGIN_DB = 1.0


def select_format(gsnr_db: float, margin_db: float = DEFAULT_MARGIN_DB) -> ModulationFormat | None:
    """Highest-order format that closes with `margin_db` to spare.

    Returns None if even DP-QPSK does not close -- the channel carries nothing.
    That None is why `fact_channel_performance.modulation_key` is nullable.
    """
    usable = [f for f in FORMATS if f.required_snr_db + margin_db <= gsnr_db]
    return usable[-1] if usable else None


def margin_db(gsnr_db: float, fmt: ModulationFormat | None) -> float | None:
    """How much GSNR the channel has above its format's requirement, dB."""
    if fmt is None:
        return None
    return gsnr_db - fmt.required_snr_db


def channel_capacity_gbps(fmt: ModulationFormat | None, symbol_rate_gbd: float) -> float:
    """Line rate of one channel, Gb/s. Zero if the channel is unusable.

    This is the *information* rate carried on the line at the given symbol rate;
    FEC overhead is already accounted for by the required-SNR thresholds, which
    are post-FEC.
    """
    if fmt is None:
        return 0.0
    return fmt.bits_per_symbol * symbol_rate_gbd


_THRESHOLDS_DB = np.array([f.required_snr_db for f in FORMATS])
_BITS = np.array([f.bits_per_symbol for f in FORMATS])


def bits_per_symbol_vector(gsnr_db: np.ndarray, margin_db: float = DEFAULT_MARGIN_DB) -> np.ndarray:
    """Vectorised `select_format` -> bits/symbol, 0 where the channel is dark.

    Same ladder, same margin rule, no per-channel Python objects. The baseline
    grid search evaluates a few dozen launch powers x a hundred channels per
    link and runs a thousand times over a sweep, so building dataclasses there
    dominated the runtime. `test_modulation.py` pins this against
    `select_format` so the two can never drift.
    """
    idx = np.searchsorted(_THRESHOLDS_DB + margin_db, np.asarray(gsnr_db, dtype=float), "right")
    return np.where(idx == 0, 0, _BITS[np.clip(idx - 1, 0, None)])


def shannon_capacity_gbps(gsnr_lin: float | np.ndarray, symbol_rate_gbd: float) -> np.ndarray:
    """Shannon bound for the same channel, Gb/s.

        C = 2 * R_s * log2(1 + GSNR)

    The leading 2 is dual polarisation: two independent orthogonal channels
    share the same fibre and the same GSNR.

    Kept alongside the practical ladder so the README can show the gap. The
    ladder sits several dB below the bound because it is quantised (you cannot
    transmit 9.3 bits/symbol) and because the thresholds carry implementation
    penalty.
    """
    return 2.0 * symbol_rate_gbd * np.log2(1.0 + np.asarray(gsnr_lin, dtype=float))
