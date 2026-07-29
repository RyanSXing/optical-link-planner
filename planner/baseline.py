"""Uniform-launch-power baseline.

This is the comparison point for the headline capacity-gain number, so it has
to be a FAIR baseline. The comparison is against the *best* uniform launch
power found by an exhaustive grid search -- not against an arbitrary fixed
power like -6 dBm, which would manufacture a large gain out of nothing.

WHAT "UNIFORM" MEANS HERE
-------------------------
Two things, matching how a system without per-channel provisioning actually
runs:

  1. One launch power for every channel, chosen as the best such value.
  2. One line format for every channel, chosen as the highest format that
     *every* usable channel can close.

Point 2 is the one that carries weight. Channel GSNR is not flat across a
loaded C band -- fiber loss varies with wavelength and the comb edges see less
nonlinear interference than the centre -- so a system forced to run one common
format has to size that format for its worst channel, and every better channel
wastes the difference. Per-channel provisioning recovers exactly that waste.

`uniform_format=False` isolates the launch-power component alone, which is the
smaller of the two effects and is reported separately rather than folded in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optical.constants import dbm_to_w
from optical.link import ChannelResult, Link, evaluate, total_capacity_tbps
from optical.modulation import FORMATS_BY_NAME, bits_per_symbol_vector

DEFAULT_GRID_DBM = np.arange(-8.0, 6.01, 0.1)


@dataclass(frozen=True)
class BaselineResult:
    launch_power_dbm: float
    total_capacity_tbps: float
    channels: list[ChannelResult]
    n_grid_points: int
    common_format: str | None = None


def _uniform_format_capacity_tbps(
    channels: list[ChannelResult], symbol_rate_gbd: float
) -> tuple[float, str | None]:
    """Capacity if every usable channel must run the same format.

    The common format is the weakest format selected by any usable channel --
    i.e. the highest one all of them close. Channels that cannot close even
    DP-QPSK stay dark and contribute nothing, in the uniform case exactly as in
    the optimized case.
    """
    usable = [c.modulation_format for c in channels if c.modulation_format is not None]
    if not usable:
        return 0.0, None
    common = min(usable, key=lambda name: FORMATS_BY_NAME[name].bits_per_symbol)
    bits = FORMATS_BY_NAME[common].bits_per_symbol
    return len(usable) * bits * symbol_rate_gbd / 1000.0, common


def best_uniform_power(
    link: Link, grid_dbm: np.ndarray = DEFAULT_GRID_DBM, uniform_format: bool = True
) -> BaselineResult:
    """Exhaustive search for the single best uniform launch power.

    Capacity is a staircase in launch power, so a wide band of powers usually
    ties on capacity. Ties are broken on total GSNR margin: among the powers
    that deliver the most Tb/s, take the one that delivers it with the most
    headroom. Without this the search returns whichever end of the plateau it
    scanned first -- a power several dB from the physical optimum that happens
    to tie -- which would be an honest capacity number attached to a
    misleading launch power.
    """
    p_ase = link.ase_power_w()
    eta_matrix = link.eta_matrix()
    n_spans = link.n_spans
    r_s = link.grid.symbol_rate_gbd

    best_p: float | None = None
    best_key: tuple[float, float] | None = None
    for p in grid_dbm:
        p_w = dbm_to_w(np.full(link.grid.n_channels, float(p)))
        p_nli = n_spans * p_w * (eta_matrix @ (p_w**2))
        gsnr_db = 10.0 * np.log10(p_w / (p_ase + p_nli))
        bits = bits_per_symbol_vector(gsnr_db, link.margin_db)
        usable = bits > 0
        if not usable.any():
            total, headroom = 0.0, 0.0
        elif uniform_format:
            total = float(usable.sum() * bits[usable].min() * r_s) / 1000.0
            headroom = float(gsnr_db[usable].sum())
        else:
            total = float((bits * r_s).sum()) / 1000.0
            headroom = float(gsnr_db[usable].sum())
        key = (total, headroom)
        if best_key is None or key > best_key:
            best_key, best_p = key, float(p)

    assert best_p is not None, "grid_dbm must not be empty"
    # Re-evaluate the winner once, properly, to get the full per-channel records.
    channels = evaluate(link, best_p)
    if uniform_format:
        total, common = _uniform_format_capacity_tbps(channels, r_s)
    else:
        total, common = total_capacity_tbps(channels), None
    return BaselineResult(best_p, total, channels, len(grid_dbm), common)


def closed_form_uniform_power(link: Link) -> BaselineResult:
    """The analytic LOGO ("local optimization, global optimization") answer:
    set every channel to the closed-form optimum of the centre channel.

    Costs one evaluation instead of a few hundred and lands within a fraction
    of a dB of the grid search, which is the practical argument for the closed
    form existing at all.
    """
    import numpy as _np

    from optical.snr import optimum_launch_power_dbm

    n = link.grid.n_channels
    eta_centre = float(link.eta_total_per_channel()[n // 2])
    p_ase_centre = float(_np.atleast_1d(link.ase_power_w())[n // 2])
    p_opt = float(optimum_launch_power_dbm(p_ase_centre, eta_centre))
    channels = evaluate(link, p_opt)
    return BaselineResult(p_opt, total_capacity_tbps(channels), channels, 1)
