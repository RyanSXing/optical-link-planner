"""Format ladder, selection logic and capacity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from optical.modulation import (
    FORMATS,
    FORMATS_BY_NAME,
    channel_capacity_gbps,
    margin_db,
    select_format,
    shannon_capacity_gbps,
)


def test_ladder_is_ordered_by_spectral_efficiency() -> None:
    bits = [f.bits_per_symbol for f in FORMATS]
    assert bits == sorted(bits)
    assert bits == [4, 6, 8, 10, 12]


def test_ladder_required_snr_increases_with_order() -> None:
    snrs = [f.required_snr_db for f in FORMATS]
    assert snrs == sorted(snrs)


def test_ladder_names_are_unique() -> None:
    assert len(FORMATS_BY_NAME) == len(FORMATS)


def test_all_formats_are_dual_polarisation_even_bit_counts() -> None:
    assert all(f.bits_per_symbol % 2 == 0 for f in FORMATS)


def test_select_format_picks_the_highest_that_closes() -> None:
    """13.0 required + 1.0 margin = 14.0, so 14.5 dB gets DP-16QAM, not 32QAM."""
    assert select_format(14.5).name == "DP-16QAM"


def test_select_format_respects_the_margin() -> None:
    """Exactly at threshold+margin closes; a hair below does not."""
    assert select_format(14.0).name == "DP-16QAM"
    assert select_format(13.99).name == "DP-8QAM"


def test_select_format_returns_none_below_qpsk() -> None:
    assert select_format(7.0) is None
    assert select_format(7.5) is not None


def test_select_format_zero_margin_relaxes_the_ladder() -> None:
    assert select_format(13.0, margin_db=0.0).name == "DP-16QAM"
    assert select_format(13.0, margin_db=1.0).name == "DP-8QAM"


def test_select_format_tops_out_at_64qam() -> None:
    assert select_format(40.0).name == "DP-64QAM"


def test_select_format_is_monotonic_in_gsnr() -> None:
    bits = [
        (select_format(g).bits_per_symbol if select_format(g) else 0)
        for g in np.arange(4.0, 25.0, 0.25)
    ]
    assert bits == sorted(bits)


def test_capacity_is_bits_times_baud() -> None:
    assert channel_capacity_gbps(FORMATS_BY_NAME["DP-16QAM"], 32.0) == pytest.approx(256.0)
    assert channel_capacity_gbps(FORMATS_BY_NAME["DP-QPSK"], 64.0) == pytest.approx(256.0)


def test_unusable_channel_carries_nothing() -> None:
    assert channel_capacity_gbps(None, 32.0) == 0.0


def test_margin_is_gsnr_above_the_requirement() -> None:
    fmt = FORMATS_BY_NAME["DP-16QAM"]
    assert margin_db(15.5, fmt) == pytest.approx(2.5)
    assert margin_db(15.5, None) is None


def test_shannon_bound_includes_the_dual_polarisation_factor_two() -> None:
    """C = 2 * R_s * log2(1 + GSNR)."""
    assert float(shannon_capacity_gbps(1.0, 32.0)) == pytest.approx(64.0)
    assert float(shannon_capacity_gbps(3.0, 32.0)) == pytest.approx(128.0)


def test_shannon_bound_grows_with_gsnr() -> None:
    vals = shannon_capacity_gbps(np.array([1.0, 10.0, 100.0]), 32.0)
    assert np.all(np.diff(vals) > 0)


def test_practical_ladder_sits_below_the_shannon_bound() -> None:
    """At every rung, the format carries strictly less than theory allows at
    its own threshold GSNR. If this ever fails, a threshold is wrong."""
    for fmt in FORMATS:
        gsnr_lin = 10.0 ** (fmt.required_snr_db / 10.0)
        bound = float(shannon_capacity_gbps(gsnr_lin, 32.0))
        assert channel_capacity_gbps(fmt, 32.0) < bound


def test_shannon_bound_matches_hand_calculation() -> None:
    gsnr_lin = 10.0 ** (19.0 / 10.0)
    expected = 2 * 32.0 * math.log2(1 + gsnr_lin)
    assert float(shannon_capacity_gbps(gsnr_lin, 32.0)) == pytest.approx(expected, rel=1e-12)
