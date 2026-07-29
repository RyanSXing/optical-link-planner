"""Shared fixtures.

`reference_link` is the link the §3.4 validation gates are stated against and
the one quoted in the README: 10 x 80 km of G.652.D, EDFA NF 5 dB, 96 channels
at 32 GBd on a 50 GHz grid.
"""

from __future__ import annotations

import pytest

from optical.fiber import G652D, G654E
from optical.link import Amplifier, GridConfig, Link, Route

REFERENCE_SPANS = 10
REFERENCE_SPAN_KM = 80.0


@pytest.fixture
def reference_route() -> Route:
    return Route(
        name="reference-10x80",
        distance_km=REFERENCE_SPANS * REFERENCE_SPAN_KM,
        span_length_km=REFERENCE_SPAN_KM,
        cable_type="terrestrial_lh",
    )


@pytest.fixture
def reference_grid() -> GridConfig:
    return GridConfig(n_channels=96, spacing_ghz=50.0, symbol_rate_gbd=32.0)


@pytest.fixture
def reference_link(reference_route: Route, reference_grid: GridConfig) -> Link:
    return Link(
        route=reference_route,
        fiber=G652D,
        amplifier=Amplifier("EDFA", noise_figure_db=5.0, max_gain_db=25.0),
        grid=reference_grid,
    )


@pytest.fixture
def subsea_link(reference_grid: GridConfig) -> Link:
    """A short subsea link on G.654.E with 65 km spans, for fiber comparisons."""
    return Link(
        route=Route(
            name="subsea-test",
            distance_km=1300.0,
            span_length_km=65.0,
            cable_type="subsea",
        ),
        fiber=G654E,
        amplifier=Amplifier("EDFA", noise_figure_db=5.0, max_gain_db=25.0),
        grid=reference_grid,
    )
