"""API tests against a loaded warehouse.

Thin endpoints deserve thin tests: each one checks the contract (status, shape,
types) and one substantive invariant that would break if the underlying query
were wrong. Skips without a database, like test_schema.py.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def client():
    if not os.environ.get("OLP_DATABASE_URL"):
        pytest.skip("OLP_DATABASE_URL not set; API tests need a live warehouse")
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        health = c.get("/health")
        if health.status_code != 200 or not health.json().get("fact_rows"):
            pytest.skip("warehouse not loaded; run `make run` first")
        yield c


def test_health_reports_a_loaded_warehouse(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["fact_rows"] > 0


def test_openapi_schema_is_served(client) -> None:
    assert client.get("/openapi.json").status_code == 200


# --- /routes ------------------------------------------------------------
def test_routes_lists_every_route(client) -> None:
    resp = client.get("/routes")
    assert resp.status_code == 200
    routes = resp.json()
    assert len(routes) >= 12
    assert {"New York - London"} <= {r["name"] for r in routes}


def test_routes_resolves_both_ends_of_the_geography(client) -> None:
    """The snowflake join must produce a country at both ends, not just one."""
    for route in client.get("/routes").json():
        assert route["origin_country"]
        assert route["dest_country"]
        assert route["origin_city"] != route["dest_city"]


def test_routes_are_ordered_by_distance(client) -> None:
    distances = [r["distance_km"] for r in client.get("/routes").json()]
    assert distances == sorted(distances)


def test_routes_carry_provenance(client) -> None:
    for route in client.get("/routes").json():
        assert route["source_url"].startswith("http")
        assert len(route["distance_basis"]) > 20


# --- /routes/{name}/best-config -----------------------------------------
def test_best_config_returns_the_best_run(client) -> None:
    resp = client.get("/routes/Yellow/best-config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["route_name"] == "Yellow"
    assert body["total_tbps"] > 0
    assert body["channels"] > 0
    assert body["fiber_grade"] in {"G.652.D", "G.654.E"}


def test_best_config_is_at_least_as_good_as_any_channel_listing(client) -> None:
    """The best-config total must not be beaten by the per-channel endpoint for
    the same route -- that would mean the MV picked the wrong run."""
    best = client.get("/routes/Yellow/best-config").json()
    channels = client.get("/routes/Yellow/channels", params={"optimizer": "scipy"}).json()
    listed_tbps = sum(c["capacity_gbps"] for c in channels) / 1000.0
    assert best["total_tbps"] >= listed_tbps - 1e-6


def test_best_config_404s_for_an_unknown_route(client) -> None:
    resp = client.get("/routes/Nonexistent%20Cable/best-config")
    assert resp.status_code == 404


# --- /routes/{name}/channels --------------------------------------------
def test_channels_returns_the_fact_grain(client) -> None:
    channels = client.get("/routes/Yellow/channels").json()
    assert len(channels) > 1
    assert [c["channel_index"] for c in channels] == sorted(c["channel_index"] for c in channels)


def test_channels_gsnr_composition_holds(client) -> None:
    """1/GSNR = 1/OSNR + 1/SNR_NLI on what the API actually serves."""
    import math

    for c in client.get("/routes/Yellow/channels").json():
        recomposed = -10 * math.log10(10 ** (-c["osnr_db"] / 10) + 10 ** (-c["nli_db"] / 10))
        assert recomposed == pytest.approx(c["gsnr_db"], abs=0.01)


def test_channels_wavelengths_fall_as_frequency_rises(client) -> None:
    channels = client.get("/routes/Yellow/channels").json()
    freqs = [c["frequency_thz"] for c in channels]
    waves = [c["wavelength_nm"] for c in channels]
    assert freqs == sorted(freqs)
    assert waves == sorted(waves, reverse=True)


def test_channels_rejects_an_unknown_optimizer(client) -> None:
    resp = client.get("/routes/Yellow/channels", params={"optimizer": "gradient-descent"})
    assert resp.status_code == 422


def test_channels_uniform_optimizer_uses_one_format(client) -> None:
    channels = client.get("/routes/Yellow/channels", params={"optimizer": "uniform"}).json()
    formats = {c["modulation_format"] for c in channels if c["modulation_format"]}
    assert len(formats) == 1


def test_channels_404s_for_an_unknown_route(client) -> None:
    assert client.get("/routes/Nope/channels").status_code == 404


# --- /compare/fibers ----------------------------------------------------
def test_compare_fibers_covers_every_route(client) -> None:
    resp = client.get("/compare/fibers")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == len(client.get("/routes").json())


def test_g654e_wins_on_long_subsea_routes(client) -> None:
    """The physical claim, served through the API: ultra-low-loss large-area
    fiber must beat standard single-mode where it is actually deployed."""
    long_subsea = [
        r
        for r in client.get("/compare/fibers").json()
        if r["cable_type"] == "subsea" and r["distance_km"] >= 5000
    ]
    assert long_subsea
    assert all(r["g654e_tbps"] >= r["g652d_tbps"] for r in long_subsea)
    assert any(r["pct_gain"] and r["pct_gain"] > 5 for r in long_subsea)
