"""Read-only FastAPI over the warehouse.

Thin on purpose. Each endpoint is one query from warehouse/analytics.sql with
parameters bound; there is no business logic here, because the business logic
is the physics in `optical/` and the aggregation in SQL. An API layer that
recomputed anything would be a second place for the numbers to disagree.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

_engine: Engine | None = None


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        url = os.environ.get("OLP_DATABASE_URL")
        if not url:
            raise RuntimeError("OLP_DATABASE_URL is not set")
        _engine = create_engine(url, future=True, pool_pre_ping=True)
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None


app = FastAPI(
    title="Optical Link Capacity Planner",
    description=(
        "Predicts end-to-end optical system performance (GSNR per channel) and "
        "reports the equipment configuration that maximises Tb/s at a given reach. "
        "Public data only: TeleGeography route lengths, published ITU-T fiber "
        "parameters, published EDFA noise-figure ranges."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# --- response models -----------------------------------------------------
class RouteOut(BaseModel):
    name: str
    distance_km: float
    span_length_km: float
    span_count: int
    cable_type: str
    origin_city: str
    origin_country: str
    dest_city: str
    dest_country: str
    distance_basis: str
    source_url: str


class BestConfigOut(BaseModel):
    route_name: str
    distance_km: float
    span_count: int
    cable_type: str
    fiber_grade: str
    noise_figure_db: float
    optimizer: str
    scenario_name: str
    total_tbps: float
    mean_gsnr_db: float
    worst_margin_db: float | None
    mean_launch_dbm: float
    channels: int
    dark_channels: int


class ChannelOut(BaseModel):
    channel_index: int
    frequency_thz: float
    wavelength_nm: float
    band: str
    launch_power_dbm: float
    osnr_db: float = Field(description="signal-to-ASE in the symbol-rate bandwidth, not 0.1 nm")
    nli_db: float
    gsnr_db: float
    margin_db: float | None
    modulation_format: str | None
    capacity_gbps: float
    shannon_capacity_gbps: float


class FiberCompareOut(BaseModel):
    route: str
    distance_km: float
    cable_type: str
    g652d_tbps: float | None
    g654e_tbps: float | None
    delta_tbps: float | None
    pct_gain: float | None


def _rows(sql: str, params: dict[str, Any] | None = None) -> list[dict]:
    with get_engine().connect() as conn:
        return [dict(r) for r in conn.execute(text(sql), params or {}).mappings()]


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness plus a row count, so a green health check means a loaded
    warehouse rather than merely a running process."""
    try:
        n = _rows("SELECT COUNT(*) AS n FROM fact_channel_performance")[0]["n"]
    except Exception as exc:  # noqa: BLE001 - surfaced to the caller verbatim
        raise HTTPException(status_code=503, detail=f"warehouse unavailable: {exc}") from exc
    return {"status": "ok", "fact_rows": n}


@app.get("/routes", response_model=list[RouteOut])
def list_routes() -> list[dict]:
    """Every modelled route, with both ends resolved through the snowflaked
    geography hierarchy."""
    return _rows(
        """
        SELECT r.name, r.distance_km, r.span_length_km, r.span_count, r.cable_type,
               o.city AS origin_city, oc.country_name AS origin_country,
               d.city AS dest_city,   dc.country_name AS dest_country,
               r.distance_basis, r.source_url
        FROM dim_route r
        JOIN dim_landing_station o  ON o.landing_station_key = r.origin_station_key
        JOIN dim_region          orr ON orr.region_key       = o.region_key
        JOIN dim_country         oc ON oc.country_key        = orr.country_key
        JOIN dim_landing_station d  ON d.landing_station_key = r.dest_station_key
        JOIN dim_region          drr ON drr.region_key       = d.region_key
        JOIN dim_country         dc ON dc.country_key        = drr.country_key
        ORDER BY r.distance_km
        """
    )


@app.get("/routes/{name}/best-config", response_model=BestConfigOut)
def best_config(name: str) -> dict:
    """The highest-Tb/s configuration for one route.

    Served from mv_best_config_per_route, so this is a single indexed row read
    rather than an aggregation over the fact table. The view is a snapshot --
    see warehouse/indexes.sql for what that staleness costs.
    """
    rows = _rows(
        "SELECT * FROM mv_best_config_per_route WHERE route_name = :name",
        {"name": name},
    )
    if not rows:
        raise HTTPException(status_code=404, detail=f"no route named {name!r}")
    return rows[0]


@app.get("/routes/{name}/channels", response_model=list[ChannelOut])
def route_channels(
    name: str,
    optimizer: str = Query("scipy", pattern="^(uniform|logo_closed_form|scipy)$"),
) -> list[dict]:
    """Per-channel detail for a route's best-performing run under one optimizer.
    This is the fact table at its native grain."""
    rows = _rows(
        """
        WITH best AS (
            SELECT f.run_key, SUM(f.capacity_gbps) AS total
            FROM fact_channel_performance f
            JOIN dim_route r ON r.route_key = f.route_key
            JOIN dim_run  ru ON ru.run_key  = f.run_key
            WHERE r.name = :name AND ru.optimizer = :optimizer
            GROUP BY f.run_key
            ORDER BY total DESC
            LIMIT 1
        )
        SELECT c.channel_index, c.frequency_thz, c.wavelength_nm, c.band,
               f.launch_power_dbm, f.osnr_db, f.nli_db, f.gsnr_db, f.margin_db,
               m.name AS modulation_format,
               f.capacity_gbps, f.shannon_capacity_gbps
        FROM fact_channel_performance f
        JOIN best              b ON b.run_key     = f.run_key
        JOIN dim_route         r ON r.route_key   = f.route_key
        JOIN dim_channel       c ON c.channel_key = f.channel_key
        LEFT JOIN dim_modulation m ON m.modulation_key = f.modulation_key
        WHERE r.name = :name
        ORDER BY c.channel_index
        """,
        {"name": name, "optimizer": optimizer},
    )
    if not rows:
        raise HTTPException(
            status_code=404, detail=f"no rows for route {name!r} with optimizer {optimizer!r}"
        )
    return rows


@app.get("/compare/fibers", response_model=list[FiberCompareOut])
def compare_fibers() -> list[dict]:
    """G.654.E against G.652.D on every route, same everything else.
    analytics.sql query #3."""
    return _rows(
        """
        -- Per-run totals first, then MAX. Capacity is additive across channels
        -- within one run but never across runs: the 35 runs behind each
        -- (route, fiber) are alternative designs, not parts of one system.
        WITH run_totals AS (
            SELECT f.route_key, fb.itu_grade, f.run_key,
                   SUM(f.capacity_gbps) / 1000.0 AS run_tbps
            FROM fact_channel_performance f
            JOIN dim_fiber fb ON fb.fiber_key = f.fiber_key
            JOIN dim_run  run ON run.run_key  = f.run_key
            WHERE run.optimizer = 'scipy'
            GROUP BY f.route_key, fb.itu_grade, f.run_key
        ),
        totals AS (
            SELECT route_key, itu_grade, MAX(run_tbps) AS total_tbps
            FROM run_totals GROUP BY route_key, itu_grade
        ),
        pivoted AS (
            SELECT route_key,
                   MAX(total_tbps) FILTER (WHERE itu_grade = 'G.652.D') AS g652d_tbps,
                   MAX(total_tbps) FILTER (WHERE itu_grade = 'G.654.E') AS g654e_tbps
            FROM totals GROUP BY route_key
        )
        SELECT r.name AS route, r.distance_km, r.cable_type,
               ROUND(p.g652d_tbps, 3) AS g652d_tbps,
               ROUND(p.g654e_tbps, 3) AS g654e_tbps,
               ROUND(p.g654e_tbps - p.g652d_tbps, 3) AS delta_tbps,
               ROUND(100 * (p.g654e_tbps / NULLIF(p.g652d_tbps, 0) - 1), 2) AS pct_gain
        FROM pivoted p
        JOIN dim_route r ON r.route_key = p.route_key
        ORDER BY r.distance_km
        """
    )
