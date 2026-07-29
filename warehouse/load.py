"""Bulk loader: sweep results -> star schema.

SQLAlchemy Core, not the ORM. This is a warehouse load: a few hundred thousand
narrow rows with no object identity, no lazy loading and no unit of work to
manage. Core lets the rows go in as tuples through psycopg's fast path; the ORM
would build an object per row for no benefit.

Idempotent by default: truncate and reload, so `make run` twice in a row gives
the same warehouse rather than a doubled one. `--append` exists for adding
scenarios to an existing load.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from optical.fiber import FIBERS
from optical.modulation import FORMATS
from planner.routes import load_route_records
from planner.sweep import (
    GRIDS,
    Scenario,
    SweepRow,
    build_scenarios,
    code_version,
    expected_row_count,
    run_sweep,
)

WAREHOUSE_DIR = Path(__file__).resolve().parent
DEFAULT_BATCH = 10_000


def database_url() -> str:
    url = os.environ.get("OLP_DATABASE_URL")
    if not url:
        raise SystemExit(
            "OLP_DATABASE_URL is not set. Example:\n"
            "  OLP_DATABASE_URL=postgresql+psycopg://olp:olp@localhost:5432/olp"
        )
    return url


def get_engine(url: str | None = None) -> Engine:
    return create_engine(url or database_url(), future=True)


def run_sql_file(engine: Engine, filename: str) -> None:
    sql = (WAREHOUSE_DIR / filename).read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql))


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------
def seed_dimensions(engine: Engine) -> dict[str, dict]:
    """Insert dimension rows and return natural-key -> surrogate-key maps.

    Everything is derived from the same Python objects the physics uses, so the
    warehouse cannot drift from the model: dim_modulation is
    `optical.modulation.FORMATS`, dim_fiber is `optical.fiber.FIBERS`, and
    dim_channel is generated from the same GridConfig objects the sweep runs.
    """
    records = load_route_records()
    keys: dict[str, dict] = {}

    with engine.begin() as conn:
        # --- geography, deepest first so FKs resolve -----------------------
        countries = {(r.country_a, r.iso3_a) for r in records} | {
            (r.country_b, r.iso3_b) for r in records
        }
        country_key: dict[str, int] = {}
        for name, iso3 in sorted(countries):
            country_key[name] = conn.execute(
                text(
                    "INSERT INTO dim_country (country_name, iso3) VALUES (:n, :i)"
                    " ON CONFLICT (country_name) DO UPDATE SET iso3 = EXCLUDED.iso3"
                    " RETURNING country_key"
                ),
                {"n": name, "i": iso3},
            ).scalar_one()

        regions = {(r.region_a, r.country_a) for r in records} | {
            (r.region_b, r.country_b) for r in records
        }
        region_key: dict[tuple[str, str], int] = {}
        for region, country in sorted(regions):
            region_key[(region, country)] = conn.execute(
                text(
                    "INSERT INTO dim_region (region_name, country_key) VALUES (:r, :c)"
                    " ON CONFLICT (region_name, country_key) DO UPDATE"
                    " SET region_name = EXCLUDED.region_name RETURNING region_key"
                ),
                {"r": region, "c": country_key[country]},
            ).scalar_one()

        stations = {(r.landing_a, r.city_a, r.region_a, r.country_a) for r in records} | {
            (r.landing_b, r.city_b, r.region_b, r.country_b) for r in records
        }
        station_key: dict[tuple[str, str], int] = {}
        for station, city, region, country in sorted(stations):
            station_key[(station, city)] = conn.execute(
                text(
                    "INSERT INTO dim_landing_station (station_name, city, region_key)"
                    " VALUES (:s, :c, :r)"
                    " ON CONFLICT (station_name, city, region_key) DO UPDATE"
                    " SET city = EXCLUDED.city RETURNING landing_station_key"
                ),
                {"s": station, "c": city, "r": region_key[(region, country)]},
            ).scalar_one()

        # --- routes -------------------------------------------------------
        route_key: dict[str, int] = {}
        for rec in records:
            route = rec.route
            route_key[route.name] = conn.execute(
                text(
                    "INSERT INTO dim_route (name, distance_km, span_length_km, span_count,"
                    " cable_type, distance_basis, source_url, origin_station_key, dest_station_key)"
                    " VALUES (:n, :d, :s, :c, :t, :b, :u, :o, :e)"
                    " ON CONFLICT (name) DO UPDATE SET distance_km = EXCLUDED.distance_km"
                    " RETURNING route_key"
                ),
                {
                    "n": route.name,
                    "d": route.distance_km,
                    "s": route.span_length_km,
                    "c": route.span_count,
                    "t": route.cable_type,
                    "b": rec.distance_basis,
                    "u": rec.source_url,
                    "o": station_key[(rec.landing_a, rec.city_a)],
                    "e": station_key[(rec.landing_b, rec.city_b)],
                },
            ).scalar_one()

        # --- fiber and modulation come from seed_dimensions.sql -----------
        # Applied by the caller before this function; here we only read back
        # the surrogate keys. Single source of truth, no duplicated INSERTs.
        fiber_key = {
            grade: key
            for grade, key in conn.execute(text("SELECT itu_grade, fiber_key FROM dim_fiber"))
        }
        modulation_key = {
            name: key
            for name, key in conn.execute(text("SELECT name, modulation_key FROM dim_modulation"))
        }
        missing_fibers = set(FIBERS) - set(fiber_key)
        missing_formats = {f.name for f in FORMATS} - set(modulation_key)
        if missing_fibers or missing_formats:
            raise SystemExit(
                "seed_dimensions.sql is out of step with the model; missing "
                f"fibers={sorted(missing_fibers)} formats={sorted(missing_formats)}"
            )

        # --- amplifier ----------------------------------------------------
        amplifier_key: dict[tuple[str, float, float], int] = {}
        for scenario in build_scenarios():
            amp = scenario.amplifier
            nk = (amp.technology, float(amp.noise_figure_db), float(amp.max_gain_db))
            if nk in amplifier_key:
                continue
            amplifier_key[nk] = conn.execute(
                text(
                    "INSERT INTO dim_amplifier (technology, noise_figure_db, max_gain_db)"
                    " VALUES (:t, :n, :g)"
                    " ON CONFLICT (technology, noise_figure_db, max_gain_db) DO UPDATE"
                    " SET technology = EXCLUDED.technology RETURNING amplifier_key"
                ),
                {"t": amp.technology, "n": amp.noise_figure_db, "g": amp.max_gain_db},
            ).scalar_one()

        # --- channel ------------------------------------------------------
        channel_key: dict[tuple[int, float, float], int] = {}
        for grid in GRIDS:
            for i in range(grid.n_channels):
                nk = (i, float(grid.spacing_ghz), float(grid.symbol_rate_gbd))
                if nk in channel_key:
                    continue
                channel_key[nk] = conn.execute(
                    text(
                        "INSERT INTO dim_channel (channel_index, frequency_thz, wavelength_nm,"
                        " band, grid_spacing_ghz, symbol_rate_gbd)"
                        " VALUES (:i, :f, :w, :b, :s, :r)"
                        " ON CONFLICT (channel_index, grid_spacing_ghz, symbol_rate_gbd) DO UPDATE"
                        " SET band = EXCLUDED.band RETURNING channel_key"
                    ),
                    {
                        "i": i,
                        "f": float(grid.frequencies_thz[i]),
                        "w": float(grid.wavelengths_nm[i]),
                        "b": grid.bands[i],
                        "s": grid.spacing_ghz,
                        "r": grid.symbol_rate_gbd,
                    },
                ).scalar_one()

    keys.update(
        route=route_key,
        fiber=fiber_key,
        modulation=modulation_key,
        amplifier=amplifier_key,
        channel=channel_key,
    )
    return keys


def seed_runs(engine: Engine, scenarios: list[Scenario], version: str) -> dict[str, int]:
    run_key: dict[str, int] = {}
    with engine.begin() as conn:
        for s in scenarios:
            run_key[s.name] = conn.execute(
                text(
                    "INSERT INTO dim_run (scenario_name, optimizer, code_version)"
                    " VALUES (:n, :o, :v)"
                    " ON CONFLICT (scenario_name) DO UPDATE SET code_version = EXCLUDED.code_version"
                    " RETURNING run_key"
                ),
                {"n": s.name, "o": s.optimizer, "v": version},
            ).scalar_one()
    return run_key


# ---------------------------------------------------------------------------
# Fact
# ---------------------------------------------------------------------------
_FACT_INSERT = text(
    "INSERT INTO fact_channel_performance ("
    " run_key, route_key, fiber_key, amplifier_key, modulation_key, channel_key,"
    " launch_power_dbm, osnr_db, nli_db, gsnr_db, margin_db,"
    " capacity_gbps, shannon_capacity_gbps) VALUES ("
    " :run_key, :route_key, :fiber_key, :amplifier_key, :modulation_key, :channel_key,"
    " :launch_power_dbm, :osnr_db, :nli_db, :gsnr_db, :margin_db,"
    " :capacity_gbps, :shannon_capacity_gbps)"
    " ON CONFLICT (run_key, route_key, channel_key) DO NOTHING"
)


def _to_params(row: SweepRow, keys: dict[str, dict], run_key: dict[str, int]) -> dict:
    return {
        "run_key": run_key[row.scenario_name],
        "route_key": keys["route"][row.route_name],
        "fiber_key": keys["fiber"][row.fiber_grade],
        "amplifier_key": keys["amplifier"][
            (row.amplifier_technology, row.amplifier_nf_db, row.amplifier_max_gain_db)
        ],
        "modulation_key": (
            None if row.modulation_name is None else keys["modulation"][row.modulation_name]
        ),
        "channel_key": keys["channel"][
            (row.channel_index, row.grid_spacing_ghz, row.symbol_rate_gbd)
        ],
        "launch_power_dbm": row.launch_power_dbm,
        "osnr_db": row.osnr_db,
        "nli_db": row.nli_db,
        "gsnr_db": row.gsnr_db,
        "margin_db": row.margin_db,
        "capacity_gbps": row.capacity_gbps,
        "shannon_capacity_gbps": row.shannon_capacity_gbps,
    }


def _batched(rows: Iterator[dict], size: int) -> Iterator[list[dict]]:
    batch: list[dict] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def load_facts(
    engine: Engine,
    keys: dict[str, dict],
    run_key: dict[str, int],
    rows: Iterator[SweepRow],
    batch_size: int = DEFAULT_BATCH,
) -> int:
    total = 0
    params = (_to_params(r, keys, run_key) for r in rows)
    for batch in _batched(params, batch_size):
        with engine.begin() as conn:
            conn.execute(_FACT_INSERT, batch)
        total += len(batch)
        print(f"  loaded {total:,} rows", file=sys.stderr, flush=True)
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load sweep results into the star schema.")
    parser.add_argument("--append", action="store_true", help="keep existing rows")
    parser.add_argument("--skip-schema", action="store_true", help="do not re-run schema.sql")
    parser.add_argument("--no-indexes", action="store_true", help="skip indexes.sql (for timing)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    args = parser.parse_args(argv)

    engine = get_engine()
    version = code_version()
    routes = [r.route for r in load_route_records()]
    scenarios = build_scenarios()

    if not args.append and not args.skip_schema:
        print("applying schema.sql (drops and recreates)", file=sys.stderr)
        run_sql_file(engine, "schema.sql")

    print("seeding dimensions", file=sys.stderr)
    run_sql_file(engine, "seed_dimensions.sql")
    keys = seed_dimensions(engine)
    run_key = seed_runs(engine, scenarios, version)

    expected = expected_row_count(routes, scenarios)
    print(
        f"running sweep: {len(scenarios)} runs x {len(routes)} routes -> {expected:,} rows",
        file=sys.stderr,
    )
    loaded = load_facts(
        engine, keys, run_key, run_sweep(routes, scenarios, version), args.batch_size
    )
    print(f"loaded {loaded:,} fact rows (expected {expected:,})", file=sys.stderr)

    if not args.no_indexes:
        print("applying indexes.sql", file=sys.stderr)
        run_sql_file(engine, "indexes.sql")

    with engine.begin() as conn:
        conn.execute(text("ANALYZE"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
