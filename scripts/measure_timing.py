#!/usr/bin/env python
"""Measure the best-config query with and without indexes.

Order matters and is the whole reason this is a separate script: the unindexed
timing must be captured BEFORE indexes.sql is applied, or the "before" number is
not a before. The sequence is

    drop indexes -> ANALYZE -> time N runs -> apply indexes.sql -> ANALYZE
    -> time N runs -> also time the materialized-view path

Reports the median of N, not the mean, because query timings have a long right
tail from checkpoints and autovacuum that a mean would absorb.

Writes docs/timing.json, which scripts/measure_metrics.py reads.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from sqlalchemy import text

from warehouse.load import get_engine, run_sql_file

REPEATS = 5
OUT = Path(__file__).resolve().parent.parent / "docs" / "timing.json"

# ---------------------------------------------------------------------------
# WHICH QUERY TO TIME, and why the obvious choice is the wrong one.
#
# The first version of this script timed the all-routes aggregation below and
# measured a 1.07x "speedup" from indexing (25.4 ms -> 23.8 ms). That is not a
# result, and it is not because the table is too small: that query GROUPs over
# every row in the fact table, so it must read all of them no matter what
# indexes exist. A sequential scan is already the optimal plan. Adding rows
# would scale both sides equally and still show ~1x.
#
# The query that a "best-configuration lookup" actually means is SELECTIVE --
# one route, which is what the API serves. There, route_key is a real filter and
# the covering index turns a full scan plus aggregation into an index-only scan
# over a small slice. That is the number worth reporting, and the all-routes
# figure is kept alongside it precisely so the difference is visible rather than
# hidden.
# ---------------------------------------------------------------------------

# Selective: the best configuration for ONE route. This is the API's query and
# the one the reported lookup latency refers to.
SINGLE_ROUTE_QUERY = """
WITH route_totals AS (
    SELECT f.run_key,
           SUM(f.capacity_gbps) / 1000.0 AS total_tbps,
           MIN(f.margin_db) AS worst_margin_db
    FROM fact_channel_performance f
    JOIN dim_route r ON r.route_key = f.route_key
    WHERE r.name = :name
    GROUP BY f.run_key
)
SELECT run_key, total_tbps
FROM route_totals
ORDER BY total_tbps DESC, worst_margin_db DESC
LIMIT 1
"""

# Non-selective: aggregate every route at once. Reported for contrast.
BEST_CONFIG_QUERY = """
WITH route_totals AS (
    SELECT f.route_key, f.run_key,
           SUM(f.capacity_gbps) / 1000.0 AS total_tbps,
           MIN(f.margin_db) AS worst_margin_db
    FROM fact_channel_performance f
    GROUP BY f.route_key, f.run_key
),
ranked AS (
    SELECT rt.*, RANK() OVER (
               PARTITION BY rt.route_key
               ORDER BY rt.total_tbps DESC, rt.worst_margin_db DESC) AS rnk
    FROM route_totals rt
)
SELECT r.name, ranked.total_tbps
FROM ranked JOIN dim_route r ON r.route_key = ranked.route_key
WHERE ranked.rnk = 1
"""

MV_QUERY = "SELECT route_name, total_tbps FROM mv_best_config_per_route WHERE route_name = :name"

FACT_INDEXES = (
    "ix_fact_route",
    "ix_fact_run",
    "ix_fact_fiber",
    "ix_fact_amplifier",
    "ix_fact_channel",
    "ix_fact_modulation",
    "ix_fact_best_config",
    "ix_fact_dark_channels",
)


def _explain_ms(conn, sql: str, params: dict | None = None) -> float:
    """Planning + execution time in ms, from EXPLAIN (ANALYZE, BUFFERS).

    Both, not just execution. For a fast selective lookup planning time is a
    real and sometimes dominant part of the latency, and quoting execution
    alone would flatter the result. Client round-trip is still excluded, so this
    is server-side time.
    """
    rows = conn.execute(
        text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}"), params or {}
    ).scalar_one()
    plan = rows[0] if isinstance(rows, list) else rows
    return float(plan["Execution Time"]) + float(plan.get("Planning Time", 0.0))


def _median_ms(conn, sql: str, params: dict | None = None, repeats: int = REPEATS) -> dict:
    samples = [_explain_ms(conn, sql, params) for _ in range(repeats)]
    return {
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "samples": [round(s, 3) for s in samples],
        "repeats": repeats,
    }


def _plan_text(conn, sql: str, params: dict | None = None) -> str:
    rows = conn.execute(text(f"EXPLAIN (ANALYZE, BUFFERS) {sql}"), params or {}).fetchall()
    return "\n".join(r[0] for r in rows)


def main() -> int:
    engine = get_engine()
    result: dict = {}

    with engine.begin() as conn:
        result["fact_rows"] = conn.execute(
            text("SELECT COUNT(*) FROM fact_channel_performance")
        ).scalar_one()
        result["fact_table_bytes"] = conn.execute(
            text("SELECT pg_total_relation_size('fact_channel_performance')")
        ).scalar_one()

    # ---- BEFORE: drop every index except the primary key ------------------
    print("dropping secondary indexes and the materialized view", file=sys.stderr)
    with engine.begin() as conn:
        conn.execute(text("DROP MATERIALIZED VIEW IF EXISTS mv_best_config_per_route"))
        for name in FACT_INDEXES:
            conn.execute(text(f"DROP INDEX IF EXISTS {name}"))
        conn.execute(text("ANALYZE fact_channel_performance"))

    with engine.connect() as conn:
        route = conn.execute(
            text("SELECT name FROM dim_route ORDER BY distance_km LIMIT 1 OFFSET 5")
        ).scalar_one()
        result["timed_route"] = route
        print(f"timing unindexed, median of {REPEATS}", file=sys.stderr)
        result["unindexed_single_route"] = _median_ms(conn, SINGLE_ROUTE_QUERY, {"name": route})
        result["unindexed_single_route_plan"] = _plan_text(
            conn, SINGLE_ROUTE_QUERY, {"name": route}
        )
        result["unindexed"] = _median_ms(conn, BEST_CONFIG_QUERY)
        result["unindexed_plan"] = _plan_text(conn, BEST_CONFIG_QUERY)

    # ---- AFTER ------------------------------------------------------------
    print("applying indexes.sql", file=sys.stderr)
    run_sql_file(engine, "indexes.sql")
    with engine.begin() as conn:
        conn.execute(text("ANALYZE fact_channel_performance"))

    with engine.connect() as conn:
        route = result["timed_route"]
        print(f"timing indexed, median of {REPEATS}", file=sys.stderr)
        result["indexed_single_route"] = _median_ms(conn, SINGLE_ROUTE_QUERY, {"name": route})
        result["indexed_single_route_plan"] = _plan_text(conn, SINGLE_ROUTE_QUERY, {"name": route})
        result["indexed"] = _median_ms(conn, BEST_CONFIG_QUERY)
        result["indexed_plan"] = _plan_text(conn, BEST_CONFIG_QUERY)

        print("timing the materialized-view lookup", file=sys.stderr)
        result["materialized_view"] = _median_ms(conn, MV_QUERY, {"name": route})
        result["materialized_view_plan"] = _plan_text(conn, MV_QUERY, {"name": route})
        result["materialized_view_route"] = route

    # ---- what the MV costs to keep ---------------------------------------
    import time as _time

    t0 = _time.monotonic()
    with engine.begin() as conn:
        conn.execute(text("REFRESH MATERIALIZED VIEW mv_best_config_per_route"))
    result["mv_refresh_ms"] = round((_time.monotonic() - t0) * 1000.0, 1)

    result["speedup_index_single_route"] = round(
        result["unindexed_single_route"]["median_ms"] / result["indexed_single_route"]["median_ms"],
        2,
    )
    result["speedup_index_all_routes"] = round(
        result["unindexed"]["median_ms"] / result["indexed"]["median_ms"], 2
    )
    result["speedup_mv_vs_unindexed_single_route"] = round(
        result["unindexed_single_route"]["median_ms"] / result["materialized_view"]["median_ms"],
        2,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"\nfact rows                      {result['fact_rows']:,}\n"
        f"timed route                    {result['timed_route']}\n"
        "\nSELECTIVE best-config lookup (one route -- the API's query):\n"
        f"  unindexed median             {result['unindexed_single_route']['median_ms']:.3f} ms\n"
        f"  indexed median               {result['indexed_single_route']['median_ms']:.3f} ms"
        f"   ({result['speedup_index_single_route']}x)\n"
        f"  via materialized view        {result['materialized_view']['median_ms']:.3f} ms"
        f"   ({result['speedup_mv_vs_unindexed_single_route']}x)\n"
        "\nNON-SELECTIVE all-routes aggregation (for contrast):\n"
        f"  unindexed median             {result['unindexed']['median_ms']:.2f} ms\n"
        f"  indexed median               {result['indexed']['median_ms']:.2f} ms"
        f"   ({result['speedup_index_all_routes']}x -- indexes cannot help a full aggregation)\n"
        f"\nMV refresh cost                {result['mv_refresh_ms']:.0f} ms\n"
        f"-> {OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
