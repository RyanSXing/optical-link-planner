"""Warehouse integrity: grain, referential integrity, additivity, snowflake.

These are the tests that make the star schema trustworthy rather than merely
present. They need a loaded warehouse and skip cleanly without one, so
`make test-fast` stays green on a machine with no database.

The load-bearing tests here are grain uniqueness and additivity-against-Python:
if the fact table can hold two rows at the same grain, every aggregate is
suspect; if SUM(capacity_gbps) disagrees with the simulator, the warehouse is
telling a different story from the model that produced it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from sqlalchemy import text

from optical.fiber import FIBERS
from optical.modulation import FORMATS
from planner.routes import load_route_records
from planner.sweep import GRIDS, build_scenarios, evaluate_scenario_route, expected_row_count

pytestmark = pytest.mark.db

WAREHOUSE = Path(__file__).resolve().parent.parent / "warehouse"


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("OLP_DATABASE_URL"):
        pytest.skip("OLP_DATABASE_URL not set; warehouse tests need a live database")
    from warehouse.load import get_engine

    eng = get_engine()
    try:
        with eng.connect() as conn:
            n = conn.execute(text("SELECT COUNT(*) FROM fact_channel_performance")).scalar_one()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"warehouse not reachable or not loaded: {exc}")
    if not n:
        pytest.skip("fact table is empty; run `make run` or warehouse/load.py first")
    return eng


def _scalar(engine, sql: str, **params):
    with engine.connect() as conn:
        return conn.execute(text(sql), params).scalar_one()


def _rows(engine, sql: str, **params):
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(text(sql), params).mappings()]


# --- exactly one fact table, exactly six conformed dimensions -----------
def test_there_is_exactly_one_fact_table(engine) -> None:
    facts = _rows(
        engine,
        "SELECT table_name FROM information_schema.tables"
        " WHERE table_schema = 'public' AND table_name LIKE 'fact_%'",
    )
    assert [f["table_name"] for f in facts] == ["fact_channel_performance"]


def test_there_are_six_conformed_dimensions_plus_three_snowflake_tables(engine) -> None:
    dims = {
        d["table_name"]
        for d in _rows(
            engine,
            "SELECT table_name FROM information_schema.tables"
            " WHERE table_schema = 'public' AND table_name LIKE 'dim_%'",
        )
    }
    conformed = {
        "dim_run",
        "dim_route",
        "dim_fiber",
        "dim_amplifier",
        "dim_modulation",
        "dim_channel",
    }
    snowflake = {"dim_landing_station", "dim_region", "dim_country"}
    assert conformed <= dims
    assert snowflake <= dims
    assert dims == conformed | snowflake
    assert len(conformed) == 6


# --- GRAIN --------------------------------------------------------------
def test_grain_is_unique(engine) -> None:
    """One row per run x route x channel. Enforced by the primary key; this
    asserts the property directly so the test still means something if the key
    is ever changed."""
    dupes = _scalar(
        engine,
        "SELECT COUNT(*) FROM (SELECT run_key, route_key, channel_key"
        " FROM fact_channel_performance GROUP BY 1,2,3 HAVING COUNT(*) > 1) d",
    )
    assert dupes == 0


def test_grain_is_declared_in_the_primary_key(engine) -> None:
    cols = _rows(
        engine,
        """
        SELECT a.attname AS col
        FROM pg_index i
        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
        WHERE i.indrelid = 'fact_channel_performance'::regclass AND i.indisprimary
        """,
    )
    assert {c["col"] for c in cols} == {"run_key", "route_key", "channel_key"}


def test_row_count_matches_the_sweep_configuration(engine) -> None:
    routes = [r.route for r in load_route_records()]
    assert _scalar(engine, "SELECT COUNT(*) FROM fact_channel_performance") == expected_row_count(
        routes, build_scenarios()
    )


# --- REFERENTIAL INTEGRITY ---------------------------------------------
@pytest.mark.parametrize(
    ("fact_col", "dim_table", "dim_col"),
    [
        ("run_key", "dim_run", "run_key"),
        ("route_key", "dim_route", "route_key"),
        ("fiber_key", "dim_fiber", "fiber_key"),
        ("amplifier_key", "dim_amplifier", "amplifier_key"),
        ("channel_key", "dim_channel", "channel_key"),
        ("modulation_key", "dim_modulation", "modulation_key"),
    ],
)
def test_no_orphan_foreign_keys(engine, fact_col: str, dim_table: str, dim_col: str) -> None:
    orphans = _scalar(
        engine,
        f"SELECT COUNT(*) FROM fact_channel_performance f"
        f" LEFT JOIN {dim_table} d ON d.{dim_col} = f.{fact_col}"
        f" WHERE f.{fact_col} IS NOT NULL AND d.{dim_col} IS NULL",
    )
    assert orphans == 0


def test_every_dimension_row_is_actually_used(engine) -> None:
    """Unused dimension rows are not an error, but an entirely unused dimension
    means the sweep is not exercising what the schema claims."""
    for dim, key in (
        ("dim_run", "run_key"),
        ("dim_route", "route_key"),
        ("dim_fiber", "fiber_key"),
        ("dim_amplifier", "amplifier_key"),
        ("dim_channel", "channel_key"),
    ):
        used = _scalar(engine, f"SELECT COUNT(DISTINCT {key}) FROM fact_channel_performance")
        assert used > 0, dim


# --- SNOWFLAKE INTEGRITY ------------------------------------------------
def test_every_route_resolves_through_station_region_country(engine) -> None:
    """Both role FKs must walk the full hierarchy. A route whose destination end
    dangled would silently halve the geography roll-up."""
    broken = _scalar(
        engine,
        """
        SELECT COUNT(*) FROM dim_route r
        LEFT JOIN dim_landing_station o  ON o.landing_station_key = r.origin_station_key
        LEFT JOIN dim_region          orr ON orr.region_key       = o.region_key
        LEFT JOIN dim_country         oc ON oc.country_key        = orr.country_key
        LEFT JOIN dim_landing_station d  ON d.landing_station_key = r.dest_station_key
        LEFT JOIN dim_region          drr ON drr.region_key       = d.region_key
        LEFT JOIN dim_country         dc ON dc.country_key        = drr.country_key
        WHERE oc.country_key IS NULL OR dc.country_key IS NULL
        """,
    )
    assert broken == 0


def test_no_orphan_regions_or_stations(engine) -> None:
    assert (
        _scalar(
            engine,
            "SELECT COUNT(*) FROM dim_region r"
            " LEFT JOIN dim_country c ON c.country_key = r.country_key"
            " WHERE c.country_key IS NULL",
        )
        == 0
    )
    assert (
        _scalar(
            engine,
            "SELECT COUNT(*) FROM dim_landing_station s"
            " LEFT JOIN dim_region r ON r.region_key = s.region_key"
            " WHERE r.region_key IS NULL",
        )
        == 0
    )


def test_iso3_codes_are_three_characters(engine) -> None:
    bad = _rows(engine, "SELECT country_name, iso3 FROM dim_country WHERE length(trim(iso3)) <> 3")
    assert bad == []


def test_route_endpoints_are_distinct_stations(engine) -> None:
    same = _scalar(
        engine, "SELECT COUNT(*) FROM dim_route WHERE origin_station_key = dest_station_key"
    )
    assert same == 0


# --- ADDITIVITY vs the Python model ------------------------------------
def test_route_capacity_matches_the_python_total(engine) -> None:
    """SUM(capacity_gbps) from the warehouse against the simulator that produced
    it, for a real scenario. This is the test that proves the fact table is a
    faithful record rather than a plausible one."""
    scenario = next(
        s
        for s in build_scenarios(
            fibers=(FIBERS["G.652.D"],),
            noise_figures_db=(5.0,),
            grids=(GRIDS[0],),
            optimizers=("uniform",),
        )
    )
    record = next(r for r in load_route_records() if r.route.name == "Yellow")
    python_total = sum(c.capacity_gbps for c in evaluate_scenario_route(scenario, record.route))
    sql_total = _scalar(
        engine,
        """
        SELECT SUM(f.capacity_gbps) FROM fact_channel_performance f
        JOIN dim_run   run ON run.run_key   = f.run_key
        JOIN dim_route r   ON r.route_key   = f.route_key
        WHERE run.scenario_name = :s AND r.name = :r
        """,
        s=scenario.name,
        r=record.route.name,
    )
    assert float(sql_total) == pytest.approx(python_total, rel=1e-6)


def test_gsnr_composition_identity_survives_the_round_trip(engine) -> None:
    """1/GSNR = 1/OSNR + 1/SNR_NLI must still hold on the stored, rounded rows.
    NUMERIC(6,3) keeps three decimals, so the tolerance is set by rounding."""
    rows = _rows(
        engine,
        "SELECT osnr_db, nli_db, gsnr_db FROM fact_channel_performance"
        " ORDER BY run_key, route_key, channel_key LIMIT 500",
    )
    assert rows
    for row in rows:
        recomposed = -10.0 * (
            __import__("math").log10(
                10 ** (-float(row["osnr_db"]) / 10) + 10 ** (-float(row["nli_db"]) / 10)
            )
        )
        assert recomposed == pytest.approx(float(row["gsnr_db"]), abs=0.01)


def test_capacity_is_bits_times_symbol_rate(engine) -> None:
    """Every non-dark row's capacity must equal its format's bits x its baud."""
    bad = _scalar(
        engine,
        """
        SELECT COUNT(*) FROM fact_channel_performance f
        JOIN dim_modulation m ON m.modulation_key = f.modulation_key
        JOIN dim_channel    c ON c.channel_key    = f.channel_key
        WHERE abs(f.capacity_gbps - m.bits_per_symbol * c.symbol_rate_gbd) > 0.01
        """,
    )
    assert bad == 0


def test_shannon_bound_is_never_beaten(engine) -> None:
    beaten = _scalar(
        engine,
        "SELECT COUNT(*) FROM fact_channel_performance"
        " WHERE capacity_gbps > shannon_capacity_gbps + 0.01",
    )
    assert beaten == 0


def test_dark_channels_carry_nothing_and_have_no_margin(engine) -> None:
    bad = _scalar(
        engine,
        "SELECT COUNT(*) FROM fact_channel_performance"
        " WHERE modulation_key IS NULL AND (capacity_gbps <> 0 OR margin_db IS NOT NULL)",
    )
    assert bad == 0


def test_margin_exists_exactly_when_a_format_was_assigned(engine) -> None:
    bad = _scalar(
        engine,
        "SELECT COUNT(*) FROM fact_channel_performance"
        " WHERE (modulation_key IS NULL) <> (margin_db IS NULL)",
    )
    assert bad == 0


def test_assigned_formats_actually_close_with_margin(engine) -> None:
    """No row may claim a format its GSNR does not support."""
    bad = _scalar(
        engine,
        "SELECT COUNT(*) FROM fact_channel_performance f"
        " JOIN dim_modulation m ON m.modulation_key = f.modulation_key"
        " WHERE f.gsnr_db < m.required_snr_db - 0.001",
    )
    assert bad == 0


def test_launch_powers_are_within_the_optimizer_bounds(engine) -> None:
    out = _scalar(
        engine,
        "SELECT COUNT(*) FROM fact_channel_performance"
        " WHERE launch_power_dbm < -10.001 OR launch_power_dbm > 6.001",
    )
    assert out == 0


# --- the run dimension --------------------------------------------------
def test_every_run_is_stamped_with_a_code_version(engine) -> None:
    blank = _scalar(
        engine, "SELECT COUNT(*) FROM dim_run WHERE code_version IS NULL OR code_version = ''"
    )
    assert blank == 0


def test_optimizer_values_are_constrained(engine) -> None:
    values = {r["optimizer"] for r in _rows(engine, "SELECT DISTINCT optimizer FROM dim_run")}
    assert values <= {"uniform", "logo_closed_form", "scipy"}
    assert len(values) == 3


# --- seed SQL must not drift from the model -----------------------------
def test_seed_sql_matches_the_python_model() -> None:
    """seed_dimensions.sql duplicates reference data that also lives in Python.
    Duplication is fine; drift is not. This parses the SQL and compares."""
    sql = (WAREHOUSE / "seed_dimensions.sql").read_text(encoding="utf-8")

    mod_rows = re.findall(r"\('(DP-[\w-]+)',\s*(\d+),\s*([\d.]+),\s*'([^']+)'\)", sql)
    assert len(mod_rows) == len(FORMATS)
    for (name, bits, snr, fec), fmt in zip(mod_rows, FORMATS, strict=True):
        assert name == fmt.name
        assert int(bits) == fmt.bits_per_symbol
        assert float(snr) == pytest.approx(fmt.required_snr_db)
        assert fec == fmt.fec_type

    fiber_rows = re.findall(
        r"\('(G\.\d+\.\w+)',\s*([\d.]+),\s*(-?[\d.]+),\s*([\d.]+),\s*([\d.]+),\s*'([^']+)'\)", sql
    )
    assert len(fiber_rows) == len(FIBERS)
    for grade, alpha, beta2, gamma, aeff, ref in fiber_rows:
        fiber = FIBERS[grade]
        assert float(alpha) == pytest.approx(fiber.alpha_db_km)
        assert float(beta2) == pytest.approx(fiber.beta2_ps2_km, abs=0.001)
        assert float(gamma) == pytest.approx(fiber.gamma_w_km)
        assert float(aeff) == pytest.approx(fiber.a_eff_um2)
        assert ref == fiber.source_ref


def test_dim_fiber_matches_the_python_model(engine) -> None:
    for row in _rows(engine, "SELECT * FROM dim_fiber"):
        fiber = FIBERS[row["itu_grade"]]
        assert float(row["alpha_db_km"]) == pytest.approx(fiber.alpha_db_km)
        assert float(row["gamma_w_km"]) == pytest.approx(fiber.gamma_w_km)


def test_dim_modulation_matches_the_python_model(engine) -> None:
    by_name = {f.name: f for f in FORMATS}
    rows = _rows(engine, "SELECT * FROM dim_modulation")
    assert len(rows) == len(FORMATS)
    for row in rows:
        fmt = by_name[row["name"]]
        assert row["bits_per_symbol"] == fmt.bits_per_symbol
        assert float(row["required_snr_db"]) == pytest.approx(fmt.required_snr_db)


def test_dim_channel_matches_the_grid_configs(engine) -> None:
    expected = {
        (i, float(g.spacing_ghz), float(g.symbol_rate_gbd))
        for g in GRIDS
        for i in range(g.n_channels)
    }
    actual = {
        (r["channel_index"], float(r["grid_spacing_ghz"]), float(r["symbol_rate_gbd"]))
        for r in _rows(
            engine,
            "SELECT channel_index, grid_spacing_ghz, symbol_rate_gbd FROM dim_channel",
        )
    }
    assert actual == expected


def test_dim_route_span_count_matches_the_geometry(engine) -> None:
    for row in _rows(engine, "SELECT name, distance_km, span_length_km, span_count FROM dim_route"):
        assert row["span_count"] == max(
            1, round(float(row["distance_km"]) / float(row["span_length_km"]))
        )


# --- the materialized view ----------------------------------------------
def test_materialized_view_agrees_with_the_fact_table(engine) -> None:
    """The MV is a snapshot, so it can go stale. Immediately after a refresh it
    must agree exactly -- this catches a wrong aggregation in the view, which
    staleness would otherwise mask."""
    rows = _rows(
        engine,
        """
        WITH direct AS (
            SELECT f.route_key, f.run_key, SUM(f.capacity_gbps)/1000.0 AS total_tbps,
                   MIN(f.margin_db) AS worst_margin_db
            FROM fact_channel_performance f GROUP BY 1, 2
        ), ranked AS (
            SELECT d.*, RANK() OVER (PARTITION BY route_key
                ORDER BY total_tbps DESC, worst_margin_db DESC) AS rnk FROM direct d
        )
        SELECT mv.route_name, mv.total_tbps AS mv_tbps, ranked.total_tbps AS direct_tbps
        FROM mv_best_config_per_route mv
        JOIN ranked ON ranked.route_key = mv.route_key AND ranked.rnk = 1
        """,
    )
    assert rows
    for row in rows:
        assert float(row["mv_tbps"]) == pytest.approx(float(row["direct_tbps"]), rel=1e-9)


def test_materialized_view_has_one_row_per_route(engine) -> None:
    assert _scalar(engine, "SELECT COUNT(*) FROM mv_best_config_per_route") == _scalar(
        engine, "SELECT COUNT(*) FROM dim_route"
    )


def test_expected_indexes_exist(engine) -> None:
    names = {
        r["indexname"]
        for r in _rows(
            engine, "SELECT indexname FROM pg_indexes WHERE tablename = 'fact_channel_performance'"
        )
    }
    assert "ix_fact_best_config" in names
    assert "ix_fact_route" in names


# --- the analytics queries must all run --------------------------------
def _split_statements(sql: str) -> list[str]:
    """Split on statement terminators, ignoring semicolons inside `--` comments.

    Comments must be stripped BEFORE splitting, not after: prose in a comment can
    legitimately contain a semicolon, and a naive `sql.split(";")` then tears one
    query into several unparseable fragments.
    """
    code_only = "\n".join(
        line.split("--", 1)[0] for line in sql.splitlines() if not line.strip().startswith("--")
    )
    return [s.strip() for s in code_only.split(";") if s.strip()]


def test_every_analytics_query_runs(engine) -> None:
    """All five queries must parse and return rows. A query that does not run is
    a broken deliverable, not a broken test."""
    statements = _split_statements((WAREHOUSE / "analytics.sql").read_text(encoding="utf-8"))
    assert len(statements) == 5
    with engine.connect() as conn:
        for stmt in statements:
            rows = conn.execute(text(stmt)).fetchall()
            assert rows, f"query returned no rows:\n{stmt[:160]}"


def test_no_analytics_query_reports_a_physically_impossible_capacity(engine) -> None:
    """Guards against summing capacity ACROSS runs.

    Each (route, fiber) has 35 runs behind it. A query that SUMs capacity over
    that whole group instead of aggregating per run and then picking the best
    reports several hundred Tb/s -- adding together alternative system designs
    as though they ran simultaneously. This regressed once in both
    analytics.sql #3 and /compare/fibers, reporting 404 Tb/s on an 11,806 km
    route.

    The ceiling is the best grid at the top of the format ladder, evaluated per
    grid rather than by crossing the widest channel count with the fastest baud
    (those belong to different grids, which would loosen the bound for nothing).

    Only applied to rows that describe a SINGLE route -- identified by a route
    column. The geography roll-up legitimately sums across routes and the
    capacity-vs-reach query averages over them, so neither is bounded by a
    single configuration.
    """
    ceiling_gbps = _single_config_ceiling_gbps()
    statements = _split_statements((WAREHOUSE / "analytics.sql").read_text(encoding="utf-8"))
    checked = 0
    with engine.connect() as conn:
        for stmt in statements:
            rows = list(conn.execute(text(stmt)).mappings())
            if not rows or not any(c in ("route", "route_name") for c in rows[0]):
                continue
            for row in rows:
                for col, value in row.items():
                    if "tbps" in col.lower() and value is not None and "delta" not in col.lower():
                        checked += 1
                        assert float(value) * 1000.0 <= ceiling_gbps * 1.01, (
                            f"{col} = {value} Tb/s on route {row.get('route') or row.get('route_name')} "
                            f"exceeds the single-configuration ceiling of "
                            f"{ceiling_gbps / 1000.0:.2f} Tb/s -- capacity summed across runs?"
                        )
    assert checked > 0, "no per-route capacity columns were checked"


def _single_config_ceiling_gbps() -> float:
    """Most Gb/s any one configuration in this sweep could carry: every channel
    of the best grid at the top format."""
    top_bits = max(f.bits_per_symbol for f in FORMATS)
    return max(g.n_channels * top_bits * g.symbol_rate_gbd for g in GRIDS)


def test_route_capacity_never_exceeds_the_grid_ceiling(engine) -> None:
    """The same invariant straight off the fact table, per run x route."""
    worst = _scalar(
        engine,
        "SELECT COALESCE(MAX(t), 0) FROM (SELECT SUM(capacity_gbps) AS t"
        " FROM fact_channel_performance GROUP BY run_key, route_key) s",
    )
    assert float(worst) <= _single_config_ceiling_gbps() * 1.01


def test_analytics_queries_are_read_only(engine) -> None:
    """Nothing in analytics.sql may mutate the warehouse."""
    statements = _split_statements((WAREHOUSE / "analytics.sql").read_text(encoding="utf-8"))
    forbidden = ("insert", "update", "delete", "drop", "truncate", "alter", "create")
    for stmt in statements:
        head = stmt.lower().lstrip()
        assert head.startswith(("select", "with")), stmt[:80]
        assert not any(f"{word} " in head.split("select")[0] for word in forbidden), stmt[:80]
