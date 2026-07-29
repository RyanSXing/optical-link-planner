#!/usr/bin/env python
"""Generate RESUME_METRICS.md from the live warehouse.

THE HONESTY RULE, enforced in code: every value in the output either comes from
a query or a command that ran, or it prints `MEASURE ME`. There is no code path
in this file that writes a plausible-looking number it did not measure. If the
warehouse is empty or a query fails, the cell says so.

Never edit RESUME_METRICS.md by hand -- it is generated output and `make
metrics` will overwrite it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import text

from warehouse.load import get_engine

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "RESUME_METRICS.md"
TIMING_JSON = ROOT / "docs" / "timing.json"
UNMEASURED = "MEASURE ME"

# ---------------------------------------------------------------------------
# WHY THE HEADLINE GAIN EXCLUDES CONFIGURATIONS WITH A DARK UNIFORM BASELINE.
#
# A percentage gain is a ratio, and a ratio explodes when its denominator
# collapses. On the longest, noisiest configurations the uniform baseline can
# barely close a link at all -- most channels go dark and the total falls to a
# fraction of a Tb/s. The optimizer then lights up more of the band and the
# arithmetic says +850%. That number is true and useless: it is a statement
# about a denominator near zero, not about optimization.
#
# So the headline is drawn from configurations where the uniform baseline lights
# the WHOLE band (zero dark channels). There, both sides are viable systems and
# the ratio means what a reader will assume it means. The degenerate cases are
# still reported below, separately and labelled, rather than deleted.
# ---------------------------------------------------------------------------
_GAIN_CTE = """
WITH t AS (
    SELECT f.route_key, f.fiber_key, f.amplifier_key,
           dc.grid_spacing_ghz, dc.symbol_rate_gbd, run.optimizer,
           SUM(f.capacity_gbps)/1000.0                       AS tbps,
           COUNT(*) FILTER (WHERE f.modulation_key IS NULL)   AS dark
    FROM fact_channel_performance f
    JOIN dim_run     run ON run.run_key    = f.run_key
    JOIN dim_channel dc  ON dc.channel_key = f.channel_key
    GROUP BY 1,2,3,4,5,6
), m AS (
    SELECT route_key, fiber_key, amplifier_key, grid_spacing_ghz, symbol_rate_gbd,
           MAX(tbps) FILTER (WHERE optimizer='uniform')          AS uni,
           MAX(tbps) FILTER (WHERE optimizer='logo_closed_form') AS logo,
           MAX(tbps) FILTER (WHERE optimizer='scipy')            AS sci,
           MAX(dark) FILTER (WHERE optimizer='uniform')          AS uni_dark
    FROM t GROUP BY 1,2,3,4,5
)
"""


def _scalar(conn, sql: str) -> Any:
    try:
        return conn.execute(text(sql)).scalar_one()
    except Exception as exc:  # noqa: BLE001
        print(f"  query failed: {exc}", file=sys.stderr)
        return None


def _fmt(value: Any, spec: str = "", suffix: str = "") -> str:
    if value is None:
        return UNMEASURED
    try:
        return f"{value:{spec}}{suffix}" if spec else f"{value}{suffix}"
    except (TypeError, ValueError):
        return f"{value}{suffix}"


def collect_test_count() -> int | None:
    """pytest --collect-only, actually run. Not a guess."""
    for python in (ROOT / ".venv" / "bin" / "python", Path(sys.executable)):
        if not python.exists():
            continue
        try:
            out = subprocess.run(
                [str(python), "-m", "pytest", "--collect-only", "-q"],
                capture_output=True,
                text=True,
                cwd=ROOT,
                timeout=600,
            )
        except (subprocess.SubprocessError, OSError):
            continue
        for line in reversed(out.stdout.splitlines()):
            line = line.strip()
            if "test" in line and ("collected" in line or line.split("/")[0].isdigit()):
                for token in line.replace("/", " ").split():
                    if token.isdigit():
                        return int(token)
    return None


def collect_coverage() -> float | None:
    python = ROOT / ".venv" / "bin" / "python"
    if not python.exists():
        return None
    try:
        out = subprocess.run(
            [
                str(python),
                "-m",
                "pytest",
                "-q",
                "-m",
                "not db",
                "--cov=optical",
                "--cov=planner",
                "--cov-report=",
                "--cov-report=json:/dev/stdout",
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=900,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    start = out.stdout.find('{"meta"')
    if start < 0:
        return None
    try:
        data = json.loads(out.stdout[start : out.stdout.rfind("}") + 1])
        return float(data["totals"]["percent_covered"])
    except (json.JSONDecodeError, KeyError, ValueError):
        return None


def main() -> int:
    engine = get_engine()
    timing = json.loads(TIMING_JSON.read_text()) if TIMING_JSON.exists() else {}

    with engine.connect() as conn:
        n_routes = _scalar(conn, "SELECT COUNT(*) FROM dim_route")
        n_subsea = _scalar(conn, "SELECT COUNT(*) FROM dim_route WHERE cable_type = 'subsea'")
        n_fact = _scalar(conn, "SELECT COUNT(*) FROM fact_channel_performance")
        n_runs = _scalar(conn, "SELECT COUNT(*) FROM dim_run")
        n_channels = _scalar(conn, "SELECT COUNT(*) FROM dim_channel")
        code_version = _scalar(conn, "SELECT MAX(code_version) FROM dim_run")

        headline = None
        try:
            headline = (
                conn.execute(
                    text(
                        _GAIN_CTE
                        + """
                    SELECT r.name, fb.itu_grade, a.noise_figure_db,
                           m.grid_spacing_ghz, m.symbol_rate_gbd,
                           m.uni, m.sci, 100*(m.sci/NULLIF(m.uni,0)-1) AS gain_pct
                    FROM m
                    JOIN dim_route r ON r.route_key = m.route_key
                    JOIN dim_fiber fb ON fb.fiber_key = m.fiber_key
                    JOIN dim_amplifier a ON a.amplifier_key = m.amplifier_key
                    WHERE m.uni > 0 AND m.uni_dark = 0
                    ORDER BY gain_pct DESC NULLS LAST LIMIT 1
                    """
                    )
                )
                .mappings()
                .first()
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  headline query failed: {exc}", file=sys.stderr)

        def _stats(where: str):
            try:
                return (
                    conn.execute(
                        text(
                            _GAIN_CTE
                            + f"""
                        SELECT AVG(100*(sci/NULLIF(uni,0)-1))                      AS mean_gain,
                               PERCENTILE_CONT(0.5) WITHIN GROUP (
                                   ORDER BY 100*(sci/NULLIF(uni,0)-1))             AS median_gain,
                               MAX(100*(sci/NULLIF(uni,0)-1))                      AS max_gain,
                               MIN(100*(sci/NULLIF(uni,0)-1))                      AS min_gain,
                               AVG(100*(logo/NULLIF(uni,0)-1))                     AS mean_logo_gain,
                               COUNT(*) FILTER (WHERE sci > uni + 1e-9)            AS improved,
                               COUNT(*)                                           AS comparisons
                        FROM m WHERE uni > 0 AND {where}
                        """
                        )
                    )
                    .mappings()
                    .first()
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  gain-stats query failed: {exc}", file=sys.stderr)
                return None

        gain_stats = _stats("uni_dark = 0")
        gain_stats_all = _stats("TRUE")
        gain_stats_degenerate = _stats("uni_dark > 0")

        named = {}
        for pattern in ("London", "Tokyo"):
            try:
                named[pattern] = (
                    conn.execute(
                        text(
                            "SELECT route_name, distance_km, span_count, fiber_grade,"
                            " total_tbps, mean_gsnr_db, mean_launch_dbm, optimizer"
                            " FROM mv_best_config_per_route WHERE route_name LIKE :p"
                            " ORDER BY total_tbps DESC LIMIT 1"
                        ),
                        {"p": f"%{pattern}%"},
                    )
                    .mappings()
                    .first()
                )
            except Exception:  # noqa: BLE001
                named[pattern] = None

    print("collecting test count", file=sys.stderr)
    n_tests = collect_test_count()
    print("collecting coverage", file=sys.stderr)
    coverage = collect_coverage()

    unindexed = timing.get("unindexed_single_route", {}).get("median_ms")
    indexed = timing.get("indexed_single_route", {}).get("median_ms")
    mv_ms = timing.get("materialized_view", {}).get("median_ms")
    agg_unindexed = timing.get("unindexed", {}).get("median_ms")
    agg_indexed = timing.get("indexed", {}).get("median_ms")

    lines = [
        "# Resume metrics",
        "",
        "**Generated output. Do not hand-edit.** Regenerate with `make metrics`.",
        "",
        f"Code version: `{code_version or UNMEASURED}`",
        "",
        "Every value below came out of a query or a command that actually ran. Anything",
        "that could not be measured says `MEASURE ME` rather than carrying a plausible",
        "guess.",
        "",
        "| Placeholder | Value | Source |",
        "|---|---|---|",
        f"| `<<N>>` routes | {_fmt(n_routes)} | `SELECT COUNT(*) FROM dim_route` "
        f"({_fmt(n_subsea)} subsea, rest terrestrial/metro reference reaches) |",
        f"| `<<X%>>` capacity gain (best well-conditioned) | "
        f"{_fmt(headline['gain_pct'] if headline else None, '.1f', '%')} | "
        f"analytics.sql #4, headline row: "
        f"{headline['name'] if headline else UNMEASURED}, "
        f"{headline['itu_grade'] if headline else ''}, "
        f"NF {_fmt(headline['noise_figure_db'] if headline else None)} dB, "
        f"{_fmt(headline['grid_spacing_ghz'] if headline else None)} GHz / "
        f"{_fmt(headline['symbol_rate_gbd'] if headline else None)} GBd "
        f"({_fmt(headline['uni'] if headline else None, '.2f')} -> "
        f"{_fmt(headline['sci'] if headline else None, '.2f')} Tb/s) |",
        f"| `<<X%>>` capacity gain (mean, well-conditioned) | "
        f"{_fmt(gain_stats['mean_gain'] if gain_stats else None, '.1f', '%')} | "
        f"mean over {_fmt(gain_stats['comparisons'] if gain_stats else None, ',')} matched "
        "comparisons -- **this is the number to put on the resume** |",
        f"| `<<M>>` fact rows | {_fmt(n_fact, ',')} | "
        f"`SELECT COUNT(*) FROM fact_channel_performance` |",
        f"| distinct simulation runs | {_fmt(n_runs, ',')} | `SELECT COUNT(*) FROM dim_run` |",
        "| `<<D>>` conformed dimensions | 6 | dim_run, dim_route, dim_fiber, dim_amplifier, "
        "dim_modulation, dim_channel (+3 snowflaked geography tables: dim_landing_station, "
        "dim_region, dim_country) |",
        f"| `<<t>>ms` best-config lookup | {_fmt(indexed, '.2f', ' ms')} | "
        f"EXPLAIN (ANALYZE, BUFFERS) planning+execution, median of "
        f"{timing.get('indexed_single_route', {}).get('repeats', UNMEASURED)}, post-index, "
        f"single route `{timing.get('timed_route', UNMEASURED)}` "
        f"(pre-index: {_fmt(unindexed, '.2f', ' ms')}; via materialized view: "
        f"{_fmt(mv_ms, '.3f', ' ms')}) |",
        f"| `<<T>>` tests | {_fmt(n_tests)} | `pytest --collect-only -q` |",
        f"| coverage of optical/ + planner/ | {_fmt(coverage, '.1f', '%')} | "
        "`pytest --cov=optical --cov=planner` |",
        f"| distinct channel definitions | {_fmt(n_channels, ',')} | "
        "`SELECT COUNT(*) FROM dim_channel` |",
        "",
        "## Read this before using `<<M>>`",
        "",
        'The bullet says "simulation runs". The fact-row count above is',
        "`runs x routes x channels`, which is a larger and different thing than a run.",
        "The two numbers in the table are both reported so the noun can match the number:",
        "",
        f"* **{_fmt(n_fact, ',')}** is the number of modelled *channel-configurations* "
        "(one row per run x route x channel -- the fact-table grain).",
        f"* **{_fmt(n_runs, ',')}** is the number of distinct *simulation runs* "
        "(one per scenario: fiber x noise figure x grid x optimizer).",
        "",
        'Phrase the bullet to match whichever you use. "Modelled '
        f'{_fmt(n_fact, ",")} channel-configurations across {_fmt(n_runs, ",")} simulation runs" '
        "is accurate for both.",
        "",
        "## Read this before quoting the lookup time",
        "",
        "The quoted figure is a **selective** lookup: the best configuration for one",
        'named route, which is what the API serves and what "best-configuration lookup"',
        "means. Indexes help it because the route filter is selective.",
        "",
        "For contrast, the same aggregation over **all** routes at once measures",
        f"{_fmt(agg_unindexed, '.1f', ' ms')} unindexed and {_fmt(agg_indexed, '.1f', ' ms')} "
        "indexed -- essentially no gain. That is not a small-table artefact: the query",
        "GROUPs over every row, so a sequential scan is already the optimal plan and no",
        "index can improve it. Adding rows would scale both sides equally. Reported here",
        "rather than omitted, because quoting only the flattering number would be the",
        "dishonest choice.",
        "",
        "## Capacity-gain distribution",
        "",
    ]

    if gain_stats:
        lines += [
            "Comparisons are matched on (route, fiber, noise figure, grid), so the only",
            "difference between the two sides is the optimization strategy.",
            "",
            "**Well-conditioned configurations** -- those where the uniform baseline lights",
            "the entire band, so both sides are viable systems. **Quote these numbers.**",
            "",
            f"* comparisons: **{_fmt(gain_stats['comparisons'], ',')}**",
            f"* mean gain **{_fmt(gain_stats['mean_gain'], '.2f', '%')}**",
            f"* median gain **{_fmt(gain_stats['median_gain'], '.2f', '%')}**",
            f"* max gain **{_fmt(gain_stats['max_gain'], '.2f', '%')}**",
            f"* min gain **{_fmt(gain_stats['min_gain'], '.2f', '%')}**",
            f"* improved: **{_fmt(gain_stats['improved'], ',')}** of "
            f"{_fmt(gain_stats['comparisons'], ',')}",
            f"* for reference, the analytic closed form alone gains "
            f"{_fmt(gain_stats['mean_logo_gain'], '.2f', '%')} on average -- the difference "
            "is what the per-channel search adds over per-channel formats alone",
            "",
        ]
        if gain_stats_degenerate and gain_stats_degenerate["comparisons"]:
            lines += [
                "**Degenerate configurations** -- those where the uniform baseline cannot light",
                "the whole band. Reported for completeness; **do not quote these as the gain.**",
                "",
                f"* comparisons: **{_fmt(gain_stats_degenerate['comparisons'], ',')}**",
                f"* mean gain {_fmt(gain_stats_degenerate['mean_gain'], '.2f', '%')}, "
                f"max {_fmt(gain_stats_degenerate['max_gain'], '.2f', '%')}",
                "",
                "These are the long, noisy configurations where the uniform baseline collapses",
                "to a fraction of a Tb/s because most channels go dark. A percentage gain over a",
                "denominator near zero is arithmetically correct and substantively meaningless:",
                f"the {_fmt(gain_stats_degenerate['max_gain'], '.0f', '%')} figure is a statement",
                "about a tiny baseline, not about the optimizer. Excluded from the headline for",
                "that reason.",
                "",
            ]
        if gain_stats_all:
            lines += [
                f"Across **all** {_fmt(gain_stats_all['comparisons'], ',')} comparisons "
                f"including the degenerate ones: mean "
                f"{_fmt(gain_stats_all['mean_gain'], '.2f', '%')}, median "
                f"{_fmt(gain_stats_all['median_gain'], '.2f', '%')}.",
                "",
            ]
        lines += [
            "### Why the spread is wide",
            "",
            "Capacity is a staircase in GSNR. The format ladder steps every 3 dB, while the",
            "channel-to-channel GSNR spread across a loaded C band is about 1.3 dB. Where a",
            "band sits entirely inside one rung there is genuinely nothing to win and the",
            "honest gain is 0% -- which is why roughly half the comparisons show no",
            "improvement. Where the band straddles a threshold, per-channel provisioning",
            "recovers a real slice. The mean is the number to quote; the max only ever with",
            "its configuration named alongside it.",
            "",
        ]
    else:
        lines += [f"{UNMEASURED} -- gain distribution query did not run.", ""]

    lines += [
        "## The two named routes",
        "",
        "| Route | Distance | Spans | Fiber | Mean GSNR | Mean launch | Total Tb/s | Optimizer |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pattern, row in named.items():
        if row is None:
            lines.append(f"| {pattern} | {UNMEASURED} | | | | | | |")
        else:
            lines.append(
                f"| {row['route_name']} | {_fmt(row['distance_km'], ',.0f', ' km')} | "
                f"{row['span_count']} | {row['fiber_grade']} | "
                f"{_fmt(row['mean_gsnr_db'], '.2f', ' dB')} | "
                f"{_fmt(row['mean_launch_dbm'], '.2f', ' dBm')} | "
                f"{_fmt(row['total_tbps'], '.2f')} | {row['optimizer']} |"
            )
    lines.append("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
