-- Applied AFTER the unindexed timing baseline is captured, so the before/after
-- comparison in the README is honest. `make timing` captures both.
--
-- The primary key already gives a btree on (run_key, route_key, channel_key),
-- which serves lookups that lead with run_key. It does nothing for the queries
-- that lead with route_key or that filter on optimizer -- which is every query
-- in analytics.sql.

-- ---------------------------------------------------------------------------
-- Foreign-key indexes. Postgres does NOT create these automatically (it only
-- indexes the referenced side, via the PK). Without them every dimension join
-- against the fact table is a hash join over the whole table.
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS ix_fact_route      ON fact_channel_performance (route_key);
CREATE INDEX IF NOT EXISTS ix_fact_run        ON fact_channel_performance (run_key);
CREATE INDEX IF NOT EXISTS ix_fact_fiber      ON fact_channel_performance (fiber_key);
CREATE INDEX IF NOT EXISTS ix_fact_amplifier  ON fact_channel_performance (amplifier_key);
CREATE INDEX IF NOT EXISTS ix_fact_channel    ON fact_channel_performance (channel_key);
CREATE INDEX IF NOT EXISTS ix_fact_modulation ON fact_channel_performance (modulation_key);

-- ---------------------------------------------------------------------------
-- Covering index for the best-config query.
--
-- It groups by (route_key, run_key) and aggregates capacity_gbps, gsnr_db and
-- margin_db. With those three in the INCLUDE list the planner can satisfy the
-- whole aggregation from an index-only scan: no heap fetches, and the rows
-- arrive already grouped by route so the GROUP BY needs no sort.
--
-- INCLUDE rather than extra key columns on purpose -- the payload columns are
-- never used for searching or ordering, so paying to keep them sorted in the
-- btree would be waste.
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS ix_fact_best_config
    ON fact_channel_performance (route_key, run_key)
    INCLUDE (capacity_gbps, gsnr_db, margin_db, launch_power_dbm);

-- Partial index for the common "which channels are dark" question. Tiny,
-- because most channels carry traffic.
CREATE INDEX IF NOT EXISTS ix_fact_dark_channels
    ON fact_channel_performance (route_key, run_key)
    WHERE modulation_key IS NULL;

-- ---------------------------------------------------------------------------
-- Materialized view for the best configuration per route.
--
-- WHAT IT BUYS: the best-config lookup stops being an aggregation over the
-- whole fact table and becomes a single-row-per-route read.
--
-- WHAT IT COSTS, stated plainly because the tradeoff is the point:
--   * Staleness. The view is a snapshot. Any row loaded after the last REFRESH
--     is invisible to it, so an API served from the view can disagree with the
--     fact table. Acceptable here because the warehouse is loaded in one batch
--     by the `sim` service and then read-only; it would NOT be acceptable under
--     continuous ingest without a refresh policy.
--   * Refresh time. REFRESH re-runs the full aggregation, so it costs about
--     what one unindexed query cost, every time.
--   * Storage and a second thing to keep correct.
--   * CONCURRENTLY (which avoids locking readers) requires a unique index and
--     is strictly slower. Included below because a read-only API that returns
--     an error during refresh is worse than a slower refresh.
-- ---------------------------------------------------------------------------
DROP MATERIALIZED VIEW IF EXISTS mv_best_config_per_route;

CREATE MATERIALIZED VIEW mv_best_config_per_route AS
WITH route_totals AS (
    SELECT
        f.route_key,
        f.run_key,
        f.fiber_key,
        f.amplifier_key,
        SUM(f.capacity_gbps) / 1000.0                    AS total_tbps,
        10 * log(10, AVG(power(10, f.gsnr_db / 10)))     AS mean_gsnr_db,
        MIN(f.margin_db)                                 AS worst_margin_db,
        AVG(f.launch_power_dbm)                          AS mean_launch_dbm,
        COUNT(*)                                         AS channels,
        COUNT(*) FILTER (WHERE f.modulation_key IS NULL)  AS dark_channels
    FROM fact_channel_performance f
    GROUP BY f.route_key, f.run_key, f.fiber_key, f.amplifier_key
),
ranked AS (
    SELECT rt.*,
           RANK() OVER (
               PARTITION BY rt.route_key
               ORDER BY rt.total_tbps DESC, rt.worst_margin_db DESC
           ) AS rnk
    FROM route_totals rt
)
SELECT
    r.route_key,
    r.name              AS route_name,
    r.distance_km,
    r.span_count,
    r.cable_type,
    fb.itu_grade        AS fiber_grade,
    a.noise_figure_db,
    run.optimizer,
    run.scenario_name,
    ranked.total_tbps,
    ranked.mean_gsnr_db,
    ranked.worst_margin_db,
    ranked.mean_launch_dbm,
    ranked.channels,
    ranked.dark_channels
FROM ranked
JOIN dim_route     r   ON r.route_key     = ranked.route_key
JOIN dim_run       run ON run.run_key     = ranked.run_key
JOIN dim_fiber     fb  ON fb.fiber_key    = ranked.fiber_key
JOIN dim_amplifier a   ON a.amplifier_key = ranked.amplifier_key
WHERE ranked.rnk = 1;

-- Unique index: required for REFRESH ... CONCURRENTLY, and it makes the
-- by-name API lookup a single index probe.
CREATE UNIQUE INDEX IF NOT EXISTS ix_mv_best_config_route
    ON mv_best_config_per_route (route_key);
CREATE UNIQUE INDEX IF NOT EXISTS ix_mv_best_config_name
    ON mv_best_config_per_route (route_name);

REFRESH MATERIALIZED VIEW mv_best_config_per_route;
