-- ============================================================================
-- Analytical queries over fact_channel_performance.
--
-- A NOTE ON AGGREGATING GSNR, which appears in several queries below.
-- gsnr_db is a logarithm. AVG(gsnr_db) is not the mean GSNR -- it is the
-- geometric mean, which is not what anyone means by "average GSNR". The
-- correct aggregate converts to linear power ratio, averages, and converts
-- back:
--
--     10 * log10( AVG( power(10, gsnr_db/10) ) )
--
-- Every query here does that. The difference is small when the spread is small
-- and grows with the spread, which is exactly when you care.
-- capacity_gbps, by contrast, is fully additive and just gets SUM().
-- ============================================================================


-- ---------------------------------------------------------------------------
-- 1. BEST CONFIGURATION PER ROUTE
--    For each route, which (optimizer, fiber, amplifier, grid) combination
--    delivers the most Tb/s. This is the query the API's /best-config endpoint
--    serves and the one the index work in Phase 4 targets.
-- ---------------------------------------------------------------------------
WITH route_totals AS (
    SELECT
        f.route_key,
        f.run_key,
        f.fiber_key,
        f.amplifier_key,
        SUM(f.capacity_gbps) / 1000.0                        AS total_tbps,
        10 * log(10, AVG(power(10, f.gsnr_db / 10)))         AS mean_gsnr_db,
        MIN(f.margin_db)                                     AS worst_margin_db,
        AVG(f.launch_power_dbm)                              AS mean_launch_dbm,
        COUNT(*)                                             AS channels,
        COUNT(*) FILTER (WHERE f.modulation_key IS NULL)      AS dark_channels
    FROM fact_channel_performance f
    GROUP BY f.route_key, f.run_key, f.fiber_key, f.amplifier_key
),
ranked AS (
    SELECT
        rt.*,
        RANK() OVER (PARTITION BY rt.route_key ORDER BY rt.total_tbps DESC, rt.worst_margin_db DESC)
            AS rnk
    FROM route_totals rt
)
SELECT
    r.name                AS route,
    r.distance_km,
    r.span_count,
    r.cable_type,
    fb.itu_grade          AS fiber,
    a.noise_figure_db,
    c.grid_spacing_ghz,
    c.symbol_rate_gbd,
    run.optimizer,
    ROUND(ranked.total_tbps, 3)     AS total_tbps,
    ROUND(ranked.mean_gsnr_db, 3)   AS mean_gsnr_db,
    ROUND(ranked.mean_launch_dbm, 3) AS mean_launch_dbm,
    ranked.channels,
    ranked.dark_channels
FROM ranked
JOIN dim_route      r   ON r.route_key      = ranked.route_key
JOIN dim_run        run ON run.run_key      = ranked.run_key
JOIN dim_fiber      fb  ON fb.fiber_key     = ranked.fiber_key
JOIN dim_amplifier  a   ON a.amplifier_key  = ranked.amplifier_key
-- one channel row is enough to identify the grid, since run_key fixes it
JOIN LATERAL (
    SELECT dc.grid_spacing_ghz, dc.symbol_rate_gbd
    FROM fact_channel_performance ff
    JOIN dim_channel dc ON dc.channel_key = ff.channel_key
    WHERE ff.run_key = ranked.run_key AND ff.route_key = ranked.route_key
    LIMIT 1
) c ON TRUE
WHERE ranked.rnk = 1
ORDER BY r.distance_km;


-- ---------------------------------------------------------------------------
-- 2. CAPACITY VS REACH
--    Total Tb/s bucketed by distance, with LAG() giving the marginal Tb/s lost
--    per additional 1000 km. Restricted to the scipy optimizer so the trend is
--    not a mixture of three different optimization strategies.
-- ---------------------------------------------------------------------------
WITH per_route AS (
    SELECT
        r.route_key,
        r.name,
        r.distance_km,
        width_bucket(r.distance_km, 0, 12000, 12)    AS reach_bucket,
        MAX(agg.total_tbps)                          AS best_tbps
    FROM dim_route r
    JOIN (
        SELECT f.route_key, f.run_key, SUM(f.capacity_gbps) / 1000.0 AS total_tbps
        FROM fact_channel_performance f
        JOIN dim_run run ON run.run_key = f.run_key
        WHERE run.optimizer = 'scipy'
        GROUP BY f.route_key, f.run_key
    ) agg ON agg.route_key = r.route_key
    GROUP BY r.route_key, r.name, r.distance_km
),
bucketed AS (
    SELECT
        reach_bucket,
        MIN(distance_km)  AS bucket_min_km,
        MAX(distance_km)  AS bucket_max_km,
        AVG(distance_km)  AS mean_distance_km,
        AVG(best_tbps)    AS mean_best_tbps,
        COUNT(*)          AS routes
    FROM per_route
    GROUP BY reach_bucket
)
SELECT
    reach_bucket,
    ROUND(bucket_min_km, 0)    AS from_km,
    ROUND(bucket_max_km, 0)    AS to_km,
    routes,
    ROUND(mean_best_tbps, 3)   AS mean_best_tbps,
    ROUND(mean_best_tbps - LAG(mean_best_tbps) OVER (ORDER BY reach_bucket), 3)
        AS delta_tbps_vs_previous_bucket,
    ROUND(
        (mean_best_tbps - LAG(mean_best_tbps) OVER (ORDER BY reach_bucket))
        / NULLIF((mean_distance_km - LAG(mean_distance_km) OVER (ORDER BY reach_bucket)) / 1000.0, 0),
        4
    ) AS tbps_lost_per_1000km
FROM bucketed
ORDER BY reach_bucket;


-- ---------------------------------------------------------------------------
-- 3. FIBER COMPARISON: G.654.E vs G.652.D
--    Same route, same amplifier, same grid, same optimizer -- only the fiber
--    differs. The subsea fiber should win, and win harder as reach grows,
--    because its lower loss and larger effective area attack ASE and NLI at
--    the same time.
-- ---------------------------------------------------------------------------
-- SUM then MAX, not SUM alone. Each (route, fiber) has 35 runs behind it -- seven
-- noise figures x five grids -- so summing capacity over the whole group would
-- add 35 alternative system designs together and report a number several
-- hundred Tb/s large that no single configuration could ever carry. Capacity is
-- additive across CHANNELS within one run, never across runs: runs are mutually
-- exclusive designs, not parts of one system. Aggregate to per-run totals first,
-- then take the best.
WITH run_totals AS (
    SELECT
        f.route_key,
        fb.itu_grade,
        f.run_key,
        SUM(f.capacity_gbps) / 1000.0 AS run_tbps
    FROM fact_channel_performance f
    JOIN dim_fiber fb ON fb.fiber_key = f.fiber_key
    JOIN dim_run  run ON run.run_key  = f.run_key
    WHERE run.optimizer = 'scipy'
    GROUP BY f.route_key, fb.itu_grade, f.run_key
),
totals AS (
    SELECT route_key, itu_grade, MAX(run_tbps) AS total_tbps
    FROM run_totals
    GROUP BY route_key, itu_grade
),
pivoted AS (
    SELECT
        route_key,
        MAX(total_tbps) FILTER (WHERE itu_grade = 'G.652.D') AS g652d_tbps,
        MAX(total_tbps) FILTER (WHERE itu_grade = 'G.654.E') AS g654e_tbps
    FROM totals
    GROUP BY route_key
)
SELECT
    r.name                                    AS route,
    r.distance_km,
    r.cable_type,
    ROUND(p.g652d_tbps, 3)                    AS g652d_tbps,
    ROUND(p.g654e_tbps, 3)                    AS g654e_tbps,
    ROUND(p.g654e_tbps - p.g652d_tbps, 3)     AS delta_tbps,
    ROUND(100 * (p.g654e_tbps / NULLIF(p.g652d_tbps, 0) - 1), 2) AS pct_gain,
    RANK() OVER (ORDER BY (p.g654e_tbps / NULLIF(p.g652d_tbps, 0)) DESC) AS gain_rank
FROM pivoted p
JOIN dim_route r ON r.route_key = p.route_key
ORDER BY r.distance_km;


-- ---------------------------------------------------------------------------
-- 4. OPTIMIZER GAIN: scipy vs uniform
--    The headline capacity-gain number. Held to the same fiber, amplifier and
--    grid on both sides, so the only difference is the optimization strategy.
--    Comparing logo_closed_form as well separates how much of the gain comes
--    from per-channel format assignment alone.
-- ---------------------------------------------------------------------------
WITH scenario_totals AS (
    SELECT
        f.route_key,
        f.fiber_key,
        f.amplifier_key,
        dc.grid_spacing_ghz,
        dc.symbol_rate_gbd,
        run.optimizer,
        SUM(f.capacity_gbps) / 1000.0 AS total_tbps
    FROM fact_channel_performance f
    JOIN dim_run     run ON run.run_key     = f.run_key
    JOIN dim_channel dc  ON dc.channel_key  = f.channel_key
    GROUP BY f.route_key, f.fiber_key, f.amplifier_key,
             dc.grid_spacing_ghz, dc.symbol_rate_gbd, run.optimizer
),
matched AS (
    SELECT
        route_key, fiber_key, amplifier_key, grid_spacing_ghz, symbol_rate_gbd,
        MAX(total_tbps) FILTER (WHERE optimizer = 'uniform')          AS uniform_tbps,
        MAX(total_tbps) FILTER (WHERE optimizer = 'logo_closed_form') AS logo_tbps,
        MAX(total_tbps) FILTER (WHERE optimizer = 'scipy')            AS scipy_tbps
    FROM scenario_totals
    GROUP BY route_key, fiber_key, amplifier_key, grid_spacing_ghz, symbol_rate_gbd
)
SELECT
    r.name                AS route,
    r.distance_km,
    fb.itu_grade          AS fiber,
    a.noise_figure_db,
    m.grid_spacing_ghz,
    m.symbol_rate_gbd,
    ROUND(m.uniform_tbps, 3) AS uniform_tbps,
    ROUND(m.logo_tbps, 3)    AS logo_tbps,
    ROUND(m.scipy_tbps, 3)   AS scipy_tbps,
    ROUND(100 * (m.scipy_tbps / NULLIF(m.uniform_tbps, 0) - 1), 2) AS scipy_gain_pct,
    ROUND(100 * (m.logo_tbps  / NULLIF(m.uniform_tbps, 0) - 1), 2) AS logo_gain_pct
FROM matched m
JOIN dim_route     r  ON r.route_key     = m.route_key
JOIN dim_fiber     fb ON fb.fiber_key    = m.fiber_key
JOIN dim_amplifier a  ON a.amplifier_key = m.amplifier_key
WHERE m.uniform_tbps > 0
ORDER BY scipy_gain_pct DESC NULLS LAST
LIMIT 25;


-- ---------------------------------------------------------------------------
-- 5. GEOGRAPHY ROLL-UP -- the query that justifies snowflaking
--    Total Tb/s by country and region, reached through
--    route -> landing_station -> region -> country. Each route is counted at
--    BOTH of its ends, because a transatlantic cable delivers capacity to two
--    countries; the UNION ALL over the two role FKs is what makes that
--    explicit rather than accidental.
-- ---------------------------------------------------------------------------
WITH run_totals AS (
    SELECT fc.route_key, fc.run_key, SUM(fc.capacity_gbps) / 1000.0 AS total_tbps
    FROM fact_channel_performance fc
    JOIN dim_run run ON run.run_key = fc.run_key
    WHERE run.optimizer = 'scipy'
    GROUP BY fc.route_key, fc.run_key
),
route_best AS (
    SELECT route_key, MAX(total_tbps) AS best_tbps
    FROM run_totals
    GROUP BY route_key
),
-- A route delivers capacity to BOTH of its ends, so it is counted at each. The
-- UNION ALL over the two role FKs makes that explicit; a single landing-station
-- FK would silently attribute every transatlantic cable to one country only.
endpoints AS (
    SELECT route_key, origin_station_key AS station_key, 'origin'      AS role FROM dim_route
    UNION ALL
    SELECT route_key, dest_station_key   AS station_key, 'destination' AS role FROM dim_route
),
-- Aggregate FIRST, then window. Postgres rejects a window function wrapped
-- around an aggregate of an aggregate (SUM(SUM(x)) OVER ...), so the group-by
-- and the percent-of-country calculation have to be separate steps.
by_region AS (
    SELECT
        co.country_name,
        co.iso3,
        reg.region_name,
        COUNT(DISTINCT e.route_key) AS routes_landing,
        SUM(rb.best_tbps)           AS total_tbps,
        AVG(rb.best_tbps)           AS mean_tbps_per_route
    FROM endpoints e
    JOIN route_best          rb  ON rb.route_key           = e.route_key
    JOIN dim_landing_station ls  ON ls.landing_station_key  = e.station_key
    JOIN dim_region          reg ON reg.region_key          = ls.region_key
    JOIN dim_country         co  ON co.country_key          = reg.country_key
    GROUP BY co.country_name, co.iso3, reg.region_name
)
SELECT
    country_name,
    iso3,
    region_name,
    routes_landing,
    ROUND(total_tbps, 3)          AS total_tbps,
    ROUND(mean_tbps_per_route, 3) AS mean_tbps_per_route,
    ROUND(100 * total_tbps / SUM(total_tbps) OVER (PARTITION BY country_name), 2)
        AS pct_of_country,
    ROUND(100 * total_tbps / SUM(total_tbps) OVER (), 2) AS pct_of_all_landings
FROM by_region
ORDER BY total_tbps DESC;
