-- ============================================================================
-- GRAIN: one row per simulation run x route x channel.
-- ============================================================================
-- That is the finest level at which a measurement actually exists: the model
-- produces a GSNR and a capacity for one channel of one route under one
-- scenario, and nothing finer. Declaring the grain at the atomic level is what
-- lets every higher aggregate -- per-route Tb/s, per-fiber Tb/s, per-band
-- Tb/s, per-country Tb/s -- roll up by plain summation with no double
-- counting and no pre-aggregated summary tables to keep in sync.
--
-- ADDITIVITY OF THE MEASURES
--   capacity_gbps          fully additive. Sums cleanly along every dimension;
--                          this is the measure every headline number uses.
--   shannon_capacity_gbps  fully additive, same reasoning.
--   launch_power_dbm       NON-additive. A logarithmic quantity; summing dBm
--                          is meaningless. Average in linear watts if needed.
--   osnr_db, nli_db,
--   gsnr_db                NON-additive and, worse, non-averageable in dB.
--                          A correct mean GSNR converts to linear, averages,
--                          and converts back. analytics.sql does exactly that
--                          and says so at the call site.
--   margin_db              non-additive; MIN() is the meaningful aggregate,
--                          since a route is limited by its worst channel.
--
-- WHY modulation_key IS NULLABLE
--   A channel whose GSNR does not clear even DP-QPSK plus margin carries
--   nothing. It is a real, measured outcome -- not missing data -- so the row
--   exists with capacity_gbps = 0 and no modulation. Making the FK NOT NULL
--   would force either a synthetic "none" dimension row or silently dropping
--   the channel, and dropping it would understate the channel count.
-- ============================================================================

DROP TABLE IF EXISTS fact_channel_performance CASCADE;
DROP TABLE IF EXISTS dim_run CASCADE;
DROP TABLE IF EXISTS dim_route CASCADE;
DROP TABLE IF EXISTS dim_landing_station CASCADE;
DROP TABLE IF EXISTS dim_region CASCADE;
DROP TABLE IF EXISTS dim_country CASCADE;
DROP TABLE IF EXISTS dim_fiber CASCADE;
DROP TABLE IF EXISTS dim_amplifier CASCADE;
DROP TABLE IF EXISTS dim_modulation CASCADE;
DROP TABLE IF EXISTS dim_channel CASCADE;

-- ============ SNOWFLAKED GEOGRAPHY =========================================
-- Normalised out of dim_route rather than flattened into it. The reason is not
-- storage: it is that country and region are shared by many landing stations
-- and many routes, and a route has TWO ends. Flattening would put
-- country_a/region_a/country_b/region_b on every route row and then require
-- updating both copies whenever a country attribute changed. Normalised, the
-- roll-up query in analytics.sql #5 walks one join path and each geography
-- fact is stored once.
--
-- The cost is real and worth naming: three extra joins on every geographic
-- query, which is why analytics.sql #5 is the slowest of the five.

CREATE TABLE dim_country (
  country_key  SERIAL PRIMARY KEY,
  country_name TEXT     NOT NULL UNIQUE,
  iso3         CHAR(3)  NOT NULL
);

CREATE TABLE dim_region (
  region_key  SERIAL PRIMARY KEY,
  region_name TEXT NOT NULL,
  country_key INT  NOT NULL REFERENCES dim_country(country_key),
  UNIQUE (region_name, country_key)
);

CREATE TABLE dim_landing_station (
  landing_station_key SERIAL PRIMARY KEY,
  station_name        TEXT NOT NULL,
  city                TEXT NOT NULL,
  region_key          INT  NOT NULL REFERENCES dim_region(region_key),
  UNIQUE (station_name, city, region_key)
);

-- ============ THE SIX CONFORMED DIMENSIONS =================================

CREATE TABLE dim_run (
  run_key       SERIAL PRIMARY KEY,
  scenario_name TEXT NOT NULL UNIQUE,
  optimizer     TEXT NOT NULL CHECK (optimizer IN ('uniform','logo_closed_form','scipy')),
  code_version  TEXT NOT NULL,          -- git short SHA: every row traces to its code
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Two FKs into the same dimension, in the origin and destination ROLES. A
-- route genuinely has two ends; a single landing_station_key would model only
-- half of it and make the geography roll-up wrong for one end of every route.
-- This is the standard role-playing-dimension pattern and does not add a
-- seventh dimension -- both roles resolve through the same conformed hierarchy.
CREATE TABLE dim_route (
  route_key             SERIAL PRIMARY KEY,
  name                  TEXT NOT NULL UNIQUE,
  distance_km           NUMERIC(9,2) NOT NULL CHECK (distance_km > 0),
  span_length_km        NUMERIC(6,2) NOT NULL CHECK (span_length_km > 0),
  span_count            INT NOT NULL CHECK (span_count > 0),
  cable_type            TEXT NOT NULL CHECK (cable_type IN ('subsea','terrestrial_lh','metro_dci')),
  distance_basis        TEXT NOT NULL,  -- where the distance came from; see data/routes.csv
  source_url            TEXT NOT NULL,
  origin_station_key    INT NOT NULL REFERENCES dim_landing_station(landing_station_key),
  dest_station_key      INT NOT NULL REFERENCES dim_landing_station(landing_station_key)
);

CREATE TABLE dim_fiber (
  fiber_key    SERIAL PRIMARY KEY,
  itu_grade    TEXT NOT NULL UNIQUE,     -- G.652.D | G.654.E
  alpha_db_km  NUMERIC(5,3) NOT NULL,
  beta2_ps2_km NUMERIC(7,3) NOT NULL,
  gamma_w_km   NUMERIC(5,3) NOT NULL,
  a_eff_um2    NUMERIC(6,2) NOT NULL,
  source_ref   TEXT NOT NULL             -- the ITU-T Recommendation
);

CREATE TABLE dim_amplifier (
  amplifier_key   SERIAL PRIMARY KEY,
  technology      TEXT NOT NULL CHECK (technology IN ('EDFA','Raman')),
  noise_figure_db NUMERIC(4,2) NOT NULL,
  max_gain_db     NUMERIC(4,1) NOT NULL,
  UNIQUE (technology, noise_figure_db, max_gain_db)
);

CREATE TABLE dim_modulation (
  modulation_key  SERIAL PRIMARY KEY,
  name            TEXT NOT NULL UNIQUE,
  bits_per_symbol SMALLINT NOT NULL,
  required_snr_db NUMERIC(4,1) NOT NULL,
  fec_type        TEXT NOT NULL
);

CREATE TABLE dim_channel (
  channel_key      SERIAL PRIMARY KEY,
  channel_index    SMALLINT NOT NULL,
  frequency_thz    NUMERIC(8,5) NOT NULL,
  wavelength_nm    NUMERIC(8,4) NOT NULL,
  band             CHAR(1) NOT NULL CHECK (band IN ('C','L')),
  grid_spacing_ghz NUMERIC(5,1) NOT NULL,
  symbol_rate_gbd  NUMERIC(5,1) NOT NULL,
  UNIQUE (channel_index, grid_spacing_ghz, symbol_rate_gbd)
);

-- ============ THE ONE FACT TABLE ===========================================

CREATE TABLE fact_channel_performance (
  run_key        INT NOT NULL REFERENCES dim_run(run_key),
  route_key      INT NOT NULL REFERENCES dim_route(route_key),
  fiber_key      INT NOT NULL REFERENCES dim_fiber(fiber_key),
  amplifier_key  INT NOT NULL REFERENCES dim_amplifier(amplifier_key),
  modulation_key INT     NULL REFERENCES dim_modulation(modulation_key),  -- NULL = channel dark
  channel_key    INT NOT NULL REFERENCES dim_channel(channel_key),

  launch_power_dbm      NUMERIC(6,3) NOT NULL,
  osnr_db               NUMERIC(6,3) NOT NULL,  -- signal-to-ASE in the SYMBOL-RATE bandwidth,
                                                -- not 0.1 nm, so that
                                                -- 1/gsnr = 1/osnr + 1/nli holds exactly
  nli_db                NUMERIC(6,3) NOT NULL,  -- signal-to-NLI, same bandwidth
  gsnr_db               NUMERIC(6,3) NOT NULL,
  margin_db             NUMERIC(6,3),           -- NULL exactly when modulation_key is NULL
  capacity_gbps         NUMERIC(9,2) NOT NULL,  -- fully additive
  shannon_capacity_gbps NUMERIC(9,2) NOT NULL,

  -- The grain, declared as a constraint rather than a comment. run_key already
  -- pins fiber, amplifier and grid (a scenario fixes all three), so the
  -- business key is exactly these three columns.
  PRIMARY KEY (run_key, route_key, channel_key),

  -- margin exists if and only if a format was assigned
  CONSTRAINT margin_iff_modulation
    CHECK ((modulation_key IS NULL) = (margin_db IS NULL)),
  -- a dark channel carries nothing
  CONSTRAINT dark_channel_carries_nothing
    CHECK (modulation_key IS NOT NULL OR capacity_gbps = 0)
);
