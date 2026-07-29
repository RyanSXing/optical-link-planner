-- Static reference dimensions.
--
-- These two dimensions are pure published reference data with no dependency on
-- the sweep configuration, so they live in SQL and the warehouse can be stood
-- up and inspected without running any Python. The rest of the dimensions are
-- derived (routes from data/routes.csv, channels and amplifiers from the sweep
-- config) and are seeded by warehouse/load.py.
--
-- The risk with duplicating reference data in SQL is that it drifts from the
-- model. tests/test_schema.py::test_seed_sql_matches_the_python_model parses
-- this file and asserts row-for-row equality with optical.modulation.FORMATS
-- and optical.fiber.FIBERS, so drift fails the build rather than silently
-- producing a warehouse that disagrees with the simulator.

-- ---------------------------------------------------------------------------
-- Modulation formats.
-- required_snr_db values are APPROXIMATE PUBLISHED figures for
-- dual-polarisation coherent formats with ~20% soft-decision FEC, back to back.
-- They are representative of the open literature, not measurements and not any
-- vendor's datasheet. Real thresholds move 1-2 dB with FEC and DSP choices.
-- ---------------------------------------------------------------------------
INSERT INTO dim_modulation (name, bits_per_symbol, required_snr_db, fec_type) VALUES
  ('DP-QPSK',   4,  6.5, 'SD-FEC 20%'),
  ('DP-8QAM',   6, 10.0, 'SD-FEC 20%'),
  ('DP-16QAM',  8, 13.0, 'SD-FEC 20%'),
  ('DP-32QAM', 10, 16.0, 'SD-FEC 20%'),
  ('DP-64QAM', 12, 19.0, 'SD-FEC 20%')
ON CONFLICT (name) DO UPDATE SET
  bits_per_symbol = EXCLUDED.bits_per_symbol,
  required_snr_db = EXCLUDED.required_snr_db,
  fec_type        = EXCLUDED.fec_type;

-- ---------------------------------------------------------------------------
-- Fiber types. Published nominal values from the cited ITU-T Recommendations.
-- alpha is quoted at 1550 nm; the model also carries a C-band loss slope,
-- which is not stored here because it is not part of the reporting dimension.
-- beta2 is derived from D via beta2 = -D*lambda^2/(2*pi*c).
-- ---------------------------------------------------------------------------
INSERT INTO dim_fiber (itu_grade, alpha_db_km, beta2_ps2_km, gamma_w_km, a_eff_um2, source_ref) VALUES
  ('G.652.D', 0.200, -21.045, 1.300,  80.00, 'ITU-T G.652 (11/2016), single-mode fiber, terrestrial'),
  ('G.654.E', 0.160, -26.146, 0.800, 125.00, 'ITU-T G.654 (03/2020), cut-off shifted / large-Aeff, subsea')
ON CONFLICT (itu_grade) DO UPDATE SET
  alpha_db_km  = EXCLUDED.alpha_db_km,
  beta2_ps2_km = EXCLUDED.beta2_ps2_km,
  gamma_w_km   = EXCLUDED.gamma_w_km,
  a_eff_um2    = EXCLUDED.a_eff_um2,
  source_ref   = EXCLUDED.source_ref;
