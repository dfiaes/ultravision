-- UltraVision Schema v5 (F3.8)
-- Local adult-content score persisted per asset.
--   * assets.adult_score: real in 0.0..=1.0 produced by the local calibrated tagger plus the
--     skin-proportion cue (uv_ml::adult_score). NULL means "not scored yet" and is treated as
--     "not adult" by the opt-in `adulto:` filter.
--   * assets.adult_score_model: provenance identifier of the scorer and formula version
--     (e.g. siglip2-base-224@1.1@fp16#adult-score@1.0), so batch reindexing can detect staleness.
--
-- This is local-only data. Nothing is censored: adult content stays indexed, tagged and
-- searchable; the filter is a user choice and is off by default.

ALTER TABLE assets ADD COLUMN adult_score REAL;
ALTER TABLE assets ADD COLUMN adult_score_model TEXT;
