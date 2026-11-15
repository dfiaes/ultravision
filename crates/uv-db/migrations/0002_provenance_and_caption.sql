-- UltraVision Schema v2 (F2.1)
-- Per-stage provenance/status, tag provenance, and caption in asset FTS.
-- Face embeddings already live in vec_face/vec_map (v1); no duplicate column is added.

CREATE TABLE IF NOT EXISTS asset_stage_status (
  asset_id   INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  stage      TEXT    NOT NULL,
  status     TEXT    NOT NULL
             CHECK (status IN ('pending','running','done','failed','skipped','legacy_unverified')),
  model_id   TEXT,
  provider   TEXT,
  mode       TEXT,
  error      TEXT,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (asset_id, stage)
);

CREATE INDEX IF NOT EXISTS idx_stage_status_stage
  ON asset_stage_status(stage, status);

ALTER TABLE asset_tags ADD COLUMN model_id TEXT;

-- FTS5 does not support ALTER TABLE ADD COLUMN; rebuild with the caption column.
CREATE VIRTUAL TABLE asset_fts_v2 USING fts5(
  file_name,
  note,
  tags,
  people,
  place,
  caption,
  tokenize = "unicode61 remove_diacritics 2",
  prefix = '2 3'
);

INSERT INTO asset_fts_v2(rowid, file_name, note, tags, people, place, caption)
  SELECT rowid, file_name, note, tags, people, place, '' FROM asset_fts;

DROP TABLE asset_fts;
ALTER TABLE asset_fts_v2 RENAME TO asset_fts;
