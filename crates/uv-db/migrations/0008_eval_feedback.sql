-- F6.20: human relevance feedback captured while using search.
--
-- One row per (normalized query, asset). The row is current state; the UI keeps a session undo
-- stack and the service can delete it. AI prelabels never write here: `source` is always human.
CREATE TABLE IF NOT EXISTS eval_feedback (
  id              INTEGER PRIMARY KEY,
  query_norm      TEXT    NOT NULL,
  query_text      TEXT    NOT NULL,
  asset_id        INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  grade           INTEGER CHECK (grade IS NULL OR (grade >= 0 AND grade <= 3)),
  verdict         TEXT    NOT NULL CHECK (verdict IN ('irrelevant', 'relevant', 'graded')),
  terms_json      TEXT,
  context         TEXT,
  search_mode     TEXT,
  model_ids_json  TEXT,
  source          TEXT    NOT NULL DEFAULT 'human' CHECK (source = 'human'),
  created_at_ms   INTEGER NOT NULL,
  updated_at_ms   INTEGER NOT NULL,
  UNIQUE (query_norm, asset_id)
);

CREATE INDEX IF NOT EXISTS idx_eval_feedback_asset
  ON eval_feedback(asset_id);

CREATE INDEX IF NOT EXISTS idx_eval_feedback_query
  ON eval_feedback(query_norm);
