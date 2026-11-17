-- F6.12: exact-duplicate links. A duplicate asset keeps its own path/id but resolves
-- artifacts (derivatives, tags, faces, OCR, transcript) from the canonical row.
CREATE TABLE IF NOT EXISTS asset_duplicates (
  asset_id     INTEGER PRIMARY KEY REFERENCES assets(id) ON DELETE CASCADE,
  canonical_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE RESTRICT,
  created_at   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_asset_duplicates_canonical
  ON asset_duplicates(canonical_id);
