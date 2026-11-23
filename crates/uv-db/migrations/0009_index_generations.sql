-- Schema 9 owner: published/building index generations (UV2-104).
--
-- One registry (`index_generations`) records every generation and a singleton
-- `index_state` row points at the published generation and, while a reindex
-- runs, at the building one. Search must only read rows tagged with the
-- published generation.
--
-- `vec_map.generation` is added with a constant default and no backfill: SQLite
-- stores the default in the schema and existing rows read it without a rewrite,
-- so an existing library becomes generation 1 in O(1). There is no foreign key
-- on the column (SQLite forbids `ADD COLUMN ... REFERENCES` with a non-NULL
-- default); membership is enforced by the API in `IndexGenerationRepo`.

CREATE TABLE index_generations (
  id              INTEGER PRIMARY KEY,
  created_at_ms   INTEGER NOT NULL,
  state           TEXT    NOT NULL DEFAULT 'building'
                  CHECK (state IN ('building','published','retired')),
  base_generation INTEGER REFERENCES index_generations(id) ON DELETE SET NULL,
  asset_count     INTEGER NOT NULL DEFAULT 0 CHECK (asset_count >= 0),
  vector_count    INTEGER NOT NULL DEFAULT 0 CHECK (vector_count >= 0),
  manifest_sha256 TEXT,
  published_at_ms INTEGER,
  retired_at_ms   INTEGER
);

-- At most one generation may be published at any time.
CREATE UNIQUE INDEX idx_index_generations_published
  ON index_generations(state) WHERE state = 'published';

CREATE INDEX idx_index_generations_state ON index_generations(state, id);

CREATE TABLE index_state (
  id                   INTEGER PRIMARY KEY CHECK (id = 1),
  published_generation INTEGER REFERENCES index_generations(id) ON DELETE RESTRICT,
  building_generation  INTEGER REFERENCES index_generations(id) ON DELETE SET NULL,
  updated_at_ms        INTEGER NOT NULL
);

-- Every existing library migrates to a single published generation 1 that owns
-- the already stored vectors/assets.
INSERT INTO index_generations (
  id, created_at_ms, state, base_generation, asset_count, vector_count,
  manifest_sha256, published_at_ms
)
VALUES (
  1,
  CAST(strftime('%s','now') AS INTEGER) * 1000,
  'published',
  NULL,
  (SELECT COUNT(*) FROM assets),
  (SELECT COUNT(*) FROM vec_map),
  NULL,
  CAST(strftime('%s','now') AS INTEGER) * 1000
);

INSERT INTO index_state (id, published_generation, building_generation, updated_at_ms)
VALUES (1, 1, NULL, CAST(strftime('%s','now') AS INTEGER) * 1000);

ALTER TABLE vec_map ADD COLUMN generation INTEGER NOT NULL DEFAULT 1;

CREATE INDEX idx_vec_map_generation ON vec_map(generation, space, model_id);
CREATE INDEX idx_vec_map_generation_asset ON vec_map(generation, asset_id);
