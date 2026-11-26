-- Schema 10, UV2-104 P0: persistent tombstones for intentional vector removals.
--
-- One append-only row is recorded for every deleted vec_map identity. The identity is the
-- same one used by generation delta replay. `deleted_at_ms >= vector_created_at_ms` hides the
-- deleted version (equality covers operations within the same millisecond); a deliberately
-- newer vector may reuse the identity without being mistaken for the deleted version.
--
-- There are intentionally no foreign keys to assets/scenes/frames: a tombstone must outlive
-- cascading deletion of the entity that owned the vector.

CREATE TABLE space_journal (
  id                   INTEGER PRIMARY KEY,
  operation            TEXT    NOT NULL CHECK (operation = 'delete'),
  space                TEXT    NOT NULL CHECK (space IN ('visual','audio','text','face')),
  model_id             TEXT    NOT NULL CHECK (length(model_id) > 0),
  asset_id             INTEGER NOT NULL,
  ref_kind             TEXT    NOT NULL CHECK (ref_kind IN
                         ('photo','scene','audio_window','transcript_segment','ocr_block','face')),
  ref_id               INTEGER,
  scene_id             INTEGER,
  frame_id             INTEGER,
  ts_ms                INTEGER,
  vector_created_at_ms INTEGER NOT NULL,
  deleted_at_ms        INTEGER NOT NULL
);

CREATE INDEX idx_space_journal_identity
  ON space_journal(
    space, model_id, asset_id, ref_kind, ref_id, scene_id, frame_id, ts_ms,
    vector_created_at_ms, deleted_at_ms
  );
CREATE INDEX idx_space_journal_asset ON space_journal(asset_id, deleted_at_ms, id);
CREATE INDEX idx_space_journal_space_model ON space_journal(space, model_id, deleted_at_ms, id);
CREATE INDEX idx_space_journal_deleted_at ON space_journal(deleted_at_ms, id);

-- The journal is evidence, not mutable index state. Corrections are new operations, never
-- rewrites or removal of the original deletion.
-- REPLACE removes a conflicting row before inserting its replacement, but DELETE triggers do not
-- recurse by default. Reject an existing id at INSERT time so replacement cannot bypass them.
CREATE TRIGGER space_journal_no_replace
BEFORE INSERT ON space_journal
WHEN EXISTS (SELECT 1 FROM space_journal WHERE id = NEW.id)
BEGIN
  SELECT RAISE(ABORT, 'space_journal is append-only');
END;

CREATE TRIGGER space_journal_no_update
BEFORE UPDATE ON space_journal
BEGIN
  SELECT RAISE(ABORT, 'space_journal is append-only');
END;

CREATE TRIGGER space_journal_no_delete
BEFORE DELETE ON space_journal
BEGIN
  SELECT RAISE(ABORT, 'space_journal is append-only');
END;
