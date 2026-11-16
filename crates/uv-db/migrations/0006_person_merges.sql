-- UltraVision Schema v6 (F3.9)
-- Undo log for person merges.
--
-- Every `MergePeople` records which faces moved, from which person and with which previous
-- `locked_person` flag, so `UndoMerge` can restore the exact previous state and re-create the
-- source person with its old name. The log is append-only: an undo only stamps `undone_at`.
--
-- There is no foreign key to `people` on purpose: a merge deletes the source person row, and an
-- undo re-creates it (possibly with a new id), so a FK would either cascade the log away or block
-- the undo. Ids are catalog person ids, which is what the app and the UI use.
--
-- Idempotent: the table and the index use IF NOT EXISTS, so a re-run is a no-op.

CREATE TABLE IF NOT EXISTS person_merges (
  id               INTEGER PRIMARY KEY,
  target_person_id INTEGER NOT NULL,
  source_person_id INTEGER NOT NULL,
  source_name      TEXT    NOT NULL,
  -- JSON array of { face_id, person_id, locked }: one entry per face the merge moved.
  faces_json       TEXT    NOT NULL,
  created_at       INTEGER NOT NULL,
  undone_at        INTEGER
);

CREATE INDEX IF NOT EXISTS idx_person_merges_target
  ON person_merges(target_person_id, undone_at);
