-- UltraVision Schema v4 (F2.13)
-- Persist two session-only flags that used to be reset when the catalog was loaded from the DB:
--   * assets.preview_unavailable: the F0.9 "no preview" marker (HEIC/AVIF rendering failure).
--   * faces.locked_person: the user pinned that face to a person (merged/verified identity).

ALTER TABLE assets ADD COLUMN preview_unavailable INTEGER NOT NULL DEFAULT 0;
ALTER TABLE faces ADD COLUMN locked_person INTEGER NOT NULL DEFAULT 0;
