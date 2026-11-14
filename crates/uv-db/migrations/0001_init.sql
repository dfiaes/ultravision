-- UltraVision Schema v1 (M0)
-- Includes M0 DDL + Matryoshka vec_full_blobs, temporal scene_id FKs, pHash, and visual metadata.

-- 3.2 Migration control
CREATE TABLE IF NOT EXISTS schema_migrations (
  version    INTEGER PRIMARY KEY,
  name       TEXT    NOT NULL,
  checksum   TEXT    NOT NULL,
  applied_at INTEGER NOT NULL
);

-- 3.3 Volumes and assets
CREATE TABLE volumes (
  id            TEXT PRIMARY KEY,
  label         TEXT NOT NULL,
  kind          TEXT NOT NULL CHECK (kind IN ('fixed','removable','network')),
  serial        TEXT,
  mount_path    TEXT,
  fs            TEXT,
  total_bytes   INTEGER,
  free_bytes    INTEGER,
  last_seen_at  INTEGER,
  state         TEXT NOT NULL DEFAULT 'online'
                CHECK (state IN ('online','offline','read_only','error'))
);

CREATE TABLE assets (
  id              INTEGER PRIMARY KEY,
  volume_id       TEXT    NOT NULL REFERENCES volumes(id) ON DELETE CASCADE,
  rel_path        TEXT    NOT NULL,
  file_name       TEXT    NOT NULL,
  ext             TEXT,
  kind            TEXT    NOT NULL CHECK (kind IN ('photo','video','audio','other')),
  mime            TEXT,
  size_bytes      INTEGER NOT NULL,
  mtime_ns        INTEGER NOT NULL,
  ctime_ns        INTEGER,
  content_hash    BLOB,
  quick_hash      BLOB,
  phash           INTEGER,
  dominant_color  TEXT,
  aspect_ratio    REAL,
  burst_group_id  TEXT,

  width           INTEGER,
  height          INTEGER,
  duration_ms     INTEGER,
  orientation     INTEGER,
  rotation        INTEGER,
  has_audio       INTEGER,

  captured_at     INTEGER,
  captured_src    TEXT CHECK (captured_src IN ('exif','filename','mtime','manual')),
  gps_lat         REAL,
  gps_lon         REAL,
  gps_alt         REAL,

  camera_make     TEXT,
  camera_model    TEXT,
  lens            TEXT,
  iso             INTEGER,
  f_number        REAL,
  exposure        TEXT,
  focal_len       REAL,

  codec_video     TEXT,
  codec_audio     TEXT,
  fps             REAL,
  bitrate_bps     INTEGER,
  color_primaries TEXT,
  hdr             INTEGER,

  rating          INTEGER NOT NULL DEFAULT 0 CHECK (rating BETWEEN 0 AND 5),
  favorite        INTEGER NOT NULL DEFAULT 0,
  note            TEXT,

  status          TEXT NOT NULL DEFAULT 'pending'
                  CHECK (status IN ('pending','ready','missing','error','ignored')),
  error           TEXT,
  indexed_at      INTEGER,
  created_at      INTEGER NOT NULL,
  updated_at      INTEGER NOT NULL,

  UNIQUE (volume_id, rel_path)
);

CREATE INDEX idx_assets_captured     ON assets(captured_at);
CREATE INDEX idx_assets_kind_status  ON assets(kind, status);
CREATE INDEX idx_assets_hash         ON assets(content_hash);
CREATE INDEX idx_assets_quick_hash   ON assets(quick_hash);
CREATE INDEX idx_assets_phash        ON assets(phash) WHERE phash IS NOT NULL;
CREATE INDEX idx_assets_burst        ON assets(burst_group_id) WHERE burst_group_id IS NOT NULL;
CREATE INDEX idx_assets_favorite     ON assets(favorite) WHERE favorite = 1;
CREATE INDEX idx_assets_gps          ON assets(gps_lat, gps_lon) WHERE gps_lat IS NOT NULL;

-- 3.4 Derivatives, scenes, and frames
CREATE TABLE derivatives (
  id         INTEGER PRIMARY KEY,
  asset_id   INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  kind       TEXT NOT NULL CHECK (kind IN
             ('thumb256','thumb1024','keyframe','poster','waveform','proxy')),
  variant    TEXT NOT NULL DEFAULT 'default',
  rel_path   TEXT NOT NULL,
  width      INTEGER,
  height     INTEGER,
  ts_ms      INTEGER,
  bytes      INTEGER,
  created_at INTEGER NOT NULL,
  UNIQUE (asset_id, kind, variant, ts_ms)
);

CREATE INDEX idx_derivatives_asset ON derivatives(asset_id);

CREATE TABLE scenes (
  id             INTEGER PRIMARY KEY,
  asset_id       INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  seq            INTEGER NOT NULL,
  start_ms       INTEGER NOT NULL,
  end_ms         INTEGER NOT NULL,
  keyframe_ts_ms INTEGER NOT NULL,
  detector       TEXT NOT NULL,
  threshold      REAL,
  avg_motion     REAL,
  quality        REAL,
  UNIQUE (asset_id, seq)
);

CREATE INDEX idx_scenes_asset_time ON scenes(asset_id, start_ms);

CREATE TABLE frames (
  id         INTEGER PRIMARY KEY,
  asset_id   INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  scene_id   INTEGER REFERENCES scenes(id) ON DELETE SET NULL,
  ts_ms      INTEGER NOT NULL,
  reason     TEXT NOT NULL CHECK (reason IN ('keyframe','ocr','face','user')),
  thumb_path TEXT,
  phash      INTEGER,
  UNIQUE (asset_id, ts_ms, reason)
);

CREATE INDEX idx_frames_asset ON frames(asset_id);

-- 3.5 Vectors (native SQLite BLOB storage compatible with bundled rusqlite;
-- rowid semantics match sqlite-vec vec0 tables)
CREATE TABLE vec_visual (
  embedding BLOB NOT NULL
);

CREATE TABLE vec_audio (
  embedding BLOB NOT NULL
);

CREATE TABLE vec_text (
  embedding BLOB NOT NULL
);

CREATE TABLE vec_face (
  embedding BLOB NOT NULL
);

CREATE TABLE vec_map (
  space      TEXT    NOT NULL CHECK (space IN ('visual','audio','text','face')),
  vec_rowid  INTEGER NOT NULL,
  ref_kind   TEXT    NOT NULL CHECK (ref_kind IN
             ('photo','scene','audio_window','transcript_segment','ocr_block','face')),
  ref_id     INTEGER,
  asset_id   INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  scene_id   INTEGER,
  frame_id   INTEGER,
  ts_ms      INTEGER,
  model_id   TEXT    NOT NULL,
  dim        INTEGER NOT NULL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (space, vec_rowid)
);

CREATE INDEX idx_vec_map_asset ON vec_map(asset_id, space);
CREATE INDEX idx_vec_map_ref   ON vec_map(space, ref_kind, ref_id);

CREATE TABLE vec_full_blobs (
  space          TEXT    NOT NULL CHECK (space IN ('visual','audio','text')),
  vec_rowid      INTEGER NOT NULL,
  asset_id       INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  model_id       TEXT    NOT NULL,
  embedding_f16  BLOB    NOT NULL,
  PRIMARY KEY (space, vec_rowid)
) WITHOUT ROWID;

CREATE INDEX idx_vec_full_blobs_asset ON vec_full_blobs(asset_id);

-- 3.6 Transcription (ASR)
CREATE TABLE transcript_segments (
  id             INTEGER PRIMARY KEY,
  asset_id       INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  scene_id       INTEGER REFERENCES scenes(id) ON DELETE SET NULL,
  start_ms       INTEGER NOT NULL,
  end_ms         INTEGER NOT NULL,
  text           TEXT    NOT NULL,
  lang           TEXT,
  speaker_label  TEXT,
  avg_logprob    REAL,
  no_speech_prob REAL,
  model_id       TEXT NOT NULL,
  created_at     INTEGER NOT NULL,
  UNIQUE (asset_id, start_ms, end_ms, model_id)
);

CREATE INDEX idx_segments_asset_time ON transcript_segments(asset_id, start_ms);
CREATE INDEX idx_segments_scene      ON transcript_segments(scene_id) WHERE scene_id IS NOT NULL;

CREATE TABLE transcript_words (
  id         INTEGER PRIMARY KEY,
  segment_id INTEGER NOT NULL REFERENCES transcript_segments(id) ON DELETE CASCADE,
  start_ms   INTEGER NOT NULL,
  end_ms     INTEGER NOT NULL,
  word       TEXT    NOT NULL,
  prob       REAL
);

CREATE INDEX idx_words_segment ON transcript_words(segment_id);

CREATE VIRTUAL TABLE transcript_fts USING fts5(
  text,
  tokenize = "unicode61 remove_diacritics 2",
  prefix = '2 3'
);

-- 3.7 OCR
CREATE TABLE ocr_blocks (
  id         INTEGER PRIMARY KEY,
  asset_id   INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  scene_id   INTEGER REFERENCES scenes(id) ON DELETE SET NULL,
  frame_id   INTEGER REFERENCES frames(id) ON DELETE CASCADE,
  ts_ms      INTEGER NOT NULL,
  x1         REAL NOT NULL,
  y1         REAL NOT NULL,
  x2         REAL NOT NULL,
  y2         REAL NOT NULL,
  text       TEXT NOT NULL,
  confidence REAL,
  lang       TEXT,
  model_id   TEXT NOT NULL,
  created_at INTEGER NOT NULL
);

CREATE INDEX idx_ocr_asset_time ON ocr_blocks(asset_id, ts_ms);
CREATE INDEX idx_ocr_scene      ON ocr_blocks(scene_id) WHERE scene_id IS NOT NULL;

CREATE VIRTUAL TABLE ocr_fts USING fts5(
  text,
  tokenize = "unicode61 remove_diacritics 2",
  prefix = '2 3'
);

-- 3.8 Faces and people
CREATE TABLE people (
  id            INTEGER PRIMARY KEY,
  name          TEXT NOT NULL COLLATE NOCASE,
  cover_face_id INTEGER,
  hidden        INTEGER NOT NULL DEFAULT 0,
  created_at    INTEGER NOT NULL,
  updated_at    INTEGER NOT NULL,
  UNIQUE (name)
);

CREATE TABLE faces (
  id              INTEGER PRIMARY KEY,
  asset_id        INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  scene_id        INTEGER REFERENCES scenes(id) ON DELETE SET NULL,
  frame_id        INTEGER REFERENCES frames(id) ON DELETE SET NULL,
  ts_ms           INTEGER,
  x1              REAL NOT NULL,
  y1              REAL NOT NULL,
  x2              REAL NOT NULL,
  y2              REAL NOT NULL,
  det_confidence  REAL,
  quality         REAL,
  blur_score      REAL,
  pose_yaw        REAL,
  pose_pitch      REAL,
  embedding_model TEXT NOT NULL,
  person_id       INTEGER REFERENCES people(id) ON DELETE SET NULL,
  cluster_id      INTEGER,
  cluster_conf    REAL,
  created_at      INTEGER NOT NULL
);

CREATE INDEX idx_faces_asset   ON faces(asset_id);
CREATE INDEX idx_faces_scene   ON faces(scene_id) WHERE scene_id IS NOT NULL;
CREATE INDEX idx_faces_person  ON faces(person_id);
CREATE INDEX idx_faces_cluster ON faces(cluster_id);

CREATE TABLE face_feedback (
  id         INTEGER PRIMARY KEY,
  face_id    INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
  person_id  INTEGER REFERENCES people(id) ON DELETE SET NULL,
  action     TEXT NOT NULL CHECK (action IN ('assign','reject','merge','split')),
  created_at INTEGER NOT NULL
);

-- 3.9 Places, tags, albums
CREATE TABLE places (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL COLLATE NOCASE,
  lat        REAL,
  lon        REAL,
  radius_m   INTEGER,
  kind       TEXT CHECK (kind IN ('gps_cluster','manual','osm_none')),
  source     TEXT,
  created_at INTEGER NOT NULL,
  UNIQUE (name)
);

CREATE TABLE asset_places (
  asset_id   INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  place_id   INTEGER NOT NULL REFERENCES places(id) ON DELETE CASCADE,
  confidence REAL,
  source     TEXT,
  PRIMARY KEY (asset_id, place_id)
);

CREATE TABLE tags (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL COLLATE NOCASE,
  color      TEXT,
  kind       TEXT NOT NULL DEFAULT 'manual' CHECK (kind IN ('manual','auto','people','place')),
  created_at INTEGER NOT NULL,
  UNIQUE (name)
);

CREATE TABLE asset_tags (
  asset_id   INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  tag_id     INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
  source     TEXT NOT NULL DEFAULT 'manual',
  confidence REAL,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (asset_id, tag_id)
);

CREATE TABLE albums (
  id             INTEGER PRIMARY KEY,
  name           TEXT NOT NULL,
  kind           TEXT NOT NULL DEFAULT 'manual' CHECK (kind IN ('manual','smart','imported')),
  cover_asset_id INTEGER REFERENCES assets(id) ON DELETE SET NULL,
  created_at     INTEGER NOT NULL,
  updated_at     INTEGER NOT NULL
);

CREATE TABLE album_assets (
  album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
  asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  position INTEGER,
  added_at INTEGER NOT NULL,
  PRIMARY KEY (album_id, asset_id)
);

CREATE TABLE smart_folders (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL,
  query_json TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL
);

-- 3.10 Jobs queue
CREATE TABLE jobs (
  id           INTEGER PRIMARY KEY,
  kind         TEXT NOT NULL,
  asset_id     INTEGER REFERENCES assets(id) ON DELETE CASCADE,
  volume_id    TEXT,
  priority     INTEGER NOT NULL DEFAULT 200,
  state        TEXT NOT NULL DEFAULT 'queued'
               CHECK (state IN ('queued','running','done','failed','skipped','cancelled')),
  attempts     INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  input_key    TEXT NOT NULL,
  payload_json TEXT,
  result_json  TEXT,
  error        TEXT,
  worker       TEXT,
  lease_until  INTEGER,
  created_at   INTEGER NOT NULL,
  started_at   INTEGER,
  finished_at  INTEGER,
  UNIQUE (kind, input_key)
);

CREATE INDEX idx_jobs_pick  ON jobs(state, priority, id);
CREATE INDEX idx_jobs_asset ON jobs(asset_id, kind);
CREATE INDEX idx_jobs_lease ON jobs(state, lease_until);

-- 3.11 Models, settings, and search feedback
CREATE TABLE models (
  id           TEXT PRIMARY KEY,
  role         TEXT NOT NULL CHECK (role IN
               ('embed','asr','ocr','face_det','face_emb','rerank','llm','vlm','vad')),
  name         TEXT NOT NULL,
  version      TEXT NOT NULL,
  dtype        TEXT,
  dim          INTEGER,
  files_json   TEXT NOT NULL,
  sha256       TEXT NOT NULL,
  license      TEXT,
  size_bytes   INTEGER,
  state        TEXT NOT NULL DEFAULT 'installed'
               CHECK (state IN ('missing','verifying','installed','error')),
  installed_at INTEGER,
  meta_json    TEXT
);

CREATE TABLE settings (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE search_events (
  id           INTEGER PRIMARY KEY,
  query        TEXT NOT NULL,
  filters_json TEXT,
  mode         TEXT NOT NULL CHECK (mode IN ('fast','deep')),
  planner      TEXT NOT NULL DEFAULT 'deterministic'
               CHECK (planner IN ('deterministic','llm','manual')),
  result_count INTEGER,
  latency_ms   INTEGER,
  created_at   INTEGER NOT NULL
);

CREATE TABLE search_impressions (
  id        INTEGER PRIMARY KEY,
  event_id  INTEGER NOT NULL REFERENCES search_events(id) ON DELETE CASCADE,
  asset_id  INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  ts_ms     INTEGER,
  rank      INTEGER NOT NULL,
  score     REAL,
  channel   TEXT,
  clicked   INTEGER NOT NULL DEFAULT 0,
  dwell_ms  INTEGER,
  feedback  TEXT CHECK (feedback IN ('up','down','open','save','hide'))
);

CREATE INDEX idx_impressions_event ON search_impressions(event_id);
CREATE INDEX idx_impressions_asset ON search_impressions(asset_id);

-- 3.12 Assets FTS5
CREATE VIRTUAL TABLE asset_fts USING fts5(
  file_name,
  note,
  tags,
  people,
  place,
  tokenize = "unicode61 remove_diacritics 2",
  prefix = '2 3'
);
