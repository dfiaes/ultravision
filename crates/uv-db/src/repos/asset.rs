use crate::error::{OptionalExt, SqliteResultExt, now_unix_ms, with_savepoint};
use rusqlite::{Connection, params, types::Value};
use uv_core::{AspectRatioKind, AssetFilter, AssetId, AssetKind, LibraryCounts, Space, UvError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetStatus {
    Pending,
    Ready,
    Missing,
    Error,
    Ignored,
}

impl AssetStatus {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Ready => "ready",
            Self::Missing => "missing",
            Self::Error => "error",
            Self::Ignored => "ignored",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "ready" => Self::Ready,
            "missing" => Self::Missing,
            "error" => Self::Error,
            "ignored" => Self::Ignored,
            _ => Self::Pending,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapturedSrc {
    Exif,
    Filename,
    Mtime,
    Manual,
}

impl CapturedSrc {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Exif => "exif",
            Self::Filename => "filename",
            Self::Mtime => "mtime",
            Self::Manual => "manual",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "exif" => Some(Self::Exif),
            "filename" => Some(Self::Filename),
            "mtime" => Some(Self::Mtime),
            "manual" => Some(Self::Manual),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewAsset {
    pub volume_id: String,
    pub rel_path: String,
    pub file_name: String,
    pub ext: Option<String>,
    pub kind: AssetKind,
    pub mime: Option<String>,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub ctime_ns: Option<i64>,
    pub content_hash: Option<Vec<u8>>,
    pub quick_hash: Option<Vec<u8>>,
    pub phash: Option<i64>,
    pub dominant_color: Option<String>,
    pub aspect_ratio: Option<f64>,
    pub burst_group_id: Option<String>,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub duration_ms: Option<i64>,
    pub orientation: Option<i32>,
    pub rotation: Option<i32>,
    pub has_audio: Option<bool>,
    pub captured_at: Option<i64>,
    pub captured_src: Option<CapturedSrc>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub gps_alt: Option<f64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<i32>,
    pub f_number: Option<f64>,
    pub exposure: Option<String>,
    pub focal_len: Option<f64>,
    pub codec_video: Option<String>,
    pub codec_audio: Option<String>,
    pub fps: Option<f64>,
    pub bitrate_bps: Option<i64>,
    pub color_primaries: Option<String>,
    pub hdr: Option<bool>,
    pub rating: i32,
    pub favorite: bool,
    pub note: Option<String>,
    pub status: AssetStatus,
    pub error: Option<String>,
    pub indexed_at: Option<i64>,
    pub now_ms: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AssetRecord {
    pub id: AssetId,
    pub volume_id: String,
    pub rel_path: String,
    pub file_name: String,
    pub ext: Option<String>,
    pub kind: AssetKind,
    pub mime: Option<String>,
    pub size_bytes: i64,
    pub mtime_ns: i64,
    pub ctime_ns: Option<i64>,
    pub content_hash: Option<Vec<u8>>,
    pub quick_hash: Option<Vec<u8>>,
    pub phash: Option<i64>,
    pub dominant_color: Option<String>,
    pub aspect_ratio: Option<f64>,
    pub burst_group_id: Option<String>,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub duration_ms: Option<i64>,
    pub orientation: Option<i32>,
    pub rotation: Option<i32>,
    pub has_audio: Option<bool>,
    pub captured_at: Option<i64>,
    pub captured_src: Option<CapturedSrc>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub gps_alt: Option<f64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<i32>,
    pub f_number: Option<f64>,
    pub exposure: Option<String>,
    pub focal_len: Option<f64>,
    pub codec_video: Option<String>,
    pub codec_audio: Option<String>,
    pub fps: Option<f64>,
    pub bitrate_bps: Option<i64>,
    pub color_primaries: Option<String>,
    pub hdr: Option<bool>,
    pub rating: i32,
    pub favorite: bool,
    pub note: Option<String>,
    pub status: AssetStatus,
    pub error: Option<String>,
    pub indexed_at: Option<i64>,
    /// Verified AI caption (F2.2). Legacy captions are never written here.
    pub ai_caption: Option<String>,
    /// F0.9 marker: no preview could be rendered for this asset (retry is skipped).
    pub preview_unavailable: bool,
    /// Local adult-content score (F3.8) inside `0.0..=1.0`; `None` means "not scored yet".
    pub adult_score: Option<f32>,
    /// Provenance of [`Self::adult_score`]: scorer identity plus the formula version.
    pub adult_score_model: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// One keyset page of assets (F2.5), ordered by capture time descending, id descending.
#[derive(Clone, Debug, PartialEq)]
pub struct AssetPage {
    pub records: Vec<AssetRecord>,
    /// Cursor of the next page: `(capture sort key, id)` of the last record in this page.
    ///
    /// `None` means the page is the last one. The sort key is `COALESCE(captured_at,
    /// created_at)` — the exact expression used by the `ORDER BY` — so the keyset stays total and
    /// stable even for assets without `captured_at`.
    pub next_cursor: Option<(i64, i64)>,
}

pub struct AssetRepo;

/// Sort key of a page cursor: the same expression as the `ORDER BY` in [`AssetRepo::list_page`].
const ASSET_PAGE_SORT_KEY: &str = "COALESCE(a.captured_at, a.created_at)";

const ASSET_SELECT_COLS: &str = "
  id, volume_id, rel_path, file_name, ext, kind, mime, size_bytes, mtime_ns, ctime_ns,
  content_hash, quick_hash, phash, dominant_color, aspect_ratio, burst_group_id,
  width, height, duration_ms, orientation, rotation, has_audio,
  captured_at, captured_src, gps_lat, gps_lon, gps_alt,
  camera_make, camera_model, lens, iso, f_number, exposure, focal_len,
  codec_video, codec_audio, fps, bitrate_bps, color_primaries, hdr,
  rating, favorite, note, status, error, indexed_at, created_at, updated_at, ai_caption,
  preview_unavailable, adult_score, adult_score_model
";

impl AssetRepo {
    /// Inserts or updates an asset keyed by `(volume_id, rel_path)` and keeps `asset_fts` synced.
    pub fn upsert(conn: &Connection, asset: &NewAsset) -> Result<AssetId, UvError> {
        with_savepoint(conn, "asset_upsert", || {
            conn.execute(
                "
                INSERT INTO assets (
                  volume_id, rel_path, file_name, ext, kind, mime, size_bytes, mtime_ns, ctime_ns,
                  content_hash, quick_hash, phash, dominant_color, aspect_ratio, burst_group_id,
                  width, height, duration_ms, orientation, rotation, has_audio,
                  captured_at, captured_src, gps_lat, gps_lon, gps_alt,
                  camera_make, camera_model, lens, iso, f_number, exposure, focal_len,
                  codec_video, codec_audio, fps, bitrate_bps, color_primaries, hdr,
                  rating, favorite, note, status, error, indexed_at, created_at, updated_at
                ) VALUES (
                  ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9,
                  ?10, ?11, ?12, ?13, ?14, ?15,
                  ?16, ?17, ?18, ?19, ?20, ?21,
                  ?22, ?23, ?24, ?25, ?26,
                  ?27, ?28, ?29, ?30, ?31, ?32, ?33,
                  ?34, ?35, ?36, ?37, ?38, ?39,
                  ?40, ?41, ?42, ?43, ?44, ?45, ?46, ?46
                )
                ON CONFLICT(volume_id, rel_path) DO UPDATE SET
                  file_name = excluded.file_name,
                  ext = excluded.ext,
                  kind = excluded.kind,
                  mime = excluded.mime,
                  size_bytes = excluded.size_bytes,
                  mtime_ns = excluded.mtime_ns,
                  ctime_ns = excluded.ctime_ns,
                  content_hash = COALESCE(excluded.content_hash, assets.content_hash),
                  quick_hash = COALESCE(excluded.quick_hash, assets.quick_hash),
                  phash = COALESCE(excluded.phash, assets.phash),
                  dominant_color = COALESCE(excluded.dominant_color, assets.dominant_color),
                  aspect_ratio = COALESCE(excluded.aspect_ratio, assets.aspect_ratio),
                  burst_group_id = COALESCE(excluded.burst_group_id, assets.burst_group_id),
                  width = COALESCE(excluded.width, assets.width),
                  height = COALESCE(excluded.height, assets.height),
                  duration_ms = COALESCE(excluded.duration_ms, assets.duration_ms),
                  orientation = COALESCE(excluded.orientation, assets.orientation),
                  rotation = COALESCE(excluded.rotation, assets.rotation),
                  has_audio = COALESCE(excluded.has_audio, assets.has_audio),
                  captured_at = COALESCE(excluded.captured_at, assets.captured_at),
                  captured_src = COALESCE(excluded.captured_src, assets.captured_src),
                  gps_lat = COALESCE(excluded.gps_lat, assets.gps_lat),
                  gps_lon = COALESCE(excluded.gps_lon, assets.gps_lon),
                  gps_alt = COALESCE(excluded.gps_alt, assets.gps_alt),
                  camera_make = COALESCE(excluded.camera_make, assets.camera_make),
                  camera_model = COALESCE(excluded.camera_model, assets.camera_model),
                  lens = COALESCE(excluded.lens, assets.lens),
                  iso = COALESCE(excluded.iso, assets.iso),
                  f_number = COALESCE(excluded.f_number, assets.f_number),
                  exposure = COALESCE(excluded.exposure, assets.exposure),
                  focal_len = COALESCE(excluded.focal_len, assets.focal_len),
                  codec_video = COALESCE(excluded.codec_video, assets.codec_video),
                  codec_audio = COALESCE(excluded.codec_audio, assets.codec_audio),
                  fps = COALESCE(excluded.fps, assets.fps),
                  bitrate_bps = COALESCE(excluded.bitrate_bps, assets.bitrate_bps),
                  color_primaries = COALESCE(excluded.color_primaries, assets.color_primaries),
                  hdr = COALESCE(excluded.hdr, assets.hdr),
                  rating = excluded.rating,
                  favorite = excluded.favorite,
                  note = COALESCE(excluded.note, assets.note),
                  status = excluded.status,
                  error = excluded.error,
                  indexed_at = COALESCE(excluded.indexed_at, assets.indexed_at),
                  updated_at = excluded.updated_at
                ",
                params![
                    asset.volume_id,
                    asset.rel_path,
                    asset.file_name,
                    asset.ext,
                    asset.kind.as_str(),
                    asset.mime,
                    asset.size_bytes,
                    asset.mtime_ns,
                    asset.ctime_ns,
                    asset.content_hash,
                    asset.quick_hash,
                    asset.phash,
                    asset.dominant_color,
                    asset.aspect_ratio,
                    asset.burst_group_id,
                    asset.width,
                    asset.height,
                    asset.duration_ms,
                    asset.orientation,
                    asset.rotation,
                    asset.has_audio.map(i64::from),
                    asset.captured_at,
                    asset.captured_src.map(|s| s.as_str().to_owned()),
                    asset.gps_lat,
                    asset.gps_lon,
                    asset.gps_alt,
                    asset.camera_make,
                    asset.camera_model,
                    asset.lens,
                    asset.iso,
                    asset.f_number,
                    asset.exposure,
                    asset.focal_len,
                    asset.codec_video,
                    asset.codec_audio,
                    asset.fps,
                    asset.bitrate_bps,
                    asset.color_primaries,
                    asset.hdr.map(i64::from),
                    asset.rating,
                    i64::from(asset.favorite),
                    asset.note,
                    asset.status.as_str(),
                    asset.error,
                    asset.indexed_at,
                    asset.now_ms,
                ],
            )
            .map_db()?;

            let id: AssetId = conn
                .query_row(
                    "SELECT id FROM assets WHERE volume_id = ?1 AND rel_path = ?2",
                    params![asset.volume_id, asset.rel_path],
                    |row| row.get(0),
                )
                .map_db()?;

            Self::refresh_fts(conn, id)?;
            Ok(id)
        })
    }

    pub fn get_by_id(conn: &Connection, id: AssetId) -> Result<Option<AssetRecord>, UvError> {
        let sql = format!("SELECT {ASSET_SELECT_COLS} FROM assets WHERE id = ?1");
        conn.query_row(&sql, params![id], row_to_asset)
            .optional()
            .map_db()
    }

    /// Lists every asset in the library ordered by row id (catalog load path).
    pub fn list_all(conn: &Connection) -> Result<Vec<AssetRecord>, UvError> {
        let sql = format!("SELECT {ASSET_SELECT_COLS} FROM assets ORDER BY id");
        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map([], row_to_asset)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Returns only the ids of every asset, for diffing a full catalog sync.
    pub fn list_ids(conn: &Connection) -> Result<Vec<AssetId>, UvError> {
        let mut stmt = conn.prepare("SELECT id FROM assets ORDER BY id").map_db()?;
        let rows = stmt
            .query_map([], |r| r.get(0))
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn get_by_path(
        conn: &Connection,
        volume_id: &str,
        rel_path: &str,
    ) -> Result<Option<AssetRecord>, UvError> {
        let sql = format!(
            "SELECT {ASSET_SELECT_COLS} FROM assets WHERE volume_id = ?1 AND rel_path = ?2"
        );
        conn.query_row(&sql, params![volume_id, rel_path], row_to_asset)
            .optional()
            .map_db()
    }

    pub fn find_by_content_hash(
        conn: &Connection,
        hash: &[u8],
    ) -> Result<Vec<AssetRecord>, UvError> {
        let sql = format!("SELECT {ASSET_SELECT_COLS} FROM assets WHERE content_hash = ?1");
        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map(params![hash], row_to_asset)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Updates path/file_name after a move/rename detected via `content_hash`, preserving AI vectors.
    pub fn update_location(
        conn: &Connection,
        id: AssetId,
        volume_id: &str,
        rel_path: &str,
        file_name: &str,
        now_ms: i64,
    ) -> Result<(), UvError> {
        with_savepoint(conn, "asset_move", || {
            conn.execute(
                "
                UPDATE assets
                SET volume_id = ?2, rel_path = ?3, file_name = ?4, status = 'ready', updated_at = ?5
                WHERE id = ?1
                ",
                params![id, volume_id, rel_path, file_name, now_ms],
            )
            .map_db()?;
            Self::refresh_fts(conn, id)
        })
    }

    pub fn set_status(
        conn: &Connection,
        id: AssetId,
        status: AssetStatus,
        error: Option<&str>,
        now_ms: i64,
    ) -> Result<(), UvError> {
        conn.execute(
            "UPDATE assets SET status = ?2, error = ?3, updated_at = ?4 WHERE id = ?1",
            params![id, status.as_str(), error, now_ms],
        )
        .map_db()?;
        Ok(())
    }

    pub fn set_rating(
        conn: &Connection,
        id: AssetId,
        rating: i32,
        now_ms: i64,
    ) -> Result<(), UvError> {
        if !(0..=5).contains(&rating) {
            return Err(UvError::InvalidInput(format!(
                "rating must be in 0..=5, got {rating}"
            )));
        }
        conn.execute(
            "UPDATE assets SET rating = ?2, updated_at = ?3 WHERE id = ?1",
            params![id, rating, now_ms],
        )
        .map_db()?;
        Ok(())
    }

    pub fn toggle_favorite(conn: &Connection, id: AssetId, now_ms: i64) -> Result<bool, UvError> {
        conn.execute(
            "UPDATE assets SET favorite = 1 - favorite, updated_at = ?2 WHERE id = ?1",
            params![id, now_ms],
        )
        .map_db()?;
        let fav: i64 = conn
            .query_row(
                "SELECT favorite FROM assets WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .map_db()?;
        Ok(fav != 0)
    }

    pub fn set_note(
        conn: &Connection,
        id: AssetId,
        note: Option<&str>,
        now_ms: i64,
    ) -> Result<(), UvError> {
        with_savepoint(conn, "asset_note", || {
            conn.execute(
                "UPDATE assets SET note = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, note, now_ms],
            )
            .map_db()?;
            Self::refresh_fts(conn, id)
        })
    }

    /// Rebuilds the `asset_fts` entry for `asset_id` from `assets`, `tags`, `people`, and `places`.
    pub fn refresh_fts(conn: &Connection, asset_id: AssetId) -> Result<(), UvError> {
        let row: Option<(String, String, String)> = conn
            .query_row(
                "SELECT file_name, COALESCE(note, ''), COALESCE(ai_caption, '')
                 FROM assets WHERE id = ?1",
                params![asset_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()
            .map_db()?;

        let Some((file_name, note, caption)) = row else {
            conn.execute("DELETE FROM asset_fts WHERE rowid = ?1", params![asset_id])
                .map_db()?;
            return Ok(());
        };

        let tags: String = conn
            .query_row(
                "
                SELECT COALESCE(group_concat(t.name, ' '), '')
                FROM asset_tags at
                JOIN tags t ON t.id = at.tag_id
                WHERE at.asset_id = ?1
                ",
                params![asset_id],
                |r| r.get(0),
            )
            .map_db()?;

        let people: String = conn
            .query_row(
                "
                SELECT COALESCE(group_concat(DISTINCT p.name), '')
                FROM faces f
                JOIN people p ON p.id = f.person_id
                WHERE f.asset_id = ?1 AND p.hidden = 0
                ",
                params![asset_id],
                |r| r.get(0),
            )
            .map_db()?;

        let place: String = conn
            .query_row(
                "
                SELECT COALESCE(group_concat(pl.name, ' '), '')
                FROM asset_places ap
                JOIN places pl ON pl.id = ap.place_id
                WHERE ap.asset_id = ?1
                ",
                params![asset_id],
                |r| r.get(0),
            )
            .map_db()?;

        conn.execute("DELETE FROM asset_fts WHERE rowid = ?1", params![asset_id])
            .map_db()?;
        conn.execute(
            "INSERT INTO asset_fts
               (rowid, file_name, note, tags, people, place, caption)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![asset_id, file_name, note, tags, people, place, caption],
        )
        .map_db()?;

        Ok(())
    }

    /// Stores the AI caption and refreshes the asset FTS entry.
    pub fn set_ai_caption(
        conn: &Connection,
        asset_id: AssetId,
        caption: Option<&str>,
    ) -> Result<(), UvError> {
        conn.execute(
            "UPDATE assets SET ai_caption = ?1, updated_at = ?2 WHERE id = ?3",
            params![caption, now_unix_ms(), asset_id],
        )
        .map_db()?;
        Self::refresh_fts(conn, asset_id)
    }

    /// Persists the F0.9 "sem preview" marker so it survives a catalog reload (F2.13).
    pub fn set_preview_unavailable(
        conn: &Connection,
        asset_id: AssetId,
        preview_unavailable: bool,
    ) -> Result<(), UvError> {
        conn.execute(
            "UPDATE assets SET preview_unavailable = ?2, updated_at = ?3 WHERE id = ?1",
            params![asset_id, i64::from(preview_unavailable), now_unix_ms()],
        )
        .map_db()?;
        Ok(())
    }

    /// Persists the local adult-content score and its provenance (F3.8).
    ///
    /// `score` must be inside `0.0..=1.0` (the output of `uv_ml::adult_score`); `None` clears
    /// both the score and its provenance. Nothing is censored here: the value only feeds the
    /// opt-in `adulto:` filter and the presentation-only discrete mode.
    pub fn set_adult_score(
        conn: &Connection,
        asset_id: AssetId,
        score: Option<f32>,
        model_id: Option<&str>,
    ) -> Result<(), UvError> {
        let score = match score {
            Some(score) if score.is_finite() && (0.0..=1.0).contains(&score) => Some(score),
            Some(score) => {
                return Err(UvError::InvalidInput(format!(
                    "adult_score must be in 0..=1, got {score}"
                )));
            }
            None => None,
        };
        conn.execute(
            "UPDATE assets SET adult_score = ?2, adult_score_model = ?3, updated_at = ?4 WHERE id = ?1",
            params![
                asset_id,
                score.map(f64::from),
                score.and(model_id),
                now_unix_ms()
            ],
        )
        .map_db()?;
        Ok(())
    }

    /// Queries assets matching an [`AssetFilter`] ordered by capture time descending.
    pub fn list_filtered(
        conn: &Connection,
        filter: &AssetFilter,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<AssetRecord>, UvError> {
        let mut clauses: Vec<String> = Vec::new();
        let mut args: Vec<Value> = Vec::new();

        append_asset_filter_clauses(filter, &mut clauses, &mut args);

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };

        args.push(Value::Integer(limit as i64));
        let limit_idx = args.len();
        args.push(Value::Integer(offset as i64));
        let offset_idx = args.len();

        let sql = format!(
            "
            SELECT
              a.id, a.volume_id, a.rel_path, a.file_name, a.ext, a.kind, a.mime, a.size_bytes,
              a.mtime_ns, a.ctime_ns, a.content_hash, a.quick_hash, a.phash, a.dominant_color,
              a.aspect_ratio, a.burst_group_id, a.width, a.height, a.duration_ms, a.orientation,
              a.rotation, a.has_audio, a.captured_at, a.captured_src, a.gps_lat, a.gps_lon,
              a.gps_alt, a.camera_make, a.camera_model, a.lens, a.iso, a.f_number, a.exposure,
              a.focal_len, a.codec_video, a.codec_audio, a.fps, a.bitrate_bps, a.color_primaries,
              a.hdr, a.rating, a.favorite, a.note, a.status, a.error, a.indexed_at, a.created_at,
              a.updated_at, a.ai_caption, a.preview_unavailable, a.adult_score,
              a.adult_score_model
            FROM assets a
            {where_sql}
            ORDER BY COALESCE(a.captured_at, a.created_at) DESC, a.id DESC
            LIMIT ?{limit_idx} OFFSET ?{offset_idx}
            "
        );

        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(args), row_to_asset)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Lists one page of assets matching an [`AssetFilter`] using a keyset cursor instead of
    /// `OFFSET` (F2.5): `ORDER BY COALESCE(captured_at, created_at) DESC, id DESC` with
    /// `WHERE (sort_key, id) < (?, ?)`.
    ///
    /// `cursor` is the `next_cursor` returned by the previous call; `None` starts at the first
    /// page. `limit` is the maximum number of records in the page.
    pub fn list_page(
        conn: &Connection,
        filter: &AssetFilter,
        cursor: Option<(i64, i64)>,
        limit: usize,
    ) -> Result<AssetPage, UvError> {
        let limit = limit.max(1);
        let mut clauses: Vec<String> = Vec::new();
        let mut args: Vec<Value> = Vec::new();

        append_asset_filter_clauses(filter, &mut clauses, &mut args);
        // F5.17: do not show entries that cannot be displayed yet. `pending` assets without a
        // preview are still being processed (the fast lane publishes them via `AssetReady`);
        // `missing`/`ignored`/`error` rows are leftovers and would appear as placeholders.
        clauses.push("a.status NOT IN ('missing', 'ignored', 'error')".to_owned());
        clauses.push(
            "(a.status = 'ready' OR EXISTS (SELECT 1 FROM derivatives d \
             WHERE d.asset_id = a.id AND d.kind IN ('thumb256', 'poster', 'waveform')))"
                .to_owned(),
        );

        if let Some((sort_key, id)) = cursor {
            args.push(Value::Integer(sort_key));
            let key_idx = args.len();
            args.push(Value::Integer(id));
            let id_idx = args.len();
            // Expanded row comparison: `(sort_key, id) < (?, ?)` with a total order.
            clauses.push(format!(
                "({ASSET_PAGE_SORT_KEY} < ?{key_idx} OR ({ASSET_PAGE_SORT_KEY} = ?{key_idx} AND a.id < ?{id_idx}))"
            ));
        }

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };

        // Fetch one extra row to know whether another page exists without a second query.
        args.push(Value::Integer(
            i64::try_from(limit).unwrap_or(i64::MAX).saturating_add(1),
        ));
        let limit_idx = args.len();

        let sql = format!(
            "
            SELECT {ASSET_SELECT_COLS}
            FROM assets a
            {where_sql}
            ORDER BY {ASSET_PAGE_SORT_KEY} DESC, a.id DESC
            LIMIT ?{limit_idx}
            "
        );

        let mut stmt = conn.prepare(&sql).map_db()?;
        let mut records = stmt
            .query_map(rusqlite::params_from_iter(args), row_to_asset)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;

        let has_more = records.len() > limit;
        records.truncate(limit);
        let next_cursor = if has_more {
            records
                .last()
                .map(|record| (record.captured_at.unwrap_or(record.created_at), record.id))
        } else {
            None
        };

        Ok(AssetPage {
            records,
            next_cursor,
        })
    }

    pub fn counts(conn: &Connection) -> Result<LibraryCounts, UvError> {
        let (total_assets, photos, videos, audios): (i64, i64, i64, i64) = conn
            .query_row(
                "
                SELECT
                  COUNT(*),
                  COALESCE(SUM(CASE WHEN kind = 'photo' THEN 1 ELSE 0 END), 0),
                  COALESCE(SUM(CASE WHEN kind = 'video' THEN 1 ELSE 0 END), 0),
                  COALESCE(SUM(CASE WHEN kind = 'audio' THEN 1 ELSE 0 END), 0)
                FROM assets
                ",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .map_db()?;

        let pending_jobs: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')",
                [],
                |r| r.get(0),
            )
            .map_db()?;

        Ok(LibraryCounts {
            total_assets: total_assets.max(0) as u64,
            photos: photos.max(0) as u64,
            videos: videos.max(0) as u64,
            audios: audios.max(0) as u64,
            pending_jobs: pending_jobs.max(0) as u64,
        })
    }

    /// Atomically removes an asset and all derivatives, vectors, FTS entries, scenes, frames,
    /// transcript segments/words, OCR blocks, faces, jobs, and tag/album links.
    pub fn delete(conn: &Connection, id: AssetId) -> Result<(), UvError> {
        with_savepoint(conn, "asset_delete", || {
            // 1. Delete vector rows from space tables (virtual/native vec_* have no FK cascade).
            let mut vec_stmt = conn
                .prepare("SELECT space, vec_rowid FROM vec_map WHERE asset_id = ?1")
                .map_db()?;
            let vec_refs: Vec<(String, i64)> = vec_stmt
                .query_map(params![id], |r| Ok((r.get(0)?, r.get(1)?)))
                .map_db()?
                .collect::<Result<Vec<_>, _>>()
                .map_db()?;

            for (space_str, vec_rowid) in vec_refs {
                let table = match space_str.as_str() {
                    "visual" => vec_table_name(Space::Visual),
                    "audio" => vec_table_name(Space::Audio),
                    "text" => vec_table_name(Space::Text),
                    "face" => vec_table_name(Space::Face),
                    _ => continue,
                };
                let sql = format!("DELETE FROM {table} WHERE rowid = ?1");
                conn.execute(&sql, params![vec_rowid]).map_db()?;
            }

            // 2. Delete FTS5 virtual table entries tied to transcript_segments, ocr_blocks, and assets.
            conn.execute(
                "DELETE FROM transcript_fts WHERE rowid IN (SELECT id FROM transcript_segments WHERE asset_id = ?1)",
                params![id],
            )
            .map_db()?;

            conn.execute(
                "DELETE FROM ocr_fts WHERE rowid IN (SELECT id FROM ocr_blocks WHERE asset_id = ?1)",
                params![id],
            )
            .map_db()?;

            conn.execute("DELETE FROM asset_fts WHERE rowid = ?1", params![id])
                .map_db()?;

            // 3. Delete duplicate links that point at this asset as canonical. The FK on
            // `asset_duplicates.canonical_id` is RESTRICT, so deleting a root/canonical asset would
            // otherwise fail with FOREIGN KEY constraint failed.
            conn.execute(
                "DELETE FROM asset_duplicates WHERE asset_id = ?1 OR canonical_id = ?1",
                params![id],
            )
            .map_db()?;

            // 4. Delete asset row; ON DELETE CASCADE cleans derivatives, scenes, frames,
            // vec_map, vec_full_blobs, transcript_segments/words, ocr_blocks, faces/feedback, etc.
            conn.execute("DELETE FROM assets WHERE id = ?1", params![id])
                .map_db()?;

            Ok(())
        })
    }
}

pub(crate) fn vec_table_name(space: Space) -> &'static str {
    match space {
        Space::Visual => "vec_visual",
        Space::Audio => "vec_audio",
        Space::Text => "vec_text",
        Space::Face => "vec_face",
    }
}

fn row_to_asset(row: &rusqlite::Row<'_>) -> Result<AssetRecord, rusqlite::Error> {
    let kind_s: String = row.get(5)?;
    let has_audio_i: Option<i64> = row.get(21)?;
    let cap_src_s: Option<String> = row.get(23)?;
    let hdr_i: Option<i64> = row.get(39)?;
    let fav_i: i64 = row.get(41)?;
    let status_s: String = row.get(43)?;
    let preview_unavailable_i: i64 = row.get(49)?;
    let adult_score: Option<f64> = row.get(50)?;
    let adult_score_model: Option<String> = row.get(51)?;

    Ok(AssetRecord {
        id: row.get(0)?,
        volume_id: row.get(1)?,
        rel_path: row.get(2)?,
        file_name: row.get(3)?,
        ext: row.get(4)?,
        kind: match kind_s.as_str() {
            "photo" => AssetKind::Photo,
            "video" => AssetKind::Video,
            "audio" => AssetKind::Audio,
            _ => AssetKind::Other,
        },
        mime: row.get(6)?,
        size_bytes: row.get(7)?,
        mtime_ns: row.get(8)?,
        ctime_ns: row.get(9)?,
        content_hash: row.get(10)?,
        quick_hash: row.get(11)?,
        phash: row.get(12)?,
        dominant_color: row.get(13)?,
        aspect_ratio: row.get(14)?,
        burst_group_id: row.get(15)?,
        width: row.get(16)?,
        height: row.get(17)?,
        duration_ms: row.get(18)?,
        orientation: row.get(19)?,
        rotation: row.get(20)?,
        has_audio: has_audio_i.map(|v| v != 0),
        captured_at: row.get(22)?,
        captured_src: cap_src_s.as_deref().and_then(CapturedSrc::parse),
        gps_lat: row.get(24)?,
        gps_lon: row.get(25)?,
        gps_alt: row.get(26)?,
        camera_make: row.get(27)?,
        camera_model: row.get(28)?,
        lens: row.get(29)?,
        iso: row.get(30)?,
        f_number: row.get(31)?,
        exposure: row.get(32)?,
        focal_len: row.get(33)?,
        codec_video: row.get(34)?,
        codec_audio: row.get(35)?,
        fps: row.get(36)?,
        bitrate_bps: row.get(37)?,
        color_primaries: row.get(38)?,
        hdr: hdr_i.map(|v| v != 0),
        rating: row.get(40)?,
        favorite: fav_i != 0,
        note: row.get(42)?,
        status: AssetStatus::parse(&status_s),
        error: row.get(44)?,
        indexed_at: row.get(45)?,
        created_at: row.get(46)?,
        updated_at: row.get(47)?,
        ai_caption: row.get(48)?,
        preview_unavailable: preview_unavailable_i != 0,
        adult_score: adult_score.map(|value| value as f32),
        adult_score_model,
    })
}

/// Appends SQL `WHERE` clauses and bound parameters for [`AssetFilter`] assuming alias `a` for `assets`.
pub fn append_asset_filter_clauses(
    filter: &AssetFilter,
    clauses: &mut Vec<String>,
    args: &mut Vec<Value>,
) {
    if let Some(kinds) = &filter.kinds
        && !kinds.is_empty()
    {
        let placeholders: Vec<String> = kinds
            .iter()
            .map(|k| {
                args.push(Value::Text(k.as_str().to_owned()));
                format!("?{}", args.len())
            })
            .collect();
        clauses.push(format!("a.kind IN ({})", placeholders.join(", ")));
    }

    if let Some(date) = &filter.date {
        if let Some(start) = date.start_ms {
            args.push(Value::Integer(start));
            clauses.push(format!("a.captured_at >= ?{}", args.len()));
        }
        if let Some(end) = date.end_ms {
            args.push(Value::Integer(end));
            clauses.push(format!("a.captured_at <= ?{}", args.len()));
        }
    }

    if !filter.people.is_empty() {
        let placeholders: Vec<String> = filter
            .people
            .iter()
            .map(|p| {
                args.push(Value::Integer(*p));
                format!("?{}", args.len())
            })
            .collect();
        clauses.push(format!(
            "EXISTS (SELECT 1 FROM faces f WHERE f.asset_id = a.id AND f.person_id IN ({}))",
            placeholders.join(", ")
        ));
    }

    if !filter.places.is_empty() {
        let placeholders: Vec<String> = filter
            .places
            .iter()
            .map(|p| {
                args.push(Value::Integer(*p));
                format!("?{}", args.len())
            })
            .collect();
        clauses.push(format!(
            "EXISTS (SELECT 1 FROM asset_places ap WHERE ap.asset_id = a.id AND ap.place_id IN ({}))",
            placeholders.join(", ")
        ));
    }

    if !filter.tags.is_empty() {
        let placeholders: Vec<String> = filter
            .tags
            .iter()
            .map(|t| {
                args.push(Value::Integer(*t));
                format!("?{}", args.len())
            })
            .collect();
        clauses.push(format!(
            "EXISTS (SELECT 1 FROM asset_tags at WHERE at.asset_id = a.id AND at.tag_id IN ({}))",
            placeholders.join(", ")
        ));
    }

    if !filter.volumes.is_empty() {
        let placeholders: Vec<String> = filter
            .volumes
            .iter()
            .map(|v| {
                args.push(Value::Text(v.clone()));
                format!("?{}", args.len())
            })
            .collect();
        clauses.push(format!("a.volume_id IN ({})", placeholders.join(", ")));
    }

    if let Some(min_rating) = filter.min_rating {
        args.push(Value::Integer(i64::from(min_rating)));
        clauses.push(format!("a.rating >= ?{}", args.len()));
    }

    if filter.favorite_only {
        clauses.push("a.favorite = 1".to_owned());
    }

    if let Some(has_speech) = filter.has_speech {
        if has_speech {
            clauses.push(
                "EXISTS (SELECT 1 FROM transcript_segments ts WHERE ts.asset_id = a.id)".to_owned(),
            );
        } else {
            clauses.push(
                "NOT EXISTS (SELECT 1 FROM transcript_segments ts WHERE ts.asset_id = a.id)"
                    .to_owned(),
            );
        }
    }

    if let Some(has_text) = filter.has_text {
        if has_text {
            clauses
                .push("EXISTS (SELECT 1 FROM ocr_blocks ob WHERE ob.asset_id = a.id)".to_owned());
        } else {
            clauses.push(
                "NOT EXISTS (SELECT 1 FROM ocr_blocks ob WHERE ob.asset_id = a.id)".to_owned(),
            );
        }
    }

    if let Some(color) = &filter.dominant_color {
        append_dominant_color_clause(color, clauses, args);
    }

    if let Some(ar) = &filter.aspect_ratio {
        let ratio_expr = "COALESCE(a.aspect_ratio, CASE WHEN a.width > 0 AND a.height > 0 THEN CAST(a.width AS REAL) / CAST(a.height AS REAL) END)";
        if let Some(kind) = ar.kind {
            match kind {
                AspectRatioKind::Portrait => {
                    clauses.push(format!(
                        "({ratio_expr} IS NOT NULL AND {ratio_expr} < 0.95)"
                    ));
                }
                AspectRatioKind::Landscape => {
                    clauses.push(format!(
                        "({ratio_expr} IS NOT NULL AND {ratio_expr} > 1.05)"
                    ));
                }
                AspectRatioKind::Square => {
                    clauses.push(format!(
                        "({ratio_expr} IS NOT NULL AND {ratio_expr} >= 0.95 AND {ratio_expr} <= 1.05)"
                    ));
                }
            }
        }
        if let Some(min_x) = ar.min_x1000 {
            args.push(Value::Real(f64::from(min_x) / 1000.0));
            clauses.push(format!(
                "({ratio_expr} IS NOT NULL AND {ratio_expr} >= ?{})",
                args.len()
            ));
        }
        if let Some(max_x) = ar.max_x1000 {
            args.push(Value::Real(f64::from(max_x) / 1000.0));
            clauses.push(format!(
                "({ratio_expr} IS NOT NULL AND {ratio_expr} <= ?{})",
                args.len()
            ));
        }
    }

    // F3.8: opt-in adult filter. `None` (the default) adds no clause at all, so adult content
    // stays in every result. The threshold is the shared `ADULT_SCORE_THRESHOLD`; assets without
    // a score count as "not adult" for `Some(false)` and never match `Some(true)`.
    if let Some(adult) = filter.adult {
        args.push(Value::Real(f64::from(uv_core::ADULT_SCORE_THRESHOLD)));
        let threshold = args.len();
        if adult {
            clauses.push(format!(
                "(a.adult_score IS NOT NULL AND a.adult_score >= ?{threshold})"
            ));
        } else {
            clauses.push(format!(
                "(a.adult_score IS NULL OR a.adult_score < ?{threshold})"
            ));
        }
    }
}

fn parse_hex_rgb(raw: &str) -> Option<(u8, u8, u8)> {
    let trimmed = raw.trim();
    let hex = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some((r, g, b))
}

fn append_dominant_color_clause(raw: &str, clauses: &mut Vec<String>, args: &mut Vec<Value>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let hex_digits = "'0123456789ABCDEF'";
    let r_expr = format!(
        "((INSTR({hex_digits}, SUBSTR(UPPER(a.dominant_color), 2, 1)) - 1) * 16 + (INSTR({hex_digits}, SUBSTR(UPPER(a.dominant_color), 3, 1)) - 1))"
    );
    let g_expr = format!(
        "((INSTR({hex_digits}, SUBSTR(UPPER(a.dominant_color), 4, 1)) - 1) * 16 + (INSTR({hex_digits}, SUBSTR(UPPER(a.dominant_color), 5, 1)) - 1))"
    );
    let b_expr = format!(
        "((INSTR({hex_digits}, SUBSTR(UPPER(a.dominant_color), 6, 1)) - 1) * 16 + (INSTR({hex_digits}, SUBSTR(UPPER(a.dominant_color), 7, 1)) - 1))"
    );
    let valid_hex = "a.dominant_color IS NOT NULL AND LENGTH(a.dominant_color) = 7 AND a.dominant_color LIKE '#%'";

    if let Some((tr, tg, tb)) = parse_hex_rgb(trimmed) {
        args.push(Value::Integer(i64::from(tr)));
        let r_idx = args.len();
        args.push(Value::Integer(i64::from(tg)));
        let g_idx = args.len();
        args.push(Value::Integer(i64::from(tb)));
        let b_idx = args.len();
        clauses.push(format!(
            "({valid_hex} AND (({r_expr} - ?{r_idx}) * ({r_expr} - ?{r_idx}) + ({g_expr} - ?{g_idx}) * ({g_expr} - ?{g_idx}) + ({b_expr} - ?{b_idx}) * ({b_expr} - ?{b_idx})) <= 5625)"
        ));
        return;
    }

    let norm = trimmed.to_ascii_lowercase();
    let family_cond = match norm.as_str() {
        "preto" | "preta" | "pretos" | "pretas" | "black" | "escuro" | "escura" => Some(format!(
            "{r_expr} <= 60 AND {g_expr} <= 60 AND {b_expr} <= 60"
        )),
        "branco" | "branca" | "brancos" | "brancas" | "white" => Some(format!(
            "{r_expr} >= 200 AND {g_expr} >= 200 AND {b_expr} >= 200"
        )),
        "cinza" | "cinzas" | "gray" | "grey" => Some(format!(
            "ABS({r_expr} - {g_expr}) <= 28 AND ABS({g_expr} - {b_expr}) <= 28 AND ABS({r_expr} - {b_expr}) <= 28 AND {r_expr} > 60 AND {r_expr} < 200"
        )),
        "vermelho" | "vermelha" | "vermelhos" | "vermelhas" | "red" => Some(format!(
            "{r_expr} >= 100 AND {r_expr} > {g_expr} + 40 AND {r_expr} > {b_expr} + 40"
        )),
        "verde" | "verdes" | "green" => Some(format!(
            "{g_expr} >= 90 AND {g_expr} > {r_expr} + 25 AND {g_expr} > {b_expr} + 20"
        )),
        "azul" | "azuis" | "blue" => Some(format!(
            "{b_expr} >= 100 AND {b_expr} > {r_expr} + 30 AND {b_expr} > {g_expr} + 10"
        )),
        "amarelo" | "amarela" | "amarelos" | "amarelas" | "yellow" => Some(format!(
            "{r_expr} >= 150 AND {g_expr} >= 140 AND {b_expr} < 120 AND ABS({r_expr} - {g_expr}) <= 65"
        )),
        "laranja" | "laranjas" | "orange" => Some(format!(
            "{r_expr} >= 160 AND {g_expr} >= 65 AND {g_expr} < {r_expr} - 25 AND {b_expr} < 100"
        )),
        "roxo" | "roxa" | "roxos" | "roxas" | "purple" | "violeta" => Some(format!(
            "{r_expr} >= 80 AND {b_expr} >= 100 AND {g_expr} < {r_expr} - 20 AND {g_expr} < {b_expr} - 20"
        )),
        "rosa" | "rosas" | "pink" => Some(format!(
            "{r_expr} >= 170 AND {b_expr} >= 110 AND {g_expr} < {r_expr} - 20"
        )),
        "ciano" | "cyan" | "turquesa" => Some(format!(
            "{g_expr} >= 120 AND {b_expr} >= 120 AND {r_expr} < 100"
        )),
        _ => None,
    };

    if let Some(cond) = family_cond {
        clauses.push(format!("({valid_hex} AND {cond})"));
    } else {
        args.push(Value::Text(trimmed.to_owned()));
        clauses.push(format!("LOWER(a.dominant_color) = LOWER(?{})", args.len()));
    }
}
