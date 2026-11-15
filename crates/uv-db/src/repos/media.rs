use crate::error::{OptionalExt, SqliteResultExt, with_savepoint};
use rusqlite::{Connection, params};
use uv_core::{AssetId, FrameId, SceneId, TsMs, UvError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivativeKind {
    Thumb256,
    Thumb1024,
    Keyframe,
    Poster,
    Waveform,
    Proxy,
}

impl DerivativeKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Thumb256 => "thumb256",
            Self::Thumb1024 => "thumb1024",
            Self::Keyframe => "keyframe",
            Self::Poster => "poster",
            Self::Waveform => "waveform",
            Self::Proxy => "proxy",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "thumb1024" => Self::Thumb1024,
            "keyframe" => Self::Keyframe,
            "poster" => Self::Poster,
            "waveform" => Self::Waveform,
            "proxy" => Self::Proxy,
            _ => Self::Thumb256,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewDerivative {
    pub asset_id: AssetId,
    pub kind: DerivativeKind,
    pub variant: String,
    pub rel_path: String,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub ts_ms: Option<TsMs>,
    pub bytes: Option<i64>,
    pub created_at: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivativeRecord {
    pub id: i64,
    pub asset_id: AssetId,
    pub kind: DerivativeKind,
    pub variant: String,
    pub rel_path: String,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub ts_ms: Option<TsMs>,
    pub bytes: Option<i64>,
    pub created_at: i64,
}

pub struct DerivativeRepo;

impl DerivativeRepo {
    pub fn upsert(conn: &Connection, d: &NewDerivative) -> Result<i64, UvError> {
        conn.execute(
            "
            INSERT INTO derivatives (
              asset_id, kind, variant, rel_path, width, height, ts_ms, bytes, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            ON CONFLICT(asset_id, kind, variant, ts_ms) DO UPDATE SET
              rel_path = excluded.rel_path,
              width = excluded.width,
              height = excluded.height,
              bytes = excluded.bytes
            ",
            params![
                d.asset_id,
                d.kind.as_str(),
                d.variant,
                d.rel_path,
                d.width,
                d.height,
                d.ts_ms,
                d.bytes,
                d.created_at,
            ],
        )
        .map_db()?;

        conn.query_row(
            "
            SELECT id FROM derivatives
            WHERE asset_id = ?1 AND kind = ?2 AND variant = ?3 AND ts_ms IS ?4
            ",
            params![d.asset_id, d.kind.as_str(), d.variant, d.ts_ms],
            |r| r.get(0),
        )
        .map_db()
    }

    pub fn get(
        conn: &Connection,
        asset_id: AssetId,
        kind: DerivativeKind,
        variant: &str,
        ts_ms: Option<TsMs>,
    ) -> Result<Option<DerivativeRecord>, UvError> {
        conn.query_row(
            "
            SELECT id, asset_id, kind, variant, rel_path, width, height, ts_ms, bytes, created_at
            FROM derivatives
            WHERE asset_id = ?1 AND kind = ?2 AND variant = ?3 AND ts_ms IS ?4
            ",
            params![asset_id, kind.as_str(), variant, ts_ms],
            row_to_derivative,
        )
        .optional()
        .map_db()
    }

    pub fn list_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<DerivativeRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT id, asset_id, kind, variant, rel_path, width, height, ts_ms, bytes, created_at
                FROM derivatives WHERE asset_id = ?1 ORDER BY id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![asset_id], row_to_derivative)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    pub fn delete_by_kind(
        conn: &Connection,
        asset_id: AssetId,
        kind: DerivativeKind,
    ) -> Result<usize, UvError> {
        conn.execute(
            "DELETE FROM derivatives WHERE asset_id = ?1 AND kind = ?2",
            params![asset_id, kind.as_str()],
        )
        .map_db()
    }
}

fn row_to_derivative(row: &rusqlite::Row<'_>) -> Result<DerivativeRecord, rusqlite::Error> {
    let kind_s: String = row.get(2)?;
    Ok(DerivativeRecord {
        id: row.get(0)?,
        asset_id: row.get(1)?,
        kind: DerivativeKind::parse(&kind_s),
        variant: row.get(3)?,
        rel_path: row.get(4)?,
        width: row.get(5)?,
        height: row.get(6)?,
        ts_ms: row.get(7)?,
        bytes: row.get(8)?,
        created_at: row.get(9)?,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct NewScene {
    pub seq: i32,
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub keyframe_ts_ms: TsMs,
    pub detector: String,
    pub threshold: Option<f64>,
    pub avg_motion: Option<f64>,
    pub quality: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SceneRecord {
    pub id: SceneId,
    pub asset_id: AssetId,
    pub seq: i32,
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub keyframe_ts_ms: TsMs,
    pub detector: String,
    pub threshold: Option<f64>,
    pub avg_motion: Option<f64>,
    pub quality: Option<f64>,
}

pub struct SceneRepo;

impl SceneRepo {
    /// Replaces or inserts scenes for `asset_id` keyed by `(asset_id, seq)`.
    pub fn upsert_batch(
        conn: &Connection,
        asset_id: AssetId,
        scenes: &[NewScene],
    ) -> Result<Vec<SceneId>, UvError> {
        with_savepoint(conn, "scenes_upsert", || {
            let mut ids = Vec::with_capacity(scenes.len());
            for s in scenes {
                conn.execute(
                    "
                    INSERT INTO scenes (
                      asset_id, seq, start_ms, end_ms, keyframe_ts_ms, detector, threshold, avg_motion, quality
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                    ON CONFLICT(asset_id, seq) DO UPDATE SET
                      start_ms = excluded.start_ms,
                      end_ms = excluded.end_ms,
                      keyframe_ts_ms = excluded.keyframe_ts_ms,
                      detector = excluded.detector,
                      threshold = excluded.threshold,
                      avg_motion = excluded.avg_motion,
                      quality = excluded.quality
                    ",
                    params![
                        asset_id,
                        s.seq,
                        s.start_ms,
                        s.end_ms,
                        s.keyframe_ts_ms,
                        s.detector,
                        s.threshold,
                        s.avg_motion,
                        s.quality,
                    ],
                )
                .map_db()?;

                let id: SceneId = conn
                    .query_row(
                        "SELECT id FROM scenes WHERE asset_id = ?1 AND seq = ?2",
                        params![asset_id, s.seq],
                        |r| r.get(0),
                    )
                    .map_db()?;
                ids.push(id);
            }
            Ok(ids)
        })
    }

    pub fn list_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<SceneRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT id, asset_id, seq, start_ms, end_ms, keyframe_ts_ms, detector, threshold, avg_motion, quality
                FROM scenes WHERE asset_id = ?1 ORDER BY seq
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![asset_id], |r| {
                Ok(SceneRecord {
                    id: r.get(0)?,
                    asset_id: r.get(1)?,
                    seq: r.get(2)?,
                    start_ms: r.get(3)?,
                    end_ms: r.get(4)?,
                    keyframe_ts_ms: r.get(5)?,
                    detector: r.get(6)?,
                    threshold: r.get(7)?,
                    avg_motion: r.get(8)?,
                    quality: r.get(9)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Deletes every scene of one asset (F2.14), so a re-save can replace them without leaving
    /// stale `seq` rows behind. Rows that reference a scene (`frames`, `ocr_blocks`,
    /// `transcript_segments`) keep their `scene_id` set to NULL by the FK.
    pub fn delete_for_asset(conn: &Connection, asset_id: AssetId) -> Result<usize, UvError> {
        conn.execute("DELETE FROM scenes WHERE asset_id = ?1", params![asset_id])
            .map_db()
    }

    pub fn find_scene_at(
        conn: &Connection,
        asset_id: AssetId,
        ts_ms: TsMs,
    ) -> Result<Option<SceneId>, UvError> {
        conn.query_row(
            "
            SELECT id FROM scenes
            WHERE asset_id = ?1 AND start_ms <= ?2 AND end_ms >= ?2
            ORDER BY seq LIMIT 1
            ",
            params![asset_id, ts_ms],
            |r| r.get(0),
        )
        .optional()
        .map_db()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameReason {
    Keyframe,
    Ocr,
    Face,
    User,
}

impl FrameReason {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Keyframe => "keyframe",
            Self::Ocr => "ocr",
            Self::Face => "face",
            Self::User => "user",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "ocr" => Self::Ocr,
            "face" => Self::Face,
            "user" => Self::User,
            _ => Self::Keyframe,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewFrame {
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub ts_ms: TsMs,
    pub reason: FrameReason,
    pub thumb_path: Option<String>,
    pub phash: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameRecord {
    pub id: FrameId,
    pub asset_id: AssetId,
    pub scene_id: Option<SceneId>,
    pub ts_ms: TsMs,
    pub reason: FrameReason,
    pub thumb_path: Option<String>,
    pub phash: Option<i64>,
}

pub struct FrameRepo;

impl FrameRepo {
    pub fn upsert(conn: &Connection, f: &NewFrame) -> Result<FrameId, UvError> {
        conn.execute(
            "
            INSERT INTO frames (asset_id, scene_id, ts_ms, reason, thumb_path, phash)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            ON CONFLICT(asset_id, ts_ms, reason) DO UPDATE SET
              scene_id = COALESCE(excluded.scene_id, frames.scene_id),
              thumb_path = COALESCE(excluded.thumb_path, frames.thumb_path),
              phash = COALESCE(excluded.phash, frames.phash)
            ",
            params![
                f.asset_id,
                f.scene_id,
                f.ts_ms,
                f.reason.as_str(),
                f.thumb_path,
                f.phash,
            ],
        )
        .map_db()?;

        conn.query_row(
            "SELECT id FROM frames WHERE asset_id = ?1 AND ts_ms = ?2 AND reason = ?3",
            params![f.asset_id, f.ts_ms, f.reason.as_str()],
            |r| r.get(0),
        )
        .map_db()
    }

    pub fn list_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<FrameRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT id, asset_id, scene_id, ts_ms, reason, thumb_path, phash
                FROM frames WHERE asset_id = ?1 ORDER BY ts_ms, id
                ",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![asset_id], |r| {
                let reason_s: String = r.get(4)?;
                Ok(FrameRecord {
                    id: r.get(0)?,
                    asset_id: r.get(1)?,
                    scene_id: r.get(2)?,
                    ts_ms: r.get(3)?,
                    reason: FrameReason::parse(&reason_s),
                    thumb_path: r.get(5)?,
                    phash: r.get(6)?,
                })
            })
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }
}
