//! Persistent vector tombstones and intentional-removal journal (UV2-104 P0, schema 10).
//!
//! A tombstone identifies the exact logical vector used by generation replay:
//! `space/model_id/asset_id/ref_kind/ref_id/scene_id/frame_id/ts_ms`, plus the creation time of
//! the deleted version. A deletion at or after that creation time hides the old version from
//! search and prevents delta replay from copying it into a new generation. An explicitly newer
//! vector can reuse the identity; this is a tombstone journal, not a permanent denylist.

use crate::error::{SqliteResultExt, with_savepoint};
use rusqlite::{Connection, OptionalExtension, params, types::Value};
use uv_core::{AssetId, FrameId, RefKind, SceneId, Space, TsMs, UvError};

/// Operations currently recorded by the vector journal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceJournalOperation {
    Delete,
}

impl SpaceJournalOperation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Delete => "delete",
        }
    }
}

/// Exact identity and version timestamp of one intentionally deleted vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorTombstone {
    pub operation: SpaceJournalOperation,
    pub space: Space,
    pub model_id: String,
    pub asset_id: AssetId,
    pub ref_kind: RefKind,
    pub ref_id: Option<i64>,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
    pub vector_created_at_ms: i64,
    pub deleted_at_ms: i64,
}

/// One immutable row of `space_journal`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceJournalEntry {
    pub id: i64,
    pub operation: SpaceJournalOperation,
    pub space: Space,
    pub model_id: String,
    pub asset_id: AssetId,
    pub ref_kind: RefKind,
    pub ref_id: Option<i64>,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
    pub vector_created_at_ms: i64,
    pub deleted_at_ms: i64,
}

/// Optional exact-match constraints for journal queries and targeted deletion.
///
/// `None` means wildcard. At least one constraint is required for deletion so an accidental
/// empty filter cannot erase the whole vector index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VectorTombstoneFilter {
    pub space: Option<Space>,
    pub model_id: Option<String>,
    pub asset_id: Option<AssetId>,
    pub ref_kind: Option<RefKind>,
    pub ref_id: Option<i64>,
    pub scene_id: Option<SceneId>,
    pub frame_id: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
}

impl VectorTombstoneFilter {
    pub fn asset(asset_id: AssetId) -> Self {
        Self {
            asset_id: Some(asset_id),
            ..Self::default()
        }
    }

    pub fn space_model(space: Space, model_id: impl Into<String>) -> Self {
        Self {
            space: Some(space),
            model_id: Some(model_id.into()),
            ..Self::default()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.space.is_none()
            && self.model_id.is_none()
            && self.asset_id.is_none()
            && self.ref_kind.is_none()
            && self.ref_id.is_none()
            && self.scene_id.is_none()
            && self.frame_id.is_none()
            && self.ts_ms.is_none()
    }
}

/// Read/write API for the append-only `space_journal` table.
pub struct SpaceJournalRepo;

impl SpaceJournalRepo {
    /// False only for a pre-schema-10 database. Callers can retain legacy search behaviour.
    pub fn journal_schema_present(conn: &Connection) -> Result<bool, UvError> {
        conn.query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'space_journal'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .optional()
        .map_db()
        .map(|found| found.is_some())
    }

    /// Highest journal sequence visible to this connection, or `None` before schema 10.
    ///
    /// Readers use this cheap watermark to invalidate resident matrices after a deletion made by
    /// another connection, even when the published generation itself did not change.
    pub fn latest_id_if_supported(conn: &Connection) -> Result<Option<i64>, UvError> {
        if !Self::journal_schema_present(conn)? {
            return Ok(None);
        }
        Self::latest_id(conn)
    }

    /// Highest journal sequence; fails clearly when schema 10 is unavailable.
    pub fn latest_id(conn: &Connection) -> Result<Option<i64>, UvError> {
        if !Self::journal_schema_present(conn)? {
            return Err(UvError::Database(
                "space_journal is not available in this database (migration 0010 is missing)"
                    .to_owned(),
            ));
        }
        conn.query_row("SELECT MAX(id) FROM space_journal", [], |row| row.get(0))
            .map_db()
    }

    /// Appends one deletion without wrapping it in a transaction.
    ///
    /// [`SpaceJournalRepo::delete_vectors`] calls this inside its atomic unit. Direct callers that
    /// also mutate vector rows must supply a transaction.
    pub fn record_delete(conn: &Connection, tombstone: &VectorTombstone) -> Result<i64, UvError> {
        if !Self::journal_schema_present(conn)? {
            return Err(UvError::Database(
                "space_journal is not available in this database (migration 0010 is missing)"
                    .to_owned(),
            ));
        }
        if tombstone.model_id.is_empty() {
            return Err(UvError::InvalidInput(
                "vector tombstone model_id must not be empty".to_owned(),
            ));
        }
        if tombstone.deleted_at_ms < tombstone.vector_created_at_ms {
            return Err(UvError::InvalidInput(
                "vector tombstone deletion time precedes the vector creation time".to_owned(),
            ));
        }
        conn.execute(
            "INSERT INTO space_journal
               (operation, space, model_id, asset_id, ref_kind, ref_id, scene_id, frame_id, ts_ms,
                vector_created_at_ms, deleted_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                tombstone.operation.as_str(),
                tombstone.space.as_str(),
                tombstone.model_id,
                tombstone.asset_id,
                tombstone.ref_kind.as_str(),
                tombstone.ref_id,
                tombstone.scene_id,
                tombstone.frame_id,
                tombstone.ts_ms,
                tombstone.vector_created_at_ms,
                tombstone.deleted_at_ms,
            ],
        )
        .map_db()?;
        Ok(conn.last_insert_rowid())
    }

    /// Lists journal entries matching all supplied constraints, oldest sequence first.
    pub fn list(
        conn: &Connection,
        filter: &VectorTombstoneFilter,
    ) -> Result<Vec<SpaceJournalEntry>, UvError> {
        if !Self::journal_schema_present(conn)? {
            return Err(UvError::Database(
                "space_journal is not available in this database (migration 0010 is missing)"
                    .to_owned(),
            ));
        }
        let (clause, args) = filter_clause("j", filter)?;
        let sql = format!(
            "SELECT id, operation, space, model_id, asset_id, ref_kind, ref_id, scene_id,
                    frame_id, ts_ms, vector_created_at_ms, deleted_at_ms
             FROM space_journal j {clause} ORDER BY j.id ASC"
        );
        let mut stmt = conn.prepare(&sql).map_db()?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(args), row_to_entry)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Lists at most `limit` entries after `after_id`, in sequence order.
    pub fn list_since(
        conn: &Connection,
        after_id: i64,
        limit: usize,
    ) -> Result<Vec<SpaceJournalEntry>, UvError> {
        if !Self::journal_schema_present(conn)? {
            return Err(UvError::Database(
                "space_journal is not available in this database (migration 0010 is missing)"
                    .to_owned(),
            ));
        }
        let limit = i64::try_from(limit).map_err(|_| {
            UvError::InvalidInput("space journal query limit is too large".to_owned())
        })?;
        let mut stmt = conn
            .prepare(
                "SELECT id, operation, space, model_id, asset_id, ref_kind, ref_id, scene_id,
                        frame_id, ts_ms, vector_created_at_ms, deleted_at_ms
                 FROM space_journal WHERE id > ?1 ORDER BY id ASC LIMIT ?2",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![after_id, limit], row_to_entry)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Latest deletion for one exact identity/version, if any.
    pub fn latest_for_identity(
        conn: &Connection,
        tombstone: &VectorTombstone,
    ) -> Result<Option<SpaceJournalEntry>, UvError> {
        if !Self::journal_schema_present(conn)? {
            return Ok(None);
        }
        conn.query_row(
            "SELECT id, operation, space, model_id, asset_id, ref_kind, ref_id, scene_id,
                    frame_id, ts_ms, vector_created_at_ms, deleted_at_ms
             FROM space_journal
             WHERE operation = 'delete'
               AND space = ?1 AND model_id = ?2 AND asset_id = ?3 AND ref_kind = ?4
               AND ref_id IS ?5 AND scene_id IS ?6 AND frame_id IS ?7 AND ts_ms IS ?8
               AND vector_created_at_ms = ?9
             ORDER BY id DESC LIMIT 1",
            params![
                tombstone.space.as_str(),
                tombstone.model_id,
                tombstone.asset_id,
                tombstone.ref_kind.as_str(),
                tombstone.ref_id,
                tombstone.scene_id,
                tombstone.frame_id,
                tombstone.ts_ms,
                tombstone.vector_created_at_ms,
            ],
            row_to_entry,
        )
        .optional()
        .map_db()
    }

    /// Whether this exact vector version has been deleted at or after its creation time.
    pub fn is_deleted(conn: &Connection, tombstone: &VectorTombstone) -> Result<bool, UvError> {
        if !Self::journal_schema_present(conn)? {
            return Ok(false);
        }
        conn.query_row(
            "SELECT 1 FROM space_journal
             WHERE operation = 'delete'
               AND space = ?1 AND model_id = ?2 AND asset_id = ?3 AND ref_kind = ?4
               AND ref_id IS ?5 AND scene_id IS ?6 AND frame_id IS ?7 AND ts_ms IS ?8
               AND vector_created_at_ms = ?9 AND deleted_at_ms >= ?9
             LIMIT 1",
            params![
                tombstone.space.as_str(),
                tombstone.model_id,
                tombstone.asset_id,
                tombstone.ref_kind.as_str(),
                tombstone.ref_id,
                tombstone.scene_id,
                tombstone.frame_id,
                tombstone.ts_ms,
                tombstone.vector_created_at_ms,
            ],
            |row| row.get::<_, i64>(0),
        )
        .optional()
        .map_db()
        .map(|found| found.is_some())
    }

    /// Atomically journals and physically removes every vector matching `filter`.
    ///
    /// All generations are covered, including a concurrent/in-progress build. Payload rows in
    /// `vec_<space>`, `vec_full_blobs`, and `vec_map` are removed in the same savepoint as their
    /// tombstones. Returns the number of removed `vec_map` rows.
    pub fn delete_vectors(
        conn: &Connection,
        filter: &VectorTombstoneFilter,
        deleted_at_ms: i64,
    ) -> Result<usize, UvError> {
        if filter.is_empty() {
            return Err(UvError::InvalidInput(
                "vector deletion requires at least one scope constraint".to_owned(),
            ));
        }
        if !Self::journal_schema_present(conn)? {
            return Err(UvError::Database(
                "space_journal is not available in this database (migration 0010 is missing)"
                    .to_owned(),
            ));
        }

        with_savepoint(conn, "space_journal_delete", || {
            let (clause, args) = filter_clause("m", filter)?;
            let select_sql = format!(
                "SELECT m.space, m.model_id, m.asset_id, m.ref_kind, m.ref_id, m.scene_id,
                        m.frame_id, m.ts_ms, m.created_at, m.vec_rowid
                 FROM vec_map m {clause} ORDER BY m.space, m.vec_rowid"
            );
            let rows: Vec<(VectorTombstone, i64)> = {
                let mut stmt = conn.prepare(&select_sql).map_db()?;
                stmt.query_map(rusqlite::params_from_iter(args), |row| {
                    let space_s: String = row.get(0)?;
                    let ref_kind_s: String = row.get(3)?;
                    Ok((
                        VectorTombstone {
                            operation: SpaceJournalOperation::Delete,
                            space: parse_space(&space_s),
                            model_id: row.get(1)?,
                            asset_id: row.get(2)?,
                            ref_kind: parse_ref_kind(&ref_kind_s),
                            ref_id: row.get(4)?,
                            scene_id: row.get(5)?,
                            frame_id: row.get(6)?,
                            ts_ms: row.get(7)?,
                            vector_created_at_ms: row.get(8)?,
                            deleted_at_ms,
                        },
                        row.get(9)?,
                    ))
                })
                .map_db()?
                .collect::<Result<Vec<_>, _>>()
                .map_db()?
            };

            for (tombstone, _) in &rows {
                Self::record_delete(conn, tombstone)?;
            }
            for (tombstone, vec_rowid) in &rows {
                let table = vec_table(tombstone.space);
                conn.execute(
                    &format!("DELETE FROM {table} WHERE rowid = ?1"),
                    params![vec_rowid],
                )
                .map_db()?;
                conn.execute(
                    "DELETE FROM vec_full_blobs WHERE space = ?1 AND vec_rowid = ?2",
                    params![tombstone.space.as_str(), vec_rowid],
                )
                .map_db()?;
                conn.execute(
                    "DELETE FROM vec_map WHERE space = ?1 AND vec_rowid = ?2",
                    params![tombstone.space.as_str(), vec_rowid],
                )
                .map_db()?;
            }

            // Preserve the historical cleanup of orphan full blobs for broad asset/space scopes.
            if filter.ref_kind.is_none()
                && filter.ref_id.is_none()
                && filter.scene_id.is_none()
                && filter.frame_id.is_none()
                && filter.ts_ms.is_none()
            {
                let (clause, args) = filter_clause("f", filter)?;
                conn.execute(
                    &format!("DELETE FROM vec_full_blobs AS f {clause}"),
                    rusqlite::params_from_iter(args),
                )
                .map_db()?;
            }
            Ok(rows.len())
        })
    }
}

fn filter_clause(
    alias: &str,
    filter: &VectorTombstoneFilter,
) -> Result<(String, Vec<Value>), UvError> {
    let mut clauses = Vec::new();
    let mut args = Vec::new();
    macro_rules! exact {
        ($field:ident, $value:expr) => {
            if let Some(value) = &$value {
                clauses.push(format!(
                    "{alias}.{} = ?{}",
                    stringify!($field),
                    args.len() + 1
                ));
                args.push(Value::from(value.clone()));
            }
        };
    }
    if let Some(space) = filter.space {
        clauses.push(format!("{alias}.space = ?{}", args.len() + 1));
        args.push(Value::Text(space.as_str().to_owned()));
    }
    exact!(model_id, filter.model_id);
    exact!(asset_id, filter.asset_id);
    if let Some(ref_kind) = filter.ref_kind {
        clauses.push(format!("{alias}.ref_kind = ?{}", args.len() + 1));
        args.push(Value::Text(ref_kind.as_str().to_owned()));
    }
    exact!(ref_id, filter.ref_id);
    exact!(scene_id, filter.scene_id);
    exact!(frame_id, filter.frame_id);
    exact!(ts_ms, filter.ts_ms);

    if clauses.is_empty() {
        Ok((String::new(), args))
    } else {
        Ok((format!("WHERE {}", clauses.join(" AND ")), args))
    }
}

fn row_to_entry(row: &rusqlite::Row<'_>) -> rusqlite::Result<SpaceJournalEntry> {
    let space_s: String = row.get(2)?;
    let ref_kind_s: String = row.get(5)?;
    Ok(SpaceJournalEntry {
        id: row.get(0)?,
        operation: SpaceJournalOperation::Delete,
        space: parse_space(&space_s),
        model_id: row.get(3)?,
        asset_id: row.get(4)?,
        ref_kind: parse_ref_kind(&ref_kind_s),
        ref_id: row.get(6)?,
        scene_id: row.get(7)?,
        frame_id: row.get(8)?,
        ts_ms: row.get(9)?,
        vector_created_at_ms: row.get(10)?,
        deleted_at_ms: row.get(11)?,
    })
}

fn parse_space(value: &str) -> Space {
    match value {
        "audio" => Space::Audio,
        "text" => Space::Text,
        "face" => Space::Face,
        _ => Space::Visual,
    }
}

fn parse_ref_kind(value: &str) -> RefKind {
    match value {
        "scene" => RefKind::Scene,
        "audio_window" => RefKind::AudioWindow,
        "transcript_segment" => RefKind::TranscriptSegment,
        "ocr_block" => RefKind::OcrBlock,
        "face" => RefKind::Face,
        _ => RefKind::Photo,
    }
}

fn vec_table(space: Space) -> &'static str {
    match space {
        Space::Visual => "vec_visual",
        Space::Audio => "vec_audio",
        Space::Text => "vec_text",
        Space::Face => "vec_face",
    }
}
