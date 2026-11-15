//! Per-stage AI status and provenance repository.

use rusqlite::{Connection, params};
use uv_core::{AssetId, UvError};

use crate::error::{OptionalExt, SqliteResultExt};

/// Persisted status/provenance for one asset stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageStatusRecord {
    pub asset_id: AssetId,
    pub stage: String,
    pub status: String,
    pub model_id: Option<String>,
    pub provider: Option<String>,
    pub mode: Option<String>,
    pub error: Option<String>,
    pub updated_at: i64,
}

pub struct StageStatusRepo;

impl StageStatusRepo {
    pub fn upsert(conn: &Connection, record: &StageStatusRecord) -> Result<(), UvError> {
        conn.execute(
            "
            INSERT INTO asset_stage_status
              (asset_id, stage, status, model_id, provider, mode, error, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ON CONFLICT(asset_id, stage) DO UPDATE SET
              status = excluded.status,
              model_id = excluded.model_id,
              provider = excluded.provider,
              mode = excluded.mode,
              error = excluded.error,
              updated_at = excluded.updated_at
            ",
            params![
                record.asset_id,
                record.stage,
                record.status,
                record.model_id,
                record.provider,
                record.mode,
                record.error,
                record.updated_at
            ],
        )
        .map_db()?;
        Ok(())
    }

    pub fn get(
        conn: &Connection,
        asset_id: AssetId,
        stage: &str,
    ) -> Result<Option<StageStatusRecord>, UvError> {
        conn.query_row(
            "
            SELECT asset_id, stage, status, model_id, provider, mode, error, updated_at
            FROM asset_stage_status
            WHERE asset_id = ?1 AND stage = ?2
            ",
            params![asset_id, stage],
            map_stage_row,
        )
        .optional()
        .map_db()
    }

    pub fn list_for_asset(
        conn: &Connection,
        asset_id: AssetId,
    ) -> Result<Vec<StageStatusRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "
                SELECT asset_id, stage, status, model_id, provider, mode, error, updated_at
                FROM asset_stage_status
                WHERE asset_id = ?1
                ORDER BY stage
                ",
            )
            .map_db()?;
        let rows = stmt.query_map(params![asset_id], map_stage_row).map_db()?;
        rows.collect::<Result<Vec<_>, _>>().map_db()
    }
}

fn map_stage_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<StageStatusRecord> {
    Ok(StageStatusRecord {
        asset_id: row.get(0)?,
        stage: row.get(1)?,
        status: row.get(2)?,
        model_id: row.get(3)?,
        provider: row.get(4)?,
        mode: row.get(5)?,
        error: row.get(6)?,
        updated_at: row.get(7)?,
    })
}
