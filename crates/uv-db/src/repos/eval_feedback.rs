//! Human relevance feedback for search (F6.20).
//!
//! One current row per `(query_norm, asset_id)`. AI prelabels never write here; `source` is
//! constrained to `human` in the schema. The UI keeps a session undo stack; this repository only
//! stores the current judgment.

use rusqlite::{Connection, OptionalExtension, params};
use uv_core::{AssetId, UvError};

use crate::error::SqliteResultExt;

/// Values written by [`EvalFeedbackRepo::upsert`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewEvalFeedback {
    pub query_norm: String,
    pub query_text: String,
    pub asset_id: AssetId,
    pub grade: Option<u8>,
    pub verdict: String,
    pub terms_json: Option<String>,
    pub context: Option<String>,
    pub search_mode: Option<String>,
    pub model_ids_json: Option<String>,
    pub now_ms: i64,
}

/// Current human judgment for one `(query_norm, asset_id)` pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvalFeedbackRecord {
    pub id: i64,
    pub query_norm: String,
    pub query_text: String,
    pub asset_id: AssetId,
    pub grade: Option<u8>,
    pub verdict: String,
    pub terms_json: Option<String>,
    pub context: Option<String>,
    pub search_mode: Option<String>,
    pub model_ids_json: Option<String>,
    pub source: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

pub struct EvalFeedbackRepo;

impl EvalFeedbackRepo {
    /// Inserts or replaces the current judgment, preserving `created_at_ms` on update.
    pub fn upsert(conn: &Connection, feedback: &NewEvalFeedback) -> Result<(), UvError> {
        conn.execute(
            "INSERT INTO eval_feedback
               (query_norm, query_text, asset_id, grade, verdict, terms_json, context,
                search_mode, model_ids_json, source, created_at_ms, updated_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 'human', ?10, ?10)
             ON CONFLICT(query_norm, asset_id) DO UPDATE SET
               query_text = excluded.query_text,
               grade = excluded.grade,
               verdict = excluded.verdict,
               terms_json = excluded.terms_json,
               context = excluded.context,
               search_mode = excluded.search_mode,
               model_ids_json = excluded.model_ids_json,
               source = 'human',
               updated_at_ms = excluded.updated_at_ms",
            params![
                feedback.query_norm,
                feedback.query_text,
                feedback.asset_id,
                feedback.grade.map(i64::from),
                feedback.verdict,
                feedback.terms_json,
                feedback.context,
                feedback.search_mode,
                feedback.model_ids_json,
                feedback.now_ms,
            ],
        )
        .map_db()?;
        Ok(())
    }

    pub fn get(
        conn: &Connection,
        query_norm: &str,
        asset_id: AssetId,
    ) -> Result<Option<EvalFeedbackRecord>, UvError> {
        conn.query_row(
            "SELECT id, query_norm, query_text, asset_id, grade, verdict, terms_json, context,
                    search_mode, model_ids_json, source, created_at_ms, updated_at_ms
             FROM eval_feedback
             WHERE query_norm = ?1 AND asset_id = ?2",
            params![query_norm, asset_id],
            row_to_record,
        )
        .optional()
        .map_db()
    }

    pub fn list_for_query(
        conn: &Connection,
        query_norm: &str,
    ) -> Result<Vec<EvalFeedbackRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "SELECT id, query_norm, query_text, asset_id, grade, verdict, terms_json, context,
                        search_mode, model_ids_json, source, created_at_ms, updated_at_ms
                 FROM eval_feedback
                 WHERE query_norm = ?1
                 ORDER BY updated_at_ms DESC, id DESC",
            )
            .map_db()?;
        let rows = stmt
            .query_map(params![query_norm], row_to_record)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Every current judgment, used by `uv-cli eval feedback stats/export` (F6.20 phase 4).
    pub fn list_all(conn: &Connection) -> Result<Vec<EvalFeedbackRecord>, UvError> {
        let mut stmt = conn
            .prepare(
                "SELECT id, query_norm, query_text, asset_id, grade, verdict, terms_json, context,
                        search_mode, model_ids_json, source, created_at_ms, updated_at_ms
                 FROM eval_feedback
                 ORDER BY query_norm, asset_id",
            )
            .map_db()?;
        let rows = stmt
            .query_map([], row_to_record)
            .map_db()?
            .collect::<Result<Vec<_>, _>>()
            .map_db()?;
        Ok(rows)
    }

    /// Deletes one judgment. Returns `true` when a row existed.
    pub fn delete(conn: &Connection, query_norm: &str, asset_id: AssetId) -> Result<bool, UvError> {
        let removed = conn
            .execute(
                "DELETE FROM eval_feedback WHERE query_norm = ?1 AND asset_id = ?2",
                params![query_norm, asset_id],
            )
            .map_db()?;
        Ok(removed > 0)
    }
}

fn row_to_record(row: &rusqlite::Row<'_>) -> Result<EvalFeedbackRecord, rusqlite::Error> {
    let grade: Option<i64> = row.get(4)?;
    Ok(EvalFeedbackRecord {
        id: row.get(0)?,
        query_norm: row.get(1)?,
        query_text: row.get(2)?,
        asset_id: row.get(3)?,
        grade: grade.and_then(|value| u8::try_from(value).ok()),
        verdict: row.get(5)?,
        terms_json: row.get(6)?,
        context: row.get(7)?,
        search_mode: row.get(8)?,
        model_ids_json: row.get(9)?,
        source: row.get(10)?,
        created_at_ms: row.get(11)?,
        updated_at_ms: row.get(12)?,
    })
}
