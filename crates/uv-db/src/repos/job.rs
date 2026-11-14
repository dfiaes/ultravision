use crate::error::{OptionalExt, SqliteResultExt, with_savepoint};
use rusqlite::{Connection, params, types::Value};
use uv_core::{AssetId, JobId, UvError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Done,
    Failed,
    Skipped,
    Cancelled,
}

impl JobState {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "running" => Self::Running,
            "done" => Self::Done,
            "failed" => Self::Failed,
            "skipped" => Self::Skipped,
            "cancelled" => Self::Cancelled,
            _ => Self::Queued,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewJob {
    pub kind: String,
    pub asset_id: Option<AssetId>,
    pub volume_id: Option<String>,
    pub priority: i32,
    pub max_attempts: i32,
    pub input_key: String,
    pub payload_json: Option<String>,
    pub created_at: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobRecord {
    pub id: JobId,
    pub kind: String,
    pub asset_id: Option<AssetId>,
    pub volume_id: Option<String>,
    pub priority: i32,
    pub state: JobState,
    pub attempts: i32,
    pub max_attempts: i32,
    pub input_key: String,
    pub payload_json: Option<String>,
    pub result_json: Option<String>,
    pub error: Option<String>,
    pub worker: Option<String>,
    pub lease_until: Option<i64>,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
}

pub struct JobRepo;

impl JobRepo {
    /// Idempotently enqueues a job; returns `Some(id)` if newly inserted, `None` if `(kind, input_key)` already existed.
    pub fn enqueue(conn: &Connection, job: &NewJob) -> Result<Option<JobId>, UvError> {
        let changed = conn
            .execute(
                "
                INSERT INTO jobs (
                  kind, asset_id, volume_id, priority, state, attempts, max_attempts, input_key, payload_json, created_at
                ) VALUES (?1, ?2, ?3, ?4, 'queued', 0, ?5, ?6, ?7, ?8)
                ON CONFLICT(kind, input_key) DO NOTHING
                ",
                params![
                    job.kind,
                    job.asset_id,
                    job.volume_id,
                    job.priority,
                    job.max_attempts,
                    job.input_key,
                    job.payload_json,
                    job.created_at,
                ],
            )
            .map_db()?;

        if changed == 0 {
            return Ok(None);
        }
        Ok(Some(conn.last_insert_rowid()))
    }

    /// Leases the highest-priority queued job (optionally filtered by `kinds`).
    pub fn lease_next(
        conn: &Connection,
        worker: &str,
        kinds: Option<&[&str]>,
        now_ms: i64,
        lease_ms: i64,
    ) -> Result<Option<JobRecord>, UvError> {
        with_savepoint(conn, "job_lease", || {
            let mut args: Vec<Value> = Vec::new();
            let kind_filter = match kinds {
                Some(k_list) if !k_list.is_empty() => {
                    let placeholders: Vec<String> = k_list
                        .iter()
                        .map(|k| {
                            args.push(Value::Text((*k).to_owned()));
                            format!("?{}", args.len())
                        })
                        .collect();
                    format!("AND kind IN ({})", placeholders.join(", "))
                }
                _ => String::new(),
            };

            let sql = format!(
                "
                SELECT id FROM jobs
                WHERE state = 'queued' {kind_filter}
                ORDER BY priority ASC, id ASC
                LIMIT 1
                "
            );

            let maybe_id: Option<JobId> = conn
                .query_row(&sql, rusqlite::params_from_iter(args), |r| r.get(0))
                .optional()
                .map_db()?;

            let Some(job_id) = maybe_id else {
                return Ok(None);
            };

            let lease_until = now_ms + lease_ms;
            let updated = conn
                .execute(
                    "
                    UPDATE jobs
                    SET state = 'running',
                        worker = ?2,
                        lease_until = ?3,
                        started_at = COALESCE(started_at, ?4)
                    WHERE id = ?1 AND state = 'queued'
                    ",
                    params![job_id, worker, lease_until, now_ms],
                )
                .map_db()?;

            if updated == 0 {
                return Ok(None);
            }

            Self::get(conn, job_id)
        })
    }

    pub fn get(conn: &Connection, id: JobId) -> Result<Option<JobRecord>, UvError> {
        conn.query_row(
            "
            SELECT
              id, kind, asset_id, volume_id, priority, state, attempts, max_attempts,
              input_key, payload_json, result_json, error, worker, lease_until,
              created_at, started_at, finished_at
            FROM jobs WHERE id = ?1
            ",
            params![id],
            row_to_job,
        )
        .optional()
        .map_db()
    }

    pub fn renew_lease(
        conn: &Connection,
        job_id: JobId,
        worker: &str,
        new_lease_until: i64,
    ) -> Result<bool, UvError> {
        let updated = conn
            .execute(
                "
                UPDATE jobs SET lease_until = ?3
                WHERE id = ?1 AND state = 'running' AND worker = ?2
                ",
                params![job_id, worker, new_lease_until],
            )
            .map_db()?;
        Ok(updated > 0)
    }

    pub fn mark_done(
        conn: &Connection,
        job_id: JobId,
        result_json: Option<&str>,
        now_ms: i64,
    ) -> Result<(), UvError> {
        conn.execute(
            "
            UPDATE jobs
            SET state = 'done', result_json = ?2, error = NULL, lease_until = NULL, finished_at = ?3
            WHERE id = ?1
            ",
            params![job_id, result_json, now_ms],
        )
        .map_db()?;
        Ok(())
    }

    /// Increments `attempts` and either re-queues (`attempts < max_attempts`) or marks `failed`.
    pub fn mark_failed(
        conn: &Connection,
        job_id: JobId,
        error: &str,
        now_ms: i64,
    ) -> Result<JobState, UvError> {
        with_savepoint(conn, "job_fail", || {
            let (attempts, max_attempts): (i32, i32) = conn
                .query_row(
                    "SELECT attempts, max_attempts FROM jobs WHERE id = ?1",
                    params![job_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .map_db()?;

            let next_attempts = attempts + 1;
            let next_state = if next_attempts < max_attempts {
                JobState::Queued
            } else {
                JobState::Failed
            };
            let finished = if next_state == JobState::Failed {
                Some(now_ms)
            } else {
                None
            };

            conn.execute(
                "
                UPDATE jobs
                SET state = ?2, attempts = ?3, error = ?4, worker = NULL, lease_until = NULL, finished_at = ?5
                WHERE id = ?1
                ",
                params![job_id, next_state.as_str(), next_attempts, error, finished],
            )
            .map_db()?;

            Ok(next_state)
        })
    }

    pub fn mark_skipped(
        conn: &Connection,
        job_id: JobId,
        reason: &str,
        now_ms: i64,
    ) -> Result<(), UvError> {
        conn.execute(
            "
            UPDATE jobs
            SET state = 'skipped', error = ?2, lease_until = NULL, finished_at = ?3
            WHERE id = ?1
            ",
            params![job_id, reason, now_ms],
        )
        .map_db()?;
        Ok(())
    }

    pub fn cancel_for_asset(
        conn: &Connection,
        asset_id: AssetId,
        now_ms: i64,
    ) -> Result<usize, UvError> {
        conn.execute(
            "
            UPDATE jobs
            SET state = 'cancelled', lease_until = NULL, finished_at = ?2
            WHERE asset_id = ?1 AND state IN ('queued', 'running')
            ",
            params![asset_id, now_ms],
        )
        .map_db()
    }

    /// Startup crash recovery (Section 5.1): returns expired `running` jobs back to `queued`.
    pub fn recover_expired_leases(conn: &Connection, now_ms: i64) -> Result<usize, UvError> {
        conn.execute(
            "
            UPDATE jobs
            SET state = CASE WHEN attempts + 1 < max_attempts THEN 'queued' ELSE 'failed' END,
                attempts = attempts + 1,
                worker = NULL,
                lease_until = NULL
            WHERE state = 'running' AND lease_until IS NOT NULL AND lease_until < ?1
            ",
            params![now_ms],
        )
        .map_db()
    }
}

fn row_to_job(row: &rusqlite::Row<'_>) -> Result<JobRecord, rusqlite::Error> {
    let state_s: String = row.get(5)?;
    Ok(JobRecord {
        id: row.get(0)?,
        kind: row.get(1)?,
        asset_id: row.get(2)?,
        volume_id: row.get(3)?,
        priority: row.get(4)?,
        state: JobState::parse(&state_s),
        attempts: row.get(6)?,
        max_attempts: row.get(7)?,
        input_key: row.get(8)?,
        payload_json: row.get(9)?,
        result_json: row.get(10)?,
        error: row.get(11)?,
        worker: row.get(12)?,
        lease_until: row.get(13)?,
        created_at: row.get(14)?,
        started_at: row.get(15)?,
        finished_at: row.get(16)?,
    })
}
