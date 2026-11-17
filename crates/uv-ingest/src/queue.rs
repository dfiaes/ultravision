use std::time::Duration;

use rusqlite::{Connection, OptionalExtension};
use uv_core::{AssetId, JobId, UvError};
use uv_db::{JobRecord, JobRepo, JobState, NewJob};

/// Canonical job priority bands (Section 5.1 of `docs/ultravision-m0-spec.md`).
pub struct JobPriority;

impl JobPriority {
    pub const INTERACTIVE: i32 = 0;
    pub const RECENT: i32 = 100;
    pub const BACKGROUND: i32 = 200;
    pub const IDLE: i32 = 300;
    pub const MAINTENANCE: i32 = 999;
}

/// Default job lease window (120 seconds, renewed every 30 seconds).
pub const DEFAULT_LEASE_MS: i64 = 120_000;
pub const DEFAULT_LEASE_RENEW_MS: i64 = 30_000;
pub const DEFAULT_MAX_ATTEMPTS: i32 = 4;

/// Canonical retry backoff schedule (`5s`, `30s`, `2m`, `10m`) in milliseconds.
pub const BACKOFF_SCHEDULE_MS: [u64; 4] = [5_000, 30_000, 120_000, 600_000];

/// Canonical job kinds persisted in the `jobs` table.
pub mod job_kinds {
    pub const INGEST_ASSET: &str = "ingest_asset";
    pub const PROBE: &str = "probe";
    pub const THUMB: &str = "thumb";
    pub const SCENE_DETECT: &str = "scene_detect";
    pub const KEYFRAMES: &str = "keyframes";
    pub const VAD: &str = "vad";
    pub const FACES: &str = "faces";
    pub const OCR: &str = "ocr";
    pub const ASR: &str = "asr";
    pub const EMBED_VISUAL: &str = "embed_visual";
    pub const EMBED_AUDIO: &str = "embed_audio";
    pub const EMBED_TEXT: &str = "embed_text";
    /// Real Florence-2 caption for the photo / representative video frame (F3.5).
    pub const CAPTION: &str = "caption";
    /// Hybrid open-vocabulary tagging (F3.3).
    pub const TAG: &str = "tag";
    pub const CLUSTER_FACES: &str = "cluster_faces";
    pub const FIND_DUPLICATES: &str = "find_duplicates";
    pub const SELECT_BEST_SHOTS: &str = "select_best_shots";
}

/// Execution class of one ingest job (F4.1).
///
/// The drain always leases in this order, so the work that makes an asset visible in the grid
/// never queues behind the expensive AI stages:
///
/// - [`StageClass::Fast`]: `probe`, `thumb`, `embed_visual` — everything the grid needs to draw a
///   thumbnail and to place the asset in visual search;
/// - [`StageClass::Heavy`]: `scene_detect`, `keyframes`, `vad`, `asr`, `ocr`, `faces`,
///   `embed_audio`, `embed_text`, `caption`, `tag` — AI evidence that can finish in the
///   background;
/// - [`StageClass::Maintenance`]: `cluster_faces`, `find_duplicates`, `select_best_shots` —
///   library-wide organization jobs with no `asset_id`. They run alone (never next to asset jobs),
///   because they read and rewrite the rows the per-asset stages produce.
///
/// Unknown kinds (and the bookkeeping `ingest_asset`) classify as [`StageClass::Heavy`] so a job
/// inserted by another writer is still leased instead of starving forever.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StageClass {
    Fast,
    Heavy,
    Maintenance,
}

impl StageClass {
    /// Lease order: Fast before Heavy before Maintenance.
    pub const ORDERED: [Self; 3] = [Self::Fast, Self::Heavy, Self::Maintenance];

    /// Stable label used by progress text and metrics.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Heavy => "heavy",
            Self::Maintenance => "maintenance",
        }
    }

    /// `jobs.kind` values that belong to this class.
    pub const fn kinds(self) -> &'static [&'static str] {
        match self {
            Self::Fast => &[job_kinds::PROBE, job_kinds::THUMB, job_kinds::EMBED_VISUAL],
            Self::Heavy => &[
                job_kinds::SCENE_DETECT,
                job_kinds::KEYFRAMES,
                job_kinds::VAD,
                job_kinds::ASR,
                job_kinds::OCR,
                job_kinds::FACES,
                job_kinds::EMBED_AUDIO,
                job_kinds::EMBED_TEXT,
                job_kinds::CAPTION,
                job_kinds::TAG,
            ],
            Self::Maintenance => &[
                job_kinds::CLUSTER_FACES,
                job_kinds::FIND_DUPLICATES,
                job_kinds::SELECT_BEST_SHOTS,
            ],
        }
    }

    /// Classifies a `jobs.kind`.
    pub fn of(kind: &str) -> Self {
        if Self::Fast.kinds().contains(&kind) {
            Self::Fast
        } else if Self::Maintenance.kinds().contains(&kind) {
            Self::Maintenance
        } else {
            Self::Heavy
        }
    }
}

/// Outcome of failing a leased job under exponential backoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetryDisposition {
    Retrying { attempts: i32, next_delay: Duration },
    Exhausted { attempts: i32 },
}

/// Computes the idempotent job `input_key = hex(blake3(kind || asset_id || content_hash || model_id || params))`.
pub fn compute_input_key(
    kind: &str,
    asset_id: Option<AssetId>,
    content_hash: Option<&[u8]>,
    model_id: &str,
    params: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(kind.as_bytes());
    hasher.update(b"|");
    if let Some(id) = asset_id {
        hasher.update(&id.to_le_bytes());
    }
    hasher.update(b"|");
    if let Some(hash) = content_hash {
        hasher.update(hash);
    }
    hasher.update(b"|");
    hasher.update(model_id.as_bytes());
    hasher.update(b"|");
    hasher.update(params.as_bytes());
    hex::encode(hasher.finalize().as_bytes())
}

/// Computes exponential backoff delay (`5s`, `30s`, `2m`, `10m`) plus bounded jitter.
pub fn backoff_delay_ms(attempt: i32, jitter_ms: u64) -> u64 {
    let base_ms = match attempt {
        i32::MIN..=1 => 5_000,
        2 => 30_000,
        3 => 120_000,
        _ => 600_000,
    };
    base_ms + jitter_ms.min(5_000)
}

/// Persistent job queue & state-machine wrapper over `uv_db::JobRepo`.
pub struct JobQueue;

impl JobQueue {
    /// Idempotently enqueues a job keyed by `(kind, input_key)`.
    pub fn enqueue(conn: &Connection, job: &NewJob) -> Result<Option<JobId>, UvError> {
        JobRepo::enqueue(conn, job)
    }

    /// Leases the highest-priority queued job for `worker`.
    pub fn lease_next(
        conn: &Connection,
        worker: &str,
        kinds: Option<&[&str]>,
        now_ms: i64,
        lease_ms: i64,
    ) -> Result<Option<JobRecord>, UvError> {
        JobRepo::lease_next(conn, worker, kinds, now_ms, lease_ms)
    }

    /// Leases the highest-priority queued job of one [`StageClass`] (F4.1).
    ///
    /// `excluded_assets` keeps a bounded in-flight window honest: a job of an asset that already
    /// has a leased job is never handed out, so two stages of the same asset never run at the same
    /// time (thumbnail before keyframes before OCR/caption, etc.). Library-wide maintenance jobs
    /// (`asset_id IS NULL`) are always eligible and the caller serializes them.
    ///
    /// `embed_visual` carries one extra dependency: for a video it embeds the stored keyframes, so
    /// it is not eligible while that asset still has a `scene_detect`/`keyframes` job queued or
    /// running. Otherwise the fast class would produce the grey fallback vector of a video whose
    /// keyframes were never extracted.
    pub fn lease_next_in_class(
        conn: &Connection,
        worker: &str,
        class: StageClass,
        excluded_assets: &[AssetId],
        now_ms: i64,
        lease_ms: i64,
    ) -> Result<Option<JobRecord>, UvError> {
        use job_kinds::*;
        let mut args: Vec<rusqlite::types::Value> = Vec::new();
        let kind_placeholders = class
            .kinds()
            .iter()
            .map(|kind| {
                args.push(rusqlite::types::Value::Text((*kind).to_owned()));
                format!("?{}", args.len())
            })
            .collect::<Vec<_>>()
            .join(", ");
        let asset_filter = if excluded_assets.is_empty() {
            String::new()
        } else {
            let placeholders = excluded_assets
                .iter()
                .map(|asset_id| {
                    args.push(rusqlite::types::Value::Integer(*asset_id));
                    format!("?{}", args.len())
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("AND (asset_id IS NULL OR asset_id NOT IN ({placeholders}))")
        };

        let sql = format!(
            "SELECT id FROM jobs
             WHERE state = 'queued' AND kind IN ({kind_placeholders}) {asset_filter}
               AND NOT (
                 kind = '{EMBED_VISUAL}'
                 AND asset_id IN (
                   SELECT asset_id FROM jobs
                   WHERE asset_id IS NOT NULL
                     AND kind IN ('{SCENE_DETECT}', '{KEYFRAMES}')
                     AND state IN ('queued', 'running')
                 )
               )
             ORDER BY
               CASE kind
                 WHEN '{SCENE_DETECT}' THEN 0
                 WHEN '{KEYFRAMES}' THEN 1
                 WHEN '{VAD}' THEN 2
                 WHEN '{FACES}' THEN 3
                 WHEN '{TAG}' THEN 4
                 WHEN '{OCR}' THEN 5
                 WHEN '{CAPTION}' THEN 6
                 WHEN '{ASR}' THEN 7
                 WHEN '{EMBED_AUDIO}' THEN 8
                 WHEN '{EMBED_TEXT}' THEN 9
                 ELSE 10
               END,
               priority ASC,
               id ASC
             LIMIT 1",
            EMBED_VISUAL = job_kinds::EMBED_VISUAL,
            SCENE_DETECT = job_kinds::SCENE_DETECT,
            KEYFRAMES = job_kinds::KEYFRAMES,
        );
        let maybe_id: Option<JobId> = conn
            .query_row(&sql, rusqlite::params_from_iter(args), |row| row.get(0))
            .optional()
            .map_err(|e| UvError::Database(e.to_string()))?;
        let Some(job_id) = maybe_id else {
            return Ok(None);
        };

        let updated = conn
            .execute(
                "UPDATE jobs
                 SET state = 'running',
                     worker = ?2,
                     lease_until = ?3,
                     started_at = COALESCE(started_at, ?4)
                 WHERE id = ?1 AND state = 'queued'",
                rusqlite::params![job_id, worker, now_ms + lease_ms, now_ms],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
        if updated == 0 {
            return Ok(None);
        }
        JobRepo::get(conn, job_id)
    }

    /// Releases a `running` lease back to `queued` without counting a failure (F4.7).
    ///
    /// Used when a run is cancelled mid-job (pause, shutdown, library switch): the job keeps its
    /// attempts and `input_key`, so the next resume leases it again and finishes the work instead
    /// of cancelling it or duplicating it.
    pub fn release_lease(conn: &Connection, job_id: JobId) -> Result<(), UvError> {
        conn.execute(
            "UPDATE jobs
             SET state = 'queued', worker = NULL, lease_until = NULL
             WHERE id = ?1 AND state = 'running'",
            rusqlite::params![job_id],
        )
        .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(())
    }

    /// Extends the lease of an active `running` job owned by `worker`.
    pub fn renew_lease(
        conn: &Connection,
        job_id: JobId,
        worker: &str,
        now_ms: i64,
        lease_ms: i64,
    ) -> Result<bool, UvError> {
        JobRepo::renew_lease(conn, job_id, worker, now_ms + lease_ms)
    }

    /// Transitions a leased job to `done`.
    pub fn mark_done(
        conn: &Connection,
        job_id: JobId,
        result_json: Option<&str>,
        now_ms: i64,
    ) -> Result<(), UvError> {
        JobRepo::mark_done(conn, job_id, result_json, now_ms)
    }

    /// Transitions a job to `retrying` (back to `queued` with incremented `attempts`) or `failed`.
    pub fn mark_failed(
        conn: &Connection,
        job_id: JobId,
        error: &str,
        now_ms: i64,
        jitter_ms: u64,
    ) -> Result<RetryDisposition, UvError> {
        let next_state = JobRepo::mark_failed(conn, job_id, error, now_ms)?;
        let attempts = JobRepo::get(conn, job_id)?.map(|j| j.attempts).unwrap_or(1);

        if next_state == JobState::Queued {
            let delay = Duration::from_millis(backoff_delay_ms(attempts, jitter_ms));
            Ok(RetryDisposition::Retrying {
                attempts,
                next_delay: delay,
            })
        } else {
            Ok(RetryDisposition::Exhausted { attempts })
        }
    }

    /// Marks a job as `skipped` (e.g. `not_implemented_m0` or unsupported codec).
    pub fn mark_skipped(
        conn: &Connection,
        job_id: JobId,
        reason: &str,
        now_ms: i64,
    ) -> Result<(), UvError> {
        JobRepo::mark_skipped(conn, job_id, reason, now_ms)
    }

    /// Cancels any `queued` or `running` jobs belonging to `asset_id`.
    pub fn cancel_for_asset(
        conn: &Connection,
        asset_id: AssetId,
        now_ms: i64,
    ) -> Result<usize, UvError> {
        JobRepo::cancel_for_asset(conn, asset_id, now_ms)
    }

    /// Startup crash recovery: re-queues `running` jobs whose `lease_until < now_ms`.
    pub fn recover_expired_leases(conn: &Connection, now_ms: i64) -> Result<usize, UvError> {
        JobRepo::recover_expired_leases(conn, now_ms)
    }

    /// Re-queues every `running` job at process startup.
    ///
    /// The desktop app is single-instance, so a `running` row found while opening a library has
    /// no live worker: it was orphaned by a close/crash. Waiting for the 120 s lease to expire
    /// leaves the job stuck (and makes the UI look like the work restarted).
    pub fn recover_orphaned_running(conn: &Connection) -> Result<usize, UvError> {
        conn.execute(
            "UPDATE jobs
             SET state = 'queued', worker = NULL, lease_until = NULL, started_at = NULL
             WHERE state = 'running'",
            [],
        )
        .map_err(|e| UvError::Database(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_known_job_kind_has_a_stage_class() {
        for kind in StageClass::Fast.kinds() {
            assert_eq!(StageClass::of(kind), StageClass::Fast, "{kind}");
        }
        for kind in StageClass::Heavy.kinds() {
            assert_eq!(StageClass::of(kind), StageClass::Heavy, "{kind}");
        }
        for kind in StageClass::Maintenance.kinds() {
            assert_eq!(StageClass::of(kind), StageClass::Maintenance, "{kind}");
        }
        // Unknown kinds and the bookkeeping job are leased as Heavy, never starved.
        assert_eq!(StageClass::of(job_kinds::INGEST_ASSET), StageClass::Heavy);
        assert_eq!(StageClass::of("future_kind"), StageClass::Heavy);
    }

    #[test]
    fn stage_classes_are_ordered_fast_heavy_maintenance() {
        assert!(StageClass::Fast < StageClass::Heavy);
        assert!(StageClass::Heavy < StageClass::Maintenance);
        assert_eq!(
            StageClass::ORDERED,
            [StageClass::Fast, StageClass::Heavy, StageClass::Maintenance]
        );
        // The grid-critical stages are exactly the fast pass.
        assert_eq!(
            StageClass::Fast.kinds(),
            &[job_kinds::PROBE, job_kinds::THUMB, job_kinds::EMBED_VISUAL]
        );
    }

    #[test]
    fn heavy_lease_follows_stage_order_even_when_priorities_differ() {
        let conn = uv_db::open_in_memory().expect("in-memory db");
        let now = 1_000_i64;
        // Priorities deliberately disagree with the stage order: ASR is more urgent than caption
        // and tag, but the pipeline must finish faces/caption/tag first so people and text search
        // have evidence.
        for (kind, priority) in [
            (job_kinds::ASR, 205),
            (job_kinds::TAG, 212),
            (job_kinds::CAPTION, 211),
            (job_kinds::FACES, 207),
        ] {
            let job = NewJob {
                kind: kind.to_owned(),
                asset_id: None,
                volume_id: None,
                priority,
                max_attempts: DEFAULT_MAX_ATTEMPTS,
                input_key: format!("test-{kind}"),
                payload_json: None,
                created_at: now,
            };
            JobQueue::enqueue(&conn, &job).expect("enqueue");
        }

        let mut leased = Vec::new();
        for _ in 0..4 {
            let job = JobQueue::lease_next_in_class(
                &conn,
                "worker",
                StageClass::Heavy,
                &[],
                now,
                DEFAULT_LEASE_MS,
            )
            .expect("lease")
            .expect("job");
            leased.push(job.kind);
        }
        assert_eq!(
            leased,
            vec![
                job_kinds::FACES.to_owned(),
                job_kinds::TAG.to_owned(),
                job_kinds::CAPTION.to_owned(),
                job_kinds::ASR.to_owned()
            ]
        );
    }

    #[test]
    fn orphaned_running_jobs_are_requeued_without_losing_attempts() {
        let conn = uv_db::open_in_memory().expect("in-memory db");
        let now = 1_000_i64;
        JobQueue::enqueue(
            &conn,
            &NewJob {
                kind: job_kinds::TAG.to_owned(),
                asset_id: None,
                volume_id: None,
                priority: JobPriority::BACKGROUND,
                max_attempts: DEFAULT_MAX_ATTEMPTS,
                input_key: "orphan".to_owned(),
                payload_json: None,
                created_at: now,
            },
        )
        .expect("enqueue");
        let leased = JobQueue::lease_next(&conn, "worker", None, now, DEFAULT_LEASE_MS)
            .expect("lease")
            .expect("job");
        assert_eq!(leased.state, JobState::Running);

        let recovered = JobQueue::recover_orphaned_running(&conn).expect("recover");
        assert_eq!(recovered, 1);
        let after = JobRepo::get(&conn, leased.id).expect("get").expect("row");
        assert_eq!(after.state, JobState::Queued);
        assert_eq!(after.attempts, 0);
        assert!(after.worker.is_none());
        assert!(after.lease_until.is_none());
    }
}
