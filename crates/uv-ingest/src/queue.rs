use std::time::Duration;

use rusqlite::Connection;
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
}
