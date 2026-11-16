//! F4.7: pause, resume and crash recovery never lose or duplicate work.
//!
//! The interruption is driven by [`ProgressSink::pipeline_event`], which the orchestrator emits
//! from the worker that owns the job: cancelling there is deterministic (no sleeps, no polling for
//! a stage to be "running") and exercises the same path a pause/shutdown takes.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_core::{AssetId, CancelToken, PipelineEvent, ProgressSink, UvError, VectorIndex};
use uv_db::{DbWriterActor, WriterConfig, now_unix_ms};
use uv_index::SqliteVecIndex;
use uv_ingest::{IngestConfig, IngestOrchestrator, IngestProfile, job_kinds};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("uv_resume_{name}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_png(path: &Path, seed: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    let mut img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(32, 32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = ((seed.wrapping_mul(37) + x * 7) & 0xff) as u8;
        let g = ((seed.wrapping_mul(73) + y * 11) & 0xff) as u8;
        let b = (((seed ^ (x * y)) + 29) & 0xff) as u8;
        *px = Rgba([r, g, b, 255]);
    }
    img.save(path).expect("save png");
}

fn write_pcm_wav_16k(path: &Path, sample_count: usize, freq_hz: f32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("mkdir parent");
    }
    let mut pcm: Vec<i16> = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        let t = (i as f32) / 16_000.0;
        let envelope = if (i / 4_000) % 2 == 0 { 0.7 } else { 0.05 };
        let sample = (2.0 * std::f32::consts::PI * freq_hz * t).sin() * envelope;
        pcm.push((sample * 30_000.0) as i16);
    }
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_size.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&16_000u32.to_le_bytes());
    bytes.extend_from_slice(&32_000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in pcm {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, &bytes).expect("write wav");
}

fn setup_orchestrator(
    temp: &TempDir,
    profile: IngestProfile,
    window: usize,
) -> (IngestOrchestrator, uv_db::DbHandle, Arc<SqliteVecIndex>) {
    let db_path = temp.path.join("library.db");
    let db = DbWriterActor::spawn(&db_path, WriterConfig::default()).expect("spawn db writer");
    let vec_index = Arc::new(SqliteVecIndex::open(&db_path).expect("open vec index"));
    let mut config = IngestConfig::with_profile(temp.path.join("cache"), profile);
    config.max_inflight_jobs = window;
    // Deterministic offline backend: hermetic and fast, never real weights.
    let manager = Arc::new(uv_ml::OrtModelManager::new(uv_ml::ModelManagerConfig {
        models_dir: Some(temp.path.join("missing-models")),
        manifest: None,
        load_policy: uv_ml::ModelLoadPolicy::DeterministicFallback,
        ..Default::default()
    }));
    let orch =
        IngestOrchestrator::with_model_manager(db.clone(), Arc::clone(&vec_index), config, manager);
    (orch, db, vec_index)
}

/// Cancels the run when the first job of `kind` starts running.
struct CancelOnStage {
    kind: &'static str,
    token: CancelToken,
    fired: AtomicBool,
}

impl CancelOnStage {
    fn new(kind: &'static str, token: CancelToken) -> Self {
        Self {
            kind,
            token,
            fired: AtomicBool::new(false),
        }
    }
}

impl ProgressSink for CancelOnStage {
    fn report(&self, _done: u64, _total: u64, _message: Option<&str>) {}

    fn pipeline_event(&self, event: PipelineEvent<'_>) {
        if let PipelineEvent::JobStarted { kind, .. } = event
            && kind == self.kind
            && !self.fired.swap(true, Ordering::SeqCst)
        {
            self.token.cancel();
        }
    }
}

fn count(conn: &rusqlite::Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |row| row.get(0)).expect("count")
}

fn count_param(conn: &rusqlite::Connection, sql: &str, asset: AssetId) -> i64 {
    conn.query_row(sql, rusqlite::params![asset], |row| row.get(0))
        .expect("count for asset")
}

fn asset_id(conn: &rusqlite::Connection) -> AssetId {
    conn.query_row("SELECT id FROM assets LIMIT 1", [], |row| row.get(0))
        .expect("asset id")
}

#[test]
fn cancelling_a_running_ocr_job_keeps_it_queued_and_resume_finishes_it() {
    let temp = TempDir::new("ocr");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    for seed in 0..2u32 {
        write_png(&root.join(format!("foto_{seed}.png")), seed);
    }

    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::Full, 1);
    let cancel = CancelToken::new();
    let sink = CancelOnStage::new(job_kinds::OCR, cancel.clone());
    let err = orch
        .ingest_root(&root, &cancel, Some(&sink))
        .expect_err("the OCR stage must observe the cancellation");
    assert!(matches!(err, UvError::Cancelled), "got {err:?}");

    let total_jobs = {
        let conn = db.read_conn().expect("read conn");
        assert_eq!(
            count(&conn, "SELECT COUNT(*) FROM jobs WHERE state = 'running'"),
            0,
            "a cancelled drain must not leave a running job"
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE lease_until IS NOT NULL"
            ),
            0,
            "a cancelled drain must release every lease"
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE kind = 'ocr' AND state = 'queued'"
            ),
            2,
            "the interrupted OCR jobs must go back to the queue"
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COALESCE(SUM(attempts), 0) FROM jobs WHERE kind = 'ocr'"
            ),
            0,
            "cancellation is not a failed attempt"
        );
        assert!(
            count(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE stage = 'ocr' AND status = 'pending'"
            ) >= 1,
            "the interrupted stage keeps no success evidence"
        );
        count(&conn, "SELECT COUNT(*) FROM jobs")
    };

    // The fast pass already finished for both assets before the heavy OCR job was interrupted.
    assert_eq!(vec_index.stats().expect("vec stats").visual_count, 2);

    let volume_id = orch.ensure_volume_for_root(&root).expect("volume");
    let resume_token = CancelToken::new();
    let resumed = orch
        .resume_pending_jobs(&root, &volume_id, &resume_token, None)
        .expect("resume");
    assert!(
        resumed.jobs_executed + resumed.jobs_skipped > 0,
        "the resume must finish the pending work"
    );

    {
        let conn = db.read_conn().expect("read conn");
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')"
            ),
            0
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM jobs"), total_jobs);
        assert_eq!(
            count(&conn, "SELECT COUNT(DISTINCT input_key) FROM jobs"),
            total_jobs,
            "input_key must stay unique (idempotent enqueue)"
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM assets"), 2);
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(DISTINCT asset_id) FROM derivatives WHERE kind = 'thumb256'"
            ),
            2
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE stage = 'ocr'"
            ),
            2,
            "one OCR stage row per asset"
        );
    }
    assert_eq!(
        vec_index.stats().expect("vec stats").visual_count,
        2,
        "the resume must not duplicate visual vectors"
    );

    // Reopening the same root is a no-op: the work was completed, not repeated.
    let again = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("reopen");
    assert_eq!(again.added, 0);
    assert_eq!(again.jobs_enqueued, 0);
    assert_eq!(again.skipped_unchanged, 2);

    db.shutdown().expect("shutdown db");
}

#[test]
fn cancelling_a_running_asr_job_keeps_it_queued_and_resume_finishes_it() {
    let temp = TempDir::new("asr");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_pcm_wav_16k(&root.join("voz.wav"), 16_000, 440.0);

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default, 1);
    let cancel = CancelToken::new();
    let sink = CancelOnStage::new(job_kinds::ASR, cancel.clone());
    let err = orch
        .ingest_root(&root, &cancel, Some(&sink))
        .expect_err("the ASR stage must observe the cancellation");
    assert!(matches!(err, UvError::Cancelled), "got {err:?}");

    let total_jobs = {
        let conn = db.read_conn().expect("read conn");
        assert_eq!(
            count(&conn, "SELECT COUNT(*) FROM jobs WHERE state = 'running'"),
            0
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE kind = 'asr' AND state = 'queued'"
            ),
            1
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COALESCE(SUM(attempts), 0) FROM jobs WHERE kind = 'asr'"
            ),
            0
        );
        count(&conn, "SELECT COUNT(*) FROM jobs")
    };

    let volume_id = orch.ensure_volume_for_root(&root).expect("volume");
    let resume_token = CancelToken::new();
    let resumed = orch
        .resume_pending_jobs(&root, &volume_id, &resume_token, None)
        .expect("resume");
    assert!(resumed.jobs_executed + resumed.jobs_skipped > 0);

    let segments_after_resume = {
        let conn = db.read_conn().expect("read conn");
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')"
            ),
            0
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM jobs"), total_jobs);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM assets"), 1);
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE stage = 'asr'"
            ),
            1
        );
        count(&conn, "SELECT COUNT(*) FROM transcript_segments")
    };

    // A second resume has nothing to do and must not add transcript rows.
    let again = orch
        .resume_pending_jobs(&root, &volume_id, &resume_token, None)
        .expect("second resume");
    assert_eq!(again.jobs_executed, 0);
    let conn = db.read_conn().expect("read conn");
    assert_eq!(
        count(&conn, "SELECT COUNT(*) FROM transcript_segments"),
        segments_after_resume,
        "resuming a drained queue must not duplicate transcript segments"
    );
    drop(conn);

    db.shutdown().expect("shutdown db");
}

#[test]
fn expired_lease_recovery_reexecutes_without_duplicate_artifacts() {
    let temp = TempDir::new("crash");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_png(&root.join("foto.png"), 91);

    let (orch, db, vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default, 2);
    let volume_id = orch.ensure_volume_for_root(&root).expect("volume");
    orch.ingest_root(&root, &CancelToken::new(), None)
        .expect("initial ingest");

    let asset = {
        let conn = db.read_conn().expect("read conn");
        asset_id(&conn)
    };
    let (thumb_rows, stage_rows, job_rows) = {
        let conn = db.read_conn().expect("read conn");
        (
            count_param(
                &conn,
                "SELECT COUNT(*) FROM derivatives WHERE asset_id = ?1 AND kind = 'thumb256'",
                asset,
            ),
            count_param(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE asset_id = ?1",
                asset,
            ),
            count(&conn, "SELECT COUNT(*) FROM jobs"),
        )
    };
    let visual_before = vec_index.stats().expect("vec stats").visual_count;
    assert_eq!(visual_before, 1);

    // A manual tag must survive the crash/resume untouched.
    db.write_bulk(move |conn| {
        conn.execute(
            "INSERT INTO tags (name, kind, created_at) VALUES ('viagem', 'manual', ?1)",
            rusqlite::params![now_unix_ms()],
        )
        .map_err(|e| UvError::Database(e.to_string()))?;
        let tag_id: i64 = conn
            .query_row("SELECT id FROM tags WHERE name = 'viagem'", [], |row| {
                row.get(0)
            })
            .map_err(|e| UvError::Database(e.to_string()))?;
        conn.execute(
            "INSERT INTO asset_tags (asset_id, tag_id, source, created_at)
             VALUES (?1, ?2, 'manual', ?3)",
            rusqlite::params![asset, tag_id, now_unix_ms()],
        )
        .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(())
    })
    .expect("insert manual tag");

    // Simulate a worker that died mid-job after writing its artifacts: `running` with an expired
    // lease, but the derivative/vector/stage evidence already on disk.
    let now = now_unix_ms();
    db.write_bulk(move |conn| {
        conn.execute(
            "UPDATE jobs
             SET state = 'running', worker = 'dead-worker', lease_until = ?2,
                 started_at = ?3, finished_at = NULL
             WHERE asset_id = ?1 AND kind IN ('thumb', 'embed_visual', 'tag')",
            rusqlite::params![asset, now - 60_000, now],
        )
        .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(())
    })
    .expect("simulate crash");

    assert_eq!(
        orch.recover_expired_leases().expect("recover leases"),
        3,
        "every expired lease must be requeued"
    );
    {
        let conn = db.read_conn().expect("read conn");
        assert_eq!(
            count_param(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1 AND kind IN ('thumb', 'embed_visual', 'tag') AND state = 'queued'",
                asset,
            ),
            3
        );
        assert_eq!(
            count_param(
                &conn,
                "SELECT COALESCE(SUM(attempts), 0) FROM jobs WHERE asset_id = ?1 AND kind IN ('thumb', 'embed_visual', 'tag')",
                asset,
            ),
            3,
            "recovery counts the interrupted attempt"
        );
    }

    let resumed = orch
        .resume_pending_jobs(&root, &volume_id, &CancelToken::new(), None)
        .expect("resume");
    assert!(
        resumed.jobs_executed + resumed.jobs_skipped >= 3,
        "the recovered jobs must re-run"
    );

    {
        let conn = db.read_conn().expect("read conn");
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM assets"), 1);
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')"
            ),
            0
        );
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM jobs"), job_rows);
        assert_eq!(
            count_param(
                &conn,
                "SELECT COUNT(*) FROM derivatives WHERE asset_id = ?1 AND kind = 'thumb256'",
                asset,
            ),
            thumb_rows,
            "a re-executed thumbnail must not duplicate the derivative row"
        );
        assert_eq!(
            count_param(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE asset_id = ?1",
                asset,
            ),
            stage_rows,
            "stage rows are keyed by (asset, stage) and must stay stable"
        );
        assert_eq!(
            count_param(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE asset_id = ?1 AND stage = 'visual_embedding' AND status = 'done'",
                asset,
            ),
            1
        );
        assert_eq!(
            count_param(
                &conn,
                "SELECT COUNT(*) FROM asset_tags WHERE asset_id = ?1",
                asset,
            ),
            1,
            "the manual tag must survive and not be duplicated"
        );
    }
    assert_eq!(
        vec_index.stats().expect("vec stats").visual_count,
        visual_before,
        "a re-executed visual embedding must replace its vector, not append a second one"
    );

    // A full re-scan after the recovery is still a no-op.
    let again = orch
        .ingest_root(&root, &CancelToken::new(), None)
        .expect("reopen");
    assert_eq!(again.added, 0);
    assert_eq!(again.jobs_enqueued, 0);
    assert_eq!(again.skipped_unchanged, 1);

    db.shutdown().expect("shutdown db");
}
