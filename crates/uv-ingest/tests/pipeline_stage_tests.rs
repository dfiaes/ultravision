//! F4.1: the ingest pipeline is staged into bounded in-flight work.
//!
//! Every test drives the real [`IngestOrchestrator`] against a real `library.db` in a temporary
//! directory; the files are tiny generated PNGs, so hashing, probing, thumbnails and embeddings
//! are real work without fixtures.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use image::{ImageBuffer, Rgba};
use uv_core::{
    AssetId, CancelToken, PipelineEvent, ProgressSink, UvError, WatchEvent, WatchEventKind,
};
use uv_db::{DbWriterActor, WriterConfig};
use uv_index::SqliteVecIndex;
use uv_ingest::{
    IngestConfig, IngestOrchestrator, IngestProfile, JobPriority, StageClass, job_kinds,
};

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
            std::env::temp_dir().join(format!("uv_stage_{name}_{}_{}", std::process::id(), nanos));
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
    // Hermetic manager: the deterministic offline backend, so the test never depends on the
    // workspace weights (and never spends seconds on real SigLIP/Florence inference).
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

#[derive(Default)]
struct SinkState {
    current: usize,
    max_concurrent: usize,
    first_started: Option<String>,
    /// Jobs of an asset that already finished, used to assert per-asset stage ordering.
    finished_per_asset: HashMap<AssetId, HashSet<String>>,
    ordering_violations: Vec<String>,
    /// Every `AssetReady` signal, in order (F4.2).
    ready_assets: Vec<(AssetId, String)>,
    /// DB state captured at each `AssetReady` signal (F4.2).
    ready_checks: Vec<ReadyCheck>,
}

/// Observes the pipeline from the worker side: the concurrency counter is real overlap, not the
/// scheduler's own bookkeeping.
struct LifecycleSink {
    cancel_on: Option<(&'static str, CancelToken)>,
    /// When set, the sink inspects the DB at every `AssetReady` signal (F4.2).
    db: Option<uv_db::DbHandle>,
    state: Mutex<SinkState>,
}

/// DB state captured when one asset was reported ready (F4.2).
struct ReadyCheck {
    asset: AssetId,
    rel_path: String,
    previews: i64,
    visual_done: i64,
    heavy_started: i64,
}

impl LifecycleSink {
    fn new() -> Self {
        Self {
            cancel_on: None,
            db: None,
            state: Mutex::new(SinkState::default()),
        }
    }

    fn with_db(db: uv_db::DbHandle) -> Self {
        Self {
            cancel_on: None,
            db: Some(db),
            state: Mutex::new(SinkState::default()),
        }
    }

    fn cancelling_on(kind: &'static str, token: CancelToken) -> Self {
        Self {
            cancel_on: Some((kind, token)),
            db: None,
            state: Mutex::new(SinkState::default()),
        }
    }
}

impl ProgressSink for LifecycleSink {
    fn report(&self, _done: u64, _total: u64, _message: Option<&str>) {}

    fn pipeline_event(&self, event: PipelineEvent<'_>) {
        let mut state = self.state.lock().expect("lock sink");
        match event {
            PipelineEvent::JobStarted { kind, asset } => {
                state.current += 1;
                state.max_concurrent = state.max_concurrent.max(state.current);
                if state.first_started.is_none() {
                    state.first_started = Some(kind.to_owned());
                }
                if let Some(asset_id) = asset
                    && StageClass::of(kind) == StageClass::Heavy
                {
                    let missing: Vec<&str> = [job_kinds::THUMB, job_kinds::EMBED_VISUAL]
                        .into_iter()
                        .filter(|required| {
                            !state
                                .finished_per_asset
                                .get(&asset_id)
                                .is_some_and(|done| done.contains(*required))
                        })
                        .collect();
                    for required in missing {
                        state.ordering_violations.push(format!(
                            "{kind} started before {required} on asset {asset_id}"
                        ));
                    }
                }
                if let Some((target, token)) = &self.cancel_on
                    && kind == *target
                {
                    token.cancel();
                }
            }
            PipelineEvent::JobFinished { kind, asset } => {
                state.current = state.current.saturating_sub(1);
                if let Some(asset_id) = asset {
                    state
                        .finished_per_asset
                        .entry(asset_id)
                        .or_default()
                        .insert(kind.to_owned());
                }
            }
            PipelineEvent::AssetReady { asset, rel_path } => {
                state.ready_assets.push((asset, rel_path.to_owned()));
                if let Some(db) = &self.db
                    && let Ok(conn) = db.read_conn()
                {
                    let previews = count_param(
                        &conn,
                        "SELECT COUNT(*) FROM derivatives
                         WHERE asset_id = ?1 AND kind IN ('thumb256', 'poster', 'waveform')",
                        asset,
                    );
                    let visual_done = count_param(
                        &conn,
                        "SELECT COUNT(*) FROM asset_stage_status
                         WHERE asset_id = ?1 AND stage = 'visual_embedding' AND status = 'done'",
                        asset,
                    );
                    let heavy_started = count_param(
                        &conn,
                        "SELECT COUNT(*) FROM jobs
                         WHERE asset_id = ?1
                           AND kind IN ('caption', 'tag', 'ocr', 'faces', 'asr', 'embed_text')
                           AND state <> 'queued'",
                        asset,
                    );
                    state.ready_checks.push(ReadyCheck {
                        asset,
                        rel_path: rel_path.to_owned(),
                        previews,
                        visual_done,
                        heavy_started,
                    });
                }
            }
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

#[test]
fn drain_leases_fast_before_heavy_with_a_bounded_window() {
    let temp = TempDir::new("order");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    for seed in 0..4u32 {
        write_png(&root.join(format!("foto_{seed}.png")), seed);
    }

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::Full, 2);
    let sink = LifecycleSink::new();
    let cancel = CancelToken::new();
    let stats = orch
        .ingest_root(&root, &cancel, Some(&sink))
        .expect("staged ingest");

    assert_eq!(stats.added, 4);
    assert_eq!(
        stats.max_inflight_observed, 2,
        "the drain must fill the bounded window"
    );
    assert!(
        stats.max_heavy_inflight_observed <= 1,
        "heavy jobs must not occupy the whole window, observed {}",
        stats.max_heavy_inflight_observed
    );

    {
        let state = sink.state.lock().expect("lock sink");
        assert!(
            state.max_concurrent <= 2,
            "the window must never be exceeded, observed {}",
            state.max_concurrent
        );
        assert!(
            state.ordering_violations.is_empty(),
            "heavy work overtook the fast pass: {:?}",
            state.ordering_violations
        );
        let first = state.first_started.as_deref().expect("some job started");
        assert_eq!(
            StageClass::of(first),
            StageClass::Fast,
            "the first leased job must belong to the fast pass, got {first}"
        );
    }

    let conn = db.read_conn().expect("read conn");
    // No job lost: every row reached a final state and no extra row was created.
    assert_eq!(
        count(
            &conn,
            "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')"
        ),
        0
    );
    assert_eq!(
        count(&conn, "SELECT COUNT(*) FROM jobs") as usize,
        stats.jobs_enqueued
    );
    assert_eq!(
        stats.jobs_executed + stats.jobs_skipped + stats.jobs_failed,
        stats.jobs_enqueued
    );

    // Per-class metrics: a Full photo runs 3 fast + 5 heavy stages.
    let fast = stats
        .class_stats
        .iter()
        .find(|entry| entry.class == StageClass::Fast)
        .expect("fast metrics");
    assert_eq!(
        fast.executed + fast.skipped + fast.failed + fast.cancelled,
        4 * 3
    );
    let heavy = stats
        .class_stats
        .iter()
        .find(|entry| entry.class == StageClass::Heavy)
        .expect("heavy metrics");
    assert_eq!(
        heavy.executed + heavy.skipped + heavy.failed + heavy.cancelled,
        4 * 5
    );
    for kind in [
        job_kinds::PROBE,
        job_kinds::THUMB,
        job_kinds::EMBED_VISUAL,
        job_kinds::FACES,
        job_kinds::OCR,
        job_kinds::CAPTION,
        job_kinds::TAG,
    ] {
        assert!(
            stats.stage_stats.iter().any(|entry| entry.kind == kind),
            "missing per-stage metrics for {kind}"
        );
    }
    assert!(
        !stats.class_metrics_label().is_empty(),
        "class metrics must be exposed in the progress text"
    );
    drop(conn);

    db.shutdown().expect("shutdown db");
}

#[test]
fn cancelling_the_drain_releases_leases_without_losing_jobs() {
    let temp = TempDir::new("cancel");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    for seed in 0..3u32 {
        write_png(&root.join(format!("foto_{seed}.png")), 10 + seed);
    }

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::Full, 2);
    let cancel = CancelToken::new();
    let sink = LifecycleSink::cancelling_on(job_kinds::CAPTION, cancel.clone());
    let err = orch
        .ingest_root(&root, &cancel, Some(&sink))
        .expect_err("the caption stage must observe the cancellation");
    assert!(matches!(err, UvError::Cancelled), "got {err:?}");

    let total_before = {
        let conn = db.read_conn().expect("read conn");
        assert_eq!(
            count(&conn, "SELECT COUNT(*) FROM jobs WHERE state = 'running'"),
            0,
            "no lease may survive a cancelled drain"
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE lease_until IS NOT NULL"
            ),
            0,
            "every lease must be released"
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM jobs WHERE kind = 'caption' AND state = 'queued'"
            ),
            3,
            "cancelled caption jobs must go back to the queue"
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COALESCE(SUM(attempts), 0) FROM jobs WHERE kind = 'caption'"
            ),
            0,
            "a cancellation is not a failed attempt"
        );
        assert!(
            count(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE stage = 'caption' AND status = 'pending'"
            ) >= 1,
            "a cancelled stage keeps no success evidence"
        );
        count(&conn, "SELECT COUNT(*) FROM jobs")
    };

    // Resume from the same queue: the run finishes without duplicating assets or artifacts.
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
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM jobs"), total_before);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM assets"), 3);
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(DISTINCT asset_id) FROM derivatives WHERE kind = 'thumb256'"
            ),
            3
        );
        assert_eq!(
            count(
                &conn,
                "SELECT COUNT(*) FROM asset_stage_status WHERE stage = 'caption'"
            ),
            3,
            "one caption stage row per asset"
        );
    }

    let again = orch
        .resume_pending_jobs(&root, &volume_id, &resume_token, None)
        .expect("second resume");
    assert_eq!(again.jobs_executed, 0, "a drained queue is a no-op");

    db.shutdown().expect("shutdown db");
}

fn query_i64(conn: &rusqlite::Connection, sql: &str, asset: AssetId) -> i64 {
    conn.query_row(sql, rusqlite::params![asset], |row| row.get(0))
        .expect("query for asset")
}

/// F4.2: the asset becomes grid-ready (thumbnail + visual embedding, no heavy stage started) as
/// soon as its fast pass finishes, while `caption`/`tag`/`ocr`/`faces` are still queued.
#[test]
fn asset_ready_signal_precedes_every_heavy_stage() {
    let temp = TempDir::new("ready");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    for seed in 0..3u32 {
        write_png(&root.join(format!("pronta_{seed}.png")), 30 + seed);
    }

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::Full, 2);
    let sink = LifecycleSink::with_db(db.clone());
    let cancel = CancelToken::new();
    let stats = orch
        .ingest_root(&root, &cancel, Some(&sink))
        .expect("ingest");
    assert_eq!(stats.added, 3);

    let state = sink.state.lock().expect("lock sink");
    assert_eq!(
        state.ready_assets.len(),
        3,
        "one ready signal per asset: {:?}",
        state.ready_assets
    );
    let unique: HashSet<AssetId> = state.ready_assets.iter().map(|(asset, _)| *asset).collect();
    assert_eq!(
        unique.len(),
        3,
        "an asset must never be reported ready twice"
    );
    assert_eq!(state.ready_checks.len(), 3, "every signal was inspected");
    for check in &state.ready_checks {
        assert_eq!(
            check.previews, 1,
            "asset {} ({}) must have a preview when it becomes ready",
            check.asset, check.rel_path
        );
        assert_eq!(
            check.visual_done, 1,
            "asset {} ({}) must have its visual embedding before heavy stages",
            check.asset, check.rel_path
        );
        assert_eq!(
            check.heavy_started, 0,
            "heavy work ran before the ready signal of asset {} ({})",
            check.asset, check.rel_path
        );
    }
    drop(state);

    db.shutdown().expect("shutdown db");
}

/// F4.2: a scan queues the grid work as `RECENT` and the AI evidence as `BACKGROUND`, so the fast
/// pass is always leased (and therefore executed) first.
#[test]
fn scan_queues_the_fast_pass_as_recent_and_heavy_work_as_background() {
    let temp = TempDir::new("priority_scan");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    write_png(&root.join("foto.png"), 55);

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default, 2);
    let cancel = CancelToken::new();
    orch.ingest_root(&root, &cancel, None).expect("ingest");

    let conn = db.read_conn().expect("read conn");
    let asset: AssetId = conn
        .query_row("SELECT id FROM assets LIMIT 1", [], |row| row.get(0))
        .expect("asset id");
    let fast_min = query_i64(
        &conn,
        "SELECT MIN(priority) FROM jobs
         WHERE asset_id = ?1 AND kind IN ('probe', 'thumb', 'embed_visual')",
        asset,
    );
    let fast_max = query_i64(
        &conn,
        "SELECT MAX(priority) FROM jobs
         WHERE asset_id = ?1 AND kind IN ('probe', 'thumb', 'embed_visual')",
        asset,
    );
    let heavy_min = query_i64(
        &conn,
        "SELECT MIN(priority) FROM jobs
         WHERE asset_id = ?1 AND kind IN ('faces', 'ocr', 'tag')",
        asset,
    );
    assert_eq!(fast_min, i64::from(JobPriority::RECENT));
    assert!(
        heavy_min >= i64::from(JobPriority::BACKGROUND)
            && heavy_min < i64::from(JobPriority::BACKGROUND) + 50,
        "heavy work must live in the BACKGROUND band, got {heavy_min}"
    );
    assert!(
        fast_max < heavy_min,
        "every fast stage ({fast_min}..{fast_max}) must outrank heavy work ({heavy_min})"
    );
    drop(conn);

    db.shutdown().expect("shutdown db");
}

/// F4.2: a file dropped while the app is open is `INTERACTIVE` for the grid work.
#[test]
fn watch_events_queue_the_fast_pass_as_interactive() {
    let temp = TempDir::new("priority_watch");
    let root = temp.path.join("media");
    fs::create_dir_all(&root).expect("mkdir");
    let file = root.join("chegou.png");
    write_png(&file, 77);

    let (orch, db, _vec_index) = setup_orchestrator(&temp, IngestProfile::M0Default, 2);
    let cancel = CancelToken::new();
    let stats = orch
        .handle_watch_events(
            &root,
            &[WatchEvent {
                kind: WatchEventKind::Created,
                path: file,
                old_path: None,
            }],
            &cancel,
            None,
        )
        .expect("watch event");
    assert_eq!(stats.added, 1);

    let conn = db.read_conn().expect("read conn");
    let asset: AssetId = conn
        .query_row("SELECT id FROM assets LIMIT 1", [], |row| row.get(0))
        .expect("asset id");
    assert_eq!(
        query_i64(
            &conn,
            "SELECT MIN(priority) FROM jobs
             WHERE asset_id = ?1 AND kind IN ('probe', 'thumb', 'embed_visual')",
            asset,
        ),
        i64::from(JobPriority::INTERACTIVE)
    );
    let heavy_min = query_i64(
        &conn,
        "SELECT MIN(priority) FROM jobs
         WHERE asset_id = ?1 AND kind IN ('faces', 'ocr', 'tag')",
        asset,
    );
    assert!(
        heavy_min >= i64::from(JobPriority::BACKGROUND)
            && heavy_min < i64::from(JobPriority::BACKGROUND) + 50,
        "heavy work must live in the BACKGROUND band, got {heavy_min}"
    );
    drop(conn);

    db.shutdown().expect("shutdown db");
}

#[test]
fn heavy_window_is_clamped_to_the_total_window() {
    let mut config = IngestConfig::with_profile("cache", IngestProfile::Full);
    config.max_inflight_jobs = 4;
    config.max_heavy_inflight = 99;
    assert_eq!(config.heavy_inflight_window(), 4);
    config.max_heavy_inflight = 0;
    assert_eq!(config.heavy_inflight_window(), 1);
    config.max_inflight_jobs = 0;
    assert_eq!(config.inflight_window(), 1);
    assert_eq!(config.heavy_inflight_window(), 1);
}
