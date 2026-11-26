//! Real-media ingestion concurrent with `bench search` on a temporary SQLite snapshot.
//!
//! The source library is opened read-only for SQLite's online backup API. All ingest writes go to
//! the snapshot and its temporary cache; no synthetic vector write is used as a substitute for
//! media ingestion.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::id;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, backup::Backup};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uv_core::{CancelToken, PipelineEvent, ProgressSink, UvError};
use uv_db::{DbWriterActor, SqliteResultExt, WriterConfig, db_check, open_ro};
use uv_index::SqliteVecIndex;
use uv_ingest::{IngestConfig, IngestOrchestrator, IngestProfile, IngestStats, scan_directory};
use uv_ml::{ModelLoadPolicy, ModelManagerConfig, OrtModelManager};

use crate::metrics::LatencySummary;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuringIngestStats {
    pub scanned: usize,
    pub added: usize,
    pub duplicates_reused: usize,
    pub moved_or_renamed: usize,
    pub restored: usize,
    pub modified: usize,
    pub skipped_unchanged: usize,
    pub jobs_enqueued: usize,
    pub jobs_executed: usize,
    pub jobs_skipped: usize,
    pub jobs_failed: usize,
    pub thumbs_generated: usize,
    pub embeddings_computed: usize,
    pub max_inflight_observed: usize,
    pub max_heavy_inflight_observed: usize,
    pub elapsed_ms: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuringIngestSampleCounts {
    pub assets_added: u64,
    pub vectors_added: u64,
    pub derivatives_added: u64,
    pub jobs_reached_final_state: u64,
    pub job_started_events: u64,
    pub job_finished_write_events: u64,
    pub assets_ready_events: u64,
    pub progress_reports: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuringIngestReport {
    pub real_media: bool,
    pub synthetic: bool,
    pub source_library_db: String,
    pub snapshot_db: String,
    pub snapshot_temporary: bool,
    pub source_metadata_unchanged: bool,
    pub source_db_bytes_before: u64,
    pub source_db_bytes_after: u64,
    pub source_wal_bytes_before: u64,
    pub source_wal_bytes_after: u64,
    pub source_modified_unix_ms_before: i64,
    pub source_modified_unix_ms_after: i64,
    pub source_state_verification: String,
    pub snapshot_bytes_before: u64,
    pub snapshot_bytes_after: u64,
    pub media_root: String,
    pub media_files_staged: bool,
    pub limit: usize,
    pub profile: String,
    pub require_real: bool,
    pub deterministic_fallback_allowed: bool,
    pub ingest: DuringIngestStats,
    pub sample_window: String,
    pub sample_window_search_calls: usize,
    pub search_samples: usize,
    pub during_samples: DuringIngestSampleCounts,
    pub overlapped_with_search_samples: bool,
    pub latency: LatencySummary,
    pub temporary_files_removed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileMetadata {
    bytes: u64,
    modified_unix_ms: i64,
    wal_bytes: u64,
    sha256: String,
    wal_sha256: Option<String>,
}

#[derive(Clone, Copy, Debug, Default)]
struct DbCounts {
    assets: i64,
    vectors: i64,
    derivatives: i64,
    final_jobs: i64,
}

struct TempDirGuard {
    path: PathBuf,
    cleaned: bool,
}

impl TempDirGuard {
    fn new() -> Result<Self, UvError> {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "uv-cli-bench-search-during-ingest-{}-{stamp}",
            id()
        ));
        fs::create_dir(&path)?;
        Ok(Self {
            path,
            cleaned: false,
        })
    }

    fn cleanup(&mut self) -> Result<(), UvError> {
        if !self.cleaned {
            fs::remove_dir_all(&self.path)?;
            self.cleaned = true;
        }
        Ok(())
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if !self.cleaned {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

pub struct DuringIngestSnapshot {
    pub source_db: PathBuf,
    pub db_path: PathBuf,
    pub cache_dir: PathBuf,
    pub media_root: PathBuf,
    requested_media_root: PathBuf,
    pub limit: usize,
    pub media_files_staged: bool,
    source_metadata_before: FileMetadata,
    source_metadata_after_snapshot: FileMetadata,
    snapshot_bytes_before: u64,
    guard: TempDirGuard,
}

impl DuringIngestSnapshot {
    pub fn prepare(source_db: &Path, media_root: &Path, limit: usize) -> Result<Self, UvError> {
        if !source_db.is_file() {
            return Err(UvError::InvalidInput(format!(
                "library database not found: {}",
                source_db.display()
            )));
        }
        if !media_root.is_dir() {
            return Err(UvError::InvalidInput(format!(
                "during-ingest media directory not found: {}",
                media_root.display()
            )));
        }
        if limit == 0 {
            return Err(UvError::InvalidInput(
                "--during-ingest-limit must be greater than zero".to_owned(),
            ));
        }

        let source_metadata_before = file_metadata(source_db)?;
        let guard = TempDirGuard::new()?;
        let db_path = guard.path.join("library.db");
        let cache_dir = guard.path.join("cache");
        fs::create_dir_all(&cache_dir)?;

        let source_conn = open_ro(source_db)?;
        let mut destination = Connection::open(&db_path).map_db()?;
        Backup::new(&source_conn, &mut destination)
            .and_then(|backup| backup.run_to_completion(100, Duration::from_millis(10), None))
            .map_err(|error| {
                UvError::Database(format!("SQLite benchmark snapshot failed: {error}"))
            })?;
        drop(destination);
        drop(source_conn);
        let snapshot_check = db_check(&open_ro(&db_path)?)?;
        if !snapshot_check.integrity_ok || !snapshot_check.foreign_keys_ok {
            return Err(UvError::Database(
                "temporary benchmark snapshot failed integrity/foreign-key checks".to_owned(),
            ));
        }

        let (effective_media_root, media_files_staged) =
            stage_limited_media(media_root, limit, &guard.path)?;
        let source_metadata_after_snapshot = file_metadata(source_db)?;
        let snapshot_bytes_before = fs::metadata(&db_path)?.len();
        Ok(Self {
            source_db: source_db.to_path_buf(),
            db_path,
            cache_dir,
            media_root: effective_media_root,
            requested_media_root: media_root.to_path_buf(),
            limit,
            media_files_staged,
            source_metadata_before,
            source_metadata_after_snapshot,
            snapshot_bytes_before,
            guard,
        })
    }

    pub fn cleanup(&mut self) -> Result<(), UvError> {
        self.guard.cleanup()
    }
}

fn stage_limited_media(
    media_root: &Path,
    limit: usize,
    temp_root: &Path,
) -> Result<(PathBuf, bool), UvError> {
    let cancel = CancelToken::new();
    let discovered = scan_directory(media_root, &cancel)?;
    let staged = temp_root.join("media");
    fs::create_dir_all(&staged)?;
    // Always ingest a private, fixed selection. Scanning the live root during ingest would allow
    // files created after preparation to race past `limit`; hard links would also expose staged
    // bytes to later source mutations.
    for item in discovered.into_iter().take(limit) {
        let destination = staged.join(&item.rel_path);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(&item.abs_path, &destination)?;
    }
    Ok((staged, true))
}

#[derive(Default)]
struct IngestCounters {
    active: AtomicBool,
    total_job_started: AtomicU64,
    total_job_finished: AtomicU64,
    total_assets_ready: AtomicU64,
    total_progress_reports: AtomicU64,
    sample_job_started: AtomicU64,
    sample_job_finished: AtomicU64,
    sample_assets_ready: AtomicU64,
    sample_progress_reports: AtomicU64,
}

impl IngestCounters {
    fn increment_total_and_sample(total: &AtomicU64, sample: &AtomicU64, active: &AtomicBool) {
        total.fetch_add(1, Ordering::Relaxed);
        if active.load(Ordering::Acquire) {
            sample.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl ProgressSink for IngestCounters {
    fn report(&self, _done: u64, _total: u64, _message: Option<&str>) {
        Self::increment_total_and_sample(
            &self.total_progress_reports,
            &self.sample_progress_reports,
            &self.active,
        );
    }

    fn pipeline_event(&self, event: PipelineEvent<'_>) {
        match event {
            PipelineEvent::JobStarted { .. } => Self::increment_total_and_sample(
                &self.total_job_started,
                &self.sample_job_started,
                &self.active,
            ),
            PipelineEvent::JobFinished { .. } => Self::increment_total_and_sample(
                &self.total_job_finished,
                &self.sample_job_finished,
                &self.active,
            ),
            PipelineEvent::AssetReady { .. } => Self::increment_total_and_sample(
                &self.total_assets_ready,
                &self.sample_assets_ready,
                &self.active,
            ),
        }
    }
}

pub struct DuringIngestWorker {
    db_path: PathBuf,
    counters: Arc<IngestCounters>,
    cancel: CancelToken,
    require_real: bool,
    handle: Option<JoinHandle<Result<(IngestStats, f64), UvError>>>,
    sample_before: Mutex<Option<DbCounts>>,
    sample_counts: Mutex<Option<DuringIngestSampleCounts>>,
}

impl DuringIngestWorker {
    pub fn start(snapshot: &DuringIngestSnapshot, require_real: bool) -> Result<Self, UvError> {
        let db_path = snapshot.db_path.clone();
        let worker_db_path = db_path.clone();
        let cache_dir = snapshot.cache_dir.clone();
        let media_root = snapshot.media_root.clone();
        let counters = Arc::new(IngestCounters::default());
        let cancel = CancelToken::new();
        let worker_cancel = cancel.clone();
        let worker_counters = Arc::clone(&counters);
        let handle = thread::spawn(move || {
            let mut manager_config = ModelManagerConfig::default();
            if require_real {
                manager_config.load_policy = ModelLoadPolicy::StrictManifest;
            }
            let manager = Arc::new(OrtModelManager::from_default_models(manager_config));
            let db = DbWriterActor::spawn(&worker_db_path, WriterConfig::default())?;
            let vec_index = Arc::new(SqliteVecIndex::open(&worker_db_path)?);
            let orchestrator = IngestOrchestrator::with_model_manager(
                db.clone(),
                vec_index,
                IngestConfig::with_profile(&cache_dir, IngestProfile::M0Default),
                manager,
            );
            let started = Instant::now();
            let result = orchestrator.ingest_root(
                &media_root,
                &worker_cancel,
                Some(worker_counters.as_ref()),
            );
            let shutdown = db.shutdown();
            let stats = result?;
            shutdown?;
            Ok((stats, started.elapsed().as_secs_f64() * 1000.0))
        });
        Ok(Self {
            db_path,
            counters,
            cancel,
            require_real,
            handle: Some(handle),
            sample_before: Mutex::new(None),
            sample_counts: Mutex::new(None),
        })
    }

    pub fn begin_samples(&self) -> Result<(), UvError> {
        let before = read_db_counts(&self.db_path)?;
        *self
            .sample_before
            .lock()
            .map_err(|_| UvError::Database("during-ingest sample mutex poisoned".to_owned()))? =
            Some(before);
        self.counters.active.store(true, Ordering::Release);
        Ok(())
    }

    pub fn end_samples(&self) -> Result<DuringIngestSampleCounts, UvError> {
        self.counters.active.store(false, Ordering::Release);
        let after = read_db_counts(&self.db_path)?;
        let before = self
            .sample_before
            .lock()
            .map_err(|_| UvError::Database("during-ingest sample mutex poisoned".to_owned()))?
            .take()
            .unwrap_or_default();
        let counts = DuringIngestSampleCounts {
            assets_added: delta(before.assets, after.assets),
            vectors_added: delta(before.vectors, after.vectors),
            derivatives_added: delta(before.derivatives, after.derivatives),
            jobs_reached_final_state: delta(before.final_jobs, after.final_jobs),
            job_started_events: self.counters.sample_job_started.load(Ordering::Acquire),
            job_finished_write_events: self.counters.sample_job_finished.load(Ordering::Acquire),
            assets_ready_events: self.counters.sample_assets_ready.load(Ordering::Acquire),
            progress_reports: self
                .counters
                .sample_progress_reports
                .load(Ordering::Acquire),
        };
        *self
            .sample_counts
            .lock()
            .map_err(|_| UvError::Database("during-ingest sample mutex poisoned".to_owned()))? =
            Some(counts.clone());
        Ok(counts)
    }

    pub fn finish(
        mut self,
        snapshot: &DuringIngestSnapshot,
        latency: LatencySummary,
        sample_window_search_calls: usize,
    ) -> Result<DuringIngestReport, UvError> {
        let handle = self
            .handle
            .take()
            .ok_or_else(|| UvError::Database("during-ingest worker already joined".to_owned()))?;
        let (stats, ingest_elapsed_ms) = handle
            .join()
            .map_err(|_| UvError::Database("during-ingest worker panicked".to_owned()))??;
        let during_samples = self
            .sample_counts
            .lock()
            .map_err(|_| UvError::Database("during-ingest sample mutex poisoned".to_owned()))?
            .clone()
            .unwrap_or_default();
        let source_metadata_after = file_metadata(&snapshot.source_db)?;
        let source_metadata_unchanged = snapshot.source_metadata_before
            == snapshot.source_metadata_after_snapshot
            && snapshot.source_metadata_after_snapshot == source_metadata_after;
        // Only database deltas bounded by the measured window prove a concurrent write. Pipeline
        // notifications can be delayed beyond the commit that produced them.
        let overlapped = latency.count > 0
            && sample_window_search_calls == latency.count
            && (during_samples.assets_added > 0
                || during_samples.vectors_added > 0
                || during_samples.derivatives_added > 0
                || during_samples.jobs_reached_final_state > 0);
        Ok(DuringIngestReport {
            real_media: true,
            synthetic: false,
            source_library_db: snapshot.source_db.to_string_lossy().into_owned(),
            snapshot_db: snapshot.db_path.to_string_lossy().into_owned(),
            snapshot_temporary: true,
            source_metadata_unchanged,
            source_db_bytes_before: snapshot.source_metadata_before.bytes,
            source_db_bytes_after: source_metadata_after.bytes,
            source_wal_bytes_before: snapshot.source_metadata_before.wal_bytes,
            source_wal_bytes_after: source_metadata_after.wal_bytes,
            source_modified_unix_ms_before: snapshot.source_metadata_before.modified_unix_ms,
            source_modified_unix_ms_after: source_metadata_after.modified_unix_ms,
            source_state_verification: "read_only_db_and_wal_bytes_mtime_sha256".to_owned(),
            snapshot_bytes_before: snapshot.snapshot_bytes_before,
            snapshot_bytes_after: fs::metadata(&snapshot.db_path)?.len(),
            media_root: snapshot.requested_media_root.to_string_lossy().into_owned(),
            media_files_staged: snapshot.media_files_staged,
            limit: snapshot.limit,
            profile: "m0".to_owned(),
            require_real: self.require_real,
            deterministic_fallback_allowed: !self.require_real,
            ingest: DuringIngestStats {
                scanned: stats.scanned,
                added: stats.added,
                duplicates_reused: stats.duplicates_reused,
                moved_or_renamed: stats.moved_or_renamed,
                restored: stats.restored,
                modified: stats.modified,
                skipped_unchanged: stats.skipped_unchanged,
                jobs_enqueued: stats.jobs_enqueued,
                jobs_executed: stats.jobs_executed,
                jobs_skipped: stats.jobs_skipped,
                jobs_failed: stats.jobs_failed,
                thumbs_generated: stats.thumbs_generated,
                embeddings_computed: stats.embeddings_computed,
                max_inflight_observed: stats.max_inflight_observed,
                max_heavy_inflight_observed: stats.max_heavy_inflight_observed,
                elapsed_ms: ingest_elapsed_ms,
            },
            sample_window: "measured_warm_search_passes".to_owned(),
            sample_window_search_calls,
            search_samples: latency.count,
            during_samples,
            overlapped_with_search_samples: overlapped,
            latency,
            temporary_files_removed: false,
        })
    }
}

impl Drop for DuringIngestWorker {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_db_counts(db_path: &Path) -> Result<DbCounts, UvError> {
    let conn = open_ro(db_path)?;
    let counts: (i64, i64, i64, i64) = conn
        .query_row(
            "SELECT
               (SELECT COUNT(*) FROM assets),
               (SELECT COUNT(*) FROM vec_map),
               (SELECT COUNT(*) FROM derivatives),
               (SELECT COUNT(*) FROM jobs WHERE state IN ('done','failed','skipped','cancelled'))",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .map_db()?;
    Ok(DbCounts {
        assets: counts.0,
        vectors: counts.1,
        derivatives: counts.2,
        final_jobs: counts.3,
    })
}

fn delta(before: i64, after: i64) -> u64 {
    u64::try_from(after.saturating_sub(before).max(0)).unwrap_or(u64::MAX)
}

fn file_metadata(path: &Path) -> Result<FileMetadata, UvError> {
    let metadata = fs::metadata(path)?;
    let modified_unix_ms = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis() as i64)
        .unwrap_or(0);
    let mut wal_path = path.as_os_str().to_os_string();
    wal_path.push("-wal");
    let wal_path = PathBuf::from(wal_path);
    let wal_bytes = fs::metadata(&wal_path).map_or(0, |metadata| metadata.len());
    let sha256 = hash_file(path)?.ok_or_else(|| {
        UvError::Database(format!("source database disappeared: {}", path.display()))
    })?;
    let wal_sha256 = if wal_bytes > 0 {
        hash_file(&wal_path)?
    } else {
        None
    };
    Ok(FileMetadata {
        bytes: metadata.len(),
        modified_unix_ms,
        wal_bytes,
        sha256,
        wal_sha256,
    })
}

fn hash_file(path: &Path) -> Result<Option<String>, UvError> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(Some(hex::encode(hasher.finalize())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use uv_db::open_rw;

    fn test_snapshot() -> (TempDirGuard, DuringIngestSnapshot) {
        let temp = TempDirGuard::new().expect("temp directory");
        let source_db = temp.path.join("source.db");
        {
            let conn = open_rw(&source_db).expect("source database");
            conn.execute(
                "INSERT INTO volumes (id, label, kind, state)
                 VALUES ('test', 'test', 'fixed', 'online')",
                [],
            )
            .expect("volume");
        }
        let media = temp.path.join("source-media");
        fs::create_dir_all(&media).expect("media directory");
        fs::write(media.join("source.jpg"), b"source").expect("media file");
        let snapshot = DuringIngestSnapshot::prepare(&source_db, &media, 4).expect("snapshot");
        (temp, snapshot)
    }

    fn insert_test_asset(snapshot: &DuringIngestSnapshot, rel_path: &str) {
        let conn = open_rw(&snapshot.db_path).expect("snapshot database");
        conn.execute(
            "INSERT INTO assets
               (volume_id, rel_path, file_name, kind, size_bytes, mtime_ns, status,
                created_at, updated_at)
             VALUES ('test', ?1, ?1, 'photo', 1, 1, 'ready', 1, 1)",
            [rel_path],
        )
        .expect("asset");
    }

    fn test_worker(snapshot: &DuringIngestSnapshot) -> DuringIngestWorker {
        DuringIngestWorker {
            db_path: snapshot.db_path.clone(),
            counters: Arc::new(IngestCounters::default()),
            cancel: CancelToken::new(),
            require_real: false,
            handle: Some(thread::spawn(|| Ok((IngestStats::default(), 0.0)))),
            sample_before: Mutex::new(None),
            sample_counts: Mutex::new(None),
        }
    }

    #[test]
    fn overlap_counts_only_writes_inside_the_measured_window() {
        let (_temp, snapshot) = test_snapshot();
        let worker = test_worker(&snapshot);
        worker.counters.report(0, 2, Some("cold/warmup"));
        insert_test_asset(&snapshot, "warmup.jpg");

        worker.begin_samples().expect("begin measured samples");
        insert_test_asset(&snapshot, "measured.jpg");
        worker.counters.report(1, 2, Some("measured"));
        let counts = worker.end_samples().expect("end measured samples");
        assert_eq!(counts.assets_added, 1);
        assert_eq!(counts.progress_reports, 1);

        let report = worker
            .finish(&snapshot, LatencySummary::from_samples(&[1.0]), 1)
            .expect("report");
        assert!(report.overlapped_with_search_samples);
        assert_eq!(report.sample_window, "measured_warm_search_passes");
        assert_eq!(report.sample_window_search_calls, 1);
    }

    #[test]
    fn cold_or_warmup_writes_and_non_write_events_do_not_prove_overlap() {
        let (_temp, snapshot) = test_snapshot();
        let worker = test_worker(&snapshot);
        insert_test_asset(&snapshot, "before-measured.jpg");

        worker.begin_samples().expect("begin measured samples");
        worker.counters.report(0, 1, Some("measured progress only"));
        worker.counters.pipeline_event(PipelineEvent::AssetReady {
            asset: 1,
            rel_path: "before-measured.jpg",
        });
        let counts = worker.end_samples().expect("end measured samples");
        assert_eq!(counts.assets_added, 0);
        assert_eq!(counts.progress_reports, 1);
        assert_eq!(counts.assets_ready_events, 1);

        let report = worker
            .finish(&snapshot, LatencySummary::from_samples(&[1.0]), 1)
            .expect("report");
        assert!(!report.overlapped_with_search_samples);
    }

    #[test]
    fn source_state_detects_same_size_db_and_wal_mutations() {
        let temp = TempDirGuard::new().expect("temp directory");
        let db = temp.path.join("source.db");
        let wal = temp.path.join("source.db-wal");
        fs::write(&db, b"abc").expect("database bytes");
        fs::write(&wal, b"wal-one").expect("WAL bytes");
        let before = file_metadata(&db).expect("source state");
        assert_eq!(
            before.sha256,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        fs::write(&wal, b"wal-two").expect("changed WAL bytes");
        let changed_wal = file_metadata(&db).expect("state after WAL change");
        assert_ne!(before, changed_wal);
        assert_eq!(before.sha256, changed_wal.sha256);
        assert_ne!(before.wal_sha256, changed_wal.wal_sha256);

        fs::write(&db, b"abd").expect("changed database bytes");
        let changed_db = file_metadata(&db).expect("state after database change");
        assert_ne!(changed_wal, changed_db);
        assert_ne!(changed_wal.sha256, changed_db.sha256);
    }

    #[test]
    fn media_staging_is_always_a_stable_limited_copy() {
        let temp = TempDirGuard::new().expect("temp directory");
        let source = temp.path.join("source");
        fs::create_dir_all(&source).expect("source directory");
        for index in 0..3 {
            fs::write(
                source.join(format!("{index}.jpg")),
                format!("media-{index}"),
            )
            .expect("source media");
        }

        let (staged, staged_flag) = stage_limited_media(&source, 2, &temp.path).expect("stage");
        assert!(staged_flag);
        assert_ne!(staged, source);
        assert_eq!(
            scan_directory(&staged, &CancelToken::new()).unwrap().len(),
            2
        );

        fs::write(source.join("late.jpg"), b"late").expect("late media");
        assert_eq!(
            scan_directory(&staged, &CancelToken::new()).unwrap().len(),
            2
        );
        assert_eq!(fs::read(staged.join("0.jpg")).unwrap(), b"media-0");
        assert_eq!(fs::read(staged.join("1.jpg")).unwrap(), b"media-1");
    }
}
