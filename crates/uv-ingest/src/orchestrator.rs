//! End-to-end ingestion orchestrator integrating `uv-platform`, `uv-media`, `uv-ml`, `uv-db`,
//! and `uv-index`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rusqlite::OptionalExtension;
use serde::{Deserialize, Serialize};

use uv_core::{
    AssetId, AssetKind, AudioInput, AudioSamples, CancelToken, Embedder, FaceDetector, FaceEncoder,
    FaceId, FrameId, FrameRef, ImageInput, MediaProbe, ModelManager, ModelRole, Ocr, PersonId,
    PipelineEvent, PixelFormat, ProgressSink, Rect, RefKind, ReindexStageTally, RgbaImage,
    SceneDetector, SceneId, SceneOptions, SceneSpan, Space, TextRole, ThumbRequest, ThumbVariant,
    TranscribeOptions, Transcriber, TsMs, UvError, VadDetector, VadOptions, VectorIndex,
    VectorItem, VideoDecoder, VideoSession, VolumeKind, VolumeProvider, VolumeState, WatchEvent,
    WatchEventKind, model_ids,
};
use uv_db::{
    AssetDuplicateRepo, AssetRecord, AssetRepo, AssetStatus, CapturedSrc, DbHandle, DerivativeKind,
    DerivativeRepo, FrameReason, FrameRepo, IndexGenerationRepo, JobRecord, JobRepo, NewAsset,
    NewDerivative, NewFace, NewFrame, NewJob, NewOcrBlock, NewScene, NewTranscriptSegment,
    NewTranscriptWord, PersonFaceRepo, SceneRepo, SearchRepo, StageStatusRecord, StageStatusRepo,
    TagAlbumRepo, VolumeRecord, VolumeRepo, now_unix_ms, with_savepoint,
};
use uv_index::SqliteVecIndex;
use uv_media::{
    DefaultMediaProbe, DefaultThumbnailer, FfmpegSceneDetector, FfmpegVideoDecoder,
    content_addressed_rel_path, content_hash, hamming_distance, phash_file, phash_from_rgba,
    quick_hash,
};
use uv_ml::{
    ArcFaceEncoder, CaptionSource, EmbeddingGemma2Embedder, ParakeetTranscriber, PpOcrRecognizer,
    ScrfdFaceDetector, SileroVadDetector, TagScore, UncensoredCaptioner,
};
use uv_platform::WindowsVolumeProvider;

use crate::organize::{
    BestShotOptions, BurstGroup, DuplicateGroup, DuplicateOptions, FaceClusterOptions,
    FaceClusterReport, OrganizationReport, cluster_faces, compute_rgba_sharpness_and_quality,
    find_duplicates, select_best_shots,
};
use crate::pipeline::{
    IngestConfig, IngestProfile, IngestStats, StageOutcome, dynamic_to_rgba, load_wav_mono_16k,
    matryoshka_to_vector_parts, plan_keyframe_timestamps, write_waveform_png,
};
use crate::queue::{
    JobPriority, JobQueue, RetryDisposition, StageClass, compute_input_key, job_kinds,
};
use crate::scanner::{DiscoveredFile, classify_extension, normalize_rel_path, scan_directory};

const STAGE_OFFSET_PROBE: i32 = 0;
const STAGE_OFFSET_THUMB: i32 = 1;
const STAGE_OFFSET_SCENE: i32 = 2;
const STAGE_OFFSET_KEYFRAMES: i32 = 3;
const STAGE_OFFSET_VAD: i32 = 4;
const STAGE_OFFSET_ASR: i32 = 5;
const STAGE_OFFSET_OCR: i32 = 6;
const STAGE_OFFSET_FACE: i32 = 7;
const STAGE_OFFSET_EMBED_VISUAL: i32 = 8;
const STAGE_OFFSET_EMBED_AUDIO: i32 = 9;
const STAGE_OFFSET_EMBED_TEXT: i32 = 10;
const STAGE_OFFSET_CAPTION: i32 = 11;
const STAGE_OFFSET_TAG: i32 = 12;

/// Stage keys persisted in `asset_stage_status`, matching the app's `STAGE_KEYS` (`db_store.rs`).
/// Only stages the app knows about are written; see [`stage_for_job_kind`].
const STAGE_VISUAL_EMBEDDING: &str = "visual_embedding";
const STAGE_SCENES: &str = "scenes";
const STAGE_FACES: &str = "faces";
const STAGE_OCR: &str = "ocr";
const STAGE_ASR: &str = "asr";
const STAGE_CAPTION: &str = "caption";
const STAGE_TAGS: &str = "tags";

/// Scene/keyframe detector identifier, matching the `scenes.detector` column.
const SCENE_DETECTOR_MODEL: &str = "ffmpeg.scene-detect";

/// `asset_stage_status.status` values (the app reads exactly these strings).
const STAGE_STATUS_PENDING: &str = "pending";
const STAGE_STATUS_RUNNING: &str = "running";
const STAGE_STATUS_DONE: &str = "done";
const STAGE_STATUS_FAILED: &str = "failed";
const STAGE_STATUS_SKIPPED: &str = "skipped";

/// Execution mode recorded for every completed stage. Ingestion always runs on-device.
const STAGE_MODE_LOCAL: &str = "local";

/// Counters, per-stage coverage and failures of one batch quality reindex (F3.10).
///
/// `assets_reprocessed` counts assets whose AI artifacts were invalidated and whose stage jobs were
/// re-queued successfully; `assets_failed` counts assets with a requeue error or a failed stage job.
/// The batch never aborts on one bad asset: every failure is collected in `failures`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReindexBatchStats {
    /// Assets of the library that a reindex can touch at all (not missing/ignored/other).
    pub assets_total: usize,
    /// Assets selected for this run (after `only_legacy` and `limit`).
    pub assets_selected: usize,
    /// Assets successfully invalidated and re-queued.
    pub assets_reprocessed: usize,
    /// Assets skipped because the source file is gone.
    pub assets_skipped: usize,
    /// Assets with a requeue error or at least one failed stage job.
    pub assets_failed: usize,
    /// The run was cancelled before finishing (pause, library switch, shutdown).
    pub cancelled: bool,
    /// Per-stage coverage of the selected assets after the run.
    pub stages: Vec<ReindexStageTally>,
    /// Distinct model ids that produced the `done` stages of this run.
    pub model_ids: Vec<String>,
    /// Human-readable failures (`rel_path: error`), bounded to the first 200 entries.
    pub failures: Vec<String>,
}

/// Maximum number of failure strings kept in a [`ReindexBatchStats`] report.
const REINDEX_FAILURE_LIMIT: usize = 200;

/// Priority band of each stage class when one asset's stages are enqueued (F4.2).
///
/// The fast pass is always more urgent than the heavy stages: a scan queues the grid work as
/// `RECENT` and the AI evidence as `BACKGROUND`, a user drop queues it as `INTERACTIVE`, and a
/// quality reindex keeps every stage at `MAINTENANCE` (it is background maintenance by definition).
#[derive(Clone, Copy, Debug)]
struct StagePriority {
    fast: i32,
    heavy: i32,
}

impl StagePriority {
    /// New files found by a directory scan.
    const SCAN: Self = Self {
        fast: JobPriority::RECENT,
        heavy: JobPriority::BACKGROUND,
    };
    /// Files dropped/created while the app is open.
    const WATCH: Self = Self {
        fast: JobPriority::INTERACTIVE,
        heavy: JobPriority::BACKGROUND,
    };
    /// Batch quality reindex (F3.10): everything is maintenance work.
    const REINDEX: Self = Self {
        fast: JobPriority::MAINTENANCE,
        heavy: JobPriority::MAINTENANCE,
    };

    fn priority(self, class: StageClass, offset: i32) -> i32 {
        match class {
            StageClass::Fast => self.fast + offset,
            StageClass::Heavy => self.heavy + offset,
            StageClass::Maintenance => self.heavy + offset,
        }
    }
}

/// Stage jobs (`kind`, priority offset) one asset of `kind` runs under `profile`.
///
/// Shared by the enqueue path and by the F3.10 requeue path so a quality reindex resets exactly the
/// job rows it is about to enqueue (never a stale job of another stage or model version).
fn stage_kinds(kind: AssetKind, profile: IngestProfile) -> &'static [(&'static str, i32)] {
    match kind {
        AssetKind::Photo if profile == IngestProfile::Full => &[
            (job_kinds::PROBE, STAGE_OFFSET_PROBE),
            (job_kinds::THUMB, STAGE_OFFSET_THUMB),
            (job_kinds::EMBED_VISUAL, STAGE_OFFSET_EMBED_VISUAL),
            (job_kinds::FACES, STAGE_OFFSET_FACE),
            (job_kinds::OCR, STAGE_OFFSET_OCR),
            (job_kinds::EMBED_TEXT, STAGE_OFFSET_EMBED_TEXT),
            (job_kinds::CAPTION, STAGE_OFFSET_CAPTION),
            (job_kinds::TAG, STAGE_OFFSET_TAG),
        ],
        AssetKind::Photo => &[
            (job_kinds::PROBE, STAGE_OFFSET_PROBE),
            (job_kinds::THUMB, STAGE_OFFSET_THUMB),
            (job_kinds::EMBED_VISUAL, STAGE_OFFSET_EMBED_VISUAL),
            (job_kinds::FACES, STAGE_OFFSET_FACE),
            (job_kinds::OCR, STAGE_OFFSET_OCR),
            (job_kinds::TAG, STAGE_OFFSET_TAG),
        ],
        AssetKind::Video if profile == IngestProfile::Full => &[
            (job_kinds::PROBE, STAGE_OFFSET_PROBE),
            (job_kinds::THUMB, STAGE_OFFSET_THUMB),
            (job_kinds::SCENE_DETECT, STAGE_OFFSET_SCENE),
            (job_kinds::KEYFRAMES, STAGE_OFFSET_KEYFRAMES),
            (job_kinds::FACES, STAGE_OFFSET_FACE),
            (job_kinds::OCR, STAGE_OFFSET_OCR),
            (job_kinds::VAD, STAGE_OFFSET_VAD),
            (job_kinds::ASR, STAGE_OFFSET_ASR),
            (job_kinds::EMBED_VISUAL, STAGE_OFFSET_EMBED_VISUAL),
            (job_kinds::EMBED_AUDIO, STAGE_OFFSET_EMBED_AUDIO),
            (job_kinds::EMBED_TEXT, STAGE_OFFSET_EMBED_TEXT),
            (job_kinds::CAPTION, STAGE_OFFSET_CAPTION),
            (job_kinds::TAG, STAGE_OFFSET_TAG),
        ],
        AssetKind::Video => &[
            (job_kinds::PROBE, STAGE_OFFSET_PROBE),
            (job_kinds::THUMB, STAGE_OFFSET_THUMB),
            (job_kinds::SCENE_DETECT, STAGE_OFFSET_SCENE),
            (job_kinds::KEYFRAMES, STAGE_OFFSET_KEYFRAMES),
            (job_kinds::OCR, STAGE_OFFSET_OCR),
            (job_kinds::VAD, STAGE_OFFSET_VAD),
            (job_kinds::ASR, STAGE_OFFSET_ASR),
            (job_kinds::EMBED_VISUAL, STAGE_OFFSET_EMBED_VISUAL),
            (job_kinds::EMBED_AUDIO, STAGE_OFFSET_EMBED_AUDIO),
            (job_kinds::EMBED_TEXT, STAGE_OFFSET_EMBED_TEXT),
            (job_kinds::TAG, STAGE_OFFSET_TAG),
        ],
        AssetKind::Audio => &[
            (job_kinds::PROBE, STAGE_OFFSET_PROBE),
            (job_kinds::THUMB, STAGE_OFFSET_THUMB),
            (job_kinds::VAD, STAGE_OFFSET_VAD),
            (job_kinds::ASR, STAGE_OFFSET_ASR),
            (job_kinds::EMBED_AUDIO, STAGE_OFFSET_EMBED_AUDIO),
            (job_kinds::EMBED_TEXT, STAGE_OFFSET_EMBED_TEXT),
        ],
        AssetKind::Other => &[],
    }
}

/// Orchestrates directory scanning, D9 incremental reconciliation, crash recovery, and
/// multimodal AI/media pipeline execution.
pub struct IngestOrchestrator {
    db: DbHandle,
    vec_index: Arc<SqliteVecIndex>,
    config: IngestConfig,
    /// Explicit building generation for vector writes; `None` writes to the published generation.
    target_generation: Option<i64>,
    worker_id: String,
    probe: DefaultMediaProbe,
    thumb: DefaultThumbnailer,
    scene_detector: FfmpegSceneDetector,
    video_decoder: FfmpegVideoDecoder,
    embedder: Arc<EmbeddingGemma2Embedder>,
    vad: SileroVadDetector,
    transcriber: ParakeetTranscriber,
    ocr: PpOcrRecognizer,
    face_detector: ScrfdFaceDetector,
    face_encoder: ArcFaceEncoder,
    /// Hybrid open-vocabulary tagger + real Florence-2 captioner (F3.3/F3.5).
    captioner: UncensoredCaptioner,
    volume_provider: WindowsVolumeProvider,
    /// Shared model manager, used only to read the active execution provider of each stage.
    manager: Arc<uv_ml::OrtModelManager>,
}

impl IngestOrchestrator {
    /// Job kinds owned by a generation-scoped vector rebuild.
    ///
    /// Maintenance, OCR/ASR, captions, tags and face detection are deliberately absent: their
    /// artifacts are shared across index generations and must not be touched by a vectors-only run.
    pub const VECTOR_JOB_KINDS: [&'static str; 3] = [
        job_kinds::EMBED_VISUAL,
        job_kinds::EMBED_AUDIO,
        job_kinds::EMBED_TEXT,
    ];

    /// Creates an orchestrator backed by `db` and `vec_index` with a default model manager.
    pub fn new(db: DbHandle, vec_index: Arc<SqliteVecIndex>, config: IngestConfig) -> Self {
        let manager = Arc::new(uv_ml::OrtModelManager::from_default_models(
            uv_ml::ModelManagerConfig::default(),
        ));
        Self::with_model_manager(db, vec_index, config, manager)
    }

    /// Creates an orchestrator that shares `manager` with its caller.
    ///
    /// F2.8: the app already owns a configured [`uv_ml::OrtModelManager`] (provider, thread budget,
    /// load policy). Reusing it keeps ingestion under the same policy as the rest of the app instead
    /// of silently falling back to the default `DeterministicFallback` manager.
    pub fn with_model_manager(
        db: DbHandle,
        vec_index: Arc<SqliteVecIndex>,
        config: IngestConfig,
        manager: Arc<uv_ml::OrtModelManager>,
    ) -> Self {
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let captioner = UncensoredCaptioner::new(Arc::clone(&manager), Arc::clone(&embedder));
        Self {
            db,
            vec_index,
            config,
            target_generation: None,
            worker_id: "uv-ingest-worker-1".to_owned(),
            probe: DefaultMediaProbe::new(),
            thumb: DefaultThumbnailer::new(),
            scene_detector: FfmpegSceneDetector::new(),
            video_decoder: FfmpegVideoDecoder::new(),
            embedder,
            vad: SileroVadDetector::new(Arc::clone(&manager)),
            transcriber: ParakeetTranscriber::new(Arc::clone(&manager)),
            ocr: PpOcrRecognizer::new(Arc::clone(&manager)),
            face_detector: ScrfdFaceDetector::new(Arc::clone(&manager)),
            face_encoder: ArcFaceEncoder::new(Arc::clone(&manager)),
            captioner,
            volume_provider: WindowsVolumeProvider::new(),
            manager,
        }
    }

    /// Selects an explicit building generation for every vector write made by this orchestrator.
    ///
    /// `None` preserves incremental ingest behavior: vectors are written to the currently published
    /// generation. This method does not start, publish, or abandon a generation; the caller owns that
    /// lifecycle.
    pub fn with_target_generation(mut self, target_generation: Option<i64>) -> Self {
        self.target_generation = target_generation;
        self
    }

    /// Explicit vector-write generation, or `None` for the published-generation default.
    pub fn target_generation(&self) -> Option<i64> {
        self.target_generation
    }

    pub fn db(&self) -> &DbHandle {
        &self.db
    }

    pub fn vec_index(&self) -> &Arc<SqliteVecIndex> {
        &self.vec_index
    }

    pub fn config(&self) -> &IngestConfig {
        &self.config
    }

    /// Routes every ingest upsert through the same explicit generation selection.
    fn upsert_vectors(&self, items: &[(&VectorItem, Option<&[f32]>)]) -> Result<(), UvError> {
        self.vec_index
            .upsert_with_full_blobs_in_generation(self.target_generation, items)?;
        Ok(())
    }

    /// Requeues any `running` jobs whose worker lease expired prior to `now_unix_ms()`.
    pub fn recover_expired_leases(&self) -> Result<usize, UvError> {
        let now_ms = now_unix_ms();
        self.db
            .write_bulk(move |conn| JobQueue::recover_expired_leases(conn, now_ms))
    }

    /// Re-queues every `running` job when a library is opened (single-instance startup).
    pub fn recover_orphaned_leases(&self) -> Result<usize, UvError> {
        self.db
            .write_bulk(|conn| JobQueue::recover_orphaned_running(conn))
    }

    /// Resolves (or registers a deterministic fallback) [`VolumeRecord`] for `root`.
    pub fn ensure_volume_for_root(&self, root: &Path) -> Result<String, UvError> {
        let now_ms = now_unix_ms();
        let record = match self.volume_provider.identify(root) {
            Ok(info) => VolumeRecord {
                id: info.id,
                label: info.label,
                kind: info.kind,
                serial: info.serial,
                mount_path: info.mount_path.map(|p| p.to_string_lossy().into_owned()),
                fs: info.fs,
                total_bytes: info
                    .total_bytes
                    .map(|v| i64::try_from(v).unwrap_or(i64::MAX)),
                free_bytes: info
                    .free_bytes
                    .map(|v| i64::try_from(v).unwrap_or(i64::MAX)),
                last_seen_at: Some(now_ms),
                state: info.state,
            },
            Err(_) => {
                let canon = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
                let digest = blake3::hash(canon.to_string_lossy().as_bytes());
                let guid = format!("uv-local-{}", &digest.to_hex()[..16]);
                VolumeRecord {
                    id: guid,
                    label: root
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "local".to_owned()),
                    kind: VolumeKind::Fixed,
                    serial: None,
                    mount_path: Some(canon.to_string_lossy().into_owned()),
                    fs: None,
                    total_bytes: None,
                    free_bytes: None,
                    last_seen_at: Some(now_ms),
                    state: VolumeState::Online,
                }
            }
        };

        let vol_id = record.id.clone();
        self.db
            .write_bulk(move |conn| VolumeRepo::upsert(conn, &record))?;
        Ok(vol_id)
    }

    /// Runs full crash recovery, directory scan, D9 incremental reconciliation, and job execution
    /// over `root`.
    pub fn ingest_root(
        &self,
        root: &Path,
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
    ) -> Result<IngestStats, UvError> {
        let volume_id = self.ensure_volume_for_root(root)?;
        self.ingest_root_on_volume(root, &volume_id, cancel, progress)
    }

    /// Same pipeline as [`Self::ingest_root`] against a caller-registered `volume_id`.
    ///
    /// F2.8: the app addresses assets by `root:<path>` volume ids (the same ids its `library.db`
    /// store writes), so both writers must agree on the volume instead of the orchestrator
    /// registering an OS volume (`win-vol-*`) and creating a second row for the same file. The
    /// caller is responsible for the `volumes` row existing (see `CatalogDbStore`).
    pub fn ingest_root_on_volume(
        &self,
        root: &Path,
        volume_id: &str,
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
    ) -> Result<IngestStats, UvError> {
        cancel.check()?;
        std::fs::create_dir_all(&self.config.cache_dir)?;

        let mut stats = IngestStats {
            leases_recovered: self.recover_expired_leases()?,
            ..IngestStats::default()
        };

        let volume_id = volume_id.to_owned();
        let discovered = scan_directory(root, cancel)?;
        stats.scanned = discovered.len();

        let existing = self.load_assets_for_volume(&volume_id)?;
        let mut by_rel_path: HashMap<String, AssetRecord> = existing
            .iter()
            .map(|a| (a.rel_path.clone(), a.clone()))
            .collect();
        let seen_rel_paths: HashSet<String> =
            discovered.iter().map(|f| f.rel_path.clone()).collect();
        let mut claimed_ids: HashSet<AssetId> = HashSet::new();
        let mut pending_unmatched: Vec<DiscoveredFile> = Vec::new();
        let mut touched_assets: Vec<(AssetId, PathBuf, String)> = Vec::new();

        // Pass A: exact rel_path matches (fast skip when size + mtime match).
        for file in discovered {
            cancel.check()?;
            if let Some(rec) = by_rel_path.get(&file.rel_path).cloned() {
                claimed_ids.insert(rec.id);
                let same_meta = rec.size_bytes == file.size_bytes && rec.mtime_ns == file.mtime_ns;
                if same_meta && rec.status == AssetStatus::Ready {
                    stats.skipped_unchanged += 1;
                    continue;
                }
                if same_meta && rec.status == AssetStatus::Missing {
                    let asset_id = rec.id;
                    let now_ms = now_unix_ms();
                    self.db.write_bulk(move |conn| {
                        AssetRepo::set_status(conn, asset_id, AssetStatus::Ready, None, now_ms)
                    })?;
                    stats.restored += 1;
                    stats.skipped_unchanged += 1;
                    continue;
                }

                let qhash = quick_hash(&file.abs_path)?;
                if rec.quick_hash.as_deref() == Some(qhash.as_slice())
                    && rec.status == AssetStatus::Ready
                {
                    self.update_asset_stat_metadata(
                        rec.id,
                        file.size_bytes,
                        file.mtime_ns,
                        &qhash,
                    )?;
                    stats.skipped_unchanged += 1;
                    continue;
                }

                let chash = content_hash(&file.abs_path)?;
                if rec.content_hash.as_deref() == Some(chash.as_slice()) {
                    if rec.status == AssetStatus::Ready {
                        self.update_asset_stat_metadata(
                            rec.id,
                            file.size_bytes,
                            file.mtime_ns,
                            &qhash,
                        )?;
                        stats.skipped_unchanged += 1;
                        continue;
                    }
                    if rec.status == AssetStatus::Missing {
                        let asset_id = rec.id;
                        let now_ms = now_unix_ms();
                        self.update_asset_stat_metadata(
                            asset_id,
                            file.size_bytes,
                            file.mtime_ns,
                            &qhash,
                        )?;
                        self.db.write_bulk(move |conn| {
                            AssetRepo::set_status(conn, asset_id, AssetStatus::Ready, None, now_ms)
                        })?;
                        stats.restored += 1;
                        stats.skipped_unchanged += 1;
                        continue;
                    }
                }

                // Content genuinely changed -> invalidate old derivatives/vectors and re-enqueue.
                self.invalidate_asset_artifacts(rec.id)?;
                let asset_id = self.upsert_asset_record(
                    &volume_id,
                    &file,
                    &qhash,
                    &chash,
                    AssetStatus::Pending,
                )?;
                // The upsert writes defaults; a content change must not discard the user's edits.
                self.preserve_user_fields(asset_id, &rec)?;
                let enq = self.enqueue_stages_for_asset(
                    asset_id,
                    &volume_id,
                    file.kind,
                    &chash,
                    StagePriority::SCAN,
                )?;
                stats.jobs_enqueued += enq;
                stats.modified += 1;
                touched_assets.push((asset_id, file.abs_path, file.rel_path));
            } else {
                pending_unmatched.push(file);
            }
        }

        // Pass B: newly discovered paths -> move/rename match vs brand-new asset.
        for file in pending_unmatched {
            cancel.check()?;
            let qhash = quick_hash(&file.abs_path)?;
            let chash = content_hash(&file.abs_path)?;
            let candidates = self.find_assets_by_content_hash(&chash)?;

            let moved_match = candidates
                .iter()
                .find(|old| {
                    old.volume_id == volume_id
                        && !seen_rel_paths.contains(&old.rel_path)
                        && !claimed_ids.contains(&old.id)
                })
                .cloned();

            if let Some(old) = moved_match {
                claimed_ids.insert(old.id);
                by_rel_path.remove(&old.rel_path);
                let now_ms = now_unix_ms();
                let new_rel = file.rel_path.clone();
                let new_name = file.file_name.clone();
                let new_ext = file.ext.clone();
                let new_size = file.size_bytes;
                let new_mtime = file.mtime_ns;
                let qh_clone = qhash.to_vec();
                let old_id = old.id;
                let was_missing = old.status == AssetStatus::Missing;
                let vol_clone = volume_id.clone();

                self.db.write_bulk(move |conn| {
                    AssetRepo::update_location(
                        conn,
                        old_id,
                        &vol_clone,
                        &new_rel,
                        &new_name,
                        now_ms,
                    )?;
                    conn.execute(
                        "UPDATE assets SET ext = ?2, size_bytes = ?3, mtime_ns = ?4, quick_hash = ?5, updated_at = ?6 WHERE id = ?1",
                        rusqlite::params![old_id, new_ext, new_size, new_mtime, qh_clone, now_ms],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                    if was_missing {
                        AssetRepo::set_status(conn, old_id, AssetStatus::Ready, None, now_ms)?;
                    }
                    AssetRepo::refresh_fts(conn, old_id)
                })?;

                stats.moved_or_renamed += 1;
            } else if let Some(canonical) = candidates
                .into_iter()
                .find(|old| old.status == AssetStatus::Ready && old.kind == file.kind)
                .filter(|_| matches!(file.kind, AssetKind::Photo | AssetKind::Video))
            {
                // F6.12: an exact copy of a Ready photo/video is a first-class asset but does not
                // run any model. It resolves artifacts (frames, scenes, OCR, transcript, tags,
                // caption) from the canonical row through `duplicate_of`. Photos additionally get
                // their own visual vector so kNN search can return the copy; videos keep using the
                // canonical's frame vectors, which already produce the same media.
                let asset_id = self.upsert_asset_record(
                    &volume_id,
                    &file,
                    &qhash,
                    &chash,
                    AssetStatus::Ready,
                )?;
                let canonical_id = canonical.id;
                let now_ms = now_unix_ms();
                self.db.write_bulk(move |conn| {
                    AssetDuplicateRepo::set(conn, asset_id, canonical_id, now_ms)?;
                    AssetDuplicateRepo::clone_artifacts(conn, asset_id, canonical_id)
                })?;
                stats.duplicates_reused += 1;
                stats.added += 1;
                touched_assets.push((asset_id, file.abs_path, file.rel_path));
            } else {
                let asset_id = self.upsert_asset_record(
                    &volume_id,
                    &file,
                    &qhash,
                    &chash,
                    AssetStatus::Pending,
                )?;
                let enq = self.enqueue_stages_for_asset(
                    asset_id,
                    &volume_id,
                    file.kind,
                    &chash,
                    StagePriority::SCAN,
                )?;
                stats.jobs_enqueued += enq;
                stats.added += 1;
                touched_assets.push((asset_id, file.abs_path, file.rel_path));
            }
        }

        // Pass C: mark vanished assets on this volume as missing (preserving vectors & derivatives).
        for rec in existing {
            if !seen_rel_paths.contains(&rec.rel_path)
                && !claimed_ids.contains(&rec.id)
                && rec.status != AssetStatus::Missing
            {
                let asset_id = rec.id;
                let now_ms = now_unix_ms();
                self.db.write_bulk(move |conn| {
                    AssetRepo::set_status(conn, asset_id, AssetStatus::Missing, None, now_ms)
                })?;
                stats.missing_marked += 1;
            }
        }

        let mut path_map: HashMap<AssetId, PathBuf> = HashMap::new();
        for (aid, abs_path, _) in &touched_assets {
            path_map.insert(*aid, abs_path.clone());
        }

        self.drain_queue_for_root(root, &path_map, cancel, progress, &mut stats)?;
        if self.config.profile == IngestProfile::Full
            && (stats.added + stats.modified > 0 || stats.jobs_executed > 0)
        {
            self.organize_library()?;
        }
        Ok(stats)
    }

    /// Clusters detected faces by `vec_face` cosine similarity and updates `people`.
    pub fn cluster_faces(&self, opts: &FaceClusterOptions) -> Result<FaceClusterReport, UvError> {
        cluster_faces(&self.db, opts)
    }

    /// Detects exact (`content_hash`) and near (`phash` / `vec_visual`) duplicate groups.
    pub fn find_duplicates(&self, opts: &DuplicateOptions) -> Result<Vec<DuplicateGroup>, UvError> {
        let conn = self.db.read_conn()?;
        find_duplicates(&conn, opts)
    }

    /// Groups temporal burst sequences and selects the sharpest/highest-quality best shot.
    pub fn select_best_shots(&self, opts: &BestShotOptions) -> Result<Vec<BurstGroup>, UvError> {
        select_best_shots(&self.db, Some(&self.config.cache_dir), opts)
    }

    /// Runs all Section 5 library organization jobs (`cluster_faces`, `find_duplicates`, `select_best_shots`).
    pub fn organize_library(&self) -> Result<OrganizationReport, UvError> {
        let face_clusters = self.cluster_faces(&FaceClusterOptions::default())?;
        let duplicate_groups = self.find_duplicates(&DuplicateOptions::default())?;
        let burst_groups = self.select_best_shots(&BestShotOptions::default())?;
        Ok(OrganizationReport {
            face_clusters,
            duplicate_groups,
            burst_groups,
        })
    }

    /// Processes incremental filesystem [`WatchEvent`]s under `root` and drains resulting jobs.
    ///
    /// The volume is resolved through the OS volume provider. Callers that already registered a
    /// volume for `root` (the app uses `root:<path>` ids) must use
    /// [`Self::handle_watch_events_on_volume`] instead, or the batch would target a different
    /// `assets.volume_id` and miss every row.
    pub fn handle_watch_events(
        &self,
        root: &Path,
        events: &[WatchEvent],
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
    ) -> Result<IngestStats, UvError> {
        let volume_id = self.ensure_volume_for_root(root)?;
        self.handle_watch_events_on_volume(root, &volume_id, events, cancel, progress)
    }

    /// Processes incremental filesystem [`WatchEvent`]s under `root` against a caller-registered
    /// `volume_id` (F4.5).
    ///
    /// Only the paths in `events` are touched: create/modify re-enqueue that file, rename moves the
    /// existing row (`AssetRepo::update_location`, same asset id, no artifact reindex) and delete
    /// marks the row `Missing` (user notes/tags/ratings are preserved). Nothing else in the library
    /// is scanned, reindexed or re-marked.
    pub fn handle_watch_events_on_volume(
        &self,
        root: &Path,
        volume_id: &str,
        events: &[WatchEvent],
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
    ) -> Result<IngestStats, UvError> {
        cancel.check()?;
        let volume_id = volume_id.to_owned();
        let mut stats = IngestStats::default();
        let mut path_map = HashMap::new();

        for ev in events {
            cancel.check()?;
            match ev.kind {
                WatchEventKind::Created | WatchEventKind::Modified => {
                    if !ev.path.is_file() {
                        continue;
                    }
                    let Some(kind) = ev
                        .path
                        .extension()
                        .and_then(|e| e.to_str())
                        .and_then(classify_extension)
                    else {
                        continue;
                    };
                    let Ok(rel_path) = normalize_rel_path(root, &ev.path) else {
                        continue;
                    };
                    let meta = std::fs::metadata(&ev.path)?;
                    let mtime_ns = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
                        .unwrap_or(0);
                    let file_name = ev
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let ext = ev
                        .path
                        .extension()
                        .map(|e| e.to_string_lossy().to_ascii_lowercase());
                    let file = DiscoveredFile {
                        abs_path: ev.path.clone(),
                        rel_path: rel_path.clone(),
                        file_name,
                        ext,
                        kind,
                        size_bytes: i64::try_from(meta.len()).unwrap_or(i64::MAX),
                        mtime_ns,
                        ctime_ns: None,
                    };
                    let qhash = quick_hash(&ev.path)?;
                    let chash = content_hash(&ev.path)?;

                    let existing = {
                        let conn = self.db.read_conn()?;
                        AssetRepo::get_by_path(&conn, &volume_id, &rel_path)?
                    };

                    if let Some(rec) = existing.as_ref() {
                        if rec.content_hash.as_deref() == Some(chash.as_slice())
                            && rec.status == AssetStatus::Ready
                        {
                            self.update_asset_stat_metadata(
                                rec.id,
                                file.size_bytes,
                                file.mtime_ns,
                                &qhash,
                            )?;
                            stats.skipped_unchanged += 1;
                            continue;
                        }
                        self.invalidate_asset_artifacts(rec.id)?;
                        stats.modified += 1;
                    } else if let Some(moved) =
                        self.find_moved_candidate(&volume_id, root, &chash)?
                    {
                        // A move can reach the watcher split across polls (Removed at the old path,
                        // Created at the new one) instead of as a single rename. Reusing the row by
                        // content hash keeps the asset id and skips reindexing the artifacts.
                        let now_ms = now_unix_ms();
                        let moved_id = moved.id;
                        let new_rel = rel_path.clone();
                        let new_name = file.file_name.clone();
                        let new_ext = file.ext.clone();
                        let new_size = file.size_bytes;
                        let new_mtime = file.mtime_ns;
                        let qh_clone = qhash.to_vec();
                        let was_missing = moved.status == AssetStatus::Missing;
                        let vol_clone = volume_id.clone();
                        self.db.write_bulk(move |conn| {
                            AssetRepo::update_location(
                                conn,
                                moved_id,
                                &vol_clone,
                                &new_rel,
                                &new_name,
                                now_ms,
                            )?;
                            conn.execute(
                                "UPDATE assets SET ext = ?2, size_bytes = ?3, mtime_ns = ?4, quick_hash = ?5, updated_at = ?6 WHERE id = ?1",
                                rusqlite::params![
                                    moved_id, new_ext, new_size, new_mtime, qh_clone, now_ms
                                ],
                            )
                            .map_err(|e| UvError::Database(e.to_string()))?;
                            if was_missing {
                                AssetRepo::set_status(
                                    conn,
                                    moved_id,
                                    AssetStatus::Ready,
                                    None,
                                    now_ms,
                                )?;
                            }
                            AssetRepo::refresh_fts(conn, moved_id)
                        })?;
                        stats.moved_or_renamed += 1;
                        continue;
                    } else {
                        stats.added += 1;
                    }

                    let asset_id = self.upsert_asset_record(
                        &volume_id,
                        &file,
                        &qhash,
                        &chash,
                        AssetStatus::Pending,
                    )?;
                    if let Some(rec) = existing.as_ref() {
                        self.preserve_user_fields(asset_id, rec)?;
                    }
                    stats.jobs_enqueued += self.enqueue_stages_for_asset(
                        asset_id,
                        &volume_id,
                        kind,
                        &chash,
                        StagePriority::WATCH,
                    )?;
                    path_map.insert(asset_id, ev.path.clone());
                }
                WatchEventKind::Removed => {
                    let Ok(rel_path) = normalize_rel_path(root, &ev.path) else {
                        continue;
                    };
                    let existing = {
                        let conn = self.db.read_conn()?;
                        AssetRepo::get_by_path(&conn, &volume_id, &rel_path)?
                    };
                    if let Some(rec) = existing {
                        let now_ms = now_unix_ms();
                        self.db.write_bulk(move |conn| {
                            AssetRepo::set_status(conn, rec.id, AssetStatus::Missing, None, now_ms)
                        })?;
                        stats.missing_marked += 1;
                    }
                }
                WatchEventKind::Renamed => {
                    let Some(old_path) = ev.old_path.as_deref() else {
                        continue;
                    };
                    let (Ok(old_rel), Ok(new_rel)) = (
                        normalize_rel_path(root, old_path),
                        normalize_rel_path(root, &ev.path),
                    ) else {
                        continue;
                    };
                    let existing = {
                        let conn = self.db.read_conn()?;
                        AssetRepo::get_by_path(&conn, &volume_id, &old_rel)?
                    };
                    if let Some(rec) = existing {
                        let new_name = ev
                            .path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let now_ms = now_unix_ms();
                        let vol_clone = volume_id.clone();
                        self.db.write_bulk(move |conn| {
                            AssetRepo::update_location(
                                conn, rec.id, &vol_clone, &new_rel, &new_name, now_ms,
                            )?;
                            AssetRepo::refresh_fts(conn, rec.id)
                        })?;
                        stats.moved_or_renamed += 1;
                    }
                }
            }
        }

        self.drain_queue_for_root(root, &path_map, cancel, progress, &mut stats)?;
        if self.config.profile == IngestProfile::Full
            && (stats.added + stats.modified > 0 || stats.jobs_executed > 0)
        {
            self.organize_library()?;
        }
        Ok(stats)
    }

    /// Drains the runnable jobs of `root` with a bounded in-flight window (F4.1).
    ///
    /// The scheduler leases by [`StageClass`] (`Fast` before `Heavy` before `Maintenance`) and
    /// never keeps more than [`IngestConfig::inflight_window`] jobs running at once. Backpressure
    /// is a blocking `recv` on the completion channel: when the window is full the scheduler stops
    /// leasing and waits for a worker to finish instead of polling.
    ///
    /// Per-asset ordering is guaranteed by excluding every asset that already has a job in flight,
    /// so `probe`/`thumb`/`embed_visual` of an asset always finish before its `keyframes`/`ocr`/
    /// `caption`/`tag` jobs are leased. Library-wide maintenance jobs run alone, because they read
    /// and rewrite the rows the per-asset stages produce.
    pub fn drain_queue_for_root(
        &self,
        root: &Path,
        known_paths: &HashMap<AssetId, PathBuf>,
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
        stats: &mut IngestStats,
    ) -> Result<(), UvError> {
        self.drain_queue_internal(root, known_paths, None, cancel, progress, stats)
    }

    /// Drains only the selected vector jobs of `asset_ids` (UV2-104 vectors-only rebuild).
    ///
    /// Unlike [`Self::drain_queue_for_root`], this never leases library-wide maintenance or
    /// non-vector stages, even when they are queued for the same assets. `job_kinds` must be a
    /// non-empty subset of [`Self::VECTOR_JOB_KINDS`]; an empty asset selection is a successful
    /// no-op. The caller is responsible for restarting orphaned leases with
    /// [`Self::requeue_vector_artifacts`] before draining.
    ///
    /// A successful return proves that no `queued` or `running` job remains in the requested
    /// asset/kind scope. Jobs outside that scope are neither executed nor required to be quiescent.
    #[allow(clippy::too_many_arguments)] // API explícita intencional para o CLI vectors-only.
    pub fn drain_vector_queue_for_assets(
        &self,
        root: &Path,
        known_paths: &HashMap<AssetId, PathBuf>,
        asset_ids: &[AssetId],
        job_kinds: &[&str],
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
        stats: &mut IngestStats,
    ) -> Result<(), UvError> {
        let scope = DrainScope::for_vector_jobs(asset_ids, job_kinds)?;
        self.drain_queue_internal(root, known_paths, Some(scope), cancel, progress, stats)
    }

    /// Validates that no `queued` or `running` vector job remains in the selected scope.
    ///
    /// `job_kinds` must be a subset of [`Self::VECTOR_JOB_KINDS`]. Terminal jobs (`done`, `failed`,
    /// `skipped`, `cancelled`) and jobs outside `asset_ids` do not fail this postcondition.
    pub fn verify_vector_scope_drained(
        &self,
        asset_ids: &[AssetId],
        job_kinds: &[&str],
    ) -> Result<(), UvError> {
        let scope = DrainScope::for_vector_jobs(asset_ids, job_kinds)?;
        self.ensure_vector_scope_drained(&scope)
    }

    fn drain_queue_internal(
        &self,
        root: &Path,
        known_paths: &HashMap<AssetId, PathBuf>,
        scope: Option<DrainScope>,
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
        stats: &mut IngestStats,
    ) -> Result<(), UvError> {
        cancel.check()?;
        let window = self.config.inflight_window();
        let max_heavy = self.config.heavy_inflight_window();
        let total_hint = scope
            .as_ref()
            .map_or_else(|| known_paths.len(), |scope| scope.asset_ids.len())
            .max(1);
        let mut drain = DrainState {
            total_hint,
            ..DrainState::default()
        };
        let mut in_flight_assets: HashSet<AssetId> = HashSet::new();
        let mut in_flight = 0usize;
        let mut heavy_in_flight = 0usize;
        let mut max_in_flight = 0usize;
        let mut max_heavy_in_flight = 0usize;
        let mut fatal: Option<UvError> = None;

        let work = JobWorkQueue::new();
        let (report_tx, report_rx) = mpsc::channel::<JobReport>();

        std::thread::scope(|thread_scope| {
            for _ in 0..window {
                let worker = DrainWorker {
                    orchestrator: self,
                    cancel,
                    progress,
                    work: &work,
                    reports: report_tx.clone(),
                };
                thread_scope.spawn(move || worker.run());
            }
            drop(report_tx);

            loop {
                // Fill the window. Each iteration leases at most one job, always asking for the
                // next class in order, so eligible fast work is never overtaken by heavy work.
                while in_flight < window && !drain.cancelled && fatal.is_none() {
                    if cancel.is_cancelled() {
                        drain.cancelled = true;
                        break;
                    }
                    let allow_maintenance = in_flight == 0;
                    // F4.10: do not lease more heavy jobs than the GPU gate can run. The extra
                    // workers stay available for the fast pass instead of parking on the gate.
                    let allow_heavy = heavy_in_flight < max_heavy;
                    match self.lease_scheduled_job(
                        root,
                        known_paths,
                        scope.as_ref(),
                        &in_flight_assets,
                        allow_maintenance,
                        allow_heavy,
                        stats,
                    ) {
                        Ok(Some(scheduled)) => {
                            let maintenance = scheduled.class == StageClass::Maintenance;
                            if scheduled.class == StageClass::Heavy {
                                heavy_in_flight += 1;
                                max_heavy_in_flight = max_heavy_in_flight.max(heavy_in_flight);
                            }
                            if let Some(asset_id) = scheduled.job.asset_id {
                                in_flight_assets.insert(asset_id);
                            }
                            in_flight += 1;
                            max_in_flight = max_in_flight.max(in_flight);
                            work.push(scheduled);
                            // Maintenance runs alone: nothing else is leased next to it.
                            if maintenance {
                                break;
                            }
                        }
                        Ok(None) => break,
                        Err(err) => {
                            fatal = Some(err);
                            break;
                        }
                    }
                }

                if in_flight == 0 {
                    break;
                }

                // Backpressure: block until a worker finishes; no busy-wait.
                match report_rx.recv() {
                    Ok(report) => {
                        in_flight -= 1;
                        if report.class == StageClass::Heavy {
                            heavy_in_flight = heavy_in_flight.saturating_sub(1);
                        }
                        if let Some(asset_id) = report.asset_id {
                            in_flight_assets.remove(&asset_id);
                        }
                        if let Err(err) =
                            self.record_job_report(report, progress, stats, &mut drain)
                        {
                            fatal.get_or_insert(err);
                            drain.cancelled = true;
                        }
                    }
                    // Every worker is gone: nothing else can report.
                    Err(_) => break,
                }
            }

            work.close();
        });

        stats.max_inflight_observed = stats.max_inflight_observed.max(max_in_flight);
        stats.max_heavy_inflight_observed =
            stats.max_heavy_inflight_observed.max(max_heavy_in_flight);
        if let Some(err) = fatal {
            return Err(err);
        }
        if drain.cancelled {
            return Err(UvError::Cancelled);
        }
        if let Some(scope) = scope.as_ref() {
            self.ensure_vector_scope_drained(scope)?;
        }
        Ok(())
    }

    /// Leases the next job for the drain, skipping (and recording) unusable rows inline.
    ///
    /// Returns `Ok(None)` when no class has an eligible job: either the queue is empty or every
    /// remaining job belongs to an asset that is already in flight (the caller then waits for a
    /// completion instead of spinning).
    #[allow(clippy::too_many_arguments)] // O escopo explícito preserva o scheduler existente.
    fn lease_scheduled_job(
        &self,
        root: &Path,
        known_paths: &HashMap<AssetId, PathBuf>,
        scope: Option<&DrainScope>,
        in_flight_assets: &HashSet<AssetId>,
        allow_maintenance: bool,
        allow_heavy: bool,
        stats: &mut IngestStats,
    ) -> Result<Option<ScheduledJob>, UvError> {
        let mut excluded: Vec<AssetId> = in_flight_assets.iter().copied().collect();
        excluded.sort_unstable();

        loop {
            let mut leased: Option<(StageClass, JobRecord)> = None;
            for class in StageClass::ORDERED {
                if class == StageClass::Maintenance && !allow_maintenance {
                    continue;
                }
                if class == StageClass::Heavy && !allow_heavy {
                    continue;
                }
                let job = if let Some(scope) = scope {
                    self.lease_next_vector_job_in_class(scope, class, &excluded)?
                } else {
                    let now_ms = now_unix_ms();
                    let worker = self.worker_id.clone();
                    let lease_ms = self.config.lease_ms;
                    let excluded = excluded.clone();
                    self.db.write_bulk(move |conn| {
                        JobQueue::lease_next_in_class(
                            conn, &worker, class, &excluded, now_ms, lease_ms,
                        )
                    })?
                };
                if let Some(job) = job {
                    leased = Some((class, job));
                    break;
                }
            }
            let Some((class, job)) = leased else {
                return Ok(None);
            };

            let Some(asset_id) = job.asset_id else {
                // Library-wide maintenance job: the worker runs it alone.
                return Ok(Some(ScheduledJob {
                    job,
                    class,
                    asset: None,
                    abs_path: None,
                }));
            };

            let asset = {
                let conn = self.db.read_conn()?;
                AssetRepo::get_by_id(&conn, asset_id)?
            };
            let Some(asset) = asset else {
                let ts = now_unix_ms();
                let job_id = job.id;
                let kind = job.kind.clone();
                self.db.write_bulk(move |conn| {
                    JobQueue::mark_skipped(conn, job_id, "asset_not_found", ts)
                })?;
                stats.jobs_skipped += 1;
                stats.record_stage(&kind, class, StageOutcome::Skipped, 0);
                continue;
            };

            let abs_path = known_paths.get(&asset_id).cloned().unwrap_or_else(|| {
                // F3.10: a batch reindex drains jobs for several roots at once, so the fallback
                // must resolve the asset through its own volume instead of the caller's root.
                root_for_volume(&asset.volume_id).map_or_else(
                    || asset_abs_path(root, &asset.rel_path),
                    |volume_root| asset_abs_path(&volume_root, &asset.rel_path),
                )
            });

            if !abs_path.exists() {
                let ts = now_unix_ms();
                let job_id = job.id;
                let kind = job.kind.clone();
                self.db.write_bulk(move |conn| {
                    JobQueue::mark_skipped(conn, job_id, "file_missing", ts)
                })?;
                stats.jobs_skipped += 1;
                stats.record_stage(&kind, class, StageOutcome::Skipped, 0);
                continue;
            }

            return Ok(Some(ScheduledJob {
                job,
                class,
                asset: Some(asset),
                abs_path: Some(abs_path),
            }));
        }
    }

    /// Leases one vector job without consulting or blocking on non-vector stages.
    ///
    /// The regular scheduler postpones a video's visual embedding while scene/keyframe jobs are
    /// active. A vectors-only rebuild deliberately consumes the already published frames/scenes,
    /// so those excluded jobs must not become dependencies of this scoped drain.
    fn lease_next_vector_job_in_class(
        &self,
        scope: &DrainScope,
        class: StageClass,
        excluded_assets: &[AssetId],
    ) -> Result<Option<JobRecord>, UvError> {
        let kinds: Vec<String> = scope
            .job_kinds
            .iter()
            .filter(|kind| StageClass::of(kind.as_str()) == class)
            .cloned()
            .collect();
        if kinds.is_empty() || scope.asset_ids.is_empty() {
            return Ok(None);
        }

        let now_ms = now_unix_ms();
        let worker = self.worker_id.clone();
        let lease_ms = self.config.lease_ms;
        let asset_ids = scope.asset_ids.clone();
        let excluded = excluded_assets.to_vec();
        self.db.write_bulk(move |conn| {
            with_savepoint(conn, "vector_job_lease", || {
                // Chunk the asset filter to stay below SQLite's host-parameter limit on large
                // libraries. Each chunk contributes its best row; the comparison below preserves
                // one global stage/priority/id ordering across chunks.
                let mut best: Option<(i32, i64, i64)> = None;
                for asset_chunk in asset_ids.chunks(400) {
                    let mut args: Vec<rusqlite::types::Value> = Vec::new();
                    let kind_placeholders = kinds
                        .iter()
                        .map(|kind| {
                            args.push(rusqlite::types::Value::Text((*kind).to_owned()));
                            format!("?{}", args.len())
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    let asset_placeholders = asset_chunk
                        .iter()
                        .map(|asset_id| {
                            args.push(rusqlite::types::Value::Integer(*asset_id));
                            format!("?{}", args.len())
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    let excluded_filter = if excluded.is_empty() {
                        String::new()
                    } else {
                        let placeholders = excluded
                            .iter()
                            .map(|asset_id| {
                                args.push(rusqlite::types::Value::Integer(*asset_id));
                                format!("?{}", args.len())
                            })
                            .collect::<Vec<_>>()
                            .join(", ");
                        format!("AND asset_id NOT IN ({placeholders})")
                    };
                    let sql = format!(
                        "SELECT id,
                                CASE kind
                                  WHEN '{EMBED_VISUAL}' THEN 0
                                  WHEN '{EMBED_AUDIO}' THEN 1
                                  WHEN '{EMBED_TEXT}' THEN 2
                                  ELSE 3
                                END AS kind_rank,
                                priority
                         FROM jobs
                         WHERE state = 'queued'
                           AND kind IN ({kind_placeholders})
                           AND asset_id IN ({asset_placeholders})
                           {excluded_filter}
                         ORDER BY kind_rank ASC, priority ASC, id ASC
                         LIMIT 1",
                        EMBED_VISUAL = job_kinds::EMBED_VISUAL,
                        EMBED_AUDIO = job_kinds::EMBED_AUDIO,
                        EMBED_TEXT = job_kinds::EMBED_TEXT,
                    );
                    let row: Option<(i64, i32, i64)> = conn
                        .query_row(&sql, rusqlite::params_from_iter(args), |row| {
                            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                        })
                        .optional()
                        .map_err(|e| UvError::Database(e.to_string()))?;
                    let Some((job_id, kind_rank, priority)) = row else {
                        continue;
                    };
                    let candidate = (kind_rank, priority, job_id);
                    if best.is_none_or(|current| candidate < current) {
                        best = Some(candidate);
                    }
                }

                let Some((_, _, job_id)) = best else {
                    return Ok(None);
                };
                let updated = conn
                    .execute(
                        "UPDATE jobs
                         SET state = 'running', worker = ?2, lease_until = ?3,
                             started_at = COALESCE(started_at, ?4)
                         WHERE id = ?1 AND state = 'queued'",
                        rusqlite::params![job_id, worker, now_ms + lease_ms, now_ms],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                if updated == 0 {
                    return Ok(None);
                }
                JobRepo::get(conn, job_id)
            })
        })
    }

    /// Verifies the postcondition of a successful vectors-only drain.
    fn ensure_vector_scope_drained(&self, scope: &DrainScope) -> Result<(), UvError> {
        if scope.asset_ids.is_empty() || scope.job_kinds.is_empty() {
            return Ok(());
        }
        let conn = self.db.read_conn()?;
        let mut remaining = 0_i64;
        for asset_chunk in scope.asset_ids.chunks(400) {
            let mut args: Vec<rusqlite::types::Value> = scope
                .job_kinds
                .iter()
                .cloned()
                .map(rusqlite::types::Value::Text)
                .collect();
            let kind_placeholders = (1..=scope.job_kinds.len())
                .map(|index| format!("?{index}"))
                .collect::<Vec<_>>()
                .join(", ");
            let asset_placeholders = asset_chunk
                .iter()
                .map(|asset_id| {
                    args.push(rusqlite::types::Value::Integer(*asset_id));
                    format!("?{}", args.len())
                })
                .collect::<Vec<_>>()
                .join(", ");
            let count: i64 = conn
                .query_row(
                    &format!(
                        "SELECT COUNT(*) FROM jobs
                         WHERE state IN ('queued', 'running')
                           AND kind IN ({kind_placeholders})
                           AND asset_id IN ({asset_placeholders})"
                    ),
                    rusqlite::params_from_iter(args),
                    |row| row.get(0),
                )
                .map_err(|e| UvError::Database(e.to_string()))?;
            remaining += count;
        }
        if remaining != 0 {
            return Err(UvError::Database(format!(
                "vector drain left {remaining} queued/running job(s) in the selected asset/kind scope"
            )));
        }
        Ok(())
    }

    /// Executes one leased asset job and persists its final state (F4.1).
    ///
    /// Cancellation is not a failure (F4.7): the lease is released back to `queued` with the
    /// attempts untouched and the stage keeps no success evidence, so a resume continues from the
    /// same job instead of cancelling it or duplicating it.
    fn run_leased_job(
        &self,
        job: &JobRecord,
        asset: &AssetRecord,
        abs_path: &Path,
        cancel: &CancelToken,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        let res = self.execute_job(job, asset, abs_path, cancel, stats);
        let finish_ms = now_unix_ms();
        let asset_id = asset.id;
        let job_id = job.id;

        match res {
            Ok(JobOutcome::Done) => {
                let stage =
                    self.stage_record(asset_id, &job.kind, STAGE_STATUS_DONE, None, finish_ms);
                self.db.write_bulk(move |conn| {
                    JobQueue::mark_done(conn, job_id, None, finish_ms)?;
                    if let Some(record) = stage.as_ref() {
                        StageStatusRepo::upsert(conn, record)?;
                    }
                    Ok(())
                })?;
                self.finalize_asset_if_no_remaining_jobs(asset_id, finish_ms)?;
                Ok(JobOutcome::Done)
            }
            Ok(JobOutcome::Skipped(reason)) => {
                let stage = self.stage_record(
                    asset_id,
                    &job.kind,
                    STAGE_STATUS_SKIPPED,
                    Some(reason.clone()),
                    finish_ms,
                );
                let reason_for_db = reason.clone();
                self.db.write_bulk(move |conn| {
                    JobQueue::mark_skipped(conn, job_id, &reason_for_db, finish_ms)?;
                    if let Some(record) = stage.as_ref() {
                        StageStatusRepo::upsert(conn, record)?;
                    }
                    Ok(())
                })?;
                self.finalize_asset_if_no_remaining_jobs(asset_id, finish_ms)?;
                Ok(JobOutcome::Skipped(reason))
            }
            Err(UvError::Cancelled) => {
                let stage =
                    self.stage_record(asset_id, &job.kind, STAGE_STATUS_PENDING, None, finish_ms);
                self.db.write_bulk(move |conn| {
                    JobQueue::release_lease(conn, job_id)?;
                    if let Some(record) = stage.as_ref() {
                        StageStatusRepo::upsert(conn, record)?;
                    }
                    Ok(())
                })?;
                Err(UvError::Cancelled)
            }
            Err(err) => {
                let msg = err.to_string();
                let msg_clone = msg.clone();
                let stage = self.stage_record(
                    asset_id,
                    &job.kind,
                    STAGE_STATUS_FAILED,
                    Some(msg.clone()),
                    finish_ms,
                );
                let disp = self.db.write_bulk(move |conn| {
                    let disp = JobQueue::mark_failed(conn, job_id, &msg_clone, finish_ms, 0)?;
                    if let Some(record) = stage.as_ref() {
                        StageStatusRepo::upsert(conn, record)?;
                    }
                    Ok(disp)
                })?;
                if matches!(disp, RetryDisposition::Exhausted { .. }) {
                    let error = msg.clone();
                    self.db.write_bulk(move |conn| {
                        AssetRepo::set_status(
                            conn,
                            asset_id,
                            AssetStatus::Error,
                            Some(&error),
                            finish_ms,
                        )
                    })?;
                }
                Err(err)
            }
        }
    }

    /// Runs a library-wide maintenance job (`cluster_faces`, `find_duplicates`,
    /// `select_best_shots`) or skips a job that has no asset and no maintenance handler.
    fn run_maintenance_job(&self, job: &JobRecord) -> Result<JobOutcome, UvError> {
        let ts = now_unix_ms();
        let handled = match job.kind.as_str() {
            job_kinds::CLUSTER_FACES => {
                self.cluster_faces(&FaceClusterOptions::default())?;
                true
            }
            job_kinds::FIND_DUPLICATES => {
                self.find_duplicates(&DuplicateOptions::default())?;
                true
            }
            job_kinds::SELECT_BEST_SHOTS => {
                self.select_best_shots(&BestShotOptions::default())?;
                true
            }
            _ => false,
        };
        let job_id = job.id;
        if handled {
            self.db
                .write_bulk(move |conn| JobQueue::mark_done(conn, job_id, None, ts))?;
            Ok(JobOutcome::Done)
        } else {
            self.db.write_bulk(move |conn| {
                JobQueue::mark_skipped(conn, job_id, "missing_asset_id", ts)
            })?;
            Ok(JobOutcome::Skipped("missing_asset_id".to_owned()))
        }
    }

    /// Folds one worker report into the run totals, the metrics and the progress line (F4.1).
    ///
    /// A finished fast stage also checks whether the asset's fast pass is complete and, if so,
    /// emits [`PipelineEvent::AssetReady`] once (F4.2) — even when heavy stages are still queued.
    fn record_job_report(
        &self,
        report: JobReport,
        progress: Option<&dyn ProgressSink>,
        stats: &mut IngestStats,
        drain: &mut DrainState,
    ) -> Result<(), UvError> {
        stats.merge_job_counters(&report.stats);
        let elapsed_ms = u64::try_from(report.elapsed.as_millis()).unwrap_or(u64::MAX);
        let outcome = match &report.outcome {
            Ok(JobOutcome::Done) => StageOutcome::Done,
            Ok(JobOutcome::Skipped(_)) => StageOutcome::Skipped,
            Err(UvError::Cancelled) => StageOutcome::Cancelled,
            Err(_) => StageOutcome::Failed,
        };
        stats.record_stage(&report.kind, report.class, outcome, elapsed_ms);

        match &report.outcome {
            Ok(JobOutcome::Done) => {
                stats.jobs_executed += 1;
                if let Some(asset_id) = report.asset_id {
                    if drain.completed_assets.insert(asset_id)
                        && let Some(sink) = progress
                    {
                        let done = drain.completed_assets.len().min(drain.total_hint) as u64;
                        let message = progress_message(&report.rel_path, stats);
                        sink.report(done, drain.total_hint as u64, Some(&message));
                    }
                    self.signal_asset_ready(
                        report.class,
                        asset_id,
                        &report.rel_path,
                        &mut drain.ready_assets,
                        progress,
                    )?;
                }
            }
            Ok(JobOutcome::Skipped(_)) => {
                stats.jobs_skipped += 1;
                if let Some(asset_id) = report.asset_id {
                    self.signal_asset_ready(
                        report.class,
                        asset_id,
                        &report.rel_path,
                        &mut drain.ready_assets,
                        progress,
                    )?;
                }
            }
            Err(UvError::Cancelled) => {
                // The worker already released the lease; stop leasing new work and let the jobs
                // that are still running observe the same token.
                drain.cancelled = true;
            }
            Err(err) => {
                stats.jobs_failed += 1;
                stats
                    .failed_jobs
                    .push(format!("{}: {err}", report.rel_path));
            }
        }
        Ok(())
    }

    /// Emits [`PipelineEvent::AssetReady`] once per asset, when its fast pass is complete (F4.2).
    fn signal_asset_ready(
        &self,
        class: StageClass,
        asset_id: AssetId,
        rel_path: &str,
        ready_assets: &mut HashSet<AssetId>,
        progress: Option<&dyn ProgressSink>,
    ) -> Result<(), UvError> {
        if class != StageClass::Fast || ready_assets.contains(&asset_id) {
            return Ok(());
        }
        if !self.asset_fast_pass_complete(asset_id)? {
            return Ok(());
        }
        ready_assets.insert(asset_id);
        if let Some(sink) = progress {
            sink.pipeline_event(PipelineEvent::AssetReady {
                asset: asset_id,
                rel_path,
            });
        }
        Ok(())
    }

    /// Whether every fast job of `asset_id` reached a final state and a preview exists (F4.2).
    ///
    /// The preview is what the grid needs: `thumb256` for a photo/video, `poster` for a video
    /// without the thumbnailer and `waveform` for audio. The visual vector comes from the same fast
    /// pass, but a failed embedding must not keep an asset with a usable thumbnail out of the grid.
    fn asset_fast_pass_complete(&self, asset_id: AssetId) -> Result<bool, UvError> {
        let conn = self.db.read_conn()?;
        let pending: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM jobs
                 WHERE asset_id = ?1
                   AND kind IN ('probe', 'thumb', 'embed_visual')
                   AND state IN ('queued', 'running')",
                rusqlite::params![asset_id],
                |row| row.get(0),
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
        if pending > 0 {
            return Ok(false);
        }
        let previews: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM derivatives
                 WHERE asset_id = ?1 AND kind IN ('thumb256', 'poster', 'waveform')",
                rusqlite::params![asset_id],
                |row| row.get(0),
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(previews > 0)
    }

    /// Number of `queued`/`running` jobs belonging to assets of `volume_id`.
    pub fn pending_jobs_for_volume(&self, volume_id: &str) -> Result<usize, UvError> {
        let conn = self.db.read_conn()?;
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*)
                 FROM jobs j JOIN assets a ON a.id = j.asset_id
                 WHERE a.volume_id = ?1 AND j.state IN ('queued', 'running')",
                rusqlite::params![volume_id],
                |row| row.get(0),
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(usize::try_from(count).unwrap_or(usize::MAX))
    }

    /// Crash-recovery resume for `volume_id` (F2.8): recovers expired leases, then drains whatever
    /// is still `queued` for the volume without rescanning the directory.
    ///
    /// Used when a library is opened with pending work from a previous session. Returns
    /// immediately with `leases_recovered = 0` and nothing executed when the queue is empty.
    pub fn resume_pending_jobs(
        &self,
        root: &Path,
        volume_id: &str,
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
    ) -> Result<IngestStats, UvError> {
        cancel.check()?;
        std::fs::create_dir_all(&self.config.cache_dir)?;

        let mut stats = IngestStats {
            leases_recovered: self.recover_expired_leases()?,
            ..IngestStats::default()
        };
        if self.pending_jobs_for_volume(volume_id)? == 0 {
            return Ok(stats);
        }

        let mut path_map: HashMap<AssetId, PathBuf> = HashMap::new();
        for record in self.load_assets_for_volume(volume_id)? {
            path_map.insert(record.id, asset_abs_path(root, &record.rel_path));
        }

        self.drain_queue_for_root(root, &path_map, cancel, progress, &mut stats)?;
        if self.config.profile == IngestProfile::Full && stats.jobs_executed > 0 {
            self.organize_library()?;
        }
        Ok(stats)
    }

    /// F3.10: assets of the library a quality reindex can touch at all.
    ///
    /// Excludes `missing`/`ignored` rows and `other` media (no AI stage applies), so the report's
    /// `assets_total` denominator is honest.
    pub fn count_reindex_candidates(&self) -> Result<usize, UvError> {
        let conn = self.db.read_conn()?;
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM assets
                 WHERE status NOT IN ('missing', 'ignored') AND kind IN ('photo', 'video', 'audio')",
                [],
                |row| row.get(0),
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(usize::try_from(count).unwrap_or(usize::MAX))
    }

    /// F3.10: selects the assets of a batch quality reindex.
    ///
    /// `only_legacy` keeps assets whose AI evidence still needs work: any `legacy_unverified`,
    /// `failed` or `running` stage row, plus assets with no `done` stage at all (never indexed, e.g.
    /// a JSON import). Plain `pending` rows are **not** enough: `sync_stages` materializes a
    /// `pending` row for every stage a media kind does not run (scenes/asr/caption on a photo), so
    /// counting them would select the whole library forever. `limit` caps the run.
    pub fn select_reindex_candidates(
        &self,
        only_legacy: bool,
        limit: Option<usize>,
    ) -> Result<Vec<AssetRecord>, UvError> {
        let legacy_filter = if only_legacy {
            "
            AND (
              NOT EXISTS (
                SELECT 1 FROM asset_stage_status s
                WHERE s.asset_id = a.id AND s.status = 'done'
              )
              OR EXISTS (
                SELECT 1 FROM asset_stage_status s
                WHERE s.asset_id = a.id
                  AND s.status IN ('legacy_unverified', 'failed', 'running')
              )
            )
            "
        } else {
            ""
        };
        let limit_sql = limit
            .map(|value| format!(" LIMIT {}", value.max(1)))
            .unwrap_or_default();
        let sql = format!(
            "SELECT a.id FROM assets a
             WHERE a.status NOT IN ('missing', 'ignored')
               AND a.kind IN ('photo', 'video', 'audio')
               {legacy_filter}
             ORDER BY a.id ASC{limit_sql}"
        );

        let conn = self.db.read_conn()?;
        let ids: Vec<AssetId> = conn
            .prepare(&sql)
            .map_err(|e| UvError::Database(e.to_string()))?
            .query_map([], |row| row.get(0))
            .map_err(|e| UvError::Database(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| UvError::Database(e.to_string()))?;

        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(record) = AssetRepo::get_by_id(&conn, id)? {
                out.push(record);
            }
        }
        Ok(out)
    }

    /// F3.10: invalidates the AI artifacts of one asset and re-queues its stage jobs.
    ///
    /// Only AI artifacts are dropped (`vec_*`, OCR, transcript, faces, scenes, derivatives) plus
    /// the stage rows they back; the `assets` row is untouched, so rating, favorite, note and
    /// manual tags (`asset_tags`) survive. Previously finished job rows of the same stage kinds are
    /// reset to `queued` instead of duplicated, which keeps `(kind, input_key)` unique and makes the
    /// batch idempotent.
    pub fn requeue_asset_artifacts(&self, asset: &AssetRecord) -> Result<usize, UvError> {
        self.invalidate_asset_artifacts(asset.id)?;

        let asset_id = asset.id;
        let kinds: Vec<&'static str> = stage_kinds(asset.kind, self.config.profile)
            .iter()
            .map(|(kind, _)| *kind)
            .collect();
        self.db.write_bulk(move |conn| {
            for kind in &kinds {
                conn.execute(
                    "UPDATE jobs
                     SET state = 'queued', attempts = 0, worker = NULL, lease_until = NULL,
                         error = NULL, result_json = NULL, started_at = NULL, finished_at = NULL
                     WHERE asset_id = ?1 AND kind = ?2
                       AND state IN ('done', 'failed', 'skipped', 'cancelled')",
                    rusqlite::params![asset_id, *kind],
                )
                .map_err(|e| UvError::Database(e.to_string()))?;
            }
            Ok(())
        })?;

        let content_hash = asset.content_hash.clone().unwrap_or_default();
        self.enqueue_stages_for_asset(
            asset.id,
            &asset.volume_id,
            asset.kind,
            &content_hash,
            StagePriority::REINDEX,
        )
    }

    /// Requeues only visual/audio/text embedding jobs for an explicit target generation.
    ///
    /// Unlike [`Self::requeue_asset_artifacts`], this never invalidates the asset's non-vector
    /// artifacts: OCR, transcripts, faces, scenes, frames, and derivatives are left untouched. Only
    /// the vector spaces owned by the selected embedding jobs are cleared, and only in
    /// `target_generation`; published-generation vectors remain available to search.
    ///
    /// Embedding job rows are reset in place and missing ones are enqueued with the same
    /// `(kind, input_key)` identity, so repeated requeue/drain cycles do not duplicate jobs or
    /// generation vectors. `running`/leased embedding rows are restarted too, which recovers an
    /// interrupted vectors-only rebuild without touching another asset or a non-vector job. The
    /// caller owns draining the queue and the generation lifecycle.
    pub fn requeue_vector_artifacts(&self, asset: &AssetRecord) -> Result<usize, UvError> {
        let Some(generation) = self.target_generation else {
            return Err(UvError::InvalidInput(
                "embedding requeue requires an explicit target generation".to_owned(),
            ));
        };
        self.vec_index
            .with_conn(|conn| IndexGenerationRepo::ensure_building(conn, generation))?;

        let stages: Vec<(&'static str, i32)> = stage_kinds(asset.kind, self.config.profile)
            .iter()
            .copied()
            .filter(|(kind, _)| {
                matches!(
                    *kind,
                    job_kinds::EMBED_VISUAL | job_kinds::EMBED_AUDIO | job_kinds::EMBED_TEXT
                )
            })
            .collect();
        for (kind, _) in &stages {
            let space = match *kind {
                job_kinds::EMBED_VISUAL => Space::Visual,
                job_kinds::EMBED_AUDIO => Space::Audio,
                job_kinds::EMBED_TEXT => Space::Text,
                _ => continue,
            };
            self.delete_vectors_in_target_generation(asset.id, Some(space))?;
        }

        let asset_id = asset.id;
        let job_kinds: Vec<&'static str> = stages.iter().map(|(kind, _)| *kind).collect();
        self.db.write_bulk(move |conn| {
            for kind in &job_kinds {
                conn.execute(
                    "UPDATE jobs
                     SET state = 'queued', attempts = 0, worker = NULL, lease_until = NULL,
                         error = NULL, result_json = NULL, started_at = NULL, finished_at = NULL
                     WHERE asset_id = ?1 AND kind = ?2
                       AND state IN ('queued', 'running', 'done', 'failed', 'skipped', 'cancelled')",
                    rusqlite::params![asset_id, *kind],
                )
                .map_err(|e| UvError::Database(e.to_string()))?;
            }
            Ok(())
        })?;

        let content_hash = asset.content_hash.clone().unwrap_or_default();
        self.enqueue_stage_kinds_for_asset(
            asset.id,
            &asset.volume_id,
            &content_hash,
            &stages,
            StagePriority::REINDEX,
        )
    }

    /// Requeues/recover only vector jobs for the selected asset ids.
    ///
    /// This is the batch form of [`Self::requeue_vector_artifacts`] for CLI-style rebuilds: asset
    /// metadata is loaded from the database, duplicate ids are ignored, and `running`/leased vector
    /// jobs are restarted in place. Non-vector jobs and every unselected asset remain untouched.
    /// Returns the number of selected vector stages queued across all assets.
    pub fn requeue_vector_artifacts_for_assets(
        &self,
        asset_ids: &[AssetId],
    ) -> Result<usize, UvError> {
        let Some(generation) = self.target_generation else {
            return Err(UvError::InvalidInput(
                "embedding requeue requires an explicit target generation".to_owned(),
            ));
        };
        self.vec_index
            .with_conn(|conn| IndexGenerationRepo::ensure_building(conn, generation))?;

        let mut ids = asset_ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let mut assets = Vec::with_capacity(ids.len());
        {
            let conn = self.db.read_conn()?;
            for id in ids {
                let asset = AssetRepo::get_by_id(&conn, id)?.ok_or_else(|| {
                    UvError::InvalidInput(format!("vector requeue asset {id} not found"))
                })?;
                assets.push(asset);
            }
        }
        let mut queued = 0_usize;
        for asset in &assets {
            queued += self.requeue_vector_artifacts(asset)?;
        }
        Ok(queued)
    }

    /// F3.10: runs one batch quality reindex over `assets`.
    ///
    /// Each asset is invalidated and re-queued independently, so one broken file never aborts the
    /// batch. The queue is then drained once for the whole selection, with per-job failures
    /// collected in the report. Faces the user pinned (`locked_person`) are snapshotted before
    /// their rows are dropped and re-attached afterwards by bbox, so "rostos fixados" survive a
    /// full reindex even when the detector misses the face on the new pass.
    ///
    /// With an explicit [`Self::target_generation`], this is instead a vectors-only rebuild:
    /// shared OCR/transcript/faces/scenes/FTS artifacts are preserved, pinned faces are not
    /// snapshotted or restored, and post-reindex library organization is not run.
    pub fn reindex_assets(
        &self,
        assets: &[AssetRecord],
        total_assets: usize,
        cancel: &CancelToken,
        progress: Option<&dyn ProgressSink>,
    ) -> Result<ReindexBatchStats, UvError> {
        let mut stats = ReindexBatchStats {
            assets_total: total_assets,
            assets_selected: assets.len(),
            ..ReindexBatchStats::default()
        };
        let total = assets.len() as u64;
        let vectors_only = self.target_generation.is_some();
        let mut path_map: HashMap<AssetId, PathBuf> = HashMap::new();
        let mut locked_faces: HashMap<AssetId, Vec<LockedFaceSnapshot>> = HashMap::new();
        let mut requeued: Vec<AssetRecord> = Vec::new();

        for (index, asset) in assets.iter().enumerate() {
            if cancel.is_cancelled() {
                stats.cancelled = true;
                break;
            }
            let Some(root) = root_for_volume(&asset.volume_id) else {
                stats.assets_failed += 1;
                push_reindex_failure(
                    &mut stats.failures,
                    format!(
                        "{}: volume {} has no filesystem root",
                        asset.rel_path, asset.volume_id
                    ),
                );
                continue;
            };
            let abs_path = asset_abs_path(&root, &asset.rel_path);
            if !abs_path.is_file() {
                stats.assets_skipped += 1;
                continue;
            }
            if !vectors_only {
                match self.snapshot_locked_faces(asset.id) {
                    Ok(faces) if !faces.is_empty() => {
                        locked_faces.insert(asset.id, faces);
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::warn!(error = %err, asset = asset.id, "failed to snapshot pinned faces");
                    }
                }
            }
            let requeue = if vectors_only {
                self.requeue_vector_artifacts(asset)
            } else {
                self.requeue_asset_artifacts(asset)
            };
            match requeue {
                Ok(_) => {
                    path_map.insert(asset.id, abs_path);
                    requeued.push(asset.clone());
                }
                Err(err) => {
                    stats.assets_failed += 1;
                    push_reindex_failure(&mut stats.failures, format!("{}: {err}", asset.rel_path));
                }
            }
            if let Some(sink) = progress {
                sink.report((index + 1) as u64, total, Some(asset.rel_path.as_str()));
            }
        }

        if !stats.cancelled && !path_map.is_empty() {
            let mut ingest = IngestStats::default();
            let asset_ids: Vec<AssetId> = path_map.keys().copied().collect();
            let drain_result = if vectors_only {
                self.drain_vector_queue_for_assets(
                    Path::new(""),
                    &path_map,
                    &asset_ids,
                    &Self::VECTOR_JOB_KINDS,
                    cancel,
                    progress,
                    &mut ingest,
                )
            } else {
                self.drain_queue_for_root(Path::new(""), &path_map, cancel, progress, &mut ingest)
            };
            match drain_result {
                Ok(()) => {}
                Err(UvError::Cancelled) => stats.cancelled = true,
                Err(err) => {
                    push_reindex_failure(&mut stats.failures, format!("drain: {err}"));
                }
            }
            for failure in &ingest.failed_jobs {
                push_reindex_failure(&mut stats.failures, failure.clone());
            }
            let failed_assets: HashSet<&str> = ingest
                .failed_jobs
                .iter()
                .filter_map(|failure| failure.split_once(": ").map(|(rel, _)| rel))
                .collect();
            stats.assets_failed += failed_assets.len();
            stats.assets_reprocessed = requeued
                .iter()
                .filter(|asset| !failed_assets.contains(asset.rel_path.as_str()))
                .count();
        }

        if !stats.cancelled && !vectors_only {
            for (asset_id, faces) in &locked_faces {
                if let Err(err) = self.restore_locked_faces(*asset_id, faces) {
                    tracing::warn!(error = %err, asset = asset_id, "failed to restore pinned faces");
                }
            }
            // Faces were re-detected: re-cluster so the restored pins seed their people again.
            if self.config.profile == IngestProfile::Full
                && !requeued.is_empty()
                && let Err(err) = self.organize_library()
            {
                tracing::warn!(error = %err, "post-reindex organization failed");
            }
        }

        let ids: Vec<AssetId> = requeued.iter().map(|asset| asset.id).collect();
        stats.stages = self.stage_tallies(&ids)?;
        for tally in &stats.stages {
            for model in &tally.model_ids {
                if !stats.model_ids.contains(model) {
                    stats.model_ids.push(model.clone());
                }
            }
        }
        Ok(stats)
    }

    /// F3.10: per-stage coverage of `ids` after a reindex, with the model ids behind `done` rows.
    fn stage_tallies(&self, ids: &[AssetId]) -> Result<Vec<ReindexStageTally>, UvError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.db.read_conn()?;
        let mut by_stage: BTreeMap<String, ReindexStageTally> = BTreeMap::new();
        for chunk in ids.chunks(400) {
            let placeholders: Vec<String> = (1..=chunk.len()).map(|i| format!("?{i}")).collect();
            let sql = format!(
                "SELECT stage, status, model_id FROM asset_stage_status
                 WHERE asset_id IN ({})",
                placeholders.join(", ")
            );
            let mut stmt = conn
                .prepare(&sql)
                .map_err(|e| UvError::Database(e.to_string()))?;
            let rows = stmt
                .query_map(rusqlite::params_from_iter(chunk.iter().copied()), |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                    ))
                })
                .map_err(|e| UvError::Database(e.to_string()))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| UvError::Database(e.to_string()))?;
            for (stage, status, model_id) in rows {
                let tally = by_stage
                    .entry(stage.clone())
                    .or_insert_with(|| ReindexStageTally {
                        stage,
                        ..ReindexStageTally::default()
                    });
                match status.as_str() {
                    "done" => {
                        tally.done += 1;
                        if let Some(model) = model_id
                            && !model.is_empty()
                            && !tally.model_ids.contains(&model)
                        {
                            tally.model_ids.push(model);
                        }
                    }
                    "failed" => tally.failed += 1,
                    "skipped" => tally.skipped += 1,
                    _ => tally.pending += 1,
                }
            }
        }
        Ok(by_stage.into_values().collect())
    }

    /// F3.10: reads the pinned faces of `asset_id` (with their vectors) before they are dropped.
    fn snapshot_locked_faces(&self, asset_id: AssetId) -> Result<Vec<LockedFaceSnapshot>, UvError> {
        let conn = self.db.read_conn()?;
        let mut stmt = conn
            .prepare(
                "
                SELECT f.x1, f.y1, f.x2, f.y2, f.det_confidence, f.person_id, f.embedding_model,
                       vf.embedding, vm.dim
                FROM faces f
                LEFT JOIN vec_map vm
                  ON vm.space = 'face' AND vm.ref_kind = 'face' AND vm.ref_id = f.id
                LEFT JOIN vec_face vf ON vf.rowid = vm.vec_rowid
                WHERE f.asset_id = ?1 AND f.locked_person = 1 AND f.person_id IS NOT NULL
                ORDER BY f.id ASC
                ",
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(rusqlite::params![asset_id], |row| {
                let blob: Option<Vec<u8>> = row.get(7)?;
                let dim: Option<i64> = row.get(8)?;
                let embedding = match (blob, dim) {
                    (Some(blob), Some(dim)) if dim > 0 => {
                        uv_index::decode_stored_vector(&blob, usize::try_from(dim).unwrap_or(0))
                            .unwrap_or_default()
                    }
                    _ => Vec::new(),
                };
                Ok(LockedFaceSnapshot {
                    x1: row.get(0)?,
                    y1: row.get(1)?,
                    x2: row.get(2)?,
                    y2: row.get(3)?,
                    det_confidence: row.get(4)?,
                    person_id: row.get(5)?,
                    embedding_model: row.get(6)?,
                    embedding,
                })
            })
            .map_err(|e| UvError::Database(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(rows)
    }

    /// F3.10: re-attaches the pinned faces of `asset_id` after its faces were re-detected.
    ///
    /// A face whose bbox still matches a newly detected face (center within `0.15` normalized on
    /// both axes) is assigned back to its person and marked locked. A pinned face the detector
    /// missed this run is re-inserted exactly as it was, vector included, so a reindex never loses
    /// a user-confirmed identity.
    fn restore_locked_faces(
        &self,
        asset_id: AssetId,
        snapshots: &[LockedFaceSnapshot],
    ) -> Result<usize, UvError> {
        let current = {
            let conn = self.db.read_conn()?;
            PersonFaceRepo::list_faces_for_asset(&conn, asset_id)?
        };
        let mut used: HashSet<FaceId> = HashSet::new();
        let mut restored = 0_usize;

        for snapshot in snapshots {
            let cx = (snapshot.x1 + snapshot.x2) / 2.0;
            let cy = (snapshot.y1 + snapshot.y2) / 2.0;
            let best = current
                .iter()
                .filter(|face| !used.contains(&face.id))
                .map(|face| {
                    let fx = (face.x1 + face.x2) / 2.0;
                    let fy = (face.y1 + face.y2) / 2.0;
                    (face.id, (fx - cx).abs().max((fy - cy).abs()))
                })
                .filter(|(_, distance)| *distance < 0.15)
                .min_by(|a, b| a.1.total_cmp(&b.1));

            if let Some((face_id, _)) = best {
                used.insert(face_id);
                let person = snapshot.person_id;
                let now_ms = now_unix_ms();
                self.db.write_bulk(move |conn| {
                    conn.execute(
                        "UPDATE faces SET person_id = ?2, locked_person = 1 WHERE id = ?1",
                        rusqlite::params![face_id, person],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                    PersonFaceRepo::assign_face(conn, face_id, person, now_ms)?;
                    AssetRepo::refresh_fts(conn, asset_id)
                })?;
                restored += 1;
            } else {
                let face = NewFace {
                    asset_id,
                    scene_id: None,
                    frame_id: None,
                    ts_ms: None,
                    x1: snapshot.x1,
                    y1: snapshot.y1,
                    x2: snapshot.x2,
                    y2: snapshot.y2,
                    det_confidence: snapshot.det_confidence,
                    quality: None,
                    blur_score: None,
                    pose_yaw: None,
                    pose_pitch: None,
                    embedding_model: snapshot.embedding_model.clone(),
                    person_id: Some(snapshot.person_id),
                    cluster_id: None,
                    cluster_conf: None,
                    created_at: now_unix_ms(),
                };
                let face_id = self
                    .db
                    .write_bulk(move |conn| PersonFaceRepo::insert_face(conn, &face))?;
                self.db
                    .write_bulk(move |conn| PersonFaceRepo::set_face_locked(conn, face_id, true))?;
                let encoder_model = self.face_encoder.model_id();
                let vector_model = if snapshot.embedding_model == encoder_model.as_str()
                    || snapshot.embedding_model == model_ids::FACE_ARCFACE_R100.as_str()
                {
                    Some(encoder_model)
                } else {
                    // Unknown provenance: keep the pin but never attribute a vector to a model
                    // that did not produce it.
                    None
                };
                if let Some(model) = vector_model
                    && !snapshot.embedding.is_empty()
                {
                    let data: Vec<u8> = snapshot
                        .embedding
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect();
                    let item = VectorItem {
                        space: Space::Face,
                        model,
                        dim: snapshot.embedding.len(),
                        data,
                        ref_kind: RefKind::Face,
                        ref_id: Some(face_id),
                        asset: asset_id,
                        scene: None,
                        frame: None,
                        ts_ms: None,
                    };
                    let refs: Vec<(&VectorItem, Option<&[f32]>)> = vec![(&item, None)];
                    self.upsert_vectors(&refs)?;
                }
                self.db
                    .write_bulk(move |conn| AssetRepo::refresh_fts(conn, asset_id))?;
                restored += 1;
            }
        }
        Ok(restored)
    }

    fn execute_job(
        &self,
        job: &JobRecord,
        asset: &AssetRecord,
        abs_path: &Path,
        cancel: &CancelToken,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        let now_ms = now_unix_ms();
        let job_id = job.id;
        let worker = self.worker_id.clone();
        let lease_ms = self.config.lease_ms;
        let asset_id = asset.id;
        let running_stage = stage_for_job_kind(&job.kind).map(|stage| StageStatusRecord {
            asset_id,
            stage: stage.to_owned(),
            status: STAGE_STATUS_RUNNING.to_owned(),
            model_id: None,
            provider: None,
            mode: None,
            error: None,
            updated_at: now_ms,
        });
        self.db.write_bulk(move |conn| {
            JobQueue::renew_lease(conn, job_id, &worker, now_ms, lease_ms)?;
            if let Some(record) = running_stage.as_ref() {
                StageStatusRepo::upsert(conn, record)?;
            }
            Ok(())
        })?;

        match job.kind.as_str() {
            job_kinds::PROBE => self.run_probe_stage(asset, abs_path),
            job_kinds::THUMB => self.run_thumb_stage(asset, abs_path, stats),
            job_kinds::SCENE_DETECT => self.run_scene_detect_stage(asset, abs_path, cancel),
            job_kinds::KEYFRAMES => self.run_keyframes_stage(asset, abs_path, cancel, stats),
            job_kinds::VAD => self.run_vad_stage(asset, abs_path),
            job_kinds::ASR => self.run_asr_stage(asset, abs_path, cancel, stats),
            job_kinds::OCR => self.run_ocr_stage(asset, abs_path, cancel, stats),
            job_kinds::FACES => self.run_face_stage(asset, abs_path, stats),
            job_kinds::EMBED_VISUAL => self.run_embed_visual_stage(asset, abs_path, stats),
            job_kinds::EMBED_AUDIO => self.run_embed_audio_stage(asset, abs_path, stats),
            job_kinds::EMBED_TEXT => self.run_embed_text_stage(asset, stats),
            job_kinds::CAPTION => self.run_caption_stage(asset, abs_path, cancel, stats),
            job_kinds::TAG => self.run_tag_stage(asset, abs_path, stats),
            other => Ok(JobOutcome::Skipped(format!("unknown_job_kind:{other}"))),
        }
    }

    /// Builds the `asset_stage_status` row for `job_kind`, or `None` when the job has no stage.
    ///
    /// Provenance is only attached to `done` stages: `skipped`/`failed` carry the reason and no
    /// model/provider, and `pending` (cancelled) carries nothing because no evidence was produced.
    fn stage_record(
        &self,
        asset_id: AssetId,
        job_kind: &str,
        status: &str,
        error: Option<String>,
        now_ms: i64,
    ) -> Option<StageStatusRecord> {
        let stage = stage_for_job_kind(job_kind)?;
        let done = status == STAGE_STATUS_DONE;
        Some(StageStatusRecord {
            asset_id,
            stage: stage.to_owned(),
            status: status.to_owned(),
            model_id: done.then(|| self.stage_model_id(job_kind)),
            provider: done.then(|| self.stage_provider(job_kind)),
            mode: done.then(|| STAGE_MODE_LOCAL.to_owned()),
            error,
            updated_at: now_ms,
        })
    }

    /// Real model id backing `job_kind`, falling back to [`IngestConfig::model_version_tag`].
    ///
    /// The visual embedding uses the vision tower id (the same id the produced `vec_map` row
    /// carries), not [`Embedder::model_id`] (which reports the text tower).
    fn stage_model_id(&self, job_kind: &str) -> String {
        let model_id = match job_kind {
            job_kinds::EMBED_VISUAL => model_ids::EMBED_GEMMA2_VISION.to_string(),
            job_kinds::EMBED_TEXT => self.embedder.model_id().to_string(),
            job_kinds::FACES => self.face_detector.model_id().to_string(),
            job_kinds::OCR => self.ocr.model_id().to_string(),
            job_kinds::ASR => self.transcriber.model_id().to_string(),
            job_kinds::SCENE_DETECT | job_kinds::KEYFRAMES => SCENE_DETECTOR_MODEL.to_owned(),
            job_kinds::CAPTION => self.caption_model_id(),
            job_kinds::TAG => self.tagger_model_id(),
            _ => String::new(),
        };
        if model_id.is_empty() {
            self.config.model_version_tag.clone()
        } else {
            model_id
        }
    }

    /// Execution provider actually backing `job_kind`, read from the session of that model.
    ///
    /// F4.4: provenance comes from the ONNX session that really committed the stage's model,
    /// queried by manifest model id through [`uv_ml::OrtModelManager::runtime_inventory`] — never
    /// from a process-wide global. Non-ONNX stages (scene detection/keyframes via ffmpeg) report
    /// `ffmpeg`, and a model the manager has not loaded reports `unknown` instead of pretending to
    /// run on CPU.
    fn stage_provider(&self, job_kind: &str) -> String {
        let role = match job_kind {
            job_kinds::EMBED_VISUAL => Some(ModelRole::EmbedVision),
            job_kinds::EMBED_TEXT => Some(ModelRole::EmbedText),
            job_kinds::FACES => Some(ModelRole::Face),
            job_kinds::OCR => Some(ModelRole::Ocr),
            job_kinds::ASR => Some(ModelRole::Asr),
            job_kinds::CAPTION => Some(ModelRole::Vlm),
            job_kinds::TAG => Some(ModelRole::EmbedVision),
            _ => None,
        };
        let Some(role) = role else {
            return if matches!(job_kind, job_kinds::SCENE_DETECT | job_kinds::KEYFRAMES) {
                "ffmpeg".to_owned()
            } else {
                "unknown".to_owned()
            };
        };

        let model_ids: Vec<&str> = uv_ml::model_ids_for_role(role)
            .iter()
            .map(|id| id.0)
            .collect();
        let inventory = self.manager.runtime_inventory();
        let mut providers: Vec<&str> = inventory
            .iter()
            .filter(|info| model_ids.contains(&info.model_id.as_str()))
            .map(|info| info.provider.as_str())
            .collect();
        providers.sort_by_key(|provider| match *provider {
            "cuda" => 0,
            "directml" => 1,
            "cpu" => 2,
            _ => 3,
        });
        providers.dedup();
        if providers.is_empty() {
            "unknown".to_owned()
        } else {
            providers.join(" + ")
        }
    }

    fn run_probe_stage(&self, asset: &AssetRecord, abs_path: &Path) -> Result<JobOutcome, UvError> {
        let meta = self.probe.probe(abs_path)?;
        let phash = match asset.kind {
            AssetKind::Photo => Some(phash_file(abs_path)? as i64),
            _ => None,
        };
        let aspect = match (meta.width, meta.height) {
            (Some(w), Some(h)) if h > 0 => Some((w as f64) / (h as f64)),
            _ => None,
        };
        let now_ms = now_unix_ms();
        let asset_id = asset.id;
        let captured_src = meta
            .captured_at_ms
            .map(|_| CapturedSrc::Exif.as_str().to_owned());

        self.db.write_bulk(move |conn| {
            conn.execute(
                "
                UPDATE assets SET
                  mime = COALESCE(?2, mime),
                  width = COALESCE(?3, width),
                  height = COALESCE(?4, height),
                  duration_ms = COALESCE(?5, duration_ms),
                  orientation = COALESCE(?6, orientation),
                  rotation = COALESCE(?7, rotation),
                  has_audio = COALESCE(?8, has_audio),
                  captured_at = COALESCE(?9, captured_at),
                  captured_src = COALESCE(?10, captured_src),
                  gps_lat = COALESCE(?11, gps_lat),
                  gps_lon = COALESCE(?12, gps_lon),
                  gps_alt = COALESCE(?13, gps_alt),
                  camera_make = COALESCE(?14, camera_make),
                  camera_model = COALESCE(?15, camera_model),
                  lens = COALESCE(?16, lens),
                  iso = COALESCE(?17, iso),
                  f_number = COALESCE(?18, f_number),
                  exposure = COALESCE(?19, exposure),
                  focal_len = COALESCE(?20, focal_len),
                  codec_video = COALESCE(?21, codec_video),
                  codec_audio = COALESCE(?22, codec_audio),
                  fps = COALESCE(?23, fps),
                  bitrate_bps = COALESCE(?24, bitrate_bps),
                  color_primaries = COALESCE(?25, color_primaries),
                  hdr = COALESCE(?26, hdr),
                  phash = COALESCE(?27, phash),
                  aspect_ratio = COALESCE(?28, aspect_ratio),
                  updated_at = ?29
                WHERE id = ?1
                ",
                rusqlite::params![
                    asset_id,
                    meta.mime,
                    meta.width.map(|v| v as i32),
                    meta.height.map(|v| v as i32),
                    meta.duration_ms,
                    meta.orientation.map(|v| v as i32),
                    meta.rotation.map(|v| v as i32),
                    meta.has_audio.map(i64::from),
                    meta.captured_at_ms,
                    captured_src,
                    meta.gps_lat,
                    meta.gps_lon,
                    meta.gps_alt,
                    meta.camera_make,
                    meta.camera_model,
                    meta.lens,
                    meta.iso.map(|v| v as i32),
                    meta.f_number.map(|v| v as f64),
                    meta.exposure,
                    meta.focal_len.map(|v| v as f64),
                    meta.codec_video,
                    meta.codec_audio,
                    meta.fps.map(|v| v as f64),
                    meta.bitrate_bps
                        .map(|v| i64::try_from(v).unwrap_or(i64::MAX)),
                    meta.color_primaries,
                    meta.hdr.map(i64::from),
                    phash,
                    aspect,
                    now_ms,
                ],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            AssetRepo::refresh_fts(conn, asset_id)
        })?;

        Ok(JobOutcome::Done)
    }

    fn run_thumb_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        let chash = asset.content_hash.as_deref().unwrap_or(&[]);
        let hash16 = to_hash16(chash);
        let now_ms = now_unix_ms();
        // F4.7: `ts_ms` is NULL for photo derivatives and SQLite treats NULLs as distinct in
        // `UNIQUE (asset_id, kind, variant, ts_ms)`, so a re-executed thumb job would append a
        // second row. This stage owns these derivative kinds; replace them instead.
        let asset_id = asset.id;
        self.db.write_bulk(move |conn| {
            conn.execute(
                "DELETE FROM derivatives
                 WHERE asset_id = ?1
                   AND kind IN ('thumb256', 'thumb1024', 'poster', 'waveform')",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            Ok(())
        })?;

        match asset.kind {
            AssetKind::Photo => {
                let rel_256 =
                    content_addressed_rel_path(&hash16, ThumbVariant::Thumb256, None, "webp");
                let rel_1024 =
                    content_addressed_rel_path(&hash16, ThumbVariant::Thumb1024, None, "webp");
                let out_256 = self.config.cache_dir.join(&rel_256);
                let out_1024 = self.config.cache_dir.join(&rel_1024);

                let d256 = self.thumb.generate_with_details(
                    abs_path,
                    ThumbRequest {
                        variant: ThumbVariant::Thumb256,
                        max_edge_px: 256,
                        ts_ms: None,
                        out_path: out_256,
                    },
                )?;
                let d1024 = self.thumb.generate_with_details(
                    abs_path,
                    ThumbRequest {
                        variant: ThumbVariant::Thumb1024,
                        max_edge_px: 1024,
                        ts_ms: None,
                        out_path: out_1024,
                    },
                )?;

                let asset_id = asset.id;
                let dominant = d256.result.dominant_color.clone();
                let aspect = d256.aspect_ratio as f64;
                let phash = d256.phash as i64;
                let rel_256_str = rel_to_slash(&rel_256);
                let rel_1024_str = rel_to_slash(&rel_1024);

                self.db.write_bulk(move |conn| {
                    conn.execute(
                        "UPDATE assets SET dominant_color = COALESCE(?2, dominant_color), aspect_ratio = ?3, phash = COALESCE(phash, ?4), updated_at = ?5 WHERE id = ?1",
                        rusqlite::params![asset_id, dominant, aspect, phash, now_ms],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                    DerivativeRepo::upsert(
                        conn,
                        &NewDerivative {
                            asset_id,
                            kind: DerivativeKind::Thumb256,
                            variant: "256".to_owned(),
                            rel_path: rel_256_str,
                            width: Some(d256.result.width as i32),
                            height: Some(d256.result.height as i32),
                            ts_ms: None,
                            bytes: Some(i64::try_from(d256.result.bytes).unwrap_or(i64::MAX)),
                            created_at: now_ms,
                        },
                    )?;
                    DerivativeRepo::upsert(
                        conn,
                        &NewDerivative {
                            asset_id,
                            kind: DerivativeKind::Thumb1024,
                            variant: "1024".to_owned(),
                            rel_path: rel_1024_str,
                            width: Some(d1024.result.width as i32),
                            height: Some(d1024.result.height as i32),
                            ts_ms: None,
                            bytes: Some(i64::try_from(d1024.result.bytes).unwrap_or(i64::MAX)),
                            created_at: now_ms,
                        },
                    )?;
                    Ok(())
                })?;
                stats.thumbs_generated += 1;
                Ok(JobOutcome::Done)
            }
            AssetKind::Video => {
                let rel_256 =
                    content_addressed_rel_path(&hash16, ThumbVariant::Thumb256, Some(0), "webp");
                let rel_poster =
                    content_addressed_rel_path(&hash16, ThumbVariant::Thumb1024, Some(0), "webp");
                let out_256 = self.config.cache_dir.join(&rel_256);
                let out_poster = self.config.cache_dir.join(&rel_poster);

                if let (Ok(d256), Ok(d1024)) = (
                    self.thumb.generate_with_details(
                        abs_path,
                        ThumbRequest {
                            variant: ThumbVariant::Thumb256,
                            max_edge_px: 256,
                            ts_ms: Some(0),
                            out_path: out_256,
                        },
                    ),
                    self.thumb.generate_with_details(
                        abs_path,
                        ThumbRequest {
                            variant: ThumbVariant::Thumb1024,
                            max_edge_px: 1024,
                            ts_ms: Some(0),
                            out_path: out_poster,
                        },
                    ),
                ) {
                    let asset_id = asset.id;
                    let dominant = d256.result.dominant_color;
                    let aspect = d256.aspect_ratio as f64;
                    let rel_256_str = rel_to_slash(&rel_256);
                    let rel_poster_str = rel_to_slash(&rel_poster);
                    self.db.write_bulk(move |conn| {
                        conn.execute(
                            "UPDATE assets SET dominant_color = COALESCE(?2, dominant_color), aspect_ratio = ?3, updated_at = ?4 WHERE id = ?1",
                            rusqlite::params![asset_id, dominant, aspect, now_ms],
                        )
                        .map_err(|e| UvError::Database(e.to_string()))?;
                        DerivativeRepo::upsert(
                            conn,
                            &NewDerivative {
                                asset_id,
                                kind: DerivativeKind::Thumb256,
                                variant: "256".to_owned(),
                                rel_path: rel_256_str,
                                width: Some(d256.result.width as i32),
                                height: Some(d256.result.height as i32),
                                ts_ms: Some(0),
                                bytes: Some(i64::try_from(d256.result.bytes).unwrap_or(i64::MAX)),
                                created_at: now_ms,
                            },
                        )?;
                        DerivativeRepo::upsert(
                            conn,
                            &NewDerivative {
                                asset_id,
                                kind: DerivativeKind::Poster,
                                variant: "poster".to_owned(),
                                rel_path: rel_poster_str,
                                width: Some(d1024.result.width as i32),
                                height: Some(d1024.result.height as i32),
                                ts_ms: Some(0),
                                bytes: Some(i64::try_from(d1024.result.bytes).unwrap_or(i64::MAX)),
                                created_at: now_ms,
                            },
                        )?;
                        Ok(())
                    })?;
                    stats.thumbs_generated += 1;
                    return Ok(JobOutcome::Done);
                }

                // Fallback via VideoDecoder first frame.
                let mut session = self.video_decoder.open(abs_path)?;
                if let Some(frame) = session.next_frame()? {
                    let rgba = frame_ref_to_rgba(&frame)?;
                    let ts_ms = frame.ts_ms;
                    let rel = content_addressed_rel_path(
                        &hash16,
                        ThumbVariant::Thumb1024,
                        Some(ts_ms),
                        "png",
                    );
                    let out_path = self.config.cache_dir.join(&rel);
                    if let Some(parent) = out_path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    let img = image::RgbaImage::from_raw(rgba.width, rgba.height, rgba.data)
                        .ok_or_else(|| {
                            UvError::Media("invalid RGBA buffer from video frame".to_owned())
                        })?;
                    img.save(&out_path)
                        .map_err(|e| UvError::Media(format!("save video poster: {e}")))?;
                    let byte_size = std::fs::metadata(&out_path)?.len() as i64;
                    let asset_id = asset.id;
                    let w = rgba.width as i32;
                    let h = rgba.height as i32;
                    let rel_str = rel_to_slash(&rel);
                    self.db.write_bulk(move |conn| {
                        DerivativeRepo::upsert(
                            conn,
                            &NewDerivative {
                                asset_id,
                                kind: DerivativeKind::Poster,
                                variant: "poster".to_owned(),
                                rel_path: rel_str,
                                width: Some(w),
                                height: Some(h),
                                ts_ms: Some(ts_ms),
                                bytes: Some(byte_size),
                                created_at: now_ms,
                            },
                        )?;
                        Ok(())
                    })?;
                    stats.thumbs_generated += 1;
                }
                Ok(JobOutcome::Done)
            }
            AssetKind::Audio => {
                let samples = self.load_audio_samples(abs_path)?;
                let rel = PathBuf::from(format!(
                    "{}/{}/{}_waveform.png",
                    hex::encode(&hash16[0..1]),
                    hex::encode(&hash16[1..2]),
                    hex::encode(hash16)
                ));
                let out_path = self.config.cache_dir.join(&rel);
                let (w, h, dominant) = write_waveform_png(&samples, &out_path)?;
                let byte_size = std::fs::metadata(&out_path)?.len() as i64;
                let asset_id = asset.id;
                let aspect = (w as f64) / (h as f64);
                let rel_str = rel_to_slash(&rel);

                self.db.write_bulk(move |conn| {
                    conn.execute(
                        "UPDATE assets SET dominant_color = ?2, aspect_ratio = ?3, updated_at = ?4 WHERE id = ?1",
                        rusqlite::params![asset_id, dominant, aspect, now_ms],
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                    DerivativeRepo::upsert(
                        conn,
                        &NewDerivative {
                            asset_id,
                            kind: DerivativeKind::Waveform,
                            variant: "waveform".to_owned(),
                            rel_path: rel_str,
                            width: Some(w as i32),
                            height: Some(h as i32),
                            ts_ms: None,
                            bytes: Some(byte_size),
                            created_at: now_ms,
                        },
                    )?;
                    Ok(())
                })?;
                stats.thumbs_generated += 1;
                Ok(JobOutcome::Done)
            }
            AssetKind::Other => Ok(JobOutcome::Skipped("not_applicable".to_owned())),
        }
    }

    fn run_scene_detect_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        cancel: &CancelToken,
    ) -> Result<JobOutcome, UvError> {
        let opts = SceneOptions::default();
        let mut scenes = self
            .scene_detector
            .detect(abs_path, &opts, cancel)
            .unwrap_or_default();
        if scenes.is_empty() {
            let dur = asset.duration_ms.unwrap_or(1000).max(1);
            scenes.push(SceneSpan {
                seq: 0,
                start_ms: 0,
                end_ms: dur,
                keyframe_ts_ms: dur / 2,
                avg_motion: None,
                quality: Some(1.0),
            });
        }
        let new_scenes: Vec<NewScene> = scenes
            .into_iter()
            .map(|s| NewScene {
                seq: s.seq as i32,
                start_ms: s.start_ms,
                end_ms: s.end_ms,
                keyframe_ts_ms: s.keyframe_ts_ms,
                detector: "ffmpeg_scdet".to_owned(),
                threshold: Some(opts.threshold as f64),
                avg_motion: s.avg_motion.map(|v| v as f64),
                quality: s.quality.map(|v| v as f64),
            })
            .collect();
        let asset_id = asset.id;
        self.db.write_bulk(move |conn| {
            SceneRepo::upsert_batch(conn, asset_id, &new_scenes).map(|_| ())
        })?;
        Ok(JobOutcome::Done)
    }

    /// Samples video keyframes proportionally to the clip duration (F3.7).
    ///
    /// The policy is [`crate::KeyframePolicy`]: one keyframe every `keyframe_interval_ms`, at least
    /// `min_keyframes_per_video`, at most `max_keyframes_per_video` (absolute ceiling). Timestamps
    /// are planned over the detected `scenes` so the whole clip is covered — at least one frame per
    /// scene when the ceiling allows it, and no concentration at the beginning. Near-identical
    /// frames (pHash Hamming distance ≤ `phash_ocr_threshold`) are dropped **before** the expensive
    /// OCR/face stages, keeping one representative per visual group.
    fn run_keyframes_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        cancel: &CancelToken,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        let Ok(mut session) = self.video_decoder.open(abs_path) else {
            return Ok(JobOutcome::Skipped("video_decoder_unavailable".to_owned()));
        };
        let duration_ms = session.duration_ms().max(asset.duration_ms.unwrap_or(0));
        let scenes = self.load_scenes_for_asset(asset.id)?;
        let policy = self.config.keyframe_policy();
        let target = policy.target_count(duration_ms);
        let plan = plan_keyframe_timestamps(duration_ms, &scenes, policy);

        let chash = asset.content_hash.as_deref().unwrap_or(&[]);
        let hash16 = to_hash16(chash);
        let threshold = self.config.phash_ocr_threshold;
        let mut extracted: Vec<ExtractedKeyframe> = Vec::new();
        let mut kept_hashes: Vec<u64> = Vec::new();

        // F4.3: decode every planned keyframe in a single FFmpeg pass instead of one process per
        // timestamp. The decoder maps each requested timestamp to its nearest frame and keeps the
        // hardware-vs-software validation of F3.13, retrying once in software when needed.
        let planned_ts: Vec<TsMs> = {
            let mut ts: Vec<TsMs> = plan.iter().map(|(_, ts)| *ts).collect();
            ts.sort_unstable();
            ts.dedup();
            ts
        };
        let batch = match self.video_decoder.extract_frames_at(abs_path, &planned_ts) {
            Ok(frames) => Some(frames),
            Err(err) => {
                tracing::debug!(
                    path = %abs_path.display(),
                    error = %err,
                    "batched keyframe extraction failed; falling back to per-timestamp decode"
                );
                None
            }
        };

        for (scene_id, ts_ms) in &plan {
            cancel.check()?;
            let batched = batch.as_ref().and_then(|frames| {
                planned_ts
                    .binary_search(ts_ms)
                    .ok()
                    .and_then(|idx| frames[idx].as_ref())
            });
            let rgba = match batched {
                Some(rgba) => rgba.clone(),
                // The batched pass has no frame for this timestamp (VFR gap or a duration
                // mismatch): fall back to the per-timestamp path so a planned keyframe is never
                // silently dropped.
                None => match decode_frame_at(session.as_mut(), *ts_ms)? {
                    Some(rgba) => rgba,
                    None => continue,
                },
            };
            let phash = phash_from_rgba(&rgba)?;
            if kept_hashes
                .iter()
                .any(|kept| hamming_distance(*kept, phash) <= threshold)
            {
                stats.keyframes_deduplicated += 1;
                continue;
            }
            kept_hashes.push(phash);
            let (rel_path, bytes) = self.save_keyframe_png(&hash16, &rgba, *ts_ms)?;
            extracted.push(ExtractedKeyframe {
                scene_id: *scene_id,
                ts_ms: *ts_ms,
                phash: phash as i64,
                rel_path,
                bytes,
            });
        }

        // Seeking can be unsupported by a decoder backend; walk the stream instead. The same pHash
        // dedup applies so this path cannot reintroduce duplicate OCR/face work.
        if extracted.is_empty() {
            let _ = session.seek(0);
            while let Some(frame) = session.next_frame()? {
                if extracted.len() >= target {
                    break;
                }
                cancel.check()?;
                let rgba = frame_ref_to_rgba(&frame)?;
                let phash = phash_from_rgba(&rgba)?;
                if kept_hashes
                    .iter()
                    .any(|kept| hamming_distance(*kept, phash) <= threshold)
                {
                    stats.keyframes_deduplicated += 1;
                    continue;
                }
                kept_hashes.push(phash);
                let (rel_path, bytes) = self.save_keyframe_png(&hash16, &rgba, frame.ts_ms)?;
                extracted.push(ExtractedKeyframe {
                    scene_id: None,
                    ts_ms: frame.ts_ms,
                    phash: phash as i64,
                    rel_path,
                    bytes,
                });
            }
        }

        if extracted.is_empty() {
            return Ok(JobOutcome::Skipped("no_keyframes".to_owned()));
        }

        let now_ms = now_unix_ms();
        let asset_id = asset.id;
        let width_opt = asset.width;
        let height_opt = asset.height;
        self.db.write_bulk(move |conn| {
            for frame in extracted {
                let resolved_scene = match frame.scene_id {
                    Some(sid) => Some(sid),
                    None => SceneRepo::find_scene_at(conn, asset_id, frame.ts_ms)?,
                };
                FrameRepo::upsert(
                    conn,
                    &NewFrame {
                        asset_id,
                        scene_id: resolved_scene,
                        ts_ms: frame.ts_ms,
                        reason: FrameReason::Keyframe,
                        thumb_path: Some(frame.rel_path.clone()),
                        phash: Some(frame.phash),
                    },
                )?;
                DerivativeRepo::upsert(
                    conn,
                    &NewDerivative {
                        asset_id,
                        kind: DerivativeKind::Keyframe,
                        variant: format!("kf_{}", frame.ts_ms),
                        rel_path: frame.rel_path,
                        width: width_opt,
                        height: height_opt,
                        ts_ms: Some(frame.ts_ms),
                        bytes: Some(frame.bytes),
                        created_at: now_ms,
                    },
                )?;
            }
            Ok(())
        })?;

        Ok(JobOutcome::Done)
    }

    /// Writes a decoded keyframe as a content-addressed PNG and returns `(rel_path, bytes)`.
    fn save_keyframe_png(
        &self,
        hash16: &[u8; 16],
        rgba: &RgbaImage,
        ts_ms: TsMs,
    ) -> Result<(String, i64), UvError> {
        let rel = content_addressed_rel_path(hash16, ThumbVariant::Thumb1024, Some(ts_ms), "png");
        let out_path = self.config.cache_dir.join(&rel);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let buf = image::RgbaImage::from_raw(rgba.width, rgba.height, rgba.data.clone())
            .ok_or_else(|| {
                UvError::Media(format!(
                    "invalid RGBA keyframe buffer {}x{}",
                    rgba.width, rgba.height
                ))
            })?;
        buf.save(&out_path)
            .map_err(|e| UvError::Media(format!("save keyframe png: {e}")))?;
        let bytes = i64::try_from(std::fs::metadata(&out_path)?.len()).unwrap_or(i64::MAX);
        Ok((rel_to_slash(&rel), bytes))
    }

    fn run_vad_stage(&self, asset: &AssetRecord, abs_path: &Path) -> Result<JobOutcome, UvError> {
        let audio = self.load_audio_samples(abs_path)?;
        let _segments = self.vad.detect(&audio, &VadOptions::default())?;
        let _ = asset.id;
        Ok(JobOutcome::Done)
    }

    fn run_asr_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        cancel: &CancelToken,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        cancel.check()?;
        if !self.config.enable_transcribe {
            return Ok(JobOutcome::Skipped("transcribe_disabled".to_owned()));
        }
        let audio = self.load_audio_samples(abs_path)?;
        let speech = self.vad.detect(&audio, &VadOptions::default())?;
        if speech.is_empty() && audio.samples.is_empty() {
            return Ok(JobOutcome::Skipped("no_audio_samples".to_owned()));
        }
        self.clear_transcript(asset.id)?;
        let transcript =
            self.transcriber
                .transcribe(&audio, &TranscribeOptions::default(), &|_| {}, cancel)?;
        let now_ms = now_unix_ms();
        let asset_id = asset.id;
        let model_id = self.transcriber.model_id().to_owned();
        let lang = transcript.lang.clone();
        let seg_count = transcript.segments.len();

        self.db.write_bulk(move |conn| {
            for seg in transcript.segments {
                let words: Vec<NewTranscriptWord> = seg
                    .words
                    .into_iter()
                    .map(|w| NewTranscriptWord {
                        start_ms: w.start_ms,
                        end_ms: w.end_ms,
                        word: w.text,
                        prob: Some(w.prob as f64),
                    })
                    .collect();
                let scene_id = SceneRepo::find_scene_at(conn, asset_id, seg.start_ms)?;
                SearchRepo::insert_transcript_segment(
                    conn,
                    &NewTranscriptSegment {
                        asset_id,
                        scene_id,
                        start_ms: seg.start_ms,
                        end_ms: seg.end_ms,
                        text: seg.text,
                        lang: Some(lang.clone()),
                        speaker_label: None,
                        avg_logprob: None,
                        no_speech_prob: None,
                        model_id: model_id.to_string(),
                        created_at: now_ms,
                        words,
                    },
                )?;
            }
            Ok(())
        })?;
        stats.transcript_segments_written += seg_count;
        Ok(JobOutcome::Done)
    }

    fn run_ocr_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        cancel: &CancelToken,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        cancel.check()?;
        match asset.kind {
            AssetKind::Photo => {
                if !self.config.enable_photo_ocr {
                    return Ok(JobOutcome::Skipped("not_implemented_m0".to_owned()));
                }
                self.clear_ocr_blocks(asset.id)?;
                let img = image::open(abs_path)
                    .map_err(|e| UvError::Media(format!("open image for OCR: {e}")))?;
                let rgba = dynamic_to_rgba(&img);
                cancel.check()?;
                let lines = self.ocr.recognize(&rgba)?;
                self.persist_ocr_lines(asset.id, None, None, 0, &lines)?;
                stats.ocr_frames_processed += 1;
                Ok(JobOutcome::Done)
            }
            AssetKind::Video => {
                if !self.config.enable_video_ocr {
                    return Ok(JobOutcome::Skipped("not_implemented_m0".to_owned()));
                }
                let frames = self.load_frames_for_asset(asset.id)?;
                if frames.is_empty() {
                    return Ok(JobOutcome::Skipped("no_keyframes".to_owned()));
                }
                self.clear_ocr_blocks(asset.id)?;
                // OCR runs on every deduplicated keyframe; a frame that fails is recorded and the
                // rest of the video continues (F3.7).
                let mut prev_phash: Option<u64> = None;
                let mut processed = 0usize;
                let mut skipped_phash = 0usize;
                let mut first_error: Option<UvError> = None;
                for frame in frames {
                    cancel.check()?;
                    match self.ocr_keyframe(asset.id, &frame, prev_phash) {
                        Ok(KeyframeOutcome::Processed(phash)) => {
                            prev_phash = Some(phash);
                            processed += 1;
                        }
                        Ok(KeyframeOutcome::Duplicate) => skipped_phash += 1,
                        Ok(KeyframeOutcome::Unavailable) => {}
                        Err(UvError::Cancelled) => return Err(UvError::Cancelled),
                        Err(err) => {
                            tracing::warn!(
                                asset_id = asset.id,
                                ts_ms = frame.ts_ms,
                                error = %err,
                                "OCR failed for one keyframe; continuing with the rest of the video"
                            );
                            stats.video_frames_failed += 1;
                            first_error.get_or_insert(err);
                        }
                    }
                }
                stats.ocr_frames_processed += processed;
                stats.ocr_frames_skipped_phash += skipped_phash;
                if processed == 0
                    && let Some(err) = first_error
                {
                    return Err(err);
                }
                Ok(JobOutcome::Done)
            }
            AssetKind::Audio | AssetKind::Other => {
                Ok(JobOutcome::Skipped("not_applicable".to_owned()))
            }
        }
    }

    fn run_face_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        match asset.kind {
            AssetKind::Photo => {
                if !self.config.enable_photo_faces {
                    return Ok(JobOutcome::Skipped("not_implemented_m0".to_owned()));
                }
                let img = image::open(abs_path)
                    .map_err(|e| UvError::Media(format!("open image for face detection: {e}")))?;
                let rgba = dynamic_to_rgba(&img);
                let count = self.detect_and_store_faces(asset.id, &rgba, None, None, None)?;
                stats.faces_detected += count;
                Ok(JobOutcome::Done)
            }
            AssetKind::Video => {
                if self.config.profile != IngestProfile::Full || !self.config.enable_photo_faces {
                    return Ok(JobOutcome::Skipped("not_implemented_m0".to_owned()));
                }
                let frames = self.load_frames_for_asset(asset.id)?;
                if frames.is_empty() {
                    return Ok(JobOutcome::Skipped("no_keyframes".to_owned()));
                }
                // Face detection runs on every deduplicated keyframe; one failing frame does not
                // abort the video (F3.7).
                let mut processed = 0usize;
                let mut first_error: Option<UvError> = None;
                for frame in frames {
                    match self.face_keyframe(asset.id, &frame) {
                        Ok(Some(count)) => {
                            stats.faces_detected += count;
                            processed += 1;
                        }
                        Ok(None) => {}
                        Err(UvError::Cancelled) => return Err(UvError::Cancelled),
                        Err(err) => {
                            tracing::warn!(
                                asset_id = asset.id,
                                ts_ms = frame.ts_ms,
                                error = %err,
                                "face detection failed for one keyframe; continuing with the rest"
                            );
                            stats.video_frames_failed += 1;
                            first_error.get_or_insert(err);
                        }
                    }
                }
                if processed == 0
                    && let Some(err) = first_error
                {
                    return Err(err);
                }
                Ok(JobOutcome::Done)
            }
            AssetKind::Audio | AssetKind::Other => {
                Ok(JobOutcome::Skipped("not_applicable".to_owned()))
            }
        }
    }

    fn detect_and_store_faces(
        &self,
        asset_id: AssetId,
        rgba: &RgbaImage,
        scene_id: Option<SceneId>,
        frame_id: Option<FrameId>,
        ts_ms: Option<TsMs>,
    ) -> Result<usize, UvError> {
        let detections = self.face_detector.detect(rgba)?;
        if detections.is_empty() {
            return Ok(0);
        }

        let crops: Vec<RgbaImage> = detections
            .iter()
            .map(|d| crop_rgba(rgba, &d.bbox))
            .collect();
        let sharpness_metrics: Vec<(f64, f64)> = crops
            .iter()
            .map(compute_rgba_sharpness_and_quality)
            .collect();
        // F5.20: align each face with its 5 landmarks before ArcFace. `crop_rgba` alone is not an
        // ArcFace input: the model expects the canonical 112x112 template, and feeding raw crops
        // collapsed every identity into nearly the same vector.
        let embeddings = detections
            .iter()
            .map(|detection| self.face_encoder.embed_aligned_face(rgba, detection))
            .collect::<Result<Vec<_>, _>>()?;
        let now_ms = now_unix_ms();
        let emb_model = self.face_encoder.model_id().to_string();

        let face_ids = self.db.write_bulk(move |conn| {
            let mut ids = Vec::with_capacity(detections.len());
            for (det, (blur_score, quality)) in detections.into_iter().zip(sharpness_metrics) {
                let id = PersonFaceRepo::insert_face(
                    conn,
                    &NewFace {
                        asset_id,
                        scene_id,
                        frame_id,
                        ts_ms,
                        x1: det.bbox.x1 as f64,
                        y1: det.bbox.y1 as f64,
                        x2: det.bbox.x2 as f64,
                        y2: det.bbox.y2 as f64,
                        det_confidence: Some(det.confidence as f64),
                        quality: Some(quality),
                        blur_score: Some(blur_score),
                        pose_yaw: None,
                        pose_pitch: None,
                        embedding_model: emb_model.clone(),
                        person_id: None,
                        cluster_id: None,
                        cluster_conf: None,
                        created_at: now_ms,
                    },
                )?;
                ids.push(id);
            }
            Ok(ids)
        })?;

        let mut items = Vec::with_capacity(face_ids.len());
        for (face_id, emb) in face_ids.iter().zip(embeddings) {
            items.push(uv_core::VectorItem {
                space: emb.space,
                model: emb.model,
                dim: emb.dim,
                data: emb.data,
                ref_kind: RefKind::Face,
                ref_id: Some(*face_id),
                asset: asset_id,
                scene: scene_id,
                frame: frame_id,
                ts_ms,
            });
        }
        let refs: Vec<(&uv_core::VectorItem, Option<&[f32]>)> =
            items.iter().map(|i| (i, None)).collect();
        self.upsert_vectors(&refs)?;
        Ok(face_ids.len())
    }

    /// Loads one cached keyframe image, or `None` when the file is no longer in the cache.
    fn load_keyframe_image(&self, frame: &FrameRow) -> Result<Option<RgbaImage>, UvError> {
        let Some(rel_path) = frame.thumb_path.as_deref() else {
            return Ok(None);
        };
        let full_path = self
            .config
            .cache_dir
            .join(rel_path.replace('/', std::path::MAIN_SEPARATOR_STR));
        if !full_path.exists() {
            return Ok(None);
        }
        let img = image::open(&full_path).map_err(|e| {
            UvError::Media(format!(
                "open keyframe {}: {e}",
                full_path.to_string_lossy()
            ))
        })?;
        Ok(Some(dynamic_to_rgba(&img)))
    }

    /// Runs OCR on a single keyframe of `asset_id`.
    ///
    /// Returns the frame pHash when the frame was processed so the caller can deduplicate the next
    /// frame against it.
    fn ocr_keyframe(
        &self,
        asset_id: AssetId,
        frame: &FrameRow,
        prev_phash: Option<u64>,
    ) -> Result<KeyframeOutcome, UvError> {
        let Some(rgba) = self.load_keyframe_image(frame)? else {
            return Ok(KeyframeOutcome::Unavailable);
        };
        let curr_phash = match frame.phash {
            Some(v) => v as u64,
            None => phash_from_rgba(&rgba)?,
        };
        if let Some(prev) = prev_phash
            && hamming_distance(prev, curr_phash) <= self.config.phash_ocr_threshold
        {
            return Ok(KeyframeOutcome::Duplicate);
        }
        let lines = self.ocr.recognize(&rgba)?;
        self.persist_ocr_lines(
            asset_id,
            frame.scene_id,
            Some(frame.id),
            frame.ts_ms,
            &lines,
        )?;
        Ok(KeyframeOutcome::Processed(curr_phash))
    }

    /// Runs face detection + encoding on a single keyframe of `asset_id`.
    ///
    /// Returns `None` when the cached image is gone, otherwise the number of faces stored.
    fn face_keyframe(&self, asset_id: AssetId, frame: &FrameRow) -> Result<Option<usize>, UvError> {
        let Some(rgba) = self.load_keyframe_image(frame)? else {
            return Ok(None);
        };
        let count = self.detect_and_store_faces(
            asset_id,
            &rgba,
            frame.scene_id,
            Some(frame.id),
            Some(frame.ts_ms),
        )?;
        Ok(Some(count))
    }

    /// Deletes the OCR evidence of `asset_id` before the stage rewrites it (F4.7).
    fn clear_ocr_blocks(&self, asset_id: AssetId) -> Result<(), UvError> {
        self.db
            .write_bulk(move |conn| SearchRepo::delete_ocr_blocks_for_asset(conn, asset_id))
            .map(|_| ())
    }

    /// Deletes the transcript of `asset_id` before the ASR stage rewrites it (F4.7).
    fn clear_transcript(&self, asset_id: AssetId) -> Result<(), UvError> {
        self.db
            .write_bulk(move |conn| {
                SearchRepo::delete_transcript_segments_for_asset(conn, asset_id)
            })
            .map(|_| ())
    }

    /// Deletes only this orchestrator's target-generation vectors for an asset, optionally in one
    /// space. Published-generation rows stay untouched while a building generation is filled.
    fn delete_vectors_in_target_generation(
        &self,
        asset_id: AssetId,
        space: Option<Space>,
    ) -> Result<(), UvError> {
        let Some(generation) = self.target_generation else {
            return Err(UvError::InvalidInput(
                "target generation is required for generation-scoped deletion".to_owned(),
            ));
        };
        self.vec_index.with_conn(|conn| {
            let tx = rusqlite::Transaction::new_unchecked(
                conn,
                rusqlite::TransactionBehavior::Immediate,
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            // Validate before the first delete: a published/retired target must never be mutated.
            IndexGenerationRepo::ensure_building(&tx, generation)?;

            let mut filter = String::from("asset_id = ?1");
            let mut params = vec![rusqlite::types::Value::Integer(asset_id)];
            if let Some(space) = space {
                params.push(rusqlite::types::Value::Text(space.as_str().to_owned()));
                filter.push_str(&format!(" AND space = ?{}", params.len()));
            }
            params.push(rusqlite::types::Value::Integer(generation));
            filter.push_str(&format!(" AND generation = ?{}", params.len()));

            let mut stmt = tx
                .prepare(&format!(
                    "SELECT space, vec_rowid FROM vec_map WHERE {filter}"
                ))
                .map_err(|e| UvError::Database(e.to_string()))?;
            let rows: Vec<(String, i64)> = stmt
                .query_map(rusqlite::params_from_iter(params.iter().cloned()), |row| {
                    Ok((row.get(0)?, row.get(1)?))
                })
                .map_err(|e| UvError::Database(e.to_string()))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| UvError::Database(e.to_string()))?;
            drop(stmt);

            for (space_key, rowid) in rows {
                let table = match space_key.as_str() {
                    "visual" => "vec_visual",
                    "audio" => "vec_audio",
                    "text" => "vec_text",
                    "face" => "vec_face",
                    _ => continue,
                };
                tx.execute(
                    &format!("DELETE FROM {table} WHERE rowid = ?1"),
                    rusqlite::params![rowid],
                )
                .map_err(|e| UvError::Database(e.to_string()))?;
                tx.execute(
                    "DELETE FROM vec_full_blobs WHERE space = ?1 AND vec_rowid = ?2",
                    rusqlite::params![space_key, rowid],
                )
                .map_err(|e| UvError::Database(e.to_string()))?;
            }
            tx.execute(
                &format!("DELETE FROM vec_map WHERE {filter}"),
                rusqlite::params_from_iter(params),
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            tx.commit().map_err(|e| UvError::Database(e.to_string()))?;
            Ok(())
        })
    }

    /// Deletes the vectors of one space for `asset_id` before a stage rewrites them (F4.7).
    ///
    /// A job re-executed after a crash must not append a second copy of its vectors: each
    /// embedding stage owns its space for the asset, so clearing that space first makes the stage
    /// idempotent. The matrix cache is invalidated by the following upsert.
    fn clear_space_vectors(&self, asset_id: AssetId, space: Space) -> Result<(), UvError> {
        if self.target_generation.is_some() {
            return self.delete_vectors_in_target_generation(asset_id, Some(space));
        }
        let table = match space {
            Space::Visual => "vec_visual",
            Space::Audio => "vec_audio",
            Space::Text => "vec_text",
            Space::Face => "vec_face",
        };
        let space_key = space.as_str();
        self.vec_index.with_conn(|conn| {
            conn.execute(
                &format!(
                    "DELETE FROM {table} WHERE rowid IN (
                       SELECT vec_rowid FROM vec_map WHERE space = ?1 AND asset_id = ?2
                     )"
                ),
                rusqlite::params![space_key, asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM vec_full_blobs WHERE space = ?1 AND asset_id = ?2",
                rusqlite::params![space_key, asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM vec_map WHERE space = ?1 AND asset_id = ?2",
                rusqlite::params![space_key, asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            Ok(())
        })
    }

    fn run_embed_visual_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        match asset.kind {
            AssetKind::Photo => {
                self.clear_space_vectors(asset.id, Space::Visual)?;
                let img = image::open(abs_path)
                    .map_err(|e| UvError::Media(format!("open image for embedding: {e}")))?;
                let rgba = dynamic_to_rgba(&img);
                let mats = self
                    .embedder
                    .embed_images_matryoshka(&[ImageInput { pixels: rgba }])?;
                let Some(mat) = mats.first() else {
                    return Err(UvError::Inference(
                        "embedder returned empty batch for photo".to_owned(),
                    ));
                };
                let (item, full) = matryoshka_to_vector_parts(
                    mat,
                    RefKind::Photo,
                    asset.id,
                    asset.id,
                    None,
                    None,
                    None,
                )?;
                self.upsert_vectors(&[(&item, Some(&full))])?;
                stats.embeddings_computed += 1;
                Ok(JobOutcome::Done)
            }
            AssetKind::Video => {
                self.clear_space_vectors(asset.id, Space::Visual)?;
                let frames = self.load_frames_for_asset(asset.id)?;
                if frames.is_empty() {
                    let fallback = RgbaImage {
                        width: 64,
                        height: 64,
                        data: vec![128; 64 * 64 * 4],
                    };
                    let mats = self
                        .embedder
                        .embed_images_matryoshka(&[ImageInput { pixels: fallback }])?;
                    if let Some(mat) = mats.first() {
                        let (item, full) = matryoshka_to_vector_parts(
                            mat,
                            RefKind::Photo,
                            asset.id,
                            asset.id,
                            None,
                            None,
                            Some(0),
                        )?;
                        self.upsert_vectors(&[(&item, Some(&full))])?;
                        stats.embeddings_computed += 1;
                    }
                    return Ok(JobOutcome::Done);
                }

                let mut inputs = Vec::with_capacity(frames.len());
                let mut meta = Vec::with_capacity(frames.len());
                for frame in frames {
                    let Some(rel_path) = frame.thumb_path else {
                        continue;
                    };
                    let full_path = self
                        .config
                        .cache_dir
                        .join(rel_path.replace('/', std::path::MAIN_SEPARATOR_STR));
                    if !full_path.exists() {
                        continue;
                    }
                    let img = image::open(&full_path)
                        .map_err(|e| UvError::Media(format!("open keyframe for embedding: {e}")))?;
                    inputs.push(ImageInput {
                        pixels: dynamic_to_rgba(&img),
                    });
                    meta.push((frame.id, frame.scene_id, frame.ts_ms));
                }
                if inputs.is_empty() {
                    return Ok(JobOutcome::Done);
                }
                let mats = self.embedder.embed_images_matryoshka(&inputs)?;
                let mut owned = Vec::with_capacity(mats.len() + 1);
                for (idx, (mat, (fid, sid, ts_ms))) in mats.iter().zip(meta.iter()).enumerate() {
                    let kind = if sid.is_some() {
                        RefKind::Scene
                    } else {
                        RefKind::Photo
                    };
                    owned.push(matryoshka_to_vector_parts(
                        mat,
                        kind,
                        sid.unwrap_or(*fid),
                        asset.id,
                        *sid,
                        Some(*fid),
                        Some(*ts_ms),
                    )?);
                    if idx == 0 {
                        owned.push(matryoshka_to_vector_parts(
                            mat,
                            RefKind::Photo,
                            asset.id,
                            asset.id,
                            *sid,
                            Some(*fid),
                            Some(*ts_ms),
                        )?);
                    }
                }
                let refs: Vec<(&uv_core::VectorItem, Option<&[f32]>)> =
                    owned.iter().map(|(i, f)| (i, Some(f.as_slice()))).collect();
                self.upsert_vectors(&refs)?;
                stats.embeddings_computed += owned.len();
                Ok(JobOutcome::Done)
            }
            AssetKind::Audio | AssetKind::Other => {
                Ok(JobOutcome::Skipped("not_applicable".to_owned()))
            }
        }
    }

    fn run_embed_audio_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        let audio = self.load_audio_samples(abs_path)?;
        if audio.samples.is_empty() {
            return Ok(JobOutcome::Skipped("no_audio_samples".to_owned()));
        }
        self.clear_space_vectors(asset.id, Space::Audio)?;
        let mats = self
            .embedder
            .embed_audio_matryoshka(&[AudioInput { samples: audio }])?;
        let Some(mat) = mats.first() else {
            return Ok(JobOutcome::Done);
        };
        let (item, full) = matryoshka_to_vector_parts(
            mat,
            RefKind::AudioWindow,
            asset.id,
            asset.id,
            None,
            None,
            Some(0),
        )?;
        self.upsert_vectors(&[(&item, Some(&full))])?;
        stats.embeddings_computed += 1;
        Ok(JobOutcome::Done)
    }

    fn run_embed_text_stage(
        &self,
        asset: &AssetRecord,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        let combined_text = {
            let conn = self.db.read_conn()?;
            let mut parts: Vec<String> = vec![asset.file_name.clone()];
            let mut ocr_stmt = conn
                .prepare("SELECT text FROM ocr_blocks WHERE asset_id = ?1 ORDER BY id")
                .map_err(|e| UvError::Database(e.to_string()))?;
            let ocr_rows = ocr_stmt
                .query_map(rusqlite::params![asset.id], |r| r.get::<_, String>(0))
                .map_err(|e| UvError::Database(e.to_string()))?;
            for r in ocr_rows {
                parts.push(r.map_err(|e| UvError::Database(e.to_string()))?);
            }
            let mut tr_stmt = conn
                .prepare(
                    "SELECT text FROM transcript_segments WHERE asset_id = ?1 ORDER BY start_ms",
                )
                .map_err(|e| UvError::Database(e.to_string()))?;
            let tr_rows = tr_stmt
                .query_map(rusqlite::params![asset.id], |r| r.get::<_, String>(0))
                .map_err(|e| UvError::Database(e.to_string()))?;
            for r in tr_rows {
                parts.push(r.map_err(|e| UvError::Database(e.to_string()))?);
            }
            parts.join(" ")
        };

        if combined_text.trim().is_empty() {
            return Ok(JobOutcome::Skipped("empty_text".to_owned()));
        }

        let mat = self.embedder.embed_text_with_title(
            &combined_text,
            TextRole::Document,
            Some(&asset.file_name),
        )?;
        self.clear_space_vectors(asset.id, Space::Text)?;
        let (item, full) = matryoshka_to_vector_parts(
            &mat,
            RefKind::TranscriptSegment,
            asset.id,
            asset.id,
            None,
            None,
            None,
        )?;
        self.upsert_vectors(&[(&item, Some(&full))])?;
        stats.embeddings_computed += 1;
        Ok(JobOutcome::Done)
    }

    /// Provenance identifier of the real captioner (`vlm.florence2-base@1.0@int8`).
    fn caption_model_id(&self) -> String {
        model_ids::VLM_FLORENCE2_BASE.to_string()
    }

    /// Provenance identifier of the SigLIP 2 scorer, including its calibration version and the
    /// weight variant actually loaded (F3.2/F3.3).
    fn tagger_model_id(&self) -> String {
        self.captioner
            .scorer_model_id(&self.captioner.calibration())
    }

    /// Loads the image a caption/tag stage runs on.
    ///
    /// Photos use the original; videos use their representative frame — the first stored keyframe,
    /// falling back to the poster derivative (`thumb_1024` at `ts = 0`) when no keyframe exists.
    fn load_representative_image(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
    ) -> Result<Option<RgbaImage>, UvError> {
        match asset.kind {
            AssetKind::Photo => {
                let img = image::open(abs_path)
                    .map_err(|e| UvError::Media(format!("open image for captioning: {e}")))?;
                Ok(Some(dynamic_to_rgba(&img)))
            }
            AssetKind::Video => {
                let frames = self.load_frames_for_asset(asset.id)?;
                for frame in frames {
                    let Some(rel_path) = frame.thumb_path else {
                        continue;
                    };
                    let full_path = self
                        .config
                        .cache_dir
                        .join(rel_path.replace('/', std::path::MAIN_SEPARATOR_STR));
                    if !full_path.exists() {
                        continue;
                    }
                    let img = image::open(&full_path).map_err(|e| {
                        UvError::Media(format!("open representative frame for captioning: {e}"))
                    })?;
                    return Ok(Some(dynamic_to_rgba(&img)));
                }
                let poster = {
                    let conn = self.db.read_conn()?;
                    DerivativeRepo::get(
                        &conn,
                        asset.id,
                        DerivativeKind::Thumb1024,
                        "1024",
                        Some(0),
                    )?
                };
                let Some(poster) = poster else {
                    return Ok(None);
                };
                let full_path = self
                    .config
                    .cache_dir
                    .join(poster.rel_path.replace('/', std::path::MAIN_SEPARATOR_STR));
                if !full_path.exists() {
                    return Ok(None);
                }
                let img = image::open(&full_path).map_err(|e| {
                    UvError::Media(format!("open video poster for captioning: {e}"))
                })?;
                Ok(Some(dynamic_to_rgba(&img)))
            }
            AssetKind::Audio | AssetKind::Other => Ok(None),
        }
    }

    /// Runs the real Florence-2 caption for the photo / representative video frame (F3.5).
    ///
    /// `ai_caption` is written **only** when the decoder produced text (`caption_source =
    /// florence`). Without a real caption the job is `skipped("caption_model_unavailable")` and
    /// nothing is stored: a sentence built from tags is never persisted.
    fn run_caption_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        cancel: &CancelToken,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        cancel.check()?;
        let Some(image) = self.load_representative_image(asset, abs_path)? else {
            return Ok(JobOutcome::Skipped("no_representative_frame".to_owned()));
        };
        cancel.check()?;

        let output = self.captioner.caption_image(&image)?;
        if output.caption_source != CaptionSource::Florence {
            return Ok(JobOutcome::Skipped("caption_model_unavailable".to_owned()));
        }
        // PT-BR only exists with a real translator; otherwise the real EN caption is stored.
        let caption = if output.caption_pt.trim().is_empty() {
            output.caption_en.trim().to_owned()
        } else {
            output.caption_pt.trim().to_owned()
        };
        if caption.is_empty() {
            return Ok(JobOutcome::Skipped("caption_model_unavailable".to_owned()));
        }

        let asset_id = asset.id;
        let tag_model_id = output.model_id.clone();
        // Only a real SigLIP weight variant carries calibrated evidence. The deterministic offline
        // fallback is a hash stub, so its "tags" are never persisted (F0.6/F3.3) — the same rule
        // the tag job applies when it skips with `tagger_model_unavailable`.
        let tags: Vec<(String, f64)> = if tag_model_id.ends_with("@deterministic") {
            Vec::new()
        } else {
            output
                .tag_scores
                .iter()
                .map(|tag| (tag.tag_pt.clone(), f64::from(tag.score)))
                .collect()
        };
        let now_ms = now_unix_ms();
        self.db.write_bulk(move |conn| {
            AssetRepo::set_ai_caption(conn, asset_id, Some(&caption))?;
            for (name, confidence) in &tags {
                let tag_id = TagAlbumRepo::create_tag(conn, name, "auto", None, now_ms)?;
                TagAlbumRepo::tag_asset_ai(
                    conn,
                    asset_id,
                    tag_id,
                    Some(*confidence),
                    &tag_model_id,
                    now_ms,
                )?;
            }
            Ok(())
        })?;
        stats.captions_generated += 1;
        Ok(JobOutcome::Done)
    }

    /// Runs the hybrid open-vocabulary tagger over the photo / representative video frame (F3.3).
    ///
    /// Free tags come from the **real** caption already stored by the `caption` job; the SigLIP 2
    /// seeds fill in the rest. AI tags carry `source = 'ai'`, `kind = 'auto'` and the versioned
    /// scorer `model_id`, and never overwrite a manual tag.
    fn run_tag_stage(
        &self,
        asset: &AssetRecord,
        abs_path: &Path,
        stats: &mut IngestStats,
    ) -> Result<JobOutcome, UvError> {
        // Honest skip: no real SigLIP 2 vision weights (empty slot or the compact deterministic
        // stub) means no calibrated tag evidence at all.
        {
            let _guard = self.manager.acquire(ModelRole::EmbedVision)?;
            let sessions = self.manager.sessions_for(ModelRole::EmbedVision);
            if sessions.is_empty() || sessions.iter().all(|session| session.is_compact_model()) {
                return Ok(JobOutcome::Skipped("tagger_model_unavailable".to_owned()));
            }
        }

        let Some(image) = self.load_representative_image(asset, abs_path)? else {
            return Ok(JobOutcome::Skipped("no_representative_frame".to_owned()));
        };

        let free_tags = self.caption_free_tags(asset.id)?;
        let tags: Vec<TagScore> = self.captioner.tag_image_hybrid(&image, &free_tags)?;
        if tags.is_empty() {
            return Ok(JobOutcome::Skipped("no_tags".to_owned()));
        }

        let model_id = self.tagger_model_id();
        let asset_id = asset.id;
        let now_ms = now_unix_ms();
        let written = self.db.write_bulk(move |conn| {
            let mut written = 0usize;
            for tag in &tags {
                let name = if tag.tag_pt.trim().is_empty() {
                    tag.tag_en.trim()
                } else {
                    tag.tag_pt.trim()
                };
                if name.is_empty() {
                    continue;
                }
                let tag_id = TagAlbumRepo::create_tag(conn, name, "auto", None, now_ms)?;
                if TagAlbumRepo::tag_asset_ai(
                    conn,
                    asset_id,
                    tag_id,
                    Some(f64::from(tag.score)),
                    &model_id,
                    now_ms,
                )? {
                    written += 1;
                }
            }
            Ok(written)
        })?;

        if written == 0 {
            // Every tag was already owned by the user (manual tags win) or already present.
            return Ok(JobOutcome::Skipped("no_new_tags".to_owned()));
        }
        stats.tags_written += written;
        Ok(JobOutcome::Done)
    }

    /// Free tags derived from the real caption stored for `asset_id` (F3.3).
    ///
    /// Only content words are kept (no function words, no "image"/"photo" filler) and duplicates
    /// collapse by normalized key. Returns empty when no real caption exists, so the tag stage
    /// falls back to the SigLIP seeds alone.
    fn caption_free_tags(&self, asset_id: AssetId) -> Result<Vec<String>, UvError> {
        let caption = {
            let conn = self.db.read_conn()?;
            AssetRepo::get_by_id(&conn, asset_id)?.and_then(|record| record.ai_caption)
        };
        let Some(caption) = caption else {
            return Ok(Vec::new());
        };
        Ok(caption_content_words(&caption))
    }

    fn persist_ocr_lines(
        &self,
        asset_id: AssetId,
        scene_id: Option<SceneId>,
        frame_id: Option<FrameId>,
        ts_ms: TsMs,
        lines: &[uv_core::OcrLine],
    ) -> Result<(), UvError> {
        if lines.is_empty() {
            return Ok(());
        }
        let now_ms = now_unix_ms();
        let model_id = self.ocr.model_id().to_string();
        let owned = lines.to_vec();
        self.db.write_bulk(move |conn| {
            for line in owned {
                SearchRepo::insert_ocr_block(
                    conn,
                    &NewOcrBlock {
                        asset_id,
                        scene_id,
                        frame_id,
                        ts_ms,
                        x1: line.bbox.x1 as f64,
                        y1: line.bbox.y1 as f64,
                        x2: line.bbox.x2 as f64,
                        y2: line.bbox.y2 as f64,
                        text: line.text,
                        confidence: Some(line.confidence as f64),
                        lang: line.lang,
                        model_id: model_id.to_string(),
                        created_at: now_ms,
                    },
                )?;
            }
            Ok(())
        })
    }

    fn load_audio_samples(&self, abs_path: &Path) -> Result<AudioSamples, UvError> {
        if let Some(wav) = load_wav_mono_16k(abs_path)? {
            return Ok(wav);
        }

        if let Ok(output) = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(abs_path)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
            .output()
            && output.status.success()
            && !output.stdout.is_empty()
            && output.stdout.len().is_multiple_of(4)
        {
            let (chunks, _) = output.stdout.as_chunks::<4>();
            let samples: Vec<f32> = chunks.iter().map(|b| f32::from_le_bytes(*b)).collect();
            return Ok(AudioSamples {
                sample_rate_hz: 16_000,
                samples,
            });
        }

        Ok(AudioSamples {
            sample_rate_hz: 16_000,
            samples: vec![0.0_f32; 16_000],
        })
    }

    fn enqueue_stages_for_asset(
        &self,
        asset_id: AssetId,
        volume_id: &str,
        kind: AssetKind,
        content_hash: &[u8],
        priority: StagePriority,
    ) -> Result<usize, UvError> {
        self.enqueue_stage_kinds_for_asset(
            asset_id,
            volume_id,
            content_hash,
            stage_kinds(kind, self.config.profile),
            priority,
        )
    }

    fn enqueue_stage_kinds_for_asset(
        &self,
        asset_id: AssetId,
        volume_id: &str,
        content_hash: &[u8],
        stages: &[(&'static str, i32)],
        priority: StagePriority,
    ) -> Result<usize, UvError> {
        let now_ms = now_unix_ms();
        let chash_owned = content_hash.to_vec();
        let vol_owned = volume_id.to_owned();
        let model_tag = self.config.model_version_tag.clone();
        let caption_model = self.caption_model_id();
        let tag_model = self.tagger_model_id();
        let max_attempts = self.config.max_attempts;
        let jobs: Vec<NewJob> = stages
            .iter()
            .map(|(stage_kind, offset)| {
                // F3.3/F3.5: caption and tag jobs carry the real model/calibration version in the
                // input key, so a model bump re-enqueues them instead of reusing a stale result.
                let stage_model = match *stage_kind {
                    job_kinds::CAPTION => caption_model.as_str(),
                    job_kinds::TAG => tag_model.as_str(),
                    _ => model_tag.as_str(),
                };
                let input_key = compute_input_key(
                    stage_kind,
                    Some(asset_id),
                    Some(&chash_owned),
                    stage_model,
                    "{}",
                );
                NewJob {
                    kind: (*stage_kind).to_owned(),
                    asset_id: Some(asset_id),
                    volume_id: Some(vol_owned.clone()),
                    priority: priority.priority(StageClass::of(stage_kind), *offset),
                    max_attempts,
                    input_key,
                    payload_json: Some("{}".to_owned()),
                    created_at: now_ms,
                }
            })
            .collect();

        let total = jobs.len();
        self.db.write_bulk(move |conn| {
            for job in &jobs {
                let _ = JobQueue::enqueue(conn, job)?;
            }
            Ok(total)
        })
    }

    fn upsert_asset_record(
        &self,
        volume_id: &str,
        file: &DiscoveredFile,
        quick_hash: &[u8],
        content_hash: &[u8],
        status: AssetStatus,
    ) -> Result<AssetId, UvError> {
        let now_ms = now_unix_ms();
        let new_asset = NewAsset {
            volume_id: volume_id.to_owned(),
            rel_path: file.rel_path.clone(),
            file_name: file.file_name.clone(),
            ext: file.ext.clone(),
            kind: file.kind,
            mime: None,
            size_bytes: file.size_bytes,
            mtime_ns: file.mtime_ns,
            ctime_ns: file.ctime_ns,
            content_hash: Some(content_hash.to_vec()),
            quick_hash: Some(quick_hash.to_vec()),
            phash: None,
            dominant_color: None,
            aspect_ratio: None,
            burst_group_id: None,
            width: None,
            height: None,
            duration_ms: None,
            orientation: None,
            rotation: None,
            has_audio: None,
            captured_at: None,
            captured_src: None,
            gps_lat: None,
            gps_lon: None,
            gps_alt: None,
            camera_make: None,
            camera_model: None,
            lens: None,
            iso: None,
            f_number: None,
            exposure: None,
            focal_len: None,
            codec_video: None,
            codec_audio: None,
            fps: None,
            bitrate_bps: None,
            color_primaries: None,
            hdr: None,
            rating: 0,
            favorite: false,
            note: None,
            status,
            error: None,
            indexed_at: None,
            now_ms,
        };
        self.db
            .write_bulk(move |conn| AssetRepo::upsert(conn, &new_asset))
    }

    /// Restores the fields the user owns after an `assets` upsert rewrote the row.
    ///
    /// `AssetRepo::upsert` replaces `rating`/`favorite`/`note` with the values of the incoming
    /// [`NewAsset`]; a re-ingest triggered by a content change must not discard them (F2.8).
    fn preserve_user_fields(
        &self,
        asset_id: AssetId,
        previous: &AssetRecord,
    ) -> Result<(), UvError> {
        if previous.rating == 0 && !previous.favorite && previous.note.is_none() {
            return Ok(());
        }
        let rating = previous.rating;
        let favorite = previous.favorite;
        let note = previous.note.clone();
        let now_ms = now_unix_ms();
        self.db.write_bulk(move |conn| {
            conn.execute(
                "UPDATE assets SET rating = ?2, favorite = ?3, note = ?4, updated_at = ?5 WHERE id = ?1",
                rusqlite::params![asset_id, rating, i64::from(favorite), note, now_ms],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            Ok(())
        })
    }

    fn update_asset_stat_metadata(
        &self,
        asset_id: AssetId,
        size_bytes: i64,
        mtime_ns: i64,
        quick_hash: &[u8],
    ) -> Result<(), UvError> {
        let now_ms = now_unix_ms();
        let qh = quick_hash.to_vec();
        self.db.write_bulk(move |conn| {
            conn.execute(
                "UPDATE assets SET size_bytes = ?2, mtime_ns = ?3, quick_hash = ?4, updated_at = ?5 WHERE id = ?1",
                rusqlite::params![asset_id, size_bytes, mtime_ns, qh, now_ms],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            Ok(())
        })
    }

    fn invalidate_asset_artifacts(&self, asset_id: AssetId) -> Result<(), UvError> {
        let now_ms = now_unix_ms();
        if self.target_generation.is_some() {
            self.delete_vectors_in_target_generation(asset_id, None)?;
        } else {
            self.vec_index.delete_asset(asset_id)?;
        }
        self.db.write_bulk(move |conn| {
            conn.execute(
                "DELETE FROM transcript_fts WHERE rowid IN (SELECT id FROM transcript_segments WHERE asset_id = ?1)",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM ocr_fts WHERE rowid IN (SELECT id FROM ocr_blocks WHERE asset_id = ?1)",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM ocr_blocks WHERE asset_id = ?1",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM transcript_segments WHERE asset_id = ?1",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM faces WHERE asset_id = ?1",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM frames WHERE asset_id = ?1",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM scenes WHERE asset_id = ?1",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            conn.execute(
                "DELETE FROM derivatives WHERE asset_id = ?1",
                rusqlite::params![asset_id],
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
            JobQueue::cancel_for_asset(conn, asset_id, now_ms)?;
            Ok(())
        })
    }

    fn finalize_asset_if_no_remaining_jobs(
        &self,
        asset_id: AssetId,
        now_ms: i64,
    ) -> Result<(), UvError> {
        self.db.write_bulk(move |conn| {
            let remaining: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1 AND state IN ('queued', 'running')",
                    rusqlite::params![asset_id],
                    |r| r.get(0),
                )
                .map_err(|e| UvError::Database(e.to_string()))?;
            if remaining == 0 {
                let any_failed: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM jobs WHERE asset_id = ?1 AND state = 'failed'",
                        rusqlite::params![asset_id],
                        |r| r.get(0),
                    )
                    .map_err(|e| UvError::Database(e.to_string()))?;
                if any_failed == 0 {
                    AssetRepo::set_status(conn, asset_id, AssetStatus::Ready, None, now_ms)?;
                }
            }
            Ok(())
        })
    }

    fn load_assets_for_volume(&self, volume_id: &str) -> Result<Vec<AssetRecord>, UvError> {
        let conn = self.db.read_conn()?;
        let mut stmt = conn
            .prepare("SELECT rel_path FROM assets WHERE volume_id = ?1 ORDER BY id")
            .map_err(|e| UvError::Database(e.to_string()))?;
        let rels: Vec<String> = stmt
            .query_map(rusqlite::params![volume_id], |r| r.get(0))
            .map_err(|e| UvError::Database(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| UvError::Database(e.to_string()))?;

        let mut out = Vec::with_capacity(rels.len());
        for rel in rels {
            if let Some(rec) = AssetRepo::get_by_path(&conn, volume_id, &rel)? {
                out.push(rec);
            }
        }
        Ok(out)
    }

    fn find_assets_by_content_hash(&self, hash: &[u8]) -> Result<Vec<AssetRecord>, UvError> {
        let conn = self.db.read_conn()?;
        AssetRepo::find_by_content_hash(&conn, hash)
    }

    /// Existing row on `volume_id` whose file vanished from disk but whose content matches `hash`.
    ///
    /// F4.5: the watcher may report a move as `Removed` at the old path plus `Created` at the new
    /// one instead of a single rename (the two OS notifications can land in different polls). In
    /// that case the created path has no row yet, but the same bytes already belong to a row whose
    /// path no longer exists, so the batch relocates that row instead of creating a new asset.
    ///
    /// Ambiguous matches (two rows with the same bytes, both vanished) are ignored: relocating the
    /// wrong one would silently merge two user-visible assets.
    fn find_moved_candidate(
        &self,
        volume_id: &str,
        root: &Path,
        hash: &[u8],
    ) -> Result<Option<AssetRecord>, UvError> {
        let candidates = self
            .find_assets_by_content_hash(hash)?
            .into_iter()
            .filter(|rec| rec.volume_id == volume_id && !root.join(&rec.rel_path).exists())
            .collect::<Vec<_>>();
        Ok(if candidates.len() == 1 {
            candidates.into_iter().next()
        } else {
            None
        })
    }

    fn load_scenes_for_asset(
        &self,
        asset_id: AssetId,
    ) -> Result<Vec<(SceneId, i64, i64)>, UvError> {
        let conn = self.db.read_conn()?;
        let mut stmt = conn
            .prepare("SELECT id, start_ms, end_ms FROM scenes WHERE asset_id = ?1 ORDER BY seq")
            .map_err(|e| UvError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(rusqlite::params![asset_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .map_err(|e| UvError::Database(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(rows)
    }

    fn load_frames_for_asset(&self, asset_id: AssetId) -> Result<Vec<FrameRow>, UvError> {
        let conn = self.db.read_conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT id, scene_id, ts_ms, phash, thumb_path FROM frames WHERE asset_id = ?1 ORDER BY ts_ms, id",
            )
            .map_err(|e| UvError::Database(e.to_string()))?;
        let rows = stmt
            .query_map(rusqlite::params![asset_id], |r| {
                Ok(FrameRow {
                    id: r.get(0)?,
                    scene_id: r.get(1)?,
                    ts_ms: r.get(2)?,
                    phash: r.get(3)?,
                    thumb_path: r.get(4)?,
                })
            })
            .map_err(|e| UvError::Database(e.to_string()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| UvError::Database(e.to_string()))?;
        Ok(rows)
    }
}

/// Explicit asset/kind boundary of a vectors-only drain.
struct DrainScope {
    asset_ids: Vec<AssetId>,
    job_kinds: Vec<String>,
}

impl DrainScope {
    fn for_vector_jobs(asset_ids: &[AssetId], job_kinds: &[&str]) -> Result<Self, UvError> {
        if job_kinds.is_empty() {
            return Err(UvError::InvalidInput(
                "vector drain requires at least one vector job kind".to_owned(),
            ));
        }
        for kind in job_kinds {
            if !IngestOrchestrator::VECTOR_JOB_KINDS.contains(kind) {
                return Err(UvError::InvalidInput(format!(
                    "job kind {kind} is not allowed in a vector-only drain"
                )));
            }
        }
        let mut asset_ids = asset_ids.to_vec();
        asset_ids.sort_unstable();
        asset_ids.dedup();
        let mut job_kinds: Vec<String> = job_kinds.iter().map(|kind| (*kind).to_owned()).collect();
        job_kinds.sort_unstable();
        job_kinds.dedup();
        Ok(Self {
            asset_ids,
            job_kinds,
        })
    }
}

/// Mutable scheduler state of one drain (F4.1/F4.2).
#[derive(Default)]
struct DrainState {
    /// Assets whose progress line was already reported.
    completed_assets: HashSet<AssetId>,
    /// Assets already reported ready for the grid.
    ready_assets: HashSet<AssetId>,
    /// A worker observed the cancellation token; no new job may be leased.
    cancelled: bool,
    /// Denominator used by the progress sink.
    total_hint: usize,
}

/// One job leased by the drain scheduler and handed to a worker (F4.1).
struct ScheduledJob {
    job: JobRecord,
    class: StageClass,
    /// `None` for library-wide maintenance jobs (`cluster_faces`, ...).
    asset: Option<AssetRecord>,
    abs_path: Option<PathBuf>,
}

/// Outcome one worker reports back to the scheduler (F4.1).
struct JobReport {
    asset_id: Option<AssetId>,
    kind: String,
    class: StageClass,
    rel_path: String,
    outcome: Result<JobOutcome, UvError>,
    elapsed: Duration,
    /// Stage counters produced by this job, merged into the run totals by the scheduler.
    stats: IngestStats,
}

/// Bounded work queue shared by the drain workers.
///
/// A `Condvar` instead of polling: a worker with nothing to do sleeps until the scheduler pushes a
/// job or closes the queue, and the scheduler blocks on the completion channel while the window is
/// full.
struct JobWorkQueue {
    inner: Mutex<JobWorkQueueState>,
    cv: Condvar,
}

#[derive(Default)]
struct JobWorkQueueState {
    jobs: VecDeque<ScheduledJob>,
    closed: bool,
}

impl JobWorkQueue {
    fn new() -> Self {
        Self {
            inner: Mutex::new(JobWorkQueueState::default()),
            cv: Condvar::new(),
        }
    }

    fn push(&self, job: ScheduledJob) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.jobs.push_back(job);
        drop(state);
        self.cv.notify_one();
    }

    fn close(&self) {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed = true;
        drop(state);
        self.cv.notify_all();
    }

    fn pop(&self) -> Option<ScheduledJob> {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(job) = state.jobs.pop_front() {
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state = self
                .cv
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// One drain worker: runs leased jobs and reports their outcome to the scheduler (F4.1).
struct DrainWorker<'a> {
    orchestrator: &'a IngestOrchestrator,
    cancel: &'a CancelToken,
    progress: Option<&'a dyn ProgressSink>,
    work: &'a JobWorkQueue,
    reports: mpsc::Sender<JobReport>,
}

impl DrainWorker<'_> {
    fn run(&self) {
        while let Some(scheduled) = self.work.pop() {
            let started = Instant::now();
            let kind = scheduled.job.kind.clone();
            let asset_id = scheduled.job.asset_id;
            if let Some(sink) = self.progress {
                sink.pipeline_event(PipelineEvent::JobStarted {
                    kind: &kind,
                    asset: asset_id,
                });
            }

            let mut job_stats = IngestStats::default();
            let outcome = match (&scheduled.asset, &scheduled.abs_path) {
                (Some(asset), Some(abs_path)) => self.orchestrator.run_leased_job(
                    &scheduled.job,
                    asset,
                    abs_path,
                    self.cancel,
                    &mut job_stats,
                ),
                _ => self.orchestrator.run_maintenance_job(&scheduled.job),
            };

            if let Some(sink) = self.progress {
                sink.pipeline_event(PipelineEvent::JobFinished {
                    kind: &kind,
                    asset: asset_id,
                });
            }

            let rel_path = scheduled
                .asset
                .as_ref()
                .map(|asset| asset.rel_path.clone())
                .unwrap_or_default();
            let report = JobReport {
                asset_id,
                kind,
                class: scheduled.class,
                rel_path,
                outcome,
                elapsed: started.elapsed(),
                stats: job_stats,
            };
            if self.reports.send(report).is_err() {
                return;
            }
        }
    }
}

/// Progress text of one completed asset: its path plus the per-class metrics (F4.1).
fn progress_message(rel_path: &str, stats: &IngestStats) -> String {
    let metrics = stats.class_metrics_label();
    if metrics.is_empty() {
        rel_path.to_owned()
    } else {
        format!("{rel_path} · {metrics}")
    }
}

struct FrameRow {
    id: FrameId,
    scene_id: Option<SceneId>,
    ts_ms: TsMs,
    phash: Option<i64>,
    thumb_path: Option<String>,
}

/// One user-pinned face captured before a F3.10 reindex dropped the asset's faces.
struct LockedFaceSnapshot {
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    det_confidence: Option<f64>,
    person_id: PersonId,
    embedding_model: String,
    embedding: Vec<f32>,
}

/// Appends a failure to a report, keeping the list bounded.
fn push_reindex_failure(failures: &mut Vec<String>, failure: String) {
    if failures.len() < REINDEX_FAILURE_LIMIT {
        failures.push(failure);
    }
}

/// Filesystem root behind a `root:<path>` volume id (the convention the app store writes).
fn root_for_volume(volume_id: &str) -> Option<PathBuf> {
    volume_id
        .strip_prefix("root:")
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
}

/// One keyframe kept by `run_keyframes_stage`, ready to be persisted.
struct ExtractedKeyframe {
    scene_id: Option<SceneId>,
    ts_ms: TsMs,
    phash: i64,
    rel_path: String,
    bytes: i64,
}

/// Outcome of running OCR on one cached video keyframe.
enum KeyframeOutcome {
    /// The frame was OCR'd; carries its pHash for the next frame's dedup check.
    Processed(u64),
    /// Near-duplicate of the previous frame (`pHash` within `phash_ocr_threshold`).
    Duplicate,
    /// The cached keyframe image is gone (cache cleared); nothing to do.
    Unavailable,
}

/// Maps a `jobs.kind` to the `asset_stage_status.stage` key the app persists (`STAGE_KEYS`).
///
/// Deliberately unmapped:
/// - `ingest_asset` — bookkeeping job, not an AI stage;
/// - `probe`/`thumb` — probe columns and derivatives the app already reads directly;
/// - `vad` — intermediate step of `asr`, not a catalog stage;
/// - `embed_audio` — `AssetStages` has no audio-embedding field yet, so inventing a key would
///   make the app log "unknown stage key" and drop it;
/// - `embed_text` — the text embedding feeds search; the `tags` stage now belongs to the `tag`
///   job (F3.3), which is the only stage that proves AI tags exist;
/// - `cluster_faces`/`find_duplicates`/`select_best_shots` — library-wide organization jobs with
///   no `asset_id` (see `drain_queue_for_root`).
fn stage_for_job_kind(kind: &str) -> Option<&'static str> {
    match kind {
        job_kinds::EMBED_VISUAL => Some(STAGE_VISUAL_EMBEDDING),
        job_kinds::SCENE_DETECT | job_kinds::KEYFRAMES => Some(STAGE_SCENES),
        job_kinds::FACES => Some(STAGE_FACES),
        job_kinds::OCR => Some(STAGE_OCR),
        job_kinds::ASR => Some(STAGE_ASR),
        job_kinds::CAPTION => Some(STAGE_CAPTION),
        job_kinds::TAG => Some(STAGE_TAGS),
        _ => None,
    }
}

enum JobOutcome {
    Done,
    Skipped(String),
}

/// Function words and caption filler that never make a useful tag (PT-BR + EN).
const CAPTION_STOPWORDS: &[&str] = &[
    "a",
    "o",
    "as",
    "os",
    "um",
    "uma",
    "uns",
    "umas",
    "de",
    "da",
    "do",
    "das",
    "dos",
    "em",
    "no",
    "na",
    "nos",
    "nas",
    "por",
    "para",
    "com",
    "sem",
    "que",
    "e",
    "ou",
    "se",
    "ao",
    "aos",
    "à",
    "às",
    "the",
    "an",
    "and",
    "or",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "without",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "it",
    "its",
    "his",
    "her",
    "their",
    "they",
    "them",
    "he",
    "she",
    "we",
    "you",
    "i",
    "as",
    "by",
    "from",
    "has",
    "have",
    "had",
    "not",
    "no",
    "but",
    "which",
    "who",
    "what",
    "when",
    "where",
    "image",
    "images",
    "picture",
    "pictures",
    "photo",
    "photos",
    "photograph",
    "photographs",
    "imagem",
    "imagens",
    "foto",
    "fotos",
    "fotografia",
];

/// Extracts the free tags of a real caption: content words, folded and deduplicated (F3.3).
///
/// The words come from the decoder output, not from a fixed vocabulary, so slang and adult terms
/// survive; only function words and caption filler (`image`, `photo`, ...) are dropped because
/// they carry no visual evidence.
fn caption_content_words(caption: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for token in uv_ml::tokenize_normalized(caption) {
        if token.len() < 3 || CAPTION_STOPWORDS.contains(&token.as_str()) {
            continue;
        }
        if seen.insert(token.clone()) {
            out.push(token);
        }
    }
    out
}

fn to_hash16(bytes: &[u8]) -> [u8; 16] {
    if bytes.len() >= 16 {
        let mut out = [0u8; 16];
        out.copy_from_slice(&bytes[..16]);
        out
    } else {
        let digest = blake3::hash(bytes);
        let mut out = [0u8; 16];
        out.copy_from_slice(&digest.as_bytes()[..16]);
        out
    }
}

fn rel_to_slash(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Joins a stored `/`-separated `rel_path` back onto `root`.
fn asset_abs_path(root: &Path, rel_path: &str) -> PathBuf {
    let mut path = root.to_path_buf();
    for part in rel_path.split('/') {
        if !part.is_empty() {
            path.push(part);
        }
    }
    path
}

/// Decodes the first frame at or after `ts_ms` through the session path (seek + next frame).
fn decode_frame_at(
    session: &mut dyn VideoSession,
    ts_ms: TsMs,
) -> Result<Option<RgbaImage>, UvError> {
    if session.seek(ts_ms).is_err() {
        return Ok(None);
    }
    match session.next_frame()? {
        Some(frame) => Ok(Some(frame_ref_to_rgba(&frame)?)),
        None => Ok(None),
    }
}

fn frame_ref_to_rgba(frame: &FrameRef<'_>) -> Result<RgbaImage, UvError> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 {
        return Err(UvError::Media("empty decoded video frame".to_owned()));
    }
    match frame.format {
        PixelFormat::Rgba8 => {
            let row_bytes = w * 4;
            let mut data = Vec::with_capacity(row_bytes * h);
            for y in 0..h {
                let start = y * frame.stride;
                let end = start + row_bytes;
                if end > frame.data.len() {
                    return Err(UvError::Media("truncated RGBA8 frame buffer".to_owned()));
                }
                data.extend_from_slice(&frame.data[start..end]);
            }
            Ok(RgbaImage {
                width: frame.width,
                height: frame.height,
                data,
            })
        }
        PixelFormat::Yuv420p | PixelFormat::Nv12 => {
            // Neutral grayscale luminance fallback if YUV planar buffer is returned directly.
            let mut data = Vec::with_capacity(w * h * 4);
            for y in 0..h {
                let row_start = y * frame.stride.max(w);
                for x in 0..w {
                    let luma = frame.data.get(row_start + x).copied().unwrap_or(128);
                    data.extend_from_slice(&[luma, luma, luma, 255]);
                }
            }
            Ok(RgbaImage {
                width: frame.width,
                height: frame.height,
                data,
            })
        }
    }
}

fn crop_rgba(image: &RgbaImage, bbox: &Rect) -> RgbaImage {
    // `FaceBox` coordinates are normalized (0..1); convert to pixels before slicing.
    let img_w = image.width.max(1) as f32;
    let img_h = image.height.max(1) as f32;
    let x0 = (bbox.x1 * img_w).floor().clamp(0.0, img_w - 1.0) as u32;
    let y0 = (bbox.y1 * img_h).floor().clamp(0.0, img_h - 1.0) as u32;
    let x1 = (bbox.x2 * img_w).ceil().clamp(1.0, img_w) as u32;
    let y1 = (bbox.y2 * img_h).ceil().clamp(1.0, img_h) as u32;
    let x1 = x1.max(x0 + 1).min(image.width);
    let y1 = y1.max(y0 + 1).min(image.height);
    let w = (x1 - x0).max(1);
    let h = (y1 - y0).max(1);
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for y in y0..y1 {
        let row_start = ((y * image.width + x0) as usize) * 4;
        let row_end = ((y * image.width + x1) as usize) * 4;
        data.extend_from_slice(&image.data[row_start..row_end]);
    }
    RgbaImage {
        width: w,
        height: h,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caption_content_words_drops_filler_and_dedups() {
        let words = caption_content_words(
            "The image is a graphic. The image is a grid of lines, and the lines are black.",
        );
        assert_eq!(words, vec!["graphic", "grid", "lines", "black"]);

        // Adult and slang words survive: the tagger is not a censor.
        let words = caption_content_words("Uma gostosa surfando no pôr do sol da praia");
        assert_eq!(words, vec!["gostosa", "surfando", "sol", "praia"]);

        assert!(caption_content_words("   ").is_empty());
        assert!(caption_content_words("a o e de the of").is_empty());
    }

    #[test]
    fn face_crop_uses_normalized_coordinates() {
        let image = RgbaImage {
            width: 100,
            height: 100,
            data: vec![0; 100 * 100 * 4],
        };
        let crop = crop_rgba(
            &image,
            &Rect {
                x1: 0.25,
                y1: 0.25,
                x2: 0.75,
                y2: 0.75,
            },
        );
        assert_eq!(crop.width, 50);
        assert_eq!(crop.height, 50);
    }

    #[test]
    fn stage_mapping_uses_caption_and_tags_keys() {
        assert_eq!(stage_for_job_kind(job_kinds::CAPTION), Some("caption"));
        assert_eq!(stage_for_job_kind(job_kinds::TAG), Some("tags"));
        // The text embedding feeds search; it must not claim the AI tag stage anymore.
        assert_eq!(stage_for_job_kind(job_kinds::EMBED_TEXT), None);
    }
}
