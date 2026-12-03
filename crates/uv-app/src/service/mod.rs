//! Asynchronous command/event boundary (`AppService`) isolating UI views from SQL/core storage.
//!
//! Consumes `uv-ingest`, `uv-search`, `uv-media`, `uv-ml`, `uv-index`, and `uv-platform` via
//! non-blocking `flume` channels (`AppCommand` -> `AppEvent`) with zero direct SQL dependencies.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use flume::{Receiver, RecvTimeoutError, Sender};
use serde::{Deserialize, Serialize};
pub use uv_core::CustomTag;
use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetId, AssetKind, CancelToken, ChannelStats,
    DuplicateGroupAction, EvalFeedbackUpdate, EvalFeedbackVerdict, EvalFeedbackView, Evidence,
    FACE_CLUSTER_MIN_QUALITY, FACE_CLUSTER_SUGGESTION_THRESHOLD, FaceDetector,
    FaceReclusterOptions, FaceReclusterReport, FileWatcher, KnnQuery, LibraryCounts, LibraryId,
    MediaProbe, ModelState, Moment, MovePlanSpec, Ocr, PersonId, PipelineEvent, ProgressSink,
    QueryPlanner, ReindexReport, Reranker, SceneDetector, SceneId, SceneOptions, SearchMode,
    SearchRequest, SearchToken, ShellIntegration, Space, TagId, TextInput, TextRole, ThumbRequest,
    ThumbVariant, TranscribeOptions, Transcriber, TsMs, UvError, VadDetector, VadOptions,
    VideoDecoder, VolumeInfo, VolumeProvider, VolumeState, WatchEvent, WatchEventKind,
    WatchSession, cosine_similarity_f32, model_ids,
};
use uv_db::rusqlite::{Connection, params};
use uv_db::{
    AssetDuplicateRepo, AssetRepo, DbHandle, DbWriterActor, EvalFeedbackRecord, EvalFeedbackRepo,
    MergeFaceState, NewEvalFeedback, NewPersonMerge, OptionalExt, PersonMergeRecord,
    PersonMergeRepo, SqliteResultExt, WriterConfig, WriterQueueStats,
};
use uv_index::SqliteVecIndex;
use uv_ingest::{
    FaceClusterOptions, IngestConfig, IngestOrchestrator, IngestProfile, IngestStats,
    MOVE_JOURNAL_FILE, MoveExecutorOptions, MoveUndoOptions, StageClass, execute_move_plan,
    same_volume, scan_directory, undo_moves,
};
use uv_media::{
    DefaultMediaProbe, DefaultThumbnailer, FfmpegSceneDetector, content_addressed_rel_path,
    content_hash, hamming_distance_i64, phash_file,
};
use uv_ml::{
    ArcFaceEncoder, BgeReranker, CaptionSource, EmbeddingGemma2Embedder, LoadedOrtFlavor,
    ModelLoadPolicy, ModelManagerConfig, ModelManifest, NvidiaHardwareProbe, OrtModelManager,
    ParakeetTranscriber, PpOcrRecognizer, ScrfdFaceDetector, SileroVadDetector,
    UncensoredCaptioner, VisualCaptionOutput, adult_score_for_image, adult_score_model_id,
    detect_nvidia_cuda_hardware, ensure_cuda_runtime_provisioned, inspect_cuda_runtime,
    is_ort_env_initialized, loaded_ort_flavor,
};
use uv_platform::{
    NotifyFileWatcher, WindowsShellIntegration, WindowsVolumeProvider, normalize_local_path,
};
use uv_search::{
    DeterministicQueryPlanner, SearchOrchestrator, SearchRuntime, normalize_ptbr, tokenize_ptbr,
};

mod db_store;
mod move_organize;
mod persistence;
mod progress;
mod stages;
mod watch;

pub use db_store::{
    ASR_MODEL_FALLBACK, CatalogAssetPage, CatalogDbStore, OCR_MODEL_FALLBACK,
    SCENE_DETECTOR_FALLBACK, SaveStats, backfill_adult_scores,
};
pub use move_organize::{
    BuiltMovePlan, MOVE_CRITERIA, build_move_plan, dominant_person_name, move_criterion_label,
    parse_move_template, quarantine_move_spec, year_month_utc,
};
use persistence::*;
pub use progress::*;
pub use stages::*;
use watch::{WatchEventBuffer, debounce_from_ms, is_media_event, resolve_roots, root_for_path};

/// Default number of grid assets loaded per keyset page (F2.5).
pub const ASSET_PAGE_SIZE: usize = 120;

/// Hard ceiling for a single page request, so a client bug cannot ask for the whole library.
const ASSET_PAGE_MAX: usize = 1_000;

/// Hard ceiling for one custom-tag scoring request (F3.4).
const CUSTOM_TAG_LIMIT_MAX: usize = 2_000;

/// Quiet period before an incremental save exports the `library.json` backup (F2.18).
///
/// The DB write is durable as soon as it returns; the whole-catalog JSON export is only a
/// backup/restore artifact, so a burst of edits collapses into one export.
const JSON_BACKUP_DEBOUNCE: Duration = Duration::from_secs(5);

/// How often the actor drains the OS watcher channel into the debounce buffer (F4.5).
///
/// This is only the *collection* rate: the batch itself is applied after
/// `RuntimeSettings::watch_debounce_ms` (default 500 ms), so a burst of writes collapses into one
/// incremental run.
const WATCHER_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Configuration options for spawning [`AppService`].
#[derive(Clone, Debug)]
pub struct AppServiceConfig {
    /// When `true`, `OpenAsset` skips invoking OS Explorer/default viewer so automated tests stay headless.
    pub headless: bool,
    /// When `true`, visual embeddings, faces, OCR, and speech extraction run during `ScanNow`.
    pub compute_embeddings: bool,
}

impl Default for AppServiceConfig {
    fn default() -> Self {
        Self {
            headless: false,
            compute_embeddings: true,
        }
    }
}

/// Time-aligned speech transcript segment attached to an asset.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptSnippet {
    pub segment_id: i64,
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub text: String,
    /// Language reported by the transcriber, when it reported one (F2.20).
    #[serde(default)]
    pub lang: Option<String>,
    /// Model that produced this segment, when known (F2.20). Legacy JSON has no value, so the
    /// store falls back to the `asr` stage model id.
    #[serde(default)]
    pub model_id: Option<String>,
}

/// Time-aligned OCR text block attached to an asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrSnippet {
    pub block_id: i64,
    pub ts_ms: TsMs,
    pub text: String,
    /// Normalized `[x1, y1, x2, y2]` corners, the same convention as the `ocr_blocks` columns
    /// (unlike [`FaceSnippet::bbox`], which is `[x1, y1, largura, altura]`). JSON written before
    /// F2.20 has no bbox and deserializes to the whole frame (`[0, 0, 1, 1]`).
    #[serde(default = "default_ocr_bbox")]
    pub bbox: [f32; 4],
    /// Detector confidence, when known (F2.20).
    #[serde(default)]
    pub confidence: Option<f32>,
    /// Detected language, when known (F2.20).
    #[serde(default)]
    pub lang: Option<String>,
}

impl Default for OcrSnippet {
    fn default() -> Self {
        Self {
            block_id: 0,
            ts_ms: 0,
            text: String::new(),
            bbox: default_ocr_bbox(),
            confidence: None,
            lang: None,
        }
    }
}

/// Whole-frame OCR bbox used when a snippet carries no geometry (old JSON, F2.20).
fn default_ocr_bbox() -> [f32; 4] {
    [0.0, 0.0, 1.0, 1.0]
}

/// Detected video scene boundary.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SceneSnippet {
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    #[serde(default)]
    pub rep_ts_ms: Option<TsMs>,
    #[serde(default)]
    pub visual_vec_f32: Vec<f32>,
    #[serde(default)]
    pub caption: Option<String>,
}

/// Detected face region & identity metadata on an asset.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FaceSnippet {
    pub face_id: i64,
    pub person_id: Option<PersonId>,
    pub bbox: [f32; 4],
    pub confidence: f32,
    #[serde(default)]
    pub embedding: Vec<f32>,
    #[serde(default)]
    pub locked_person: bool,
}

/// Similar person suggestion for merge review in the UI.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SimilarPersonSuggestion {
    pub person_id: PersonId,
    pub name: String,
    pub similarity: f32,
}

/// Aggregated person cluster summary exposed to the UI.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PersonClusterView {
    pub person_id: PersonId,
    pub name: String,
    pub face_count: usize,
    pub asset_ids: Vec<AssetId>,
    pub cover_asset_id: Option<AssetId>,
    #[serde(default)]
    pub cover_thumb_path: Option<String>,
    #[serde(default)]
    pub cover_face_bbox: Option<[f32; 4]>,
    #[serde(default)]
    pub suggested_merges: Vec<SimilarPersonSuggestion>,
}

/// Exact or near-duplicate group exposed to the UI.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateGroupView {
    pub group_id: String,
    /// Stable id of the group (sorted asset ids joined by `-`), used by F5.12 decisions.
    #[serde(default)]
    pub signature: String,
    pub is_exact: bool,
    pub asset_ids: Vec<AssetId>,
    pub best_asset_id: Option<AssetId>,
    /// The user ignored this group; it stays in the list so it can be restored.
    #[serde(default)]
    pub ignored: bool,
}

/// Persisted decision about one duplicate group (F5.12).
///
/// Keyed by [`DuplicateGroupView::signature`] because the display `group_id` is regenerated on
/// every duplicate pass. `best_asset_id` records "manter melhor"; `ignored` records "ignorar
/// grupo". Both survive a restart through `library.json` or the DB catalog metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateGroupChoice {
    pub signature: String,
    #[serde(default)]
    pub group_id: String,
    #[serde(default)]
    pub best_asset_id: Option<AssetId>,
    #[serde(default)]
    pub ignored: bool,
}

/// Saved smart-folder filter query.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartFolder {
    pub id: String,
    pub name: String,
    pub query: String,
    pub min_rating: Option<i32>,
    pub favorite_only: bool,
    pub has_speech: Option<bool>,
    pub has_text: Option<bool>,
}

pub use uv_ml::ExecutionProviderPreference;

/// Runtime performance, hardware, and AI pipeline configuration exposed in Settings.
fn default_true() -> bool {
    true
}

/// Default debounce window for incremental watcher batches (F4.5), in milliseconds.
fn default_watch_debounce_ms() -> u64 {
    watch::DEFAULT_WATCH_DEBOUNCE_MS
}

/// Runtime performance, hardware, and AI pipeline configuration exposed in Settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeSettings {
    pub execution_provider: ExecutionProviderPreference,
    pub intra_threads: usize,
    pub vram_budget_gb: f32,
    pub enable_visual_embeddings: bool,
    pub enable_ocr: bool,
    pub enable_asr: bool,
    pub enable_face_detection: bool,
    pub enable_scene_detection: bool,
    pub max_audio_transcribe_secs: u64,
    #[serde(default = "default_true")]
    pub watch_directories_auto: bool,
    /// F4.5: quiet window (ms) before a watcher batch is applied, clamped to `50..=10_000`.
    ///
    /// Changes under a root are coalesced per path and applied as **one incremental batch** after
    /// this window, touching only the affected paths (create/modify/rename/delete). `0` means the
    /// default of 500 ms. JSON-only libraries ignore it: they have no per-path pipeline and fall
    /// back to a full library rescan.
    #[serde(default = "default_watch_debounce_ms")]
    pub watch_debounce_ms: u64,
    /// F3.8: apply the local adult filter by default when browsing/searching.
    ///
    /// Off by default: adult content stays indexed, tagged and searchable. Turning it on hides
    /// assets whose persisted local score is at/above `ADULT_SCORE_THRESHOLD` unless the query
    /// explicitly says `adulto:sim`.
    #[serde(default)]
    pub adult_filter_default: bool,
    /// F3.8: presentation-only discrete mode. When on, thumbnails of high-score assets are
    /// blurred. It never removes, hides or reorders anything, and it is off by default.
    #[serde(default)]
    pub discrete_mode: bool,
    /// F6.13: how many days a move journal entry can be undone (default 7).
    #[serde(default = "default_move_retention_days")]
    pub move_journal_retention_days: u64,
}

fn default_move_retention_days() -> u64 {
    uv_ingest::DEFAULT_MOVE_UNDO_RETENTION_DAYS
}

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            execution_provider: ExecutionProviderPreference::Auto,
            intra_threads: 4,
            vram_budget_gb: 6.0,
            enable_visual_embeddings: true,
            enable_ocr: true,
            enable_asr: true,
            enable_face_detection: true,
            enable_scene_detection: true,
            max_audio_transcribe_secs: 0,
            watch_directories_auto: true,
            watch_debounce_ms: watch::DEFAULT_WATCH_DEBOUNCE_MS,
            adult_filter_default: false,
            discrete_mode: false,
            move_journal_retention_days: default_move_retention_days(),
        }
    }
}

/// Serde default for the runtime provider/dtype fields: never claim a provider we did not observe.
fn unknown_runtime_label() -> String {
    "unknown".to_owned()
}

/// Per-model inventory entry from `models/manifest.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInventoryItem {
    pub id: String,
    pub name: String,
    pub role: String,
    pub files_present: bool,
    pub total_bytes: u64,
    pub mode_label: String,
    /// Execution provider that actually committed this model's session (F4.4).
    ///
    /// `"unknown"` when the model is not loaded, so the UI never shows the requested
    /// preference as if it were the real backend.
    #[serde(default = "unknown_runtime_label")]
    pub active_provider: String,
    /// Weight dtype actually selected on disk (`fp16`, `int8`, ...) or `"unknown"`.
    #[serde(default = "unknown_runtime_label")]
    pub dtype: String,
    /// Measured load time of this model's sessions in milliseconds, when available.
    #[serde(default)]
    pub load_ms: Option<u64>,
    /// License declared by the model manifest (F5.14), shown during onboarding.
    #[serde(default)]
    pub license: String,
}

/// Live local dependency & model readiness summary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyStatus {
    pub ffmpeg_ok: bool,
    pub ffmpeg_detail: String,
    pub ffprobe_ok: bool,
    pub ffprobe_detail: String,
    pub system_ocr_ok: bool,
    pub system_ocr_detail: String,
    pub models_manifest_ok: bool,
    pub models_total: usize,
    pub models_present: usize,
    pub models_detail: String,
    pub library_writable: bool,
    #[serde(default)]
    pub nvidia_gpu_ok: bool,
    #[serde(default)]
    pub nvidia_gpu_detail: String,
    #[serde(default)]
    pub cuda_runtime_ok: bool,
    #[serde(default)]
    pub cuda_runtime_detail: String,
    #[serde(default)]
    pub active_ort_backend: String,
    /// Distinct execution providers actually backing loaded models (F4.4), sorted and deduped.
    #[serde(default)]
    pub providers_in_use: Vec<String>,
    #[serde(default)]
    pub cuda_provisioning: bool,
    #[serde(default)]
    pub cuda_restart_required: bool,
    #[serde(default)]
    pub cuda_notice: Option<String>,
    pub checked_at_unix_ms: i64,
}

/// Honest summary of what is missing at runtime (F5.14).
///
/// The UI shows this as a persistent banner. `ai_available` is only `true` when the manifest is
/// present **and** every declared model file exists, so the message never promises an AI pipeline
/// that cannot run. Basic features (grid, rating, manual tags, FTS search) are always available.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DegradedModeStatus {
    pub active: bool,
    pub ai_available: bool,
    /// Human-readable missing items (`FFmpeg`, `3/8 modelos de IA`, ...).
    pub missing: Vec<String>,
    /// Names of the models whose files are not on disk.
    pub missing_models: Vec<String>,
    pub message: String,
}

/// Builds the degraded-mode banner state from the last dependency probe (F5.14).
#[must_use]
pub fn degraded_mode_status(
    deps: &DependencyStatus,
    models: &[ModelInventoryItem],
) -> DegradedModeStatus {
    let mut missing: Vec<String> = Vec::new();
    if !deps.ffmpeg_ok {
        missing.push("FFmpeg".to_owned());
    }
    if !deps.ffprobe_ok {
        missing.push("FFprobe".to_owned());
    }
    let models_total = models.len().max(deps.models_total);
    let models_present = if models.is_empty() {
        deps.models_present
    } else {
        models.iter().filter(|model| model.files_present).count()
    };
    let ai_available =
        deps.models_manifest_ok && models_total > 0 && models_present == models_total;
    let missing_models: Vec<String> = models
        .iter()
        .filter(|model| !model.files_present)
        .map(|model| model.name.clone())
        .collect();
    if !ai_available {
        if models_total == 0 {
            missing.push("modelos de IA (manifesto ausente)".to_owned());
        } else {
            missing.push(format!("{models_present}/{models_total} modelos de IA"));
        }
    }

    let mut message = String::new();
    if !missing.is_empty() {
        message.push_str("Modo degradado: falta ");
        message.push_str(&missing.join(" · "));
        message.push_str(". ");
        if !deps.ffmpeg_ok || !deps.ffprobe_ok {
            message.push_str(
                "Sem FFmpeg/FFprobe, miniaturas de vídeo, detecção de cenas e transcrição não funcionam. Instale o FFmpeg e reabra o app. ",
            );
        }
        if !ai_available {
            message.push_str(
                "A IA não está disponível: busca visual, legendas automáticas, tags de IA, rostos, OCR e fala não devem ser esperados até os modelos serem instalados em Configurações & Modelos → Provisionar modelos. ",
            );
        }
        message.push_str(
            "Continuam funcionando: grade, notas, favoritos, tags manuais e busca por texto/FTS.",
        );
    }

    DegradedModeStatus {
        active: !missing.is_empty(),
        ai_available,
        missing,
        missing_models,
        message,
    }
}

/// Serializable catalog entry maintained by `AppService`'s core actor (never exposed as SQL to views).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CatalogAsset {
    pub id: AssetId,
    pub path: PathBuf,
    pub rel_path: String,
    pub file_name: String,
    pub kind: AssetKind,
    #[serde(default)]
    pub file_size_bytes: u64,
    #[serde(default)]
    pub modified_at_ms: i64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<TsMs>,
    pub captured_at_ms: Option<i64>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    #[serde(default)]
    pub camera_make: Option<String>,
    #[serde(default)]
    pub camera_model: Option<String>,
    #[serde(default)]
    pub content_hash: String,
    #[serde(default)]
    pub phash: Option<i64>,
    pub dominant_color: Option<String>,
    pub aspect_ratio: Option<f32>,
    pub thumb_256_path: Option<String>,
    #[serde(default)]
    pub thumb_1024_path: Option<String>,
    /// True when the source format has no decoder available and no preview can be generated.
    #[serde(default)]
    pub preview_unavailable: bool,
    /// Local adult-content score (F3.8) in `0.0..=1.0`; `None` when the tagger never ran.
    #[serde(default)]
    pub adult_score: Option<f32>,
    /// Provenance of [`Self::adult_score`] (scorer + formula version).
    #[serde(default)]
    pub adult_score_model: Option<String>,
    #[serde(default)]
    pub ai_caption: Option<String>,
    #[serde(default)]
    pub ai_tags: Vec<String>,
    pub rating: i32,
    pub favorite: bool,
    pub tags: Vec<TagId>,
    pub people: Vec<PersonId>,
    pub faces: Vec<i64>,
    #[serde(default)]
    pub transcript_segments: Vec<TranscriptSnippet>,
    #[serde(default)]
    pub ocr_blocks: Vec<OcrSnippet>,
    #[serde(default)]
    pub scenes: Vec<SceneSnippet>,
    #[serde(default)]
    pub face_entries: Vec<FaceSnippet>,
    #[serde(default)]
    pub duplicate_group: Option<String>,
    #[serde(default)]
    pub best_shot_score: f32,
    #[serde(default)]
    pub is_best_shot: bool,
    pub text_blob: String,
    pub visual_vec_f32: Option<Vec<f32>>,
    pub xmp_exported: bool,
    #[serde(default)]
    pub vlm_done: bool,
    #[serde(default)]
    pub ocr_done: bool,
    #[serde(default)]
    pub faces_done: bool,
    #[serde(default)]
    pub asr_done: bool,
    #[serde(default)]
    pub scenes_done: bool,
    /// Per-stage status and provenance. Legacy assets start as `LegacyUnverified`.
    #[serde(default)]
    pub stages: AssetStages,
}

/// Alias for [`UiSnapshot`].
pub type ServiceSnapshot = UiSnapshot;

/// Non-SQL UI snapshot kept synchronized with `ServiceActor` for zero-lag rendering.
#[derive(Clone, Debug, Default)]
pub struct UiSnapshot {
    pub library_id: Option<LibraryId>,
    pub library_name: String,
    pub library_dir: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub roots: Vec<PathBuf>,
    pub paused: bool,
    pub counts: LibraryCounts,
    pub assets: Vec<CatalogAsset>,
    /// Grid pages loaded through the keyset query (F2.5). Empty when paging is not active.
    pub paged_assets: Vec<CatalogAsset>,
    /// Cursor of the next page: `(capture sort key, asset id)`; `None` when nothing is left.
    pub page_cursor: Option<(i64, i64)>,
    pub page_has_more: bool,
    /// True when the open library runs on `library.db` and the grid is served by pages.
    pub paging_active: bool,
    pub detached_asset_count: usize,
    pub unused_cache_bytes: u64,
    pub tags: HashMap<TagId, String>,
    pub people_names: HashMap<PersonId, String>,
    pub people: Vec<PersonClusterView>,
    /// F6.12/F6.13: exact-duplicate map (`duplicate asset id -> canonical asset id`) for the badge
    /// and the "mostrar duplicatas" filter.
    pub duplicates: HashMap<AssetId, AssetId>,
    pub duplicate_groups: Vec<DuplicateGroupView>,
    pub smart_folders: Vec<SmartFolder>,
    /// Saved free-text tags (F3.4); they are queries, not real tags.
    pub custom_tags: Vec<CustomTag>,
    pub volumes: Vec<VolumeInfo>,
    pub dependencies: DependencyStatus,
    pub runtime_settings: RuntimeSettings,
    pub model_inventory: Vec<ModelInventoryItem>,
    /// F3.9: report of the last batch face reclustering run, when one ran in this session.
    pub face_recluster_report: Option<FaceReclusterReport>,
    /// F3.10: report of the last batch quality reindex, when one ran in this session.
    pub reindex_report: Option<ReindexReport>,
    /// F3.9: merge undo log, most recent first. DB libraries load it from `person_merges`;
    /// JSON-only libraries keep it for the session only (documented limitation).
    pub person_merges: Vec<PersonMergeRecord>,
    /// F4.6: stage, rate and ETA of the running scan/reindex/watcher batch.
    pub progress: ProgressView,
    /// F5.19: caption/tag/OCR/faces/ASR progress after the fast pass.
    pub heavy_progress: HeavyProgressView,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LibraryCatalog {
    pub library_id: LibraryId,
    pub name: String,
    pub roots: Vec<PathBuf>,
    pub paused: bool,
    pub next_asset_id: AssetId,
    pub next_tag_id: TagId,
    #[serde(default = "default_one")]
    pub next_person_id: PersonId,
    #[serde(default = "default_one")]
    pub next_face_id: i64,
    pub assets: Vec<CatalogAsset>,
    #[serde(default)]
    pub detached_assets: Vec<CatalogAsset>,
    pub tags: HashMap<TagId, String>,
    pub people: HashMap<PersonId, String>,
    #[serde(default = "default_smart_folders")]
    pub smart_folders: Vec<SmartFolder>,
    /// Free-text tags scored against the visual space at query time (F3.4).
    ///
    /// These are saved queries, not evidence: they never create `asset_tags` rows.
    #[serde(default)]
    pub custom_tags: Vec<CustomTag>,
}

fn default_one() -> i64 {
    1
}

fn default_smart_folders() -> Vec<SmartFolder> {
    vec![
        SmartFolder {
            id: "smart.favorites".into(),
            name: "Favoritos 4-5★".into(),
            query: String::new(),
            min_rating: Some(4),
            favorite_only: true,
            has_speech: None,
            has_text: None,
        },
        SmartFolder {
            id: "smart.speech".into(),
            name: "Vídeos e Áudios com Fala".into(),
            query: String::new(),
            min_rating: None,
            favorite_only: false,
            has_speech: Some(true),
            has_text: None,
        },
        SmartFolder {
            id: "smart.ocr".into(),
            name: "Documentos e Capturas (OCR)".into(),
            query: String::new(),
            min_rating: None,
            favorite_only: false,
            has_speech: None,
            has_text: Some(true),
        },
        SmartFolder {
            id: "smart.top_shots".into(),
            name: "Melhores Cliques (5★)".into(),
            query: String::new(),
            min_rating: Some(5),
            favorite_only: false,
            has_speech: None,
            has_text: None,
        },
    ]
}

/// Returns true if an asset has already been fully indexed for the given runtime settings and cache directory.
pub fn is_asset_fully_indexed(
    asset: &CatalogAsset,
    settings: &RuntimeSettings,
    compute_embeddings: bool,
    cache_dir: &Path,
) -> bool {
    // 1. Verify original file exists on disk with matching size and modified time (or content hash fallback)
    if !asset.path.is_file() {
        return false;
    }
    let Ok(meta) = fs::metadata(&asset.path) else {
        return false;
    };
    let file_sz = meta.len();
    let mod_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);

    let file_matches = (file_sz == asset.file_size_bytes && mod_ms == asset.modified_at_ms)
        || (!asset.content_hash.is_empty()
            && content_hash(&asset.path)
                .map(|h| hex_encode(&h) == asset.content_hash)
                .unwrap_or(false));

    if !file_matches {
        return false;
    }

    // 2. Verify thumbnails exist for visual media (Photo / Video), unless the format has no decoder.
    if (asset.kind == AssetKind::Photo || asset.kind == AssetKind::Video)
        && !asset.preview_unavailable
    {
        let Some(t256) = &asset.thumb_256_path else {
            return false;
        };
        if t256.is_empty() || !cache_dir.join(t256).is_file() {
            return false;
        }
        let Some(t1024) = &asset.thumb_1024_path else {
            return false;
        };
        if t1024.is_empty() || !cache_dir.join(t1024).is_file() {
            return false;
        }
    }

    // 3. When compute_embeddings is true, check enabled AI pipeline stages.
    if compute_embeddings {
        if (asset.kind == AssetKind::Photo || asset.kind == AssetKind::Video)
            && settings.enable_visual_embeddings
        {
            if !asset.stages.visual_embedding.is_usable()
                || (asset.stages.visual_embedding.is_done() && asset.visual_vec_f32.is_none())
            {
                return false;
            }
            if !asset.stages.caption.is_usable()
                || (asset.stages.caption.is_done() && asset.ai_caption.is_none())
            {
                return false;
            }
            if !asset.stages.tags.is_usable() {
                return false;
            }
        }
        if (asset.kind == AssetKind::Photo || asset.kind == AssetKind::Video)
            && settings.enable_ocr
            && !asset.stages.ocr.is_usable()
        {
            return false;
        }
        if (asset.kind == AssetKind::Photo || asset.kind == AssetKind::Video)
            && settings.enable_face_detection
            && !asset.stages.faces.is_usable()
        {
            return false;
        }
        if asset.kind == AssetKind::Video {
            if settings.enable_scene_detection && !asset.stages.scenes.is_usable() {
                return false;
            }
            if settings.enable_asr && !asset.stages.asr.is_usable() {
                return false;
            }
        }
        if asset.kind == AssetKind::Audio && settings.enable_asr && !asset.stages.asr.is_usable() {
            return false;
        }
    }

    true
}

/// Persisted application state (`app_state.json` in the app data directory).
///
/// F5.14: `onboarding_completed` is what separates a first run from an existing installation. It is
/// only set when the user finishes (or explicitly skips) the welcome screen, so a crash in the
/// middle of onboarding shows it again instead of pretending the setup is done.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppState {
    #[serde(default)]
    pub last_library_dir: Option<PathBuf>,
    #[serde(default)]
    pub onboarding_completed: bool,
}

fn app_state_path() -> PathBuf {
    default_app_data_dir().join("app_state.json")
}

/// Loads `app_state.json`, falling back to defaults when it is missing or unreadable.
#[must_use]
pub fn load_app_state() -> AppState {
    let path = app_state_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return AppState::default();
    };
    serde_json::from_str(&raw).unwrap_or_else(|error| {
        tracing::warn!(path = %path.display(), error = %error, "invalid app state; using defaults");
        AppState::default()
    })
}

/// Writes `app_state.json` (best effort: the app must still open when the state file is read-only).
pub fn save_app_state(state: &AppState) {
    let app_dir = default_app_data_dir();
    if fs::create_dir_all(&app_dir).is_err() {
        return;
    }
    if let Ok(json) = serde_json::to_string_pretty(state) {
        let _ = fs::write(app_state_path(), json);
    }
}

/// What the startup should do with the onboarding screen (F5.14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnboardingDecision {
    /// No completed onboarding was recorded: show the welcome screen.
    FirstRun,
    /// Onboarding is done and the library still exists: open it and show the grid.
    ExistingLibrary,
    /// Onboarding is done but the library is gone: ask where it is.
    NeedsLibrary,
}

/// Decides the startup path without touching the filesystem (F5.14).
#[must_use]
pub fn onboarding_decision(onboarding_completed: bool, library_exists: bool) -> OnboardingDecision {
    match (onboarding_completed, library_exists) {
        (true, true) => OnboardingDecision::ExistingLibrary,
        (true, false) => OnboardingDecision::NeedsLibrary,
        (false, _) => OnboardingDecision::FirstRun,
    }
}

/// How the user left the onboarding screen (F5.14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnboardingChoice {
    /// Start with the AI pipeline enabled and scan the chosen root.
    StartWithAi,
    /// Explicitly continue without AI: no root is scanned and no AI is promised.
    ContinueWithoutAi,
}

/// Result of finishing onboarding (F5.14).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OnboardingPlan {
    pub onboarding_completed: bool,
    /// Root to attach (and scan). `None` when the user chose "continue without AI" or picked none.
    pub add_root: Option<PathBuf>,
    /// Whether the AI stages stay enabled.
    pub ai_enabled: bool,
}

/// Pure result of the onboarding choice (F5.14).
///
/// "Continuar sem IA" never attaches a root, so the app never starts a scan the user did not ask
/// for; it only marks onboarding as done and leaves the library empty until a folder is added.
#[must_use]
pub fn plan_onboarding(choice: OnboardingChoice, root: Option<&Path>) -> OnboardingPlan {
    match choice {
        OnboardingChoice::StartWithAi => OnboardingPlan {
            onboarding_completed: true,
            add_root: root.map(Path::to_path_buf),
            ai_enabled: true,
        },
        OnboardingChoice::ContinueWithoutAi => OnboardingPlan {
            onboarding_completed: true,
            add_root: None,
            ai_enabled: false,
        },
    }
}

/// Marks onboarding as completed and remembers the library (F5.14).
pub fn persist_onboarding_completed(library_dir: &Path) {
    let mut state = load_app_state();
    state.onboarding_completed = true;
    state.last_library_dir = Some(library_dir.to_path_buf());
    save_app_state(&state);
}

/// Resolves the last opened library directory if present, otherwise `default_library_dir()`.
#[must_use]
pub fn resolve_startup_library_dir() -> PathBuf {
    if let Some(dir) = load_app_state().last_library_dir {
        return dir;
    }
    default_library_dir()
}

fn persist_last_library_dir(dir: &Path) {
    let mut state = load_app_state();
    state.last_library_dir = Some(dir.to_path_buf());
    save_app_state(&state);
}

/// Returns `%LOCALAPPDATA%\UltraVision` (or a portable fallback directory if unset).
#[must_use]
pub fn default_app_data_dir() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        && !local.is_empty()
    {
        return PathBuf::from(local).join("UltraVision");
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))
        && !home.is_empty()
    {
        return PathBuf::from(home).join(".ultravision");
    }
    PathBuf::from(".ultravision")
}

/// Returns `%LOCALAPPDATA%\UltraVision\libraries\default`.
#[must_use]
pub fn default_library_dir() -> PathBuf {
    default_app_data_dir().join("libraries").join("default")
}

/// Probes `ffmpeg`, `ffprobe`, `models/manifest.json`, and library writability.
#[must_use]
pub fn probe_dependencies(library_dir: Option<&Path>) -> DependencyStatus {
    probe_dependencies_with(library_dir, None)
}

/// Same as [`probe_dependencies`], also summarising the providers loaded models really use.
#[must_use]
pub fn probe_dependencies_with(
    library_dir: Option<&Path>,
    manager: Option<&OrtModelManager>,
) -> DependencyStatus {
    let (ffmpeg_ok, ffmpeg_detail) = probe_binary("ffmpeg", &["-version"]);
    let (ffprobe_ok, ffprobe_detail) = probe_binary("ffprobe", &["-version"]);
    let sys_ocr = uv_ml::check_system_ocr_available();
    let system_ocr_ok = sys_ocr != uv_ml::SystemOcrEngine::Unavailable;
    let system_ocr_detail = sys_ocr.as_str().to_owned();

    let manifest_candidates = [
        PathBuf::from("models/manifest.json"),
        uv_ml::default_models_dir().join("manifest.json"),
        default_app_data_dir().join("models").join("manifest.json"),
    ];
    let mut models_manifest_ok = false;
    let mut models_total = 0usize;
    let mut models_present = 0usize;
    let mut models_detail = "models/manifest.json não encontrado".to_owned();

    for manifest_path in &manifest_candidates {
        if manifest_path.is_file()
            && let Ok(raw) = fs::read_to_string(manifest_path)
            && let Ok(manifest) = serde_json::from_str::<ModelManifest>(&raw)
        {
            models_manifest_ok = true;
            models_total = manifest.models.len();
            let base_dir = manifest_path
                .parent()
                .unwrap_or_else(|| Path::new("models"));
            for m in &manifest.models {
                let all_files_exist = m
                    .files
                    .iter()
                    .all(|f| base_dir.join(&f.path).is_file() || Path::new(&f.path).is_file());
                if all_files_exist && !m.files.is_empty() {
                    models_present += 1;
                }
            }
            models_detail = format!(
                "{models_present}/{models_total} modelos em disco (fallback determinístico ativo)"
            );
            break;
        }
    }

    let library_writable = library_dir.is_some_and(|d| d.is_dir());
    let hw = cached_nvidia_hardware();
    let models_dir = uv_ml::default_models_dir();
    let cuda_st = inspect_cuda_runtime(Some(&models_dir));
    let cuda_runtime_detail = if cuda_st.ready {
        format!(
            "CUDA 13 + cuDNN 9 pronto ({})",
            cuda_st
                .cuda_dir
                .as_ref()
                .map_or_else(|| "cuda".to_owned(), |d| d.display().to_string())
        )
    } else if !hw.nvidia_gpu_present {
        "Não necessário (sem GPU NVIDIA; usando DirectML/CPU)".to_owned()
    } else if cuda_st.missing_dlls.is_empty() {
        "Runtime CUDA não baixado (DirectML ativo como fallback)".to_owned()
    } else {
        format!("Incompleto (faltam: {})", cuda_st.missing_dlls.join(", "))
    };
    let active_ort_backend = match loaded_ort_flavor() {
        Some(LoadedOrtFlavor::Cuda) => format!("CUDA GPU ({})", hw.detail),
        Some(LoadedOrtFlavor::DirectML) => "DirectML (GPU Windows)".to_owned(),
        Some(LoadedOrtFlavor::System) => "ONNX do Sistema / CPU".to_owned(),
        None => {
            if hw.nvidia_gpu_present && cuda_st.ready {
                "CUDA GPU pronto (será ativado na 1ª inferência)".to_owned()
            } else {
                "DirectML GPU / CPU (será ativado na 1ª inferência)".to_owned()
            }
        }
    };

    DependencyStatus {
        ffmpeg_ok,
        ffmpeg_detail,
        ffprobe_ok,
        ffprobe_detail,
        system_ocr_ok,
        system_ocr_detail,
        models_manifest_ok,
        models_total,
        models_present,
        models_detail,
        library_writable,
        nvidia_gpu_ok: hw.nvidia_gpu_present,
        nvidia_gpu_detail: hw.detail.clone(),
        cuda_runtime_ok: cuda_st.ready,
        cuda_runtime_detail,
        active_ort_backend,
        providers_in_use: runtime_providers_in_use(manager),
        cuda_provisioning: false,
        cuda_restart_required: false,
        cuda_notice: None,
        checked_at_unix_ms: now_ms(),
    }
}

/// Distinct execution providers actually backing loaded models, sorted and deduplicated.
///
/// Empty means no model is loaded yet (nothing to report), never a guessed provider.
#[must_use]
pub fn runtime_providers_in_use(manager: Option<&OrtModelManager>) -> Vec<String> {
    let Some(manager) = manager else {
        return Vec::new();
    };
    let mut providers: Vec<String> = manager
        .runtime_inventory()
        .into_iter()
        .map(|info| info.provider.as_str().to_owned())
        .collect();
    providers.sort_by_key(|provider| provider_rank(provider));
    providers.dedup();
    providers
}

/// Stable display order for execution providers (`cuda` → `directml` → `cpu` → fallback).
fn provider_rank(provider: &str) -> u8 {
    match provider {
        "cuda" => 0,
        "directml" => 1,
        "cpu" => 2,
        "deterministic-offline" => 3,
        _ => 4,
    }
}

fn cached_nvidia_hardware() -> &'static NvidiaHardwareProbe {
    static HW_PROBE: OnceLock<NvidiaHardwareProbe> = OnceLock::new();
    HW_PROBE.get_or_init(detect_nvidia_cuda_hardware)
}

fn apply_cuda_policy_to_deps(deps: &mut DependencyStatus, pref: ExecutionProviderPreference) {
    if deps.cuda_provisioning {
        return;
    }
    match pref {
        ExecutionProviderPreference::Cuda => {
            if !deps.nvidia_gpu_ok {
                deps.cuda_restart_required = false;
                deps.cuda_notice = Some(format!(
                    "⚠ Hardware incompatível com CUDA ({}). Usando fallback automático: DirectML e, por último, CPU.",
                    deps.nvidia_gpu_detail
                ));
            } else if deps.cuda_runtime_ok {
                let restart =
                    is_ort_env_initialized() && loaded_ort_flavor() != Some(LoadedOrtFlavor::Cuda);
                deps.cuda_restart_required = restart;
                deps.cuda_notice = Some(if restart {
                    "Runtime CUDA 13 pronto em disco! Clique em 'Reiniciar agora em CUDA' para trocar a DLL em memória.".to_owned()
                } else {
                    "✅ CUDA 13 + cuDNN 9 ativo como provedor prioritário.".to_owned()
                });
            } else {
                deps.cuda_restart_required = false;
                deps.cuda_notice = Some(
                    "GPU NVIDIA detectada. Selecione CUDA ou clique em Provisionar CUDA para baixar os arquivos exclusivos (Fallback ativo: DirectML → CPU)."
                        .to_owned(),
                );
            }
        }
        ExecutionProviderPreference::Auto => {
            if deps.nvidia_gpu_ok && deps.cuda_runtime_ok {
                let restart =
                    is_ort_env_initialized() && loaded_ort_flavor() != Some(LoadedOrtFlavor::Cuda);
                deps.cuda_restart_required = restart;
                deps.cuda_notice = if restart {
                    Some(
                        "CUDA 13 disponível! Reinicie para priorizar CUDA na próxima sessão."
                            .to_owned(),
                    )
                } else {
                    Some("✅ Modo Auto priorizando CUDA (fallback: DirectML → CPU).".to_owned())
                };
            } else {
                deps.cuda_restart_required = false;
                deps.cuda_notice = None;
            }
        }
        ExecutionProviderPreference::DirectML | ExecutionProviderPreference::Cpu => {
            deps.cuda_restart_required = false;
            deps.cuda_notice = None;
        }
    }
}

fn probe_binary(name: &str, args: &[&str]) -> (bool, String) {
    let mut candidates = vec![PathBuf::from(name)];
    let local_bin = default_app_data_dir()
        .join("bin")
        .join(format!("{name}.exe"));
    candidates.push(local_bin);

    for bin in candidates {
        if let Ok(output) = Command::new(&bin).args(args).output()
            && output.status.success()
        {
            let first_line = String::from_utf8_lossy(&output.stdout)
                .lines()
                .next()
                .unwrap_or("ok")
                .trim()
                .to_owned();
            return (true, first_line);
        }
    }
    (
        false,
        format!("{name} não encontrado no PATH (fallback ativo)"),
    )
}

/// Inspects `models/manifest.json` and returns per-model file availability & execution mode.
#[must_use]
pub fn probe_model_inventory() -> Vec<ModelInventoryItem> {
    probe_model_inventory_with(None)
}

/// Same as [`probe_model_inventory`], enriched with the provider/dtype/load time that the
/// manager's live sessions really use (F4.4). Models that are not loaded report `"unknown"`.
#[must_use]
pub fn probe_model_inventory_with(manager: Option<&OrtModelManager>) -> Vec<ModelInventoryItem> {
    let runtime = manager
        .map(OrtModelManager::runtime_inventory)
        .unwrap_or_default();
    let manifest_candidates = [
        PathBuf::from("models/manifest.json"),
        uv_ml::default_models_dir().join("manifest.json"),
        default_app_data_dir().join("models").join("manifest.json"),
    ];
    for manifest_path in &manifest_candidates {
        if manifest_path.is_file()
            && let Ok(raw) = fs::read_to_string(manifest_path)
            && let Ok(manifest) = serde_json::from_str::<ModelManifest>(&raw)
        {
            let base_dir = manifest_path
                .parent()
                .unwrap_or_else(|| Path::new("models"));
            return manifest
                .models
                .iter()
                .map(|m| {
                    let mut total_bytes = 0u64;
                    let mut all_present = !m.files.is_empty();
                    let mut all_real_weights = !m.files.is_empty();
                    for f in &m.files {
                        let p1 = base_dir.join(&f.path);
                        let p2 = Path::new(&f.path);
                        let resolved = if p1.is_file() {
                            Some(p1)
                        } else if p2.is_file() {
                            Some(p2.to_path_buf())
                        } else {
                            None
                        };
                        if let Some(rp) = resolved {
                            let sz = fs::metadata(&rp).map(|md| md.len()).unwrap_or(0);
                            total_bytes += sz;
                            if f.bytes == 0 || sz < 1024 {
                                all_real_weights = false;
                            }
                        } else {
                            all_present = false;
                            all_real_weights = false;
                        }
                    }
                    let mode_label = if all_present && all_real_weights {
                        "ONNX Ativo".to_owned()
                    } else if all_present {
                        "Compacto / Fallback Determinístico".to_owned()
                    } else {
                        "Fallback Determinístico Offline".to_owned()
                    };
                    let (active_provider, dtype, load_ms) = summarize_runtime_for(&runtime, &m.id);
                    ModelInventoryItem {
                        id: m.id.clone(),
                        name: m.name.clone(),
                        role: format!("{:?}", m.role),
                        files_present: all_present,
                        total_bytes,
                        mode_label,
                        active_provider,
                        dtype,
                        load_ms,
                        license: m.license.clone(),
                    }
                })
                .collect();
        }
    }
    Vec::new()
}

/// Collapses every loaded session of `model_id` into `(provider, dtype, load_ms)`.
///
/// A model with several ONNX files (e.g. Florence-2) may run on different providers per file;
/// all distinct values are reported joined by `" + "` instead of hiding the split. The load time
/// is the sum of its sessions and stays `None` unless every session measured one.
fn summarize_runtime_for(
    runtime: &[uv_ml::ModelRuntimeInfo],
    model_id: &str,
) -> (String, String, Option<u64>) {
    let matching: Vec<&uv_ml::ModelRuntimeInfo> = runtime
        .iter()
        .filter(|info| info.model_id == model_id)
        .collect();
    if matching.is_empty() {
        return ("unknown".to_owned(), "unknown".to_owned(), None);
    }
    let mut providers: Vec<&str> = matching.iter().map(|info| info.provider.as_str()).collect();
    providers.sort_by_key(|provider| provider_rank(provider));
    providers.dedup();
    let mut dtypes: Vec<&str> = matching.iter().map(|info| info.dtype.as_str()).collect();
    dtypes.sort_unstable();
    dtypes.dedup();
    let load_ms = matching
        .iter()
        .map(|info| info.load_ms)
        .collect::<Option<Vec<u64>>>()
        .map(|values| values.iter().sum());
    (providers.join(" + "), dtypes.join(" + "), load_ms)
}

fn runtime_settings_path() -> PathBuf {
    default_app_data_dir().join("runtime_settings.json")
}

fn load_runtime_settings() -> RuntimeSettings {
    let path = runtime_settings_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str::<RuntimeSettings>(&s).ok())
        .unwrap_or_default()
}

fn save_runtime_settings(settings: &RuntimeSettings) {
    let path = runtime_settings_path();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(settings) {
        let _ = fs::write(path, json);
    }
}

/// Handle to the background `AppService` actor communicating strictly via [`AppCommand`] / [`AppEvent`].
pub struct AppService {
    cmd_tx: Sender<AppCommand>,
    event_rx: Receiver<AppEvent>,
    worker: Option<JoinHandle<()>>,
    shell: Arc<WindowsShellIntegration>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    extra_tx: Sender<ServiceExtraCmd>,
    db_save_stats: Arc<Mutex<Option<SaveStats>>>,
    db_writer_diag: Arc<Mutex<Option<DbWriterDiagnostics>>>,
}

enum ServiceExtraCmd {
    RefreshEnvironment,
    ProvisionDependencies,
    CudaProvisionProgress(String),
    CudaProvisionFinished {
        ok: bool,
        message: String,
    },
    AddSmartFolder(SmartFolder),
    RemoveSmartFolder(String),
    UpdateSettings(RuntimeSettings),
    ClearThumbCache,
    RebuildSearchIndex,
    ReprocessAllAi,
    /// F2.18: exports the deferred `library.json` backup and acks when the file is written.
    FlushJsonBackup {
        ack: Sender<()>,
    },
    ScanAssetIngested {
        library_dir: PathBuf,
        generation: u64,
        asset: Box<CatalogAsset>,
        done: u64,
        total: u64,
        rel_path: String,
        replace_existing: bool,
    },
    #[allow(dead_code)]
    ScanAssetEnriched {
        library_dir: PathBuf,
        generation: u64,
        asset_id: AssetId,
        ai_caption: Option<String>,
        ai_tags: Vec<String>,
        transcript_segments: Vec<TranscriptSnippet>,
        scenes: Vec<SceneSnippet>,
    },
    ScanProgressTick {
        library_dir: PathBuf,
        generation: u64,
        done: u64,
        total: u64,
        rel_path: Option<String>,
    },
    /// F4.6: stage/class reported by the pipeline (`JobStarted`), so the progress line names the
    /// stage that is really running instead of a fixed label.
    ScanStage {
        library_dir: PathBuf,
        generation: u64,
        stage: String,
    },
    /// F5.19: one heavy job finished; the actor throttles a `jobs` recount and publishes it.
    HeavyProgressTick {
        library_dir: PathBuf,
        generation: u64,
    },
    /// F5.20: the background face clustering finished.
    FaceClusterFinished {
        library_dir: PathBuf,
        generation: u64,
        people: usize,
        faces: usize,
        error: Option<String>,
    },
    /// F4.2: the fast pass of one asset finished; it can be shown in the grid even with heavy
    /// stages still queued.
    ScanAssetReady {
        library_dir: PathBuf,
        generation: u64,
        asset_id: AssetId,
    },
    ScanStopped {
        library_dir: PathBuf,
        generation: u64,
    },
    /// F2.8: the background resume found no pending work; clears the scan slot without reloading.
    ScanIdle {
        library_dir: PathBuf,
        generation: u64,
    },
    ScanCompleted {
        library_dir: PathBuf,
        generation: u64,
    },
    /// F4.5: an incremental watcher batch finished. `processed` is the number of paths in the
    /// batch (never the library size), so the UI progress line only reflects what changed.
    WatchEventsApplied {
        library_dir: PathBuf,
        generation: u64,
        processed: u64,
        added: usize,
        modified: usize,
        removed: usize,
        moved: usize,
    },
    /// F3.10: progress of the batch quality reindex.
    ReindexProgressTick {
        library_dir: PathBuf,
        generation: u64,
        done: u64,
        total: u64,
        rel_path: Option<String>,
    },
    /// F3.10: the batch quality reindex finished (or was cancelled); carries its report.
    ReindexFinished {
        library_dir: PathBuf,
        generation: u64,
        report: Box<ReindexReport>,
    },
    /// F6.13: the background move worker finished.
    MovePlanFinished {
        library_dir: PathBuf,
        generation: u64,
        result: Box<Result<uv_ingest::MoveRunReport, UvError>>,
    },
    /// F6.13: the background undo worker finished.
    MovesUndone {
        library_dir: PathBuf,
        generation: u64,
        result: Box<Result<uv_ingest::MoveUndoReport, UvError>>,
    },
    /// F6.13: the background duplicate-delete worker finished.
    AssetsDeleted {
        library_dir: PathBuf,
        generation: u64,
        deleted: usize,
        failures: Vec<String>,
    },
}

impl AppService {
    /// Spawns the `AppService` background actor with default configuration.
    pub fn spawn() -> Self {
        Self::spawn_with_config(AppServiceConfig::default())
    }

    /// Spawns the `AppService` background actor with explicit [`AppServiceConfig`].
    pub fn spawn_with_config(config: AppServiceConfig) -> Self {
        let (cmd_tx, cmd_rx) = flume::unbounded::<AppCommand>();
        let (extra_tx, extra_rx) = flume::unbounded::<ServiceExtraCmd>();
        let (event_tx, event_rx) = flume::unbounded::<AppEvent>();
        let shell = Arc::new(WindowsShellIntegration::new());
        let shell_worker = Arc::clone(&shell);
        let snapshot = Arc::new(RwLock::new(UiSnapshot {
            smart_folders: default_smart_folders(),
            ..UiSnapshot::default()
        }));
        let snapshot_worker = Arc::clone(&snapshot);
        let db_save_stats = Arc::new(Mutex::new(None));
        let db_writer_diag = Arc::new(Mutex::new(None));
        let db_save_stats_worker = Arc::clone(&db_save_stats);
        let db_writer_diag_worker = Arc::clone(&db_writer_diag);

        let extra_tx_worker = extra_tx.clone();
        let worker = thread::Builder::new()
            .name("uv-app-service".to_owned())
            .spawn(move || {
                let mut actor = ServiceActor::new(
                    config,
                    event_tx,
                    extra_tx_worker,
                    shell_worker,
                    snapshot_worker,
                    db_save_stats_worker,
                    db_writer_diag_worker,
                );
                actor.run(cmd_rx, extra_rx);
            })
            .expect("spawn uv-app-service thread");

        Self {
            cmd_tx,
            event_rx,
            worker: Some(worker),
            shell,
            snapshot,
            extra_tx,
            db_save_stats,
            db_writer_diag,
        }
    }

    /// Sends a command to the core service actor without blocking the UI thread.
    pub fn send(&self, cmd: AppCommand) -> Result<(), UvError> {
        self.cmd_tx
            .send(cmd)
            .map_err(|e| UvError::Platform(format!("AppService command channel closed: {e}")))
    }

    /// Returns a fast cloned snapshot of the current library state for UI rendering.
    #[must_use]
    pub fn snapshot(&self) -> UiSnapshot {
        self.snapshot
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Requests an asynchronous refresh of mounted volumes & local dependency readiness.
    pub fn refresh_environment(&self) {
        let _ = self.extra_tx.send(ServiceExtraCmd::RefreshEnvironment);
    }

    /// Provisions compact/verified ONNX models via `uv-ml` and refreshes dependency status.
    pub fn provision_dependencies(&self) {
        let _ = self.extra_tx.send(ServiceExtraCmd::ProvisionDependencies);
    }

    /// Adds or replaces a saved Smart Folder in the active library.
    pub fn add_smart_folder(&self, folder: SmartFolder) {
        let _ = self.extra_tx.send(ServiceExtraCmd::AddSmartFolder(folder));
    }

    /// Removes a Smart Folder by id from the active library.
    pub fn remove_smart_folder(&self, id: impl Into<String>) {
        let _ = self
            .extra_tx
            .send(ServiceExtraCmd::RemoveSmartFolder(id.into()));
    }

    /// Creates or replaces a free-text custom tag in the active library (F3.4).
    pub fn save_custom_tag(&self, tag: CustomTag) -> Result<(), UvError> {
        let library = self.active_library_id()?;
        self.send(AppCommand::SaveCustomTag { library, tag })
    }

    /// Removes a saved custom tag by id from the active library (F3.4).
    pub fn remove_custom_tag(&self, id: impl Into<String>) -> Result<(), UvError> {
        let library = self.active_library_id()?;
        self.send(AppCommand::RemoveCustomTag {
            library,
            id: id.into(),
        })
    }

    /// Scores a free-text tag across the whole library without reindexing (F3.4).
    pub fn score_custom_tag(
        &self,
        tag: impl Into<String>,
        threshold: Option<f32>,
        limit: usize,
    ) -> Result<(), UvError> {
        let library = self.active_library_id()?;
        self.send(AppCommand::ScoreCustomTag {
            library,
            tag: tag.into(),
            threshold,
            limit,
        })
    }

    /// Library id of the currently open library, if any.
    fn active_library_id(&self) -> Result<LibraryId, UvError> {
        self.snapshot
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .library_id
            .clone()
            .ok_or_else(|| UvError::InvalidInput("no library is currently open".to_owned()))
    }

    /// Updates and persists runtime hardware/pipeline settings.
    pub fn update_settings(&self, settings: RuntimeSettings) {
        let _ = self
            .extra_tx
            .send(ServiceExtraCmd::UpdateSettings(settings));
    }

    /// Clears generated thumbnail cache files for the active library.
    pub fn clear_thumb_cache(&self) {
        let _ = self.extra_tx.send(ServiceExtraCmd::ClearThumbCache);
    }

    /// Rebuilds normalized text blobs, face clusters, and duplicate groups for the active library.
    pub fn rebuild_search_index(&self) {
        let _ = self.extra_tx.send(ServiceExtraCmd::RebuildSearchIndex);
    }

    /// Re-extracts visual embeddings, OCR, speech transcripts, and faces on all indexed assets.
    pub fn reprocess_all_ai(&self) {
        let _ = self.extra_tx.send(ServiceExtraCmd::ReprocessAllAi);
    }

    /// Exports the `library.json` backup of a pending incremental save and waits for it (F2.18).
    ///
    /// Incremental edits (`SetRating`, `ToggleFavorite`, tags, faces) write straight to
    /// `library.db`; the whole-catalog JSON export is debounced and flushed here on demand.
    /// A no-op when no backup is pending.
    pub fn flush_json_backup(&self) -> Result<(), UvError> {
        let (ack_tx, ack_rx) = flume::bounded::<()>(1);
        self.extra_tx
            .send(ServiceExtraCmd::FlushJsonBackup { ack: ack_tx })
            .map_err(|e| {
                UvError::Platform(format!("AppService extra command channel closed: {e}"))
            })?;
        ack_rx
            .recv_timeout(Duration::from_secs(10))
            .map_err(|_| UvError::Platform("timeout waiting for the JSON backup flush".to_owned()))
    }

    /// Triggers incremental indexing of new or modified media in the active library.
    pub fn update_library_index(
        &self,
        library: LibraryId,
        root: Option<PathBuf>,
    ) -> Result<(), UvError> {
        self.send(AppCommand::UpdateLibraryIndex { library, root })
    }

    /// Triggers complete re-indexing of all media in the active library or scoped root.
    pub fn reindex_library(
        &self,
        library: LibraryId,
        root: Option<PathBuf>,
    ) -> Result<(), UvError> {
        self.send(AppCommand::ReindexLibrary { library, root })
    }

    /// Starts a batch quality reindex of the AI artifacts of a DB library (F3.10).
    ///
    /// Preserves rating/favorite/note, manual tags, pinned faces and XMP edits; replaces only AI
    /// artifacts and `legacy_unverified` stages. Writes `<library>/reindex-report.json` and
    /// publishes the report in `UiSnapshot::reindex_report`. JSON-only libraries get a clear error.
    pub fn reindex_library_quality(
        &self,
        library: LibraryId,
        only_legacy: bool,
        limit: Option<usize>,
    ) -> Result<(), UvError> {
        self.send(AppCommand::ReindexLibraryQuality {
            library,
            only_legacy,
            limit,
        })
    }

    /// Re-clusters every face of the active library in one batch (F3.9).
    pub fn recluster_faces(
        &self,
        library: LibraryId,
        min_quality: Option<f32>,
    ) -> Result<(), UvError> {
        self.send(AppCommand::ReclusterFaces {
            library,
            min_quality,
        })
    }

    /// Undoes one recorded `MergePeople` (F3.9).
    pub fn undo_merge(&self, library: LibraryId, merge_id: i64) -> Result<(), UvError> {
        self.send(AppCommand::UndoMerge { library, merge_id })
    }

    /// Builds a dry-run move plan for the open library (F6.13 phase C).
    pub fn preview_move_plan(&self, library: LibraryId, spec: MovePlanSpec) -> Result<(), UvError> {
        self.send(AppCommand::PreviewMovePlan { library, spec })
    }

    /// Executes a move plan on a background worker (F6.13 phase C).
    pub fn execute_move_plan(&self, library: LibraryId, spec: MovePlanSpec) -> Result<(), UvError> {
        self.send(AppCommand::ExecuteMovePlan { library, spec })
    }

    /// Reverses the move journal entries inside the configured retention (F6.13).
    pub fn undo_moves(&self, library: LibraryId) -> Result<(), UvError> {
        self.send(AppCommand::UndoMoves { library })
    }

    /// Deletes media files and their catalog rows (F6.13 duplicate cleanup).
    pub fn delete_assets(&self, library: LibraryId, assets: Vec<AssetId>) -> Result<(), UvError> {
        self.send(AppCommand::DeleteAssets { library, assets })
    }

    /// Purges detached index records and unreferenced thumbnail cache files.
    pub fn purge_unused_index_cache(&self, library: LibraryId) -> Result<(), UvError> {
        self.send(AppCommand::PurgeUnusedIndexCache { library })
    }

    /// Opens the containing folder with the OS file manager selecting `path`.
    pub fn show_in_explorer(&self, path: &Path) -> Result<(), UvError> {
        self.shell.show_in_explorer(path)
    }

    /// Opens `path` using the OS default media viewer/player.
    pub fn open_with_system(&self, path: &Path) -> Result<(), UvError> {
        self.shell.open_with_default(path)
    }

    /// Returns the non-blocking [`AppEvent`] receiver.
    pub fn events(&self) -> &Receiver<AppEvent> {
        &self.event_rx
    }

    /// Receives the next event up to `timeout`.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<AppEvent>, UvError> {
        match self.event_rx.recv_timeout(timeout) {
            Ok(ev) => Ok(Some(ev)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(UvError::Platform(
                "AppService event channel disconnected".to_owned(),
            )),
        }
    }

    /// Drains all currently buffered events without blocking.
    pub fn drain_events(&self) -> Vec<AppEvent> {
        self.event_rx.try_iter().collect()
    }

    /// Exposes the shell integration instance used for tray and single-instance state inspection.
    pub fn shell(&self) -> &Arc<WindowsShellIntegration> {
        &self.shell
    }

    /// Counters of the last `library.db` save performed by the service (F2.12).
    ///
    /// `None` before the first save of a DB-backed library. A structural save reports every asset
    /// in the catalog; a user mutation reports one (or the number of assets it touched).
    #[must_use]
    pub fn last_db_save_stats(&self) -> Option<SaveStats> {
        *self
            .db_save_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Diagnostics of the single DB writer that owns the open library (F2.12).
    ///
    /// `None` while no DB-backed library is open. When the ingest pipeline is open,
    /// `ingest_writer_id` must equal `writer_id`: the catalog store and the scan share one actor.
    #[must_use]
    pub fn db_writer_diagnostics(&self) -> Option<DbWriterDiagnostics> {
        *self
            .db_writer_diag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Requests clean shutdown and joins the background worker thread.
    pub fn shutdown(mut self) -> Result<(), UvError> {
        let _ = self.cmd_tx.send(AppCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        Ok(())
    }
}

impl Drop for AppService {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(AppCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Path and classification inputs for a single ingested file.
#[derive(Clone, Copy)]
struct IngestFileSpec<'a> {
    abs_path: &'a Path,
    rel_path: &'a str,
    file_name: &'a str,
    kind: AssetKind,
}

struct IngestToolbox {
    probe: DefaultMediaProbe,
    manager: Arc<OrtModelManager>,
    thumb: DefaultThumbnailer,
    scene_detector: FfmpegSceneDetector,
    embedder: Arc<EmbeddingGemma2Embedder>,
    ocr: PpOcrRecognizer,
    face_detector: ScrfdFaceDetector,
    face_encoder: ArcFaceEncoder,
    vad: SileroVadDetector,
    asr: ParakeetTranscriber,
    captioner: Arc<UncensoredCaptioner>,
    models_ready: bool,
}

fn model_load_policy_for(headless: bool, allow_deterministic_fallback: bool) -> ModelLoadPolicy {
    if headless || allow_deterministic_fallback {
        ModelLoadPolicy::DeterministicFallback
    } else {
        ModelLoadPolicy::StrictManifest
    }
}

fn model_load_policy(headless: bool) -> ModelLoadPolicy {
    let allow = std::env::var("ULTRAVISION_ALLOW_DETERMINISTIC_FALLBACK")
        .ok()
        .is_some_and(|value| value == "1" || value.eq_ignore_ascii_case("true"));
    model_load_policy_for(headless, allow)
}

impl IngestToolbox {
    fn new(settings: &RuntimeSettings, load_policy: ModelLoadPolicy) -> Self {
        let models_dir = uv_ml::default_models_dir();
        let manifest_path = models_dir.join("manifest.json");
        let manifest = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|raw| ModelManifest::parse_str(&raw).ok())
            .or_else(|| ModelManifest::parse_str(uv_ml::embedded_default_manifest_json()).ok());
        let models_ready = manifest.as_ref().is_some_and(|manifest| {
            !manifest.models.is_empty()
                && manifest.models.iter().all(|model| {
                    !model.files.is_empty()
                        && model.files.iter().all(|file| {
                            let path = models_dir.join(&file.path);
                            let alt = Path::new(&file.path);
                            let resolved = if path.is_file() {
                                Some(path.as_path())
                            } else if alt.is_file() {
                                Some(alt)
                            } else {
                                None
                            };
                            resolved.is_some_and(|path| {
                                file.bytes == 0
                                    || fs::metadata(path)
                                        .map(|meta| meta.len() >= 1024)
                                        .unwrap_or(false)
                            })
                        })
                })
        });
        if load_policy == ModelLoadPolicy::StrictManifest && !models_ready {
            tracing::warn!(
                "strict manifest policy active but some model files are missing; AI stages will be skipped"
            );
        }
        let mm_cfg = ModelManagerConfig {
            asr_model_id: std::env::var("ULTRAVISION_ASR_MODEL")
                .ok()
                .filter(|v| v.eq_ignore_ascii_case("legacy"))
                .map(|_| model_ids::ASR_PARAKEET_V3),
            ep_preference: settings.execution_provider,
            intra_threads: settings.intra_threads.max(1),
            vram_budget_bytes: ((settings.vram_budget_gb.max(1.0) as u64) * 1024 * 1024 * 1024),
            models_dir: Some(models_dir),
            manifest,
            load_policy,
            ..ModelManagerConfig::default()
        };
        let manager = Arc::new(OrtModelManager::new(mm_cfg));
        let embedder = Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager)));
        let captioner = Arc::new(UncensoredCaptioner::new(
            Arc::clone(&manager),
            Arc::clone(&embedder),
        ));
        Self {
            manager: Arc::clone(&manager),
            probe: DefaultMediaProbe::new(),
            thumb: DefaultThumbnailer::new(),
            scene_detector: FfmpegSceneDetector::default(),
            embedder,
            ocr: PpOcrRecognizer::new(Arc::clone(&manager)),
            face_detector: ScrfdFaceDetector::new(Arc::clone(&manager)),
            face_encoder: ArcFaceEncoder::new(Arc::clone(&manager)),
            vad: SileroVadDetector::new(Arc::clone(&manager)),
            asr: ParakeetTranscriber::new(manager),
            captioner,
            models_ready,
        }
    }
}

/// DB-backed ingestion path (F2.8).
///
/// Owns the `uv-ingest` orchestrator that writes scan results straight into `library.db`
/// (assets, derivatives, vectors, `jobs`), sharing the app's model manager so provider, thread
/// budget and load policy are the same ones the rest of the app uses.
struct DbIngestPipeline {
    db: DbHandle,
    orchestrator: Arc<IngestOrchestrator>,
}

impl DbIngestPipeline {
    /// Opens the DB ingestion path on top of an existing writer (F2.12).
    ///
    /// The writer is the one `CatalogDbStore` uses, so the scan and the catalog store share a
    /// single SQLite writer per library instead of racing two connections.
    fn open(
        db: DbHandle,
        cache_dir: &Path,
        manager: Arc<OrtModelManager>,
        profile: IngestProfile,
    ) -> Result<Self, UvError> {
        let vec_index = Arc::new(SqliteVecIndex::open(db.path())?);
        let config = IngestConfig::with_profile(cache_dir, profile);
        let orchestrator =
            IngestOrchestrator::with_model_manager(db.clone(), vec_index, config, manager);
        Ok(Self {
            db,
            orchestrator: Arc::new(orchestrator),
        })
    }
}

/// Forwards orchestrator progress to the actor as `ScanProgressTick` (F2.8).
///
/// The actor validates `library_dir` + `generation` before turning a tick into
/// `AppEvent::ScanProgress`, so a scan from a library that was switched away is dropped.
struct ScanProgressBridge {
    extra_tx: Sender<ServiceExtraCmd>,
    library_dir: PathBuf,
    generation: u64,
}

impl ProgressSink for ScanProgressBridge {
    fn report(&self, done: u64, total: u64, message: Option<&str>) {
        let _ = self.extra_tx.send(ServiceExtraCmd::ScanProgressTick {
            library_dir: self.library_dir.clone(),
            generation: self.generation,
            done,
            total,
            rel_path: message.map(str::to_owned),
        });
    }

    fn pipeline_event(&self, event: PipelineEvent<'_>) {
        match event {
            // F4.2: the asset can enter the grid as soon as its fast pass is done; the heavy stages
            // keep running in the background.
            PipelineEvent::AssetReady { asset, .. } => {
                let _ = self.extra_tx.send(ServiceExtraCmd::ScanAssetReady {
                    library_dir: self.library_dir.clone(),
                    generation: self.generation,
                    asset_id: asset,
                });
            }
            // F4.6: the stage shown by the UI is the one the pipeline is really running.
            PipelineEvent::JobStarted { kind, .. } => {
                let _ = self.extra_tx.send(ServiceExtraCmd::ScanStage {
                    library_dir: self.library_dir.clone(),
                    generation: self.generation,
                    stage: stage_label(kind),
                });
            }
            PipelineEvent::JobFinished { .. } => {
                let _ = self.extra_tx.send(ServiceExtraCmd::HeavyProgressTick {
                    library_dir: self.library_dir.clone(),
                    generation: self.generation,
                });
            }
        }
    }
}

/// F4.6: human label of a pipeline job — its `StageClass` plus the `jobs.kind`.
fn stage_label(kind: &str) -> String {
    let class = match StageClass::of(kind) {
        StageClass::Fast => "Rápido",
        StageClass::Heavy => "Pesado",
        StageClass::Maintenance => "Manutenção",
    };
    format!("{class}: {kind}")
}

/// Forwards a batch quality reindex's progress to the actor (F3.10).
struct ReindexProgressBridge {
    extra_tx: Sender<ServiceExtraCmd>,
    library_dir: PathBuf,
    generation: u64,
}

impl ProgressSink for ReindexProgressBridge {
    fn report(&self, done: u64, total: u64, message: Option<&str>) {
        let _ = self.extra_tx.send(ServiceExtraCmd::ReindexProgressTick {
            library_dir: self.library_dir.clone(),
            generation: self.generation,
            done,
            total,
            rel_path: message.map(str::to_owned),
        });
    }

    fn pipeline_event(&self, event: PipelineEvent<'_>) {
        // F4.6: a reindex runs the same job queue, so its stage is reported the same way.
        match event {
            PipelineEvent::JobStarted { kind, .. } => {
                let _ = self.extra_tx.send(ServiceExtraCmd::ScanStage {
                    library_dir: self.library_dir.clone(),
                    generation: self.generation,
                    stage: stage_label(kind),
                });
            }
            PipelineEvent::JobFinished { .. } => {
                let _ = self.extra_tx.send(ServiceExtraCmd::HeavyProgressTick {
                    library_dir: self.library_dir.clone(),
                    generation: self.generation,
                });
            }
            PipelineEvent::AssetReady { .. } => {}
        }
    }
}

struct SearchTokensCache {
    revision: u64,
    tokens: Arc<Vec<Vec<String>>>,
    avgdl: f32,
}

/// Keeps `active_searches` honest: the token is removed on every exit path of `search`
/// (success, cancellation, early return or error), so the UI can never cancel a stale token.
struct ActiveSearchGuard {
    searches: Arc<Mutex<HashMap<SearchToken, CancelToken>>>,
    token: SearchToken,
}

impl Drop for ActiveSearchGuard {
    fn drop(&mut self) {
        self.searches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.token);
    }
}

/// Diagnostics of the single DB writer that owns the open library (F2.12).
///
/// `writer_id` comes from the `DbHandle` held by `CatalogDbStore`; `ingest_writer_id` comes from
/// the handle the ingest pipeline was opened with. Both are equal whenever the catalog store and
/// the ingestion path share one `DbWriterActor`, which is the F2.12 invariant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DbWriterDiagnostics {
    /// Identity of the writer actor used by the catalog store.
    pub writer_id: usize,
    /// Identity of the writer actor used by the ingest pipeline, once it is open.
    pub ingest_writer_id: Option<usize>,
    /// Queue occupancy/capacities of the shared writer.
    pub queue: WriterQueueStats,
}

/// F6.20: values sent by the UI for one human judgment.
struct EvalFeedbackInput {
    query: String,
    asset: AssetId,
    grade: Option<u8>,
    verdict: EvalFeedbackVerdict,
    terms: Vec<String>,
    context: Option<String>,
    mode: SearchMode,
}

struct ServiceActor {
    config: AppServiceConfig,
    event_tx: Sender<AppEvent>,
    extra_tx: Sender<ServiceExtraCmd>,
    shell: Arc<WindowsShellIntegration>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    /// Last `library.db` save counters, shared with `AppService` (F2.12).
    db_save_stats: Arc<Mutex<Option<SaveStats>>>,
    /// Writer diagnostics, shared with `AppService` (F2.12).
    db_writer_diag: Arc<Mutex<Option<DbWriterDiagnostics>>>,
    volumes: WindowsVolumeProvider,
    toolbox: Arc<IngestToolbox>,
    reranker: BgeReranker,
    active_library_dir: Option<PathBuf>,
    catalog: Option<LibraryCatalog>,
    /// Set only when `library.db` exists: from then on the DB is the catalog source of truth.
    catalog_db: Option<CatalogDbStore>,
    search_orchestrator: Option<SearchRuntime>,
    /// F5.9: read-only vector index used by "buscar similares" (DB mode).
    ///
    /// Kept alive for the whole library session so the F2.7 `fp16` matrix cache survives between
    /// similar searches; JSON-only libraries leave it `None` and use the in-memory vectors.
    similar_index: Option<Arc<SqliteVecIndex>>,
    active_searches: Arc<Mutex<HashMap<SearchToken, CancelToken>>>,
    catalog_revision: AtomicU64,
    search_tokens_cache: Option<SearchTokensCache>,
    active_scan_cancel: Option<CancelToken>,
    scan_worker: Option<JoinHandle<()>>,
    scan_generation: u64,
    /// Lazily created DB ingestion path (F2.8); `None` for JSON-only libraries.
    db_ingest: Option<Arc<DbIngestPipeline>>,
    /// Set once per library open when the background lease recovery/queue resume was started.
    db_resume_started: bool,
    dirty_since: Option<Instant>,
    /// First incremental save whose `library.json` backup is still pending (F2.18).
    ///
    /// Separate from `dirty_since` (which triggers the full catalog save): this only debounces
    /// the JSON export, since the DB write is already durable when `persist_assets` returns.
    backup_dirty_since: Option<Instant>,
    last_volumes: Vec<VolumeInfo>,
    last_dependencies: DependencyStatus,
    runtime_settings: RuntimeSettings,
    model_inventory: Vec<ModelInventoryItem>,
    active_watcher: Option<Box<dyn WatchSession>>,
    /// F4.5: debounced, per-path watcher batch of the open library.
    watch_buffer: Option<WatchEventBuffer>,
    /// F4.5: single incremental worker; a second batch waits in `watch_buffer` until it finishes.
    watch_worker: Option<JoinHandle<()>>,
    watch_cancel: Option<CancelToken>,
    /// JSON-only fallback: a watcher batch arrived during a scan and must rescan afterwards.
    ///
    /// DB libraries never set this: their batch stays in `watch_buffer` and is applied per path.
    pending_watch_rescan: bool,
    cached_unused_cache_bytes: u64,
    /// F3.9: report of the last batch reclustering run.
    face_recluster_report: Option<FaceReclusterReport>,
    /// F3.10: report of the last batch quality reindex.
    reindex_report: Option<ReindexReport>,
    /// F3.9: merge undo log (DB-backed when the library has a `library.db`).
    person_merges: Vec<PersonMergeRecord>,
    /// F3.9: next session-only merge id for JSON libraries.
    next_merge_id: i64,
    /// F5.12: persisted keep/ignore decisions per duplicate group signature.
    ///
    /// Stored in `<library>/duplicate_choices.json` because `DuplicateGroupView.group_id` is
    /// regenerated on every duplicate pass and the DB asset rows have no column for it.
    duplicate_choices: Vec<DuplicateGroupChoice>,
    /// F6.12/F6.13: exact-duplicate map keyed by catalog asset id.
    duplicates: HashMap<AssetId, AssetId>,
    /// F6.13: single physical-organization worker and its cancellation token.
    move_worker: Option<JoinHandle<()>>,
    move_cancel: Option<CancelToken>,
    /// Bumped when a move/undo/delete starts, so a stale worker result is dropped.
    move_generation: u64,
    /// F4.6: stage label of the last job the pipeline started.
    scan_stage: Option<String>,
    /// F4.6: sliding-window rate/ETA of the running scan.
    scan_progress: ScanProgressTracker,
    /// F4.10: assets whose fast pass finished and are already usable in the grid.
    scan_ready_count: u64,
    scan_ready_assets: HashSet<AssetId>,
    /// F4.6: last progress published, mirrored into `UiSnapshot::progress`.
    progress: ProgressView,
    /// F5.19: throttle for recomputing heavy-stage progress from the job table.
    heavy_refresh_at: Option<Instant>,
    /// F5.20: at most one background face-clustering thread per scan.
    face_cluster_started: bool,
}

impl ServiceActor {
    fn new(
        config: AppServiceConfig,
        event_tx: Sender<AppEvent>,
        extra_tx: Sender<ServiceExtraCmd>,
        shell: Arc<WindowsShellIntegration>,
        snapshot: Arc<RwLock<UiSnapshot>>,
        db_save_stats: Arc<Mutex<Option<SaveStats>>>,
        db_writer_diag: Arc<Mutex<Option<DbWriterDiagnostics>>>,
    ) -> Self {
        let volumes = WindowsVolumeProvider::new();
        let last_volumes = volumes.enumerate().unwrap_or_default();
        let runtime_settings = if config.headless {
            RuntimeSettings::default()
        } else {
            load_runtime_settings()
        };
        let toolbox = Arc::new(IngestToolbox::new(
            &runtime_settings,
            model_load_policy(config.headless),
        ));
        let mut last_dependencies = if config.compute_embeddings {
            probe_dependencies_with(None, Some(toolbox.manager.as_ref()))
        } else {
            DependencyStatus::default()
        };
        if config.compute_embeddings {
            apply_cuda_policy_to_deps(&mut last_dependencies, runtime_settings.execution_provider);
        }
        let model_inventory = if config.compute_embeddings {
            probe_model_inventory_with(Some(toolbox.manager.as_ref()))
        } else {
            Vec::new()
        };
        Self {
            config,
            event_tx,
            extra_tx,
            shell,
            snapshot,
            db_save_stats,
            db_writer_diag,
            volumes,
            toolbox: Arc::clone(&toolbox),
            reranker: BgeReranker::new(Arc::clone(&toolbox.manager)),
            active_library_dir: None,
            catalog: None,
            catalog_db: None,
            search_orchestrator: None,
            similar_index: None,
            active_searches: Arc::new(Mutex::new(HashMap::new())),
            catalog_revision: AtomicU64::new(0),
            search_tokens_cache: None,
            active_scan_cancel: None,
            scan_worker: None,
            scan_generation: 0,
            db_ingest: None,
            db_resume_started: false,
            dirty_since: None,
            backup_dirty_since: None,
            last_volumes,
            last_dependencies,
            runtime_settings,
            model_inventory,
            active_watcher: None,
            watch_buffer: None,
            watch_worker: None,
            watch_cancel: None,
            pending_watch_rescan: false,
            cached_unused_cache_bytes: 0,
            face_recluster_report: None,
            reindex_report: None,
            person_merges: Vec::new(),
            next_merge_id: 1,
            duplicate_choices: Vec::new(),
            duplicates: HashMap::new(),
            move_worker: None,
            move_cancel: None,
            move_generation: 0,
            scan_stage: None,
            scan_progress: ScanProgressTracker::new(),
            scan_ready_count: 0,
            scan_ready_assets: HashSet::new(),
            progress: ProgressView::default(),
            heavy_refresh_at: None,
            face_cluster_started: false,
        }
    }

    fn emit(&self, ev: AppEvent) {
        let _ = self.event_tx.send(ev);
    }

    /// Refreshes the provider summary and per-model runtime inventory from the live manager (F4.4).
    ///
    /// Called when models may have just loaded (scan completion, environment refresh), so the UI
    /// shows the provider/dtype that really ran instead of the requested preference.
    fn refresh_model_runtime_reports(&mut self) {
        let manager = Some(self.toolbox.manager.as_ref());
        self.last_dependencies.providers_in_use = runtime_providers_in_use(manager);
        self.model_inventory = probe_model_inventory_with(manager);
    }

    fn refresh_dependencies_preserving_cuda(&mut self, library_dir: Option<&Path>) {
        let was_prov = self.last_dependencies.cuda_provisioning;
        let prev_notice = self.last_dependencies.cuda_notice.clone();
        self.last_dependencies =
            probe_dependencies_with(library_dir, Some(self.toolbox.manager.as_ref()));
        if was_prov {
            self.last_dependencies.cuda_provisioning = true;
            self.last_dependencies.cuda_notice = prev_notice;
        } else {
            apply_cuda_policy_to_deps(
                &mut self.last_dependencies,
                self.runtime_settings.execution_provider,
            );
        }
    }

    fn maybe_start_cuda_provision_if_needed(&mut self) {
        if self.config.headless
            || self.runtime_settings.execution_provider != ExecutionProviderPreference::Cuda
            || !self.last_dependencies.nvidia_gpu_ok
            || self.last_dependencies.cuda_runtime_ok
            || self.last_dependencies.cuda_provisioning
        {
            return;
        }
        self.last_dependencies.cuda_provisioning = true;
        self.last_dependencies.cuda_restart_required = false;
        self.last_dependencies.cuda_notice = Some(
            "Detectada GPU NVIDIA! Iniciando download exclusivo CUDA 13 + cuDNN 9...".to_owned(),
        );
        let extra_tx = self.extra_tx.clone();
        let models_dir = uv_ml::default_models_dir();
        let _ = thread::Builder::new()
            .name("uv-cuda-provision".to_owned())
            .spawn(move || {
                match ensure_cuda_runtime_provisioned(Some(&models_dir), false, true, &|msg| {
                    let _ = extra_tx.send(ServiceExtraCmd::CudaProvisionProgress(msg.to_owned()));
                }) {
                    Ok(report) => {
                        let _ = extra_tx.send(ServiceExtraCmd::CudaProvisionFinished {
                            ok: report.ready,
                            message: report.detail,
                        });
                    }
                    Err(err) => {
                        let _ = extra_tx.send(ServiceExtraCmd::CudaProvisionFinished {
                            ok: false,
                            message: err.to_string(),
                        });
                    }
                }
            });
    }

    fn run(&mut self, cmd_rx: Receiver<AppCommand>, extra_rx: Receiver<ServiceExtraCmd>) {
        let mut last_watcher_poll = Instant::now();
        loop {
            for _ in 0..32 {
                match extra_rx.try_recv() {
                    Ok(extra) => self.handle_extra(extra),
                    Err(_) => break,
                }
            }
            if last_watcher_poll.elapsed() >= WATCHER_POLL_INTERVAL {
                last_watcher_poll = Instant::now();
                self.poll_active_watcher();
                if let Some(since) = self.dirty_since
                    && since.elapsed() >= Duration::from_secs(30)
                {
                    self.dirty_since = None;
                    self.persist_catalog_or_report();
                }
            }
            // F4.5: the debounce deadline is checked on every loop turn (the command wait is at most
            // 25 ms), so a batch is applied close to `watch_debounce_ms` after the last event
            // without polling the watcher session itself more often than needed.
            self.flush_watch_buffer();
            // F2.18: the debounced `library.json` backup is exported on its own tick, without a
            // full catalog save (the DB already holds every incremental edit).
            if let Some(since) = self.backup_dirty_since
                && since.elapsed() >= JSON_BACKUP_DEBOUNCE
            {
                self.flush_json_backup();
            }
            match cmd_rx.recv_timeout(Duration::from_millis(25)) {
                Ok(cmd) => {
                    let is_shutdown = matches!(cmd, AppCommand::Shutdown);
                    if let Err(err) = self.handle_command(cmd) {
                        self.emit(AppEvent::Error {
                            message: err.to_string(),
                        });
                    }
                    if is_shutdown {
                        break;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    fn is_current_scan_event(&self, library_dir: &Path, generation: u64) -> bool {
        generation == self.scan_generation
            && self.active_library_dir.as_deref() == Some(library_dir)
    }

    /// Tears down the writer actor of the open library (F2.12).
    ///
    /// The catalog store and the DB pipeline hold clones of the same handle. A scan worker still
    /// running also owns a clone, so shutting the actor down under it would fail its writes: in
    /// that case the last handle drop ends the writer thread once the worker exits.
    fn close_db_writer(&mut self) {
        let store = self.catalog_db.take();
        let pipeline = self.db_ingest.take();
        let worker_running = self
            .scan_worker
            .as_ref()
            .is_some_and(|handle| !handle.is_finished());
        self.scan_worker = None;
        // F4.5: an incremental watcher batch also writes through this handle.
        let watch_running = self
            .watch_worker
            .as_ref()
            .is_some_and(|handle| !handle.is_finished());
        self.watch_worker = None;
        // F6.13: the move/undo/delete worker also holds a clone of this writer.
        let move_running = self
            .move_worker
            .as_ref()
            .is_some_and(|handle| !handle.is_finished());
        *self
            .db_save_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .db_writer_diag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;

        let Some(handle) = store
            .as_ref()
            .map(|store| store.db().clone())
            .or_else(|| pipeline.as_ref().map(|pipeline| pipeline.db.clone()))
        else {
            return;
        };
        drop(store);
        drop(pipeline);

        if worker_running || watch_running || move_running {
            tracing::debug!(
                scan_worker = worker_running,
                watch_worker = watch_running,
                move_worker = move_running,
                "deferring the db writer shutdown: a worker still holds it"
            );
            return;
        }
        if let Err(err) = handle.shutdown() {
            tracing::warn!(error = %err, "failed to shut down the db writer");
        }
    }

    fn reset_for_library_switch(&mut self) {
        if let Some(cancel) = self.active_scan_cancel.take() {
            cancel.cancel();
        }
        self.scan_generation = self.scan_generation.wrapping_add(1);
        // F2.18: a pending debounced backup belongs to the library being left behind.
        self.flush_json_backup();
        self.dirty_since = None;
        // F4.5: buffered watcher events belong to the library being left behind, and a batch still
        // running must stop before the writer of that library is closed.
        self.discard_watch_state();
        self.pending_watch_rescan = false;
        // F6.13: a move/undo/delete worker belongs to the library being left behind.
        if let Some(cancel) = self.move_cancel.take() {
            cancel.cancel();
        }
        if let Some(handle) = self.move_worker.take() {
            let _ = handle.join();
        }
        self.move_generation = self.move_generation.wrapping_add(1);
        self.duplicates.clear();
        // F3.9/F3.10: reports and the merge log belong to the library being left behind.
        self.face_recluster_report = None;
        self.reindex_report = None;
        self.person_merges.clear();
        self.next_merge_id = 1;
        // F5.12: duplicate decisions belong to the library being left behind.
        self.duplicate_choices.clear();
        // F4.6: progress belongs to the library being left behind.
        self.finish_scan_progress();
        // F2.6: the DB search runtime (and its SQLite connection) belongs to the library being
        // left behind; the next `open_library` rebuilds it.
        self.search_orchestrator = None;
        // F2.12: close the library's single writer before the next open creates a new one. The
        // catalog store and the DB pipeline hold the same actor, so it is shut down exactly once.
        self.close_db_writer();
        self.db_resume_started = false;
        // F5.9: the read-only similar-search index belongs to the library being left behind.
        self.similar_index = None;
        let _ = self.shell.set_tray(uv_core::TrayState::Idle);

        let mut searches = self
            .active_searches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (_, token) in searches.drain() {
            token.cancel();
        }
        drop(searches);
        // F2.5: pages belong to the library that loaded them; a switch drops them.
        let mut snap = self
            .snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        snap.paged_assets.clear();
        snap.page_cursor = None;
        snap.page_has_more = false;
        snap.paging_active = false;
    }

    fn handle_extra(&mut self, extra: ServiceExtraCmd) {
        match extra {
            ServiceExtraCmd::RefreshEnvironment => {
                self.last_volumes = self.volumes.enumerate().unwrap_or_default();
                let was_prov = self.last_dependencies.cuda_provisioning;
                let prev_notice = self.last_dependencies.cuda_notice.clone();
                self.last_dependencies = probe_dependencies_with(
                    self.active_library_dir.as_deref(),
                    Some(self.toolbox.manager.as_ref()),
                );
                if was_prov {
                    self.last_dependencies.cuda_provisioning = true;
                    self.last_dependencies.cuda_notice = prev_notice;
                } else {
                    apply_cuda_policy_to_deps(
                        &mut self.last_dependencies,
                        self.runtime_settings.execution_provider,
                    );
                }
                self.model_inventory =
                    probe_model_inventory_with(Some(self.toolbox.manager.as_ref()));
                self.sync_snapshot();
            }
            ServiceExtraCmd::ProvisionDependencies => {
                match uv_ml::ensure_default_models_provisioned() {
                    Ok(report) => {
                        self.last_volumes = self.volumes.enumerate().unwrap_or_default();
                        let was_prov = self.last_dependencies.cuda_provisioning;
                        self.last_dependencies = probe_dependencies_with(
                            self.active_library_dir.as_deref(),
                            Some(self.toolbox.manager.as_ref()),
                        );
                        self.model_inventory =
                            probe_model_inventory_with(Some(self.toolbox.manager.as_ref()));
                        self.last_dependencies.models_detail = format!(
                            "{} modelos verificados (baixados: {}, compactos gerados: {})",
                            report.verified_models, report.downloaded_count, report.generated_count,
                        );
                        if !was_prov {
                            apply_cuda_policy_to_deps(
                                &mut self.last_dependencies,
                                self.runtime_settings.execution_provider,
                            );
                        }
                    }
                    Err(err) => {
                        self.emit(AppEvent::Error {
                            message: format!("Falha ao provisionar modelos: {err}"),
                        });
                    }
                }
                self.maybe_start_cuda_provision_if_needed();
                self.sync_snapshot();
            }
            ServiceExtraCmd::CudaProvisionProgress(msg) => {
                self.last_dependencies.cuda_provisioning = true;
                self.last_dependencies.cuda_notice = Some(msg);
                self.sync_snapshot();
            }
            ServiceExtraCmd::CudaProvisionFinished { ok, message } => {
                if ok {
                    self.toolbox = Arc::new(IngestToolbox::new(
                        &self.runtime_settings,
                        model_load_policy(self.config.headless),
                    ));
                    self.reranker = BgeReranker::new(Arc::clone(&self.toolbox.manager));
                    // F2.8: the DB pipeline shares the model manager, so a rebuilt toolbox
                    // invalidates it (the next scan recreates it lazily).
                    self.db_ingest = None;
                    // The search runtime pins the previous manager/embedder: rebuild it so
                    // queries use the newly provisioned provider.
                    self.rebuild_search_runtime();
                }
                self.last_dependencies = probe_dependencies_with(
                    self.active_library_dir.as_deref(),
                    Some(self.toolbox.manager.as_ref()),
                );
                self.last_dependencies.cuda_provisioning = false;
                if ok {
                    apply_cuda_policy_to_deps(
                        &mut self.last_dependencies,
                        self.runtime_settings.execution_provider,
                    );
                    if !self.last_dependencies.cuda_restart_required {
                        self.last_dependencies.cuda_notice = Some(format!("✅ {message}"));
                    }
                } else {
                    self.last_dependencies.cuda_restart_required = false;
                    self.last_dependencies.cuda_notice = Some(format!(
                        "⚠ Falha ao baixar runtime CUDA ({message}). Fallback ativo: DirectML → CPU."
                    ));
                    self.emit(AppEvent::Error { message });
                }
                self.model_inventory =
                    probe_model_inventory_with(Some(self.toolbox.manager.as_ref()));
                self.sync_snapshot();
            }
            ServiceExtraCmd::AddSmartFolder(folder) => {
                if let Some(cat) = self.catalog.as_mut() {
                    if let Some(existing) = cat.smart_folders.iter_mut().find(|f| f.id == folder.id)
                    {
                        *existing = folder;
                    } else {
                        cat.smart_folders.push(folder);
                    }
                    let library = cat.library_id.clone();
                    self.persist_catalog_or_report();
                    self.sync_snapshot();
                    self.emit(AppEvent::SmartFoldersChanged { library });
                }
            }
            ServiceExtraCmd::RemoveSmartFolder(id) => {
                if let Some(cat) = self.catalog.as_mut() {
                    cat.smart_folders.retain(|f| f.id != id);
                    let library = cat.library_id.clone();
                    self.persist_catalog_or_report();
                    self.sync_snapshot();
                    self.emit(AppEvent::SmartFoldersChanged { library });
                }
            }
            ServiceExtraCmd::UpdateSettings(settings) => {
                let watcher_changed =
                    settings.watch_directories_auto != self.runtime_settings.watch_directories_auto;
                self.runtime_settings = settings.clone();
                if !self.config.headless {
                    save_runtime_settings(&settings);
                }
                self.toolbox = Arc::new(IngestToolbox::new(
                    &settings,
                    model_load_policy(self.config.headless),
                ));
                self.reranker = BgeReranker::new(Arc::clone(&self.toolbox.manager));
                // F2.8: rebuild the DB ingestion pipeline against the new model manager.
                self.db_ingest = None;
                // Keep search on the same manager/embedder as the new toolbox.
                self.rebuild_search_runtime();
                if watcher_changed {
                    self.refresh_active_watcher();
                }
                let was_prov = self.last_dependencies.cuda_provisioning;
                let prev_notice = self.last_dependencies.cuda_notice.clone();
                self.last_dependencies = probe_dependencies_with(
                    self.active_library_dir.as_deref(),
                    Some(self.toolbox.manager.as_ref()),
                );
                self.model_inventory =
                    probe_model_inventory_with(Some(self.toolbox.manager.as_ref()));
                if was_prov {
                    self.last_dependencies.cuda_provisioning = true;
                    self.last_dependencies.cuda_notice = prev_notice;
                } else {
                    apply_cuda_policy_to_deps(
                        &mut self.last_dependencies,
                        settings.execution_provider,
                    );
                }
                if settings.execution_provider == ExecutionProviderPreference::Cuda {
                    if !self.last_dependencies.nvidia_gpu_ok {
                        self.emit(AppEvent::Error {
                            message: format!(
                                "Hardware incompatível com CUDA ({}). O sistema usará fallback automático: DirectML e, por último, CPU.",
                                self.last_dependencies.nvidia_gpu_detail
                            ),
                        });
                    } else {
                        self.maybe_start_cuda_provision_if_needed();
                    }
                }
                self.sync_snapshot();
            }
            ServiceExtraCmd::ClearThumbCache => {
                if let Some(lib_dir) = &self.active_library_dir {
                    let cache_dir = lib_dir.join("cache");
                    if cache_dir.is_dir() {
                        let _ = fs::remove_dir_all(&cache_dir);
                        let _ = fs::create_dir_all(&cache_dir);
                    }
                    if let Some(cat) = self.catalog.as_mut() {
                        for a in &mut cat.assets {
                            a.thumb_256_path = None;
                            a.thumb_1024_path = None;
                        }
                        self.persist_catalog_or_report();
                    }
                    self.sync_snapshot();
                }
            }
            ServiceExtraCmd::RebuildSearchIndex => {
                if let Some(cat) = self.catalog.as_mut() {
                    cluster_faces_in_catalog(cat);
                    find_duplicates_and_best_shots(cat, &self.duplicate_choices);
                    for asset in &mut cat.assets {
                        rebuild_text_blob(asset, &cat.tags, &cat.people);
                    }
                    self.persist_catalog_or_report();
                    self.sync_snapshot();
                }
            }
            ServiceExtraCmd::FlushJsonBackup { ack } => {
                self.flush_json_backup();
                let _ = ack.send(());
            }
            ServiceExtraCmd::ReprocessAllAi => {
                let lib_id = if let Some(cat) = self.catalog.as_mut() {
                    cat.paused = false;
                    sanitize_legacy_catalog_artifacts(cat);
                    Some(cat.library_id.clone())
                } else {
                    None
                };
                if let Some(lib_id) = lib_id {
                    let _ = self.scan_now_with_mode(lib_id, None, true);
                }
            }
            ServiceExtraCmd::ScanAssetIngested {
                library_dir,
                generation,
                mut asset,
                done,
                total,
                rel_path,
                replace_existing,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                let mut added_id = None;
                if let Some(cat_mut) = self.catalog.as_mut() {
                    cat_mut.detached_assets.retain(|d| {
                        d.path != asset.path
                            && (d.content_hash.is_empty() || d.content_hash != asset.content_hash)
                    });

                    if let Some(existing) = replace_existing
                        .then(|| {
                            cat_mut.assets.iter_mut().find(|a| {
                                a.path == asset.path
                                    || (!a.content_hash.is_empty()
                                        && a.content_hash == asset.content_hash)
                            })
                        })
                        .flatten()
                    {
                        existing.path = asset.path.clone();
                        existing.rel_path = asset.rel_path.clone();
                        existing.file_name = asset.file_name.clone();
                        existing.kind = asset.kind;
                        existing.file_size_bytes = asset.file_size_bytes;
                        existing.modified_at_ms = asset.modified_at_ms;
                        existing.width = asset.width;
                        existing.height = asset.height;
                        existing.duration_ms = asset.duration_ms;
                        existing.dominant_color = asset.dominant_color.take();
                        existing.aspect_ratio = asset.aspect_ratio;
                        existing.thumb_256_path = asset.thumb_256_path.take();
                        existing.thumb_1024_path = asset.thumb_1024_path.take();
                        existing.ai_caption = asset.ai_caption.take();
                        existing.ai_tags = std::mem::take(&mut asset.ai_tags);
                        existing.phash = asset.phash;
                        existing.visual_vec_f32 = asset.visual_vec_f32.take();
                        existing.transcript_segments =
                            std::mem::take(&mut asset.transcript_segments);
                        existing.ocr_blocks = std::mem::take(&mut asset.ocr_blocks);
                        existing.scenes = std::mem::take(&mut asset.scenes);
                        existing.vlm_done = asset.vlm_done;
                        existing.ocr_done = asset.ocr_done;
                        existing.faces_done = asset.faces_done;
                        existing.asr_done = asset.asr_done;
                        existing.scenes_done = asset.scenes_done;

                        if asset.rating != 0 {
                            existing.rating = asset.rating;
                        }
                        if asset.favorite {
                            existing.favorite = true;
                        }
                        if !asset.tags.is_empty() {
                            existing.tags = asset.tags.clone();
                        }

                        let locked_faces: Vec<FaceSnippet> = existing
                            .face_entries
                            .iter()
                            .filter(|f| f.locked_person && f.person_id.is_some())
                            .cloned()
                            .collect();

                        existing.faces.clear();
                        existing.people.clear();
                        let mut new_faces = std::mem::take(&mut asset.face_entries);
                        for f in &mut new_faces {
                            f.face_id = cat_mut.next_face_id;
                            cat_mut.next_face_id += 1;
                            existing.faces.push(f.face_id);
                        }
                        for lf in locked_faces {
                            if !new_faces
                                .iter()
                                .any(|f| f.person_id == lf.person_id && f.locked_person)
                            {
                                let mut f = lf;
                                f.face_id = cat_mut.next_face_id;
                                cat_mut.next_face_id += 1;
                                existing.faces.push(f.face_id);
                                new_faces.push(f);
                            }
                        }
                        existing.face_entries = new_faces;
                        rebuild_text_blob(existing, &cat_mut.tags, &cat_mut.people);
                        added_id = Some(existing.id);
                        self.mark_catalog_dirty();
                    } else if !cat_mut.assets.iter().any(|a| a.path == asset.path) {
                        asset.id = cat_mut.next_asset_id;
                        cat_mut.next_asset_id += 1;
                        for f in &mut asset.face_entries {
                            f.face_id = cat_mut.next_face_id;
                            cat_mut.next_face_id += 1;
                            asset.faces.push(f.face_id);
                        }
                        let aid = asset.id;
                        rebuild_text_blob(&mut asset, &cat_mut.tags, &cat_mut.people);
                        cat_mut.assets.push(*asset);
                        added_id = Some(aid);
                        self.mark_catalog_dirty();
                    }
                }
                self.sync_snapshot();
                if let Some(aid) = added_id {
                    self.emit(AppEvent::AssetUpdated { asset: aid });
                }
                let _ = self
                    .shell
                    .set_tray(uv_core::TrayState::Indexing { done, total });
                // F4.6: the legacy path has no job queue, so its stage is the phase it is really
                // in (per-file ingest) and the rate/ETA come from the measured ticks.
                self.scan_stage = Some("Indexação".to_owned());
                self.publish_scan_progress(done, total, Some(rel_path));
            }
            ServiceExtraCmd::ScanAssetEnriched {
                library_dir,
                generation,
                asset_id,
                ai_caption,
                ai_tags,
                transcript_segments,
                scenes,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                if let Some(cat_mut) = self.catalog.as_mut()
                    && let Some(asset) = cat_mut.assets.iter_mut().find(|a| a.id == asset_id)
                {
                    if ai_caption.is_some() {
                        asset.ai_caption = ai_caption;
                    }
                    if !ai_tags.is_empty() {
                        asset.ai_tags = ai_tags;
                    }
                    if !transcript_segments.is_empty() {
                        asset.transcript_segments = transcript_segments;
                    }
                    if !scenes.is_empty() {
                        asset.scenes = scenes;
                    }
                    rebuild_text_blob(asset, &cat_mut.tags, &cat_mut.people);
                    self.mark_catalog_dirty();
                }
                self.sync_snapshot();
                self.emit(AppEvent::AssetUpdated { asset: asset_id });
            }
            ServiceExtraCmd::ScanProgressTick {
                library_dir,
                generation,
                done,
                total,
                rel_path,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                let _ = self
                    .shell
                    .set_tray(uv_core::TrayState::Indexing { done, total });
                self.publish_scan_progress(done, total, rel_path);
            }
            ServiceExtraCmd::ScanStage {
                library_dir,
                generation,
                stage,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                // Only patch the snapshot when the stage really changed: a scan starts one job per
                // stage per asset, so the same label repeats for hundreds of ticks.
                if self.scan_stage.as_deref() != Some(stage.as_str()) {
                    self.scan_stage = Some(stage);
                    self.progress.stage = self.scan_stage.clone();
                    self.store_progress_snapshot();
                }
            }
            ServiceExtraCmd::HeavyProgressTick {
                library_dir,
                generation,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                let now = Instant::now();
                if self
                    .heavy_refresh_at
                    .is_some_and(|last| now.duration_since(last) < Duration::from_millis(500))
                {
                    return;
                }
                self.heavy_refresh_at = Some(now);
                self.refresh_heavy_progress();
                self.maybe_start_face_clustering();
            }
            ServiceExtraCmd::FaceClusterFinished {
                library_dir,
                generation,
                people,
                faces,
                error,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                if let Some(error) = error {
                    self.emit(AppEvent::Error {
                        message: format!("Falha ao agrupar rostos em pessoas: {error}"),
                    });
                    return;
                }
                self.reload_catalog_from_db();
                self.sync_snapshot();
                self.emit(AppEvent::PeopleClustered { people, faces });
                self.refresh_heavy_progress();
            }
            ServiceExtraCmd::ScanAssetReady {
                library_dir,
                generation,
                asset_id,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                // The grid is served by the DB pages. The legacy JSON path already publishes each
                // asset through `ScanAssetIngested`, so this signal is DB-only.
                let Some(catalog_id) = self.catalog_db.as_ref().map(|store| {
                    store
                        .asset_id_map()
                        .get(&asset_id)
                        .copied()
                        .unwrap_or(asset_id)
                }) else {
                    return;
                };
                let already_visible = self
                    .snapshot
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .paged_assets
                    .iter()
                    .any(|asset| asset.id == catalog_id);
                // F4.10: count the asset as usable as soon as its fast pass is done, even when it
                // is not on the current page yet. The progress line shows "N prontas" while the
                // heavy AI stages keep running.
                if self.scan_ready_assets.insert(catalog_id) {
                    self.scan_ready_count += 1;
                    self.progress.ready_assets = self.scan_ready_count;
                    self.store_progress_snapshot();
                    // Publish the ready count immediately: waiting for the next completed-asset
                    // tick would leave "0 prontas" while the fast lane is already filling the grid.
                    let _ = self.event_tx.send(AppEvent::ScanProgress {
                        done: self.progress.done,
                        total: self.progress.total,
                        current: self.progress.current.clone(),
                        stage: self.progress.stage.clone(),
                        rate_per_sec: self.progress.rate_per_sec,
                        eta_ms: self.progress.eta_ms,
                        elapsed_ms: self.progress.elapsed_ms,
                        ready_assets: self.scan_ready_count,
                    });
                }
                if already_visible {
                    return;
                }
                let Some(library) = self.catalog.as_ref().map(|cat| cat.library_id.clone()) else {
                    return;
                };
                // Reload only the first page: new assets are the newest rows, so the ready asset is
                // on it. Reloading is skipped while the asset is already on the page, which
                // amortizes the cost to roughly one reload per page of newly ready assets. This is
                // deliberately not an `AssetPageLoaded` (that event means "the scan finished").
                if let Err(err) = self.load_asset_page_data(
                    library,
                    AssetFilter::default(),
                    None,
                    ASSET_PAGE_SIZE,
                ) {
                    tracing::warn!(error = %err, "failed to publish a ready asset to the grid");
                    return;
                }
                self.refresh_counts_from_db();
                // F5.19: the scan worker enqueues jobs and finishes before the fast pass does, so
                // the catalog reload at `ScanCompleted` can see only a prefix of the assets. Once
                // every asset is ready, reload the full catalog so search hits and the viewer do
                // not depend on the 120-row grid page.
                let total_assets = self
                    .snapshot
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .counts
                    .total_assets;
                if total_assets > 0 && self.scan_ready_count >= total_assets {
                    self.reload_catalog_from_db();
                    self.sync_snapshot();
                }
                self.emit(AppEvent::AssetUpdated { asset: catalog_id });
            }
            ServiceExtraCmd::ReindexProgressTick {
                library_dir,
                generation,
                done,
                total,
                rel_path,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                let _ = self
                    .shell
                    .set_tray(uv_core::TrayState::Indexing { done, total });
                self.publish_scan_progress(done, total, rel_path);
            }
            ServiceExtraCmd::ReindexFinished {
                library_dir,
                generation,
                report,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                self.active_scan_cancel = None;
                self.scan_worker = None;
                self.reload_catalog_from_db();
                self.recompute_unused_cache_bytes();
                self.reindex_report = Some((*report).clone());
                self.sync_snapshot();
                self.export_json_backup_now();
                let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                // F3.10: the summary travels as the final progress line (the UI already renders
                // `ScanProgress`); the structured report lives in the snapshot and in
                // `reindex-report.json`.
                let summary = format!(
                    "Reindexação IA: {} de {} assets reprocessados, {} falha(s), {} ignorado(s) — relatório em reindex-report.json",
                    report.assets_reprocessed,
                    report.assets_total,
                    report.assets_failed,
                    report.assets_skipped
                );
                let done = u64::try_from(report.assets_reprocessed).unwrap_or(u64::MAX);
                let total = u64::try_from(report.assets_selected.max(report.assets_reprocessed))
                    .unwrap_or(u64::MAX);
                self.publish_scan_progress(done, total, Some(summary));
                self.finish_scan_progress();
            }
            ServiceExtraCmd::ScanStopped {
                library_dir,
                generation,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                self.active_scan_cancel = None;
                self.scan_worker = None;
                self.dirty_since = None;
                self.persist_catalog_or_report();
                self.recompute_unused_cache_bytes();
                // F4.6: a stopped scan must not leave a frozen ETA behind.
                self.finish_scan_progress();
                self.sync_snapshot();
            }
            ServiceExtraCmd::ScanIdle {
                library_dir,
                generation,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                self.active_scan_cancel = None;
                self.scan_worker = None;
                let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                // F4.6: nothing is running, so the last rate/ETA are dropped.
                self.finish_scan_progress();
            }
            ServiceExtraCmd::ScanCompleted {
                library_dir,
                generation,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                self.active_scan_cancel = None;
                self.scan_worker = None;
                self.dirty_since = None;
                // F4.6: the run is over; keep the last counters for the summary line but drop the
                // rate/ETA so the UI never shows a frozen estimate.
                self.finish_scan_progress();

                // F2.8: with `library.db` the orchestrator already wrote everything to the DB, so
                // completion reloads the projection (catalog + first grid page) instead of
                // persisting the stale in-memory copy back over the rows the scan just created.
                if self.catalog_db.is_some() {
                    self.reload_catalog_from_db();
                    let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                    self.recompute_unused_cache_bytes();
                    self.refresh_model_runtime_reports();
                    self.sync_snapshot();
                    self.refresh_heavy_progress();
                    self.maybe_start_face_clustering();
                    self.export_json_backup_now();
                    // F4.5: events that arrived while the scan ran stayed buffered. The scan
                    // already covered the paths it walked, so re-applying the batch is a cheap
                    // no-op for unchanged files and still catches files written after their
                    // directory was walked.
                    self.apply_buffered_watch_after_scan();
                    if self.pending_watch_rescan {
                        self.pending_watch_rescan = false;
                        if let Some(cat) = self.catalog.as_ref() {
                            let lib_id = cat.library_id.clone();
                            let _ = self.scan_now_with_mode(lib_id, None, false);
                        }
                    }
                    return;
                }

                if let Some(cat_mut) = self.catalog.as_mut() {
                    cluster_faces_in_catalog(cat_mut);
                    find_duplicates_and_best_shots(cat_mut, &self.duplicate_choices);
                    for asset in &mut cat_mut.assets {
                        rebuild_text_blob(asset, &cat_mut.tags, &cat_mut.people);
                    }
                }
                let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                self.persist_catalog_or_report();
                self.recompute_unused_cache_bytes();
                self.refresh_model_runtime_reports();
                self.sync_snapshot();

                if self.pending_watch_rescan {
                    self.pending_watch_rescan = false;
                    if let Some(cat) = self.catalog.as_ref() {
                        let lib_id = cat.library_id.clone();
                        let _ = self.scan_now_with_mode(lib_id, None, false);
                    }
                }
            }
            ServiceExtraCmd::WatchEventsApplied {
                library_dir,
                generation,
                processed,
                added,
                modified,
                removed,
                moved,
            } => {
                if !self.is_current_scan_event(&library_dir, generation) {
                    return;
                }
                self.watch_cancel = None;
                self.watch_worker = None;
                // Only the affected rows changed, so the projection is reloaded from the DB instead
                // of touching every asset: `reload_catalog_from_db` republishes the catalog and the
                // first grid page (`AssetPageLoaded`).
                self.reload_catalog_from_db();
                self.recompute_unused_cache_bytes();
                self.refresh_model_runtime_reports();
                self.sync_snapshot();
                self.export_json_backup_now();
                let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                // F4.6: an incremental batch has no rate/ETA (it is one completed batch, not a
                // long run), so the stage names the watcher and the estimate stays `None`.
                self.scan_stage = Some("Monitor".to_owned());
                self.publish_scan_progress(
                    processed,
                    processed,
                    Some(format!(
                        "Monitor: {processed} caminho(s) — {added} novo(s), {modified} alterado(s), {moved} renomeado(s), {removed} ausente(s)"
                    )),
                );
                self.finish_scan_progress();
                // The batch may have arrived while another scan finished; nothing else is pending
                // unless new events showed up after the batch was taken.
                self.flush_watch_buffer();
            }
            ServiceExtraCmd::MovePlanFinished {
                library_dir,
                generation,
                result,
            } => {
                if !self.is_current_move_event(&library_dir, generation) {
                    return;
                }
                self.move_cancel = None;
                self.move_worker = None;
                self.reload_catalog_from_db();
                self.refresh_active_watcher();
                self.sync_snapshot();
                self.export_json_backup_now();
                match *result {
                    Ok(report) => {
                        let failures = report.failure_messages(20);
                        if report.failed > 0 {
                            self.emit(AppEvent::Error {
                                message: format!(
                                    "Organização: {} move(s) falharam. {}",
                                    report.failed,
                                    failures.first().cloned().unwrap_or_default()
                                ),
                            });
                        }
                        self.emit(AppEvent::MovePlanExecuted {
                            library: self
                                .catalog
                                .as_ref()
                                .map(|cat| cat.library_id.clone())
                                .unwrap_or_else(|| LibraryId::new("lib-1")),
                            moved: report.moved,
                            copied: report.copied,
                            failed: report.failed,
                            skipped: report.skipped,
                            bytes: report.bytes,
                            warnings: report.warnings,
                            failures,
                        });
                    }
                    Err(err) => self.emit(AppEvent::Error {
                        message: format!("Falha na organização: {err}"),
                    }),
                }
            }
            ServiceExtraCmd::MovesUndone {
                library_dir,
                generation,
                result,
            } => {
                if !self.is_current_move_event(&library_dir, generation) {
                    return;
                }
                self.move_cancel = None;
                self.move_worker = None;
                self.reload_catalog_from_db();
                self.refresh_active_watcher();
                self.sync_snapshot();
                self.export_json_backup_now();
                match *result {
                    Ok(report) => {
                        self.emit(AppEvent::MovesUndone {
                            library: self
                                .catalog
                                .as_ref()
                                .map(|cat| cat.library_id.clone())
                                .unwrap_or_else(|| LibraryId::new("lib-1")),
                            undone: report.undone,
                            failed: report.failed,
                            skipped: report.skipped,
                            warnings: report.warnings,
                        });
                    }
                    Err(err) => self.emit(AppEvent::Error {
                        message: format!("Falha ao desfazer a organização: {err}"),
                    }),
                }
            }
            ServiceExtraCmd::AssetsDeleted {
                library_dir,
                generation,
                deleted,
                failures,
            } => {
                if !self.is_current_move_event(&library_dir, generation) {
                    return;
                }
                self.move_worker = None;
                self.reload_catalog_from_db();
                self.refresh_active_watcher();
                self.sync_snapshot();
                self.export_json_backup_now();
                self.emit(AppEvent::AssetsDeleted {
                    library: self
                        .catalog
                        .as_ref()
                        .map(|cat| cat.library_id.clone())
                        .unwrap_or_else(|| LibraryId::new("lib-1")),
                    deleted,
                    failed: failures.len(),
                    failures,
                });
            }
        }
    }

    fn handle_command(&mut self, cmd: AppCommand) -> Result<(), UvError> {
        match cmd {
            AppCommand::CreateLibrary { path, name } => self.create_library(&path, &name),
            AppCommand::OpenLibrary { path } => self.open_library(&path),
            AppCommand::AddRoot { library, path } => self.add_root(library, &path),
            AppCommand::RemoveRoot {
                library,
                path,
                remove_assets,
            } => self.remove_root(library, &path, remove_assets),
            AppCommand::EjectVolume { mount_path } => self.eject_volume(&mount_path),
            AppCommand::ScanNow { library } => self.scan_now(library),
            AppCommand::UpdateLibraryIndex { library, root } => {
                self.scan_now_with_mode(library, root, false)
            }
            AppCommand::ReindexLibrary { library, root } => {
                self.scan_now_with_mode(library, root, true)
            }
            AppCommand::PurgeUnusedIndexCache { library } => self.purge_unused_index_cache(library),
            AppCommand::PauseIndexing { library, paused } => self.pause_indexing(library, paused),
            AppCommand::Search { request, token } => self.search(request, token),
            AppCommand::CancelSearch { token } => self.cancel_search(token),
            AppCommand::ScoreCustomTag {
                library,
                tag,
                threshold,
                limit,
            } => self.score_custom_tag(&library, &tag, threshold, limit),
            AppCommand::SaveCustomTag { library, tag } => self.save_custom_tag(&library, tag),
            AppCommand::RemoveCustomTag { library, id } => self.remove_custom_tag(&library, &id),
            AppCommand::LoadAssetPage {
                library,
                filter,
                cursor,
                limit,
            } => self.load_asset_page(library, filter, cursor, limit),
            AppCommand::OpenAsset { asset, ts_ms } => self.open_asset(asset, ts_ms),
            AppCommand::SetRating { asset, rating } => self.set_rating(asset, rating),
            AppCommand::SetRatingMany { assets, rating } => self.set_rating_many(&assets, rating),
            AppCommand::SetEvalFeedback {
                query,
                asset,
                grade,
                verdict,
                terms,
                context,
                mode,
            } => self.set_eval_feedback(EvalFeedbackInput {
                query,
                asset,
                grade,
                verdict,
                terms,
                context,
                mode,
            }),
            AppCommand::DeleteEvalFeedback { query, asset } => {
                self.delete_eval_feedback(&query, asset)
            }
            AppCommand::LoadEvalFeedback { query } => self.load_eval_feedback(&query),
            AppCommand::SetEvalFeedbackBatch {
                query,
                updates,
                mode,
            } => self.set_eval_feedback_batch(&query, &updates, mode),
            AppCommand::DeleteEvalFeedbackBatch { query, assets } => {
                self.delete_eval_feedback_batch(&query, &assets)
            }
            AppCommand::ToggleFavorite { asset } => self.toggle_favorite(asset),
            AppCommand::SetFavoriteMany { assets, favorite } => {
                self.set_favorite_many(&assets, favorite)
            }
            AppCommand::CreateTag { name } => self.create_tag(&name),
            AppCommand::TagAssets { assets, tag } => self.tag_assets(&assets, tag),
            AppCommand::UntagAssets { assets, tag } => self.untag_assets(&assets, tag),
            AppCommand::RemoveAssets { assets } => self.remove_assets(&assets),
            AppCommand::SearchSimilar {
                asset,
                token,
                limit,
            } => self.search_similar(asset, token, limit),
            AppCommand::RenamePerson { person, name } => self.rename_person(person, &name),
            AppCommand::RejectFace { face, person } => self.reject_face(face, person),
            AppCommand::MergePeople { target, sources } => self.merge_people(target, sources),
            AppCommand::ReclusterFaces {
                library,
                min_quality,
            } => self.recluster_faces(library, min_quality),
            AppCommand::UndoMerge { library, merge_id } => self.undo_merge(library, merge_id),
            AppCommand::ReindexLibraryQuality {
                library,
                only_legacy,
                limit,
            } => self.reindex_library_quality(library, only_legacy, limit),
            AppCommand::AssignFaceToPerson {
                face,
                target_person,
            } => self.assign_face_to_person(face, target_person),
            AppCommand::ExportXmp { assets } => self.export_xmp(&assets),
            AppCommand::RemoveAiTag { asset, tag } => self.remove_ai_tag(asset, &tag),
            AppCommand::RenameAiTag { asset, from, to } => self.rename_ai_tag(asset, &from, &to),
            AppCommand::PromoteAiTag { asset, tag } => self.promote_ai_tag(asset, &tag),
            AppCommand::ResolveDuplicateGroup {
                library,
                signature,
                action,
            } => self.resolve_duplicate_group(&library, &signature, action),
            AppCommand::PreviewMovePlan { library, spec } => {
                self.preview_move_plan(&library, &spec)
            }
            AppCommand::ExecuteMovePlan { library, spec } => {
                self.execute_move_plan(&library, &spec)
            }
            AppCommand::UndoMoves { library } => self.undo_moves(&library),
            AppCommand::DeleteAssets { library, assets } => self.delete_assets(&library, &assets),
            AppCommand::Shutdown => {
                if let Some(tok) = self.active_scan_cancel.take() {
                    tok.cancel();
                }
                if let Some(handle) = self.scan_worker.take() {
                    let _ = handle.join();
                }
                // F4.5: stop the incremental worker before the writer is drained, and drop the
                // buffered batch (it belongs to a library that is closing).
                self.discard_watch_state();
                if let Some(handle) = self.watch_worker.take() {
                    let _ = handle.join();
                }
                // F6.13: a move/undo/delete worker holds the DB writer and must finish first.
                if let Some(cancel) = self.move_cancel.take() {
                    cancel.cancel();
                }
                if let Some(handle) = self.move_worker.take() {
                    let _ = handle.join();
                }
                if let Some(mut w) = self.active_watcher.take() {
                    let _ = w.stop();
                }
                // F2.8/F2.12: after the scan worker is joined nothing else uses the DB writer, so
                // persist first (it goes through the shared writer) and only then drain/join it.
                let persisted = self.persist_catalog();
                // F2.18: `persist_catalog` already exported the JSON in DB mode; this guarantees a
                // deferred backup is never lost even when the full save was skipped.
                self.flush_json_backup();
                self.close_db_writer();
                let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                persisted
            }
        }
    }

    /// Keeps the paged grid entries in sync after a user mutation (F2.5).
    ///
    /// The grid renders `paged_assets`, which are copies of the catalog rows; edits only touch
    /// `catalog.assets`, so the affected page entries are replaced from the catalog. `only: None`
    /// refreshes every page entry (people/tag renames change many rows at once).
    fn refresh_paged_assets(&self, only: Option<&[AssetId]>) {
        let Some(cat) = self.catalog.as_ref() else {
            return;
        };
        let mut snap = self
            .snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if snap.paged_assets.is_empty() {
            return;
        }
        let wanted: Option<HashSet<AssetId>> =
            only.map(|ids| ids.iter().copied().collect::<HashSet<AssetId>>());
        if let Some(wanted) = &wanted
            && wanted.is_empty()
        {
            return;
        }
        let index: HashMap<AssetId, &CatalogAsset> =
            cat.assets.iter().map(|asset| (asset.id, asset)).collect();
        for target in &mut snap.paged_assets {
            if let Some(wanted) = &wanted
                && !wanted.contains(&target.id)
            {
                continue;
            }
            if let Some(source) = index.get(&target.id) {
                *target = (*source).clone();
            }
        }
        drop(snap);
        self.catalog_revision.fetch_add(1, Ordering::Relaxed);
    }

    /// Loads one keyset page of the grid from `library.db` (F2.5).
    ///
    /// `cursor: None` restarts paging (library/filter/search changed); `Some(cursor)` appends the
    /// next page. Assets already present are skipped, so a duplicated or replayed request can
    /// never show the same thumbnail twice. In the JSON path there is nothing to page (the whole
    /// catalog is already in the snapshot), so the command is a no-op.
    fn load_asset_page(
        &self,
        library: LibraryId,
        filter: AssetFilter,
        cursor: Option<(i64, i64)>,
        limit: usize,
    ) -> Result<(), UvError> {
        let (count, has_more) =
            self.load_asset_page_data(library.clone(), filter, cursor, limit)?;
        self.emit(AppEvent::AssetPageLoaded {
            library,
            count,
            has_more,
        });
        Ok(())
    }

    /// Refreshes one grid page without emitting `AssetPageLoaded`.
    ///
    /// The early grid-ready signal (F4.2) uses it so a page refresh in the middle of a scan is not
    /// mistaken for the scan completion event; the actor emits `AssetUpdated` instead.
    fn load_asset_page_data(
        &self,
        library: LibraryId,
        filter: AssetFilter,
        cursor: Option<(i64, i64)>,
        limit: usize,
    ) -> Result<(usize, bool), UvError> {
        let Some(cat) = self.catalog.as_ref() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        if cat.library_id != library {
            return Err(UvError::InvalidInput(format!(
                "unknown library id {library}"
            )));
        }
        let Some(store) = self.catalog_db.as_ref() else {
            return Ok((0, false));
        };

        let limit = limit.clamp(1, ASSET_PAGE_MAX);
        let (page, next_cursor) = store.load_page(cursor, limit, &filter)?;
        let count = page.len();
        let has_more = next_cursor.is_some();

        {
            let mut snap = self
                .snapshot
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cursor.is_none() {
                snap.paged_assets.clear();
            }
            let mut seen: HashSet<AssetId> =
                snap.paged_assets.iter().map(|asset| asset.id).collect();
            for asset in page {
                if seen.insert(asset.id) {
                    snap.paged_assets.push(asset);
                }
            }
            snap.page_cursor = next_cursor;
            snap.page_has_more = has_more;
            snap.paging_active = true;
        }
        self.catalog_revision.fetch_add(1, Ordering::Relaxed);
        Ok((count, has_more))
    }

    /// F4.6: starts the progress clock of a new run and clears rate/ETA of the previous one.
    fn begin_scan_progress(&mut self, stage: &str) {
        self.scan_stage = Some(stage.to_owned());
        self.scan_ready_count = 0;
        self.scan_ready_assets.clear();
        self.heavy_refresh_at = None;
        self.face_cluster_started = false;
        self.scan_progress.begin(Instant::now());
        self.progress = ProgressView {
            stage: self.scan_stage.clone(),
            active: true,
            ..ProgressView::default()
        };
        self.store_progress_snapshot();
    }

    /// F4.6: publishes one progress tick with the measured rate/ETA.
    ///
    /// The event carries the same numbers the snapshot holds, and the snapshot is patched under a
    /// short write lock (never a full `sync_snapshot`), so a tick does not block the actor.
    fn publish_scan_progress(&mut self, done: u64, total: u64, current: Option<String>) {
        let estimate = self.scan_progress.observe(Instant::now(), done, total);
        self.progress = ProgressView::from_estimate(
            self.scan_stage.as_deref(),
            done,
            total,
            current.clone(),
            estimate,
        );
        self.progress.ready_assets = self.scan_ready_count;
        self.store_progress_snapshot();
        let _ = self.event_tx.send(AppEvent::ScanProgress {
            done,
            total,
            current,
            stage: self.progress.stage.clone(),
            rate_per_sec: estimate.rate_per_sec,
            eta_ms: estimate.eta_ms,
            elapsed_ms: estimate.elapsed_ms,
            ready_assets: self.scan_ready_count,
        });
    }

    /// F4.6: the run finished — rate/ETA are dropped so the UI never shows a frozen estimate.
    fn finish_scan_progress(&mut self) {
        self.scan_progress.finish();
        self.scan_stage = None;
        self.progress = std::mem::take(&mut self.progress).finished();
        self.store_progress_snapshot();
    }

    /// F4.6: mirrors the live progress into the snapshot without rebuilding the catalog view.
    fn store_progress_snapshot(&self) {
        self.snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .progress = self.progress.clone();
    }

    fn sync_snapshot(&self) {
        self.catalog_revision.fetch_add(1, Ordering::Relaxed);
        let mut snap = self
            .snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // F2.5: `paged_assets`/`page_cursor`/`page_has_more`/`paging_active` are owned by
        // `load_asset_page` and deliberately preserved here: the grid keeps the pages the user
        // already loaded while `assets` (the full catalog, F1.2/F1.3 pending) is refreshed.
        if let Some(cat) = &self.catalog {
            snap.library_id = Some(cat.library_id.clone());
            snap.library_name = cat.name.clone();
            snap.library_dir = self.active_library_dir.clone();
            snap.cache_dir = self.active_library_dir.as_ref().map(|d| d.join("cache"));
            snap.roots = cat.roots.clone();
            snap.paused = cat.paused;
            snap.counts = compute_counts(cat);
            snap.assets = cat.assets.clone();
            snap.detached_asset_count = cat.detached_assets.len();
            snap.unused_cache_bytes = self.cached_unused_cache_bytes;
            snap.tags = cat.tags.clone();
            snap.people_names = cat.people.clone();
            snap.people = build_person_views(cat);
            snap.duplicates = self.duplicates.clone();
            snap.duplicate_groups = build_duplicate_views(cat, &self.duplicate_choices);
            snap.smart_folders = cat.smart_folders.clone();
            snap.custom_tags = cat.custom_tags.clone();
        } else {
            snap.detached_asset_count = 0;
            snap.unused_cache_bytes = 0;
        }
        snap.volumes = self.last_volumes.clone();
        snap.dependencies = self.last_dependencies.clone();
        snap.runtime_settings = self.runtime_settings.clone();
        snap.model_inventory = self.model_inventory.clone();
        snap.face_recluster_report = self.face_recluster_report.clone();
        snap.reindex_report = self.reindex_report.clone();
        snap.person_merges = self.person_merges.clone();
        snap.progress = self.progress.clone();
    }

    fn create_library(&mut self, path: &Path, name: &str) -> Result<(), UvError> {
        self.reset_for_library_switch();
        fs::create_dir_all(path)?;
        fs::create_dir_all(path.join("cache"))?;

        let catalog = LibraryCatalog {
            library_id: LibraryId::new("lib-1"),
            name: name.to_owned(),
            roots: Vec::new(),
            paused: false,
            next_asset_id: 1,
            next_tag_id: 1,
            next_person_id: 1,
            next_face_id: 1,
            assets: Vec::new(),
            detached_assets: Vec::new(),
            tags: HashMap::new(),
            people: HashMap::new(),
            smart_folders: default_smart_folders(),
            custom_tags: Vec::new(),
        };

        self.active_library_dir = Some(path.to_path_buf());
        self.catalog = Some(catalog);
        self.cached_unused_cache_bytes = 0;
        self.search_orchestrator = None;
        self.similar_index = None;
        if !self.config.headless {
            persist_last_library_dir(path);
        }
        if self.config.compute_embeddings {
            self.refresh_dependencies_preserving_cuda(Some(path));
        }
        self.refresh_active_watcher();
        let should_auto_resume = self
            .catalog
            .as_ref()
            .is_some_and(|c| !c.paused && !c.roots.is_empty());
        let lib_id_for_resume = self.catalog.as_ref().map(|c| c.library_id.clone());

        self.persist_catalog()?;
        self.sync_snapshot();
        self.refresh_heavy_progress();
        self.maybe_start_face_clustering();
        self.emit_model_loaded();
        self.emit_library_opened();
        if should_auto_resume && let Some(lib_id) = lib_id_for_resume {
            let _ = self.scan_now(lib_id);
        }
        Ok(())
    }

    /// Rebuilds the DB search runtime against the active library and the current toolbox.
    ///
    /// The runtime pins the model manager/embedder it was built with, so every toolbox rebuild
    /// (CUDA provisioning, settings change) must recreate it; otherwise the app keeps querying
    /// with the previous provider. A library without `library.db` (JSON mode) has no DB runtime.
    ///
    /// Opening the index is fallible (locked or corrupt database). The failure is reported to the
    /// user instead of silently leaving the DB search path disabled.
    fn rebuild_search_runtime(&mut self) {
        // Drop the previous runtime first: from here on it would hold stale models.
        self.search_orchestrator = None;
        let Some(db_path) = self
            .catalog_db
            .as_ref()
            .map(|store| store.path().to_path_buf())
        else {
            return;
        };
        match SqliteVecIndex::open(&db_path) {
            Ok(index) => {
                let reranker: Arc<dyn uv_core::Reranker> =
                    Arc::new(BgeReranker::new(Arc::clone(&self.toolbox.manager)));
                self.search_orchestrator = Some(SearchRuntime::from_parts(
                    Arc::new(index),
                    Arc::clone(&self.toolbox.embedder),
                    Some(reranker),
                    Arc::clone(&self.toolbox.manager),
                ));
            }
            Err(error) => {
                tracing::warn!(
                    db = %db_path.display(),
                    error = %error,
                    "failed to open the DB search runtime; using the JSON pipeline"
                );
                self.emit(AppEvent::Error {
                    message: format!(
                        "Falha ao abrir a busca no banco ({}): {error}. A busca caiu para o modo \
                         JSON legado; reabra a biblioteca para tentar de novo.",
                        db_path.display()
                    ),
                });
            }
        }
    }

    fn open_library(&mut self, path: &Path) -> Result<(), UvError> {
        self.reset_for_library_switch();
        let lib_dir = if path.is_file() {
            path.parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        } else {
            path.to_path_buf()
        };
        fs::create_dir_all(&lib_dir)?;
        fs::create_dir_all(lib_dir.join("cache"))?;

        let db_candidate =
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("db") {
                Some(path.to_path_buf())
            } else {
                let default_db = lib_dir.join("library.db");
                default_db.is_file().then_some(default_db)
            };

        // D23: as soon as `library.db` exists it is the catalog source of truth; `library.json`
        // becomes an export/backup. Without a DB the legacy JSON path stays untouched.
        // F2.12: one writer actor per library, shared by the catalog store and the ingest pipeline.
        let catalog_store = match db_candidate {
            Some(db_path) => {
                let db = DbWriterActor::spawn(&db_path, WriterConfig::default())?;
                Some(CatalogDbStore::with_handle(db))
            }
            None => None,
        };
        let mut catalog = match &catalog_store {
            Some(store) => store.load()?,
            None => match read_catalog_with_recovery(&lib_dir)? {
                Some(catalog) => catalog,
                None => LibraryCatalog {
                    library_id: LibraryId::new("lib-1"),
                    name: lib_dir
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "UltraVision".to_owned()),
                    roots: Vec::new(),
                    paused: false,
                    next_asset_id: 1,
                    next_tag_id: 1,
                    next_person_id: 1,
                    next_face_id: 1,
                    assets: Vec::new(),
                    detached_assets: Vec::new(),
                    tags: HashMap::new(),
                    people: HashMap::new(),
                    smart_folders: default_smart_folders(),
                    custom_tags: Vec::new(),
                },
            },
        };
        if catalog.name.trim().is_empty() {
            catalog.name = lib_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "UltraVision".to_owned());
        }
        if catalog.smart_folders.is_empty() {
            catalog.smart_folders = default_smart_folders();
        }
        sanitize_legacy_catalog_artifacts(&mut catalog);

        self.active_library_dir = Some(lib_dir.clone());
        self.catalog = Some(catalog);
        // F5.12: keep/ignore decisions live in their own file, keyed by group signature.
        self.duplicate_choices = load_duplicate_choices(&lib_dir);
        self.catalog_db = catalog_store;
        // F2.6: whenever `library.db` exists the DB runtime is the single search path. A failure
        // to open the index is reported by `rebuild_search_runtime`, never silently swallowed.
        self.rebuild_search_runtime();
        self.refresh_duplicate_map();
        // F5.9: one long-lived read-only index per DB library, so similar searches reuse the
        // resident `fp16` matrix instead of rebuilding it on every click.
        self.similar_index = self
            .catalog_db
            .as_ref()
            .and_then(|store| store.db().read_conn().ok())
            .map(|conn| Arc::new(SqliteVecIndex::new(conn)));
        // F3.9: a DB library reloads its merge undo log so "desfazer fusão" survives a restart.
        if let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) {
            self.person_merges = load_person_merges(&db, PERSON_MERGE_LOG_LIMIT);
            self.next_merge_id = self
                .person_merges
                .iter()
                .map(|record| record.id)
                .max()
                .map_or(1, |id| id.saturating_add(1));
        }
        // F2.5: a DB-backed library serves the grid from keyset pages, starting with the first
        // one. The full `assets` list is still published (F1.2/F1.3 pending), so the UI can fall
        // back to it whenever paging is not available. JSON libraries keep paging inactive.
        if self.catalog_db.is_some()
            && let Some(library) = self.catalog.as_ref().map(|cat| cat.library_id.clone())
            && let Err(error) =
                self.load_asset_page(library, AssetFilter::default(), None, ASSET_PAGE_SIZE)
        {
            tracing::warn!(error = %error, "failed to load the first asset page");
            self.emit(AppEvent::Error {
                message: format!("Falha ao carregar a primeira página da grade: {error}"),
            });
        }
        self.recompute_unused_cache_bytes();
        if !self.config.headless {
            persist_last_library_dir(&lib_dir);
        }
        if self.config.compute_embeddings {
            self.refresh_dependencies_preserving_cuda(Some(&lib_dir));
        }
        self.refresh_active_watcher();
        let should_auto_resume = self
            .catalog
            .as_ref()
            .is_some_and(|c| !c.paused && !c.roots.is_empty());
        let lib_id_for_resume = self.catalog.as_ref().map(|c| c.library_id.clone());

        self.persist_catalog()?;
        self.sync_snapshot();
        self.refresh_heavy_progress();
        self.maybe_start_face_clustering();
        self.emit_model_loaded();
        self.emit_library_opened();
        if self.catalog_db.is_some() {
            // F2.8: opening a DB library always recovers leases left by a previous session. The
            // recovery is a single UPDATE; the drain never runs on this thread.
            if let Err(err) = self.recover_db_leases() {
                tracing::warn!(error = %err, "failed to recover expired ingest leases");
            }
            if should_auto_resume && let Some(lib_id) = lib_id_for_resume {
                if self.pending_db_jobs() > 0 {
                    // Work is queued from a previous session: resume the drain instead of
                    // walking the roots again. The open returns immediately either way.
                    self.resume_db_ingest(lib_id);
                } else if self
                    .catalog
                    .as_ref()
                    .is_some_and(|catalog| catalog.assets.is_empty())
                {
                    // First open of an empty DB library: populate it once. A non-empty library
                    // must not walk every root on every launch just to discover no changes; the
                    // watcher covers changes while open and "Atualizar Indexação" is explicit.
                    self.db_resume_started = true;
                    let _ = self.scan_now(lib_id);
                } else {
                    self.db_resume_started = true;
                }
            }
        } else if should_auto_resume && let Some(lib_id) = lib_id_for_resume {
            let _ = self.scan_now(lib_id);
        }
        // F2.12: publish the writer identity/queue once the ingest pipeline exists.
        self.publish_db_writer_diag();
        Ok(())
    }

    fn emit_model_loaded(&self) {
        self.emit(AppEvent::ModelStateChanged {
            model: model_ids::EMBED_GEMMA2_TEXT.to_string(),
            state: ModelState::Loaded,
        });
    }

    fn emit_library_opened(&self) {
        if let Some(cat) = &self.catalog {
            let counts = compute_counts(cat);
            self.emit(AppEvent::LibraryOpened {
                library: cat.library_id.clone(),
                counts,
            });
        }
    }

    fn add_root(&mut self, library: LibraryId, path: &Path) -> Result<(), UvError> {
        let path = normalize_local_path(path);
        let path = path.as_path();
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }
        if !path.is_dir() {
            return Err(UvError::VolumeOffline(format!(
                "root path is not a directory: {}",
                path.display()
            )));
        }

        if let Ok(vol) = self.volumes.identify(path) {
            self.emit(AppEvent::VolumeStateChanged {
                volume: vol.id,
                state: vol.state,
            });
        } else {
            self.emit(AppEvent::VolumeStateChanged {
                volume: path.to_string_lossy().into_owned(),
                state: VolumeState::Online,
            });
        }

        let canon =
            normalize_local_path(&path.canonicalize().unwrap_or_else(|_| path.to_path_buf()));
        let paused = {
            let Some(cat) = self.catalog.as_mut() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if !cat.roots.iter().any(|r| r == &canon || r == path) {
                cat.roots.push(canon.clone());
            }
            let restored = restore_detached_assets_under_roots(
                &[path.to_path_buf(), canon],
                &mut cat.assets,
                &mut cat.detached_assets,
            );
            if restored > 0 {
                cluster_faces_in_catalog(cat);
                find_duplicates_and_best_shots(cat, &self.duplicate_choices);
                for asset in &mut cat.assets {
                    rebuild_text_blob(asset, &cat.tags, &cat.people);
                }
            }
            cat.paused
        };
        self.recompute_unused_cache_bytes();
        self.persist_catalog()?;
        self.sync_snapshot();
        self.refresh_active_watcher();
        if !paused {
            self.scan_now_with_mode(library, Some(path.to_path_buf()), false)?;
        }
        Ok(())
    }

    fn remove_root(
        &mut self,
        library: LibraryId,
        path: &Path,
        remove_assets: bool,
    ) -> Result<(), UvError> {
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }
        if let Some(tok) = self.active_scan_cancel.take() {
            tok.cancel();
            self.scan_generation = self.scan_generation.wrapping_add(1);
        }

        let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let mut removed_thumbs = Vec::new();
        if let Some(cat) = self.catalog.as_mut() {
            cat.roots.retain(|r| r != path && r != &canon);
            let under_root = |asset: &CatalogAsset| {
                asset.path.starts_with(path) || asset.path.starts_with(&canon)
            };
            if remove_assets {
                let (removed, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut cat.assets)
                    .into_iter()
                    .partition(|asset| under_root(asset));
                cat.assets = kept;
                cat.detached_assets.retain(|asset| !under_root(asset));
                for asset in &removed {
                    removed_thumbs.extend(asset.thumb_256_path.iter().cloned());
                    removed_thumbs.extend(asset.thumb_1024_path.iter().cloned());
                }
            } else {
                move_assets_to_detached(&mut cat.assets, &mut cat.detached_assets, under_root);
            }
            cluster_faces_in_catalog(cat);
            find_duplicates_and_best_shots(cat, &self.duplicate_choices);
            for asset in &mut cat.assets {
                rebuild_text_blob(asset, &cat.tags, &cat.people);
            }
            let referenced_thumbs: HashSet<&str> = cat
                .assets
                .iter()
                .chain(cat.detached_assets.iter())
                .flat_map(|asset| {
                    [
                        asset.thumb_256_path.as_deref(),
                        asset.thumb_1024_path.as_deref(),
                    ]
                })
                .flatten()
                .collect();
            removed_thumbs.retain(|rel| !referenced_thumbs.contains(rel.as_str()));
        }
        if let Some(cache_dir) = self
            .active_library_dir
            .as_ref()
            .map(|dir| dir.join("cache"))
        {
            for rel in removed_thumbs {
                let _ = fs::remove_file(cache_dir.join(rel));
            }
        }
        self.recompute_unused_cache_bytes();
        self.persist_catalog()?;
        self.sync_snapshot();
        self.refresh_active_watcher();
        Ok(())
    }

    fn eject_volume(&mut self, mount_path: &Path) -> Result<(), UvError> {
        let mount_str = mount_path.to_string_lossy().replace('\'', "''");
        let drive_letter = mount_str.trim().trim_end_matches(['\\', '/']).to_owned();
        if drive_letter.len() == 2
            && drive_letter.ends_with(':')
            && let Err(err) = uv_platform::eject_drive(&drive_letter)
        {
            return Err(UvError::Platform(format!(
                "Falha ao ejetar volume {drive_letter}: {err}"
            )));
        }
        let mount_canon = mount_path
            .canonicalize()
            .unwrap_or_else(|_| mount_path.to_path_buf());
        if let Some(cat) = self.catalog.as_mut() {
            cat.roots
                .retain(|r| !r.starts_with(mount_path) && !r.starts_with(&mount_canon));
            move_assets_to_detached(&mut cat.assets, &mut cat.detached_assets, |a| {
                a.path.starts_with(mount_path) || a.path.starts_with(&mount_canon)
            });
            cluster_faces_in_catalog(cat);
            find_duplicates_and_best_shots(cat, &self.duplicate_choices);
            for asset in &mut cat.assets {
                rebuild_text_blob(asset, &cat.tags, &cat.people);
            }
        }
        self.last_volumes = self.volumes.enumerate().unwrap_or_default();
        self.recompute_unused_cache_bytes();
        self.persist_catalog()?;
        self.sync_snapshot();
        self.refresh_active_watcher();
        Ok(())
    }

    fn scan_now(&mut self, library: LibraryId) -> Result<(), UvError> {
        self.scan_now_with_mode(library, None, false)
    }

    fn scan_now_with_mode(
        &mut self,
        library: LibraryId,
        root: Option<PathBuf>,
        force_reprocess: bool,
    ) -> Result<(), UvError> {
        if self.move_worker_running() {
            return Err(UvError::InvalidInput(
                "aguarde a organização de arquivos terminar antes de indexar".to_owned(),
            ));
        }
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library catalog loaded".to_owned(),
                ));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
            if cat.paused {
                let _ = self.shell.set_tray(uv_core::TrayState::Paused);
                self.sync_snapshot();
                return Ok(());
            }
        }

        let (scan_roots, did_restore) = {
            let cat = self.catalog.as_mut().unwrap();
            let scan_roots: Vec<PathBuf> = if let Some(target_root) = root {
                let target_canon = target_root
                    .canonicalize()
                    .unwrap_or_else(|_| target_root.clone());
                if !cat
                    .roots
                    .iter()
                    .any(|r| r == &target_root || r == &target_canon)
                {
                    return Err(UvError::InvalidInput(format!(
                        "root '{}' is not registered in this library",
                        target_root.display()
                    )));
                }
                vec![target_root]
            } else {
                cat.roots.clone()
            };

            let mut did_restore = false;
            if !force_reprocess {
                let restored = restore_detached_assets_under_roots(
                    &scan_roots,
                    &mut cat.assets,
                    &mut cat.detached_assets,
                );
                if restored > 0 {
                    cluster_faces_in_catalog(cat);
                    find_duplicates_and_best_shots(cat, &self.duplicate_choices);
                    for asset in &mut cat.assets {
                        rebuild_text_blob(asset, &cat.tags, &cat.people);
                    }
                    did_restore = true;
                }
            }

            (scan_roots, did_restore)
        };

        if did_restore {
            self.persist_catalog()?;
            self.recompute_unused_cache_bytes();
            self.sync_snapshot();
        }

        // F2.8: a DB-backed library ingests through `uv-ingest` (scan -> `jobs` -> leases ->
        // drain), writing straight to `library.db`. The legacy in-memory path below stays for
        // JSON-only libraries (no `library.db`) and for `force_reprocess` until the remaining
        // stages reach parity — TODO(F2.8 follow-up): caption/tags (SigLIP/Florence), the
        // per-stage `enable_*` settings and StrictManifest gating are still owned by the legacy
        // toolbox. User edits (rating/favorite/note) survive a DB re-ingest.
        if self.catalog_db.is_some() && !force_reprocess {
            let db_roots = self.db_scan_roots(&scan_roots);
            return self.start_db_scan(lib_dir, db_roots);
        }

        // Legacy in-memory path: it matches discovered files against the whole catalog, so it
        // needs a snapshot of it.
        self.cancel_watch_worker();
        let (known_active, known_detached) = {
            let cat = self.catalog.as_ref().unwrap();
            (cat.assets.clone(), cat.detached_assets.clone())
        };

        if let Some(prev_cancel) = self.active_scan_cancel.take() {
            prev_cancel.cancel();
        }
        self.scan_generation = self.scan_generation.wrapping_add(1);
        let generation = self.scan_generation;

        let cancel = CancelToken::new();
        self.active_scan_cancel = Some(cancel.clone());
        // F4.6: a new scan restarts the progress clock; the directory walk is the first real phase
        // and the pipeline replaces it as soon as it starts a job.
        self.begin_scan_progress("Varredura");

        let event_tx = self.event_tx.clone();
        let extra_tx = self.extra_tx.clone();
        let library_dir = lib_dir.clone();
        let toolbox = Arc::clone(&self.toolbox);
        let compute_embeddings = self.config.compute_embeddings;
        let settings = self.runtime_settings.clone();
        let cache_dir = lib_dir.join("cache");

        let handle = thread::Builder::new()
            .name("uv-scan-worker".to_owned())
            .spawn(move || {
                let mut all_files = Vec::new();
                for r in &scan_roots {
                    if cancel.is_cancelled() {
                        let _ = extra_tx.send(ServiceExtraCmd::ScanStopped {
                            library_dir: library_dir.clone(),
                            generation,
                        });
                        return;
                    }
                    match scan_directory(r, &cancel) {
                        Ok(mut files) => all_files.append(&mut files),
                        Err(UvError::Cancelled) => {
                            let _ = extra_tx.send(ServiceExtraCmd::ScanStopped {
                                library_dir: library_dir.clone(),
                                generation,
                            });
                            return;
                        }
                        Err(err) => {
                            let _ = event_tx.send(AppEvent::JobFailed {
                                asset: None,
                                kind: "scan".to_owned(),
                                error: err.to_string(),
                            });
                        }
                    }
                }

                let total = all_files.len() as u64;
                if compute_embeddings && toolbox.models_ready && total > 0 {
                    let _ = toolbox.captioner.preload_vocabulary();
                }
                let _ = extra_tx.send(ServiceExtraCmd::ScanProgressTick {
                    library_dir: library_dir.clone(),
                    generation,
                    done: 0,
                    total,
                    rel_path: None,
                });

                let normalize_path =
                    |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
                let mut active_by_path: HashMap<PathBuf, usize> =
                    HashMap::with_capacity(known_active.len());
                let mut active_by_size: HashMap<u64, Vec<usize>> = HashMap::new();
                for (index, asset) in known_active.iter().enumerate() {
                    active_by_path.insert(normalize_path(&asset.path), index);
                    active_by_size
                        .entry(asset.file_size_bytes)
                        .or_default()
                        .push(index);
                }
                let mut detached_by_path: HashMap<PathBuf, usize> =
                    HashMap::with_capacity(known_detached.len());
                let mut detached_by_size: HashMap<u64, Vec<usize>> = HashMap::new();
                for (index, asset) in known_detached.iter().enumerate() {
                    detached_by_path.insert(normalize_path(&asset.path), index);
                    detached_by_size
                        .entry(asset.file_size_bytes)
                        .or_default()
                        .push(index);
                }

                for (idx, file) in all_files.into_iter().enumerate() {
                    if cancel.is_cancelled() {
                        let _ = extra_tx.send(ServiceExtraCmd::ScanStopped {
                            library_dir: library_dir.clone(),
                            generation,
                        });
                        return;
                    }
                    let done = (idx + 1) as u64;

                    let file_canon = normalize_path(&file.abs_path);
                    let active_match = active_by_path
                        .get(&file_canon)
                        .or_else(|| active_by_path.get(&file.abs_path))
                        .map(|&index| &known_active[index]);
                    let detached_match = if active_match.is_none() {
                        detached_by_path
                            .get(&file_canon)
                            .or_else(|| detached_by_path.get(&file.abs_path))
                            .map(|&index| &known_detached[index])
                    } else {
                        None
                    };

                    let fallback_match = if active_match.is_none() && detached_match.is_none() {
                        let file_size = file.size_bytes as u64;
                        let mut candidates: Vec<&CatalogAsset> = Vec::new();
                        if let Some(indices) = active_by_size.get(&file_size) {
                            candidates.extend(indices.iter().map(|&index| &known_active[index]));
                        }
                        if let Some(indices) = detached_by_size.get(&file_size) {
                            candidates.extend(indices.iter().map(|&index| &known_detached[index]));
                        }
                        if candidates.is_empty() {
                            None
                        } else if let Ok(hash) = content_hash(&file.abs_path) {
                            let hash_hex = hex_encode(&hash);
                            candidates
                                .into_iter()
                                .find(|asset| asset.content_hash == hash_hex)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let matched_asset = active_match.or(detached_match).or(fallback_match);

                    if !force_reprocess && let Some(existing) = matched_asset {
                        let is_from_detached = known_detached.iter().any(|d| d.id == existing.id)
                            || existing.path != file.abs_path;

                        let mut check_asset = existing.clone();
                        check_asset.path = file.abs_path.clone();

                        if is_asset_fully_indexed(
                            &check_asset,
                            &settings,
                            compute_embeddings,
                            &cache_dir,
                        ) {
                            if is_from_detached {
                                check_asset.rel_path = file.rel_path.clone();
                                check_asset.file_name = file.file_name.clone();
                                let _ = extra_tx.send(ServiceExtraCmd::ScanAssetIngested {
                                    library_dir: library_dir.clone(),
                                    generation,
                                    asset: Box::new(check_asset),
                                    done,
                                    total,
                                    rel_path: file.rel_path,
                                    replace_existing: true,
                                });
                            } else {
                                let _ = extra_tx.send(ServiceExtraCmd::ScanProgressTick {
                                    library_dir: library_dir.clone(),
                                    generation,
                                    done,
                                    total,
                                    rel_path: Some(file.rel_path),
                                });
                            }
                            continue;
                        }
                    }

                    match ServiceActor::ingest_single_file_with_tools(
                        &toolbox,
                        compute_embeddings,
                        &settings,
                        IngestFileSpec {
                            abs_path: &file.abs_path,
                            rel_path: &file.rel_path,
                            file_name: &file.file_name,
                            kind: file.kind,
                        },
                        &cache_dir,
                    ) {
                        Ok(mut asset) => {
                            if let Some(existing) = matched_asset {
                                asset.rating = existing.rating;
                                asset.favorite = existing.favorite;
                                asset.tags = existing.tags.clone();
                                for locked in existing
                                    .face_entries
                                    .iter()
                                    .filter(|f| f.locked_person && f.person_id.is_some())
                                {
                                    if let Some(matched_face) =
                                        asset.face_entries.iter_mut().find(|f| {
                                            let dx = (f.bbox[0] - locked.bbox[0]).abs();
                                            let dy = (f.bbox[1] - locked.bbox[1]).abs();
                                            dx < 0.15 && dy < 0.15
                                        })
                                    {
                                        matched_face.locked_person = true;
                                        matched_face.person_id = locked.person_id;
                                    } else {
                                        asset.face_entries.push(locked.clone());
                                    }
                                }
                            }
                            let _ = extra_tx.send(ServiceExtraCmd::ScanAssetIngested {
                                library_dir: library_dir.clone(),
                                generation,
                                asset: Box::new(asset),
                                done,
                                total,
                                rel_path: file.rel_path,
                                replace_existing: matched_asset.is_some() || force_reprocess,
                            });
                        }
                        Err(err) => {
                            let _ = event_tx.send(AppEvent::JobFailed {
                                asset: None,
                                kind: "ingest_asset".to_owned(),
                                error: format!("{}: {err}", file.rel_path),
                            });
                            let _ = extra_tx.send(ServiceExtraCmd::ScanProgressTick {
                                library_dir: library_dir.clone(),
                                generation,
                                done,
                                total,
                                rel_path: Some(file.rel_path),
                            });
                        }
                    }
                }

                let _ = extra_tx.send(ServiceExtraCmd::ScanCompleted {
                    library_dir: library_dir.clone(),
                    generation,
                });
            })
            .map_err(|e| UvError::Platform(format!("failed to spawn scan worker: {e}")))?;

        self.scan_worker = Some(handle);
        Ok(())
    }

    /// Resolves the requested scan roots to the exact strings registered in `catalog.roots`.
    ///
    /// F2.8: the DB volume id is `root:<path>` derived from that string, so the orchestrator and
    /// `CatalogDbStore` must agree byte-for-byte. `add_root` stores a canonicalized path while the
    /// command may carry the original one, so match through `canonicalize`.
    fn db_scan_roots(&self, requested: &[PathBuf]) -> Vec<PathBuf> {
        let Some(cat) = self.catalog.as_ref() else {
            return requested.to_vec();
        };
        requested
            .iter()
            .map(|root| {
                let root = normalize_local_path(root);
                let canon = root.canonicalize().ok().map(|p| normalize_local_path(&p));
                cat.roots
                    .iter()
                    .find(|registered| {
                        let registered = normalize_local_path(registered);
                        registered == root
                            || (canon.is_some()
                                && registered
                                    .canonicalize()
                                    .ok()
                                    .map(|p| normalize_local_path(&p))
                                    == canon)
                    })
                    .map(|registered| normalize_local_path(registered))
                    .unwrap_or(root)
            })
            .collect()
    }

    /// Lazily builds the DB ingestion pipeline for the open `library.db` library.
    fn db_ingest_pipeline(&mut self) -> Result<Arc<DbIngestPipeline>, UvError> {
        if let Some(pipeline) = &self.db_ingest {
            return Ok(Arc::clone(pipeline));
        }
        let Some(store) = self.catalog_db.as_ref() else {
            return Err(UvError::InvalidInput(
                "this library has no library.db".to_owned(),
            ));
        };
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        // F2.12: the scan writes through the same actor as the catalog store.
        let db = store.db().clone();
        // `compute_embeddings` mirrors the legacy gate: headless/test runs use the M0 baseline
        // (probe/thumbnail/embedding, photo faces+OCR skipped), production runs the full pipeline.
        // TODO(F2.8 follow-up): map `enable_ocr`/`enable_face_detection`/`enable_speech` per stage
        // once the orchestrator exposes them.
        let profile = if self.config.compute_embeddings {
            IngestProfile::Full
        } else {
            IngestProfile::M0Default
        };
        let pipeline = DbIngestPipeline::open(
            db,
            &lib_dir.join("cache"),
            Arc::clone(&self.toolbox.manager),
            profile,
        )?;
        let pipeline = Arc::new(pipeline);
        self.db_ingest = Some(Arc::clone(&pipeline));
        Ok(pipeline)
    }

    /// Registers the `root:<path>` volume row the orchestrator will write under.
    fn ensure_db_volume(&self, root: &Path) -> Result<String, UvError> {
        let Some(store) = self.catalog_db.as_ref() else {
            return Err(UvError::InvalidInput(
                "this library has no library.db".to_owned(),
            ));
        };
        store.ensure_root_volume(root)?;
        Ok(db_store::volume_id_for_root(root))
    }

    /// Starts the `uv-ingest` scan of `roots` on a worker thread (F2.8).
    ///
    /// Keeps the existing `active_scan_cancel`/`scan_generation` contract: a new scan cancels the
    /// previous one, and every tick/completion is tagged with `generation` so events from a
    /// library that was switched away are rejected by `is_current_scan_event`.
    fn start_db_scan(&mut self, lib_dir: PathBuf, roots: Vec<PathBuf>) -> Result<(), UvError> {
        if let Some(prev_cancel) = self.active_scan_cancel.take() {
            prev_cancel.cancel();
        }
        // F4.5: a full scan supersedes any incremental batch in flight; its buffered events stay in
        // `watch_buffer` and are applied after the scan completes.
        self.cancel_watch_worker();
        self.scan_generation = self.scan_generation.wrapping_add(1);
        let generation = self.scan_generation;

        let pipeline = self.db_ingest_pipeline()?;
        let db_handle = self.catalog_db.as_ref().map(|store| store.db().clone());
        let cache_dir = lib_dir.join("cache");
        let mut volumes = Vec::with_capacity(roots.len());
        for root in &roots {
            volumes.push((root.clone(), self.ensure_db_volume(root)?));
        }

        let cancel = CancelToken::new();
        self.active_scan_cancel = Some(cancel.clone());
        // F4.6: a new scan restarts the progress clock and clears the previous rate/ETA.
        self.begin_scan_progress("Varredura");

        let extra_tx = self.extra_tx.clone();
        let event_tx = self.event_tx.clone();
        let library_dir = lib_dir.clone();
        let handle = thread::Builder::new()
            .name("uv-scan-worker-db".to_owned())
            .spawn(move || {
                for (root, volume_id) in volumes {
                    if cancel.is_cancelled() {
                        let _ = extra_tx.send(ServiceExtraCmd::ScanStopped {
                            library_dir: library_dir.clone(),
                            generation,
                        });
                        return;
                    }
                    let progress = ScanProgressBridge {
                        extra_tx: extra_tx.clone(),
                        library_dir: library_dir.clone(),
                        generation,
                    };
                    match pipeline.orchestrator.ingest_root_on_volume(
                        &root,
                        &volume_id,
                        &cancel,
                        Some(&progress),
                    ) {
                        Ok(stats) => {
                            // A failing asset never aborts the scan: report each failure and
                            // keep going (F2.8).
                            for failure in &stats.failed_jobs {
                                let _ = event_tx.send(AppEvent::JobFailed {
                                    asset: None,
                                    kind: "ingest_job".to_owned(),
                                    error: failure.clone(),
                                });
                            }
                        }
                        Err(UvError::Cancelled) => {
                            let _ = extra_tx.send(ServiceExtraCmd::ScanStopped {
                                library_dir: library_dir.clone(),
                                generation,
                            });
                            return;
                        }
                        Err(err) => {
                            let _ = event_tx.send(AppEvent::JobFailed {
                                asset: None,
                                kind: "scan".to_owned(),
                                error: format!("{}: {err}", root.display()),
                            });
                        }
                    }
                }
                // F3.8: the ingest pipeline writes calibrated AI tags but not the adult score;
                // rebuild it from the persisted tag evidence without re-running any model.
                if !cancel.is_cancelled()
                    && let Some(db) = db_handle.as_ref()
                {
                    match db_store::backfill_adult_scores(db, &cache_dir, &cancel) {
                        Ok(0) => {}
                        Ok(count) => {
                            tracing::debug!(count, "backfilled local adult scores");
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "adult score backfill failed");
                        }
                    }
                }
                let _ = extra_tx.send(ServiceExtraCmd::ScanCompleted {
                    library_dir: library_dir.clone(),
                    generation,
                });
            })
            .map_err(|e| UvError::Platform(format!("failed to spawn db scan worker: {e}")))?;

        self.scan_worker = Some(handle);
        Ok(())
    }

    /// Starts a batch quality reindex of the open DB library (F3.10).
    ///
    /// Only `library.db` libraries can be reindexed this way: the JSON path has no per-stage
    /// provenance, so there is nothing to invalidate selectively and the command returns a clear
    /// error pointing at the legacy full reprocess (`AppCommand::ReindexLibrary`).
    ///
    /// Cancellation: the batch shares `active_scan_cancel`, so `PauseIndexing { paused: true }`,
    /// a new scan/reindex, a library switch or shutdown cancels it; the partial report is still
    /// written with `cancelled: true`.
    fn reindex_library_quality(
        &mut self,
        library: LibraryId,
        only_legacy: bool,
        limit: Option<usize>,
    ) -> Result<(), UvError> {
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library catalog loaded".to_owned(),
                ));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }
        if self.catalog_db.is_none() {
            return Err(UvError::InvalidInput(
                "Reindexação de qualidade exige library.db: no modo JSON puro use 'Reindexar' (reprocessamento completo)."
                    .to_owned(),
            ));
        }

        if let Some(previous) = self.active_scan_cancel.take() {
            previous.cancel();
        }
        if let Some(handle) = self.scan_worker.take() {
            let _ = handle.join();
        }
        let pipeline = self.db_ingest_pipeline()?;
        self.scan_generation = self.scan_generation.wrapping_add(1);
        let generation = self.scan_generation;
        let cancel = CancelToken::new();
        self.active_scan_cancel = Some(cancel.clone());
        // F4.6: the reindex is a maintenance run; its jobs report their own stage.
        self.begin_scan_progress("Manutenção");

        let extra_tx = self.extra_tx.clone();
        let event_tx = self.event_tx.clone();
        let library_dir = lib_dir.clone();
        let started_at_ms = now_ms();
        let handle = thread::Builder::new()
            .name("uv-reindex-worker".to_owned())
            .spawn(move || {
                let selected = match pipeline
                    .orchestrator
                    .select_reindex_candidates(only_legacy, limit)
                {
                    Ok(selected) => selected,
                    Err(err) => {
                        let _ = event_tx.send(AppEvent::JobFailed {
                            asset: None,
                            kind: "reindex".to_owned(),
                            error: err.to_string(),
                        });
                        let _ = extra_tx.send(ServiceExtraCmd::ScanIdle {
                            library_dir,
                            generation,
                        });
                        return;
                    }
                };
                let total_assets = pipeline
                    .orchestrator
                    .count_reindex_candidates()
                    .unwrap_or(selected.len());
                let progress = ReindexProgressBridge {
                    extra_tx: extra_tx.clone(),
                    library_dir: library_dir.clone(),
                    generation,
                };
                let mut report = ReindexReport {
                    library_id: library.to_string(),
                    started_at_ms,
                    only_legacy,
                    limit,
                    assets_total: total_assets,
                    assets_selected: selected.len(),
                    ..ReindexReport::default()
                };
                match pipeline.orchestrator.reindex_assets(
                    &selected,
                    total_assets,
                    &cancel,
                    Some(&progress),
                ) {
                    Ok(stats) => {
                        report.assets_reprocessed = stats.assets_reprocessed;
                        report.assets_skipped = stats.assets_skipped;
                        report.assets_failed = stats.assets_failed;
                        report.cancelled = stats.cancelled;
                        report.stages = stats.stages;
                        report.model_ids = stats.model_ids;
                        report.failures = stats.failures;
                    }
                    Err(err) => {
                        report.failures.push(format!("reindex: {err}"));
                        report.cancelled = matches!(&err, UvError::Cancelled);
                        let _ = event_tx.send(AppEvent::JobFailed {
                            asset: None,
                            kind: "reindex".to_owned(),
                            error: err.to_string(),
                        });
                    }
                }
                report.finished_at_ms = now_ms();
                if let Err(err) =
                    write_json_atomic(&library_dir.join("reindex-report.json"), &report)
                {
                    tracing::warn!(error = %err, "failed to write reindex-report.json");
                }
                let _ = extra_tx.send(ServiceExtraCmd::ReindexFinished {
                    library_dir,
                    generation,
                    report: Box::new(report),
                });
            })
            .map_err(|e| UvError::Platform(format!("failed to spawn reindex worker: {e}")))?;

        self.scan_worker = Some(handle);
        Ok(())
    }

    /// Requeues `running` jobs whose worker lease expired (F2.8 open-time recovery).
    fn recover_db_leases(&mut self) -> Result<usize, UvError> {
        let pipeline = self.db_ingest_pipeline()?;
        // First count the retry for leases that really expired, then requeue any remaining
        // `running` row: with the single-instance guard it has no live worker even if its
        // lease_until is still in the future (app closed/crashed moments ago).
        let expired = pipeline.orchestrator.recover_expired_leases()?;
        let orphaned = pipeline.orchestrator.recover_orphaned_leases()?;
        Ok(expired + orphaned)
    }

    /// Counts `queued`/`running` jobs for every root of the open DB library.
    fn pending_db_jobs(&mut self) -> usize {
        let roots = self
            .catalog
            .as_ref()
            .map(|cat| cat.roots.clone())
            .unwrap_or_default();
        let pipeline = match self.db_ingest_pipeline() {
            Ok(pipeline) => pipeline,
            Err(err) => {
                tracing::warn!(error = %err, "cannot inspect the ingest queue");
                return 0;
            }
        };
        let mut total = 0;
        for root in roots {
            let volume_id = db_store::volume_id_for_root(&root);
            match pipeline.orchestrator.pending_jobs_for_volume(&volume_id) {
                Ok(count) => total += count,
                Err(err) => tracing::warn!(error = %err, "failed to count pending ingest jobs"),
            }
        }
        total
    }

    /// F2.8 resume: recovers expired leases and drains pending jobs once per library open.
    ///
    /// Never blocks the open: recovery, drain and the completion reload all run on the worker
    /// thread. `db_resume_started` (reset per open) plus `active_scan_cancel` keep a second worker
    /// from being spawned for the same open.
    fn resume_db_ingest(&mut self, library: LibraryId) {
        if self.db_resume_started || self.active_scan_cancel.is_some() {
            return;
        }
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return;
        };
        let Some(cat) = self.catalog.as_ref() else {
            return;
        };
        if cat.paused || cat.library_id != library || cat.roots.is_empty() {
            return;
        }
        let roots = cat.roots.clone();

        let pipeline = match self.db_ingest_pipeline() {
            Ok(pipeline) => pipeline,
            Err(err) => {
                self.emit(AppEvent::Error {
                    message: format!("Falha ao retomar a indexação: {err}"),
                });
                return;
            }
        };
        let mut volumes = Vec::with_capacity(roots.len());
        for root in roots {
            match self.ensure_db_volume(&root) {
                Ok(volume_id) => volumes.push((root, volume_id)),
                Err(err) => {
                    self.emit(AppEvent::Error {
                        message: format!("Falha ao preparar a retomada: {err}"),
                    });
                    return;
                }
            }
        }

        self.db_resume_started = true;
        self.scan_generation = self.scan_generation.wrapping_add(1);
        let generation = self.scan_generation;
        let cancel = CancelToken::new();
        self.active_scan_cancel = Some(cancel.clone());
        // F4.6: resuming pending jobs is its own run; rate/ETA start from scratch.
        self.begin_scan_progress("Retomada");

        let extra_tx = self.extra_tx.clone();
        let event_tx = self.event_tx.clone();
        let library_dir = lib_dir.clone();
        let handle = thread::Builder::new()
            .name("uv-ingest-resume".to_owned())
            .spawn(move || {
                let mut resumed = false;
                for (root, volume_id) in volumes {
                    if cancel.is_cancelled() {
                        let _ = extra_tx.send(ServiceExtraCmd::ScanStopped {
                            library_dir: library_dir.clone(),
                            generation,
                        });
                        return;
                    }
                    let progress = ScanProgressBridge {
                        extra_tx: extra_tx.clone(),
                        library_dir: library_dir.clone(),
                        generation,
                    };
                    match pipeline.orchestrator.resume_pending_jobs(
                        &root,
                        &volume_id,
                        &cancel,
                        Some(&progress),
                    ) {
                        Ok(stats) => {
                            resumed |= stats.jobs_executed > 0
                                || stats.jobs_failed > 0
                                || stats.jobs_skipped > 0
                                || stats.leases_recovered > 0;
                            for failure in &stats.failed_jobs {
                                let _ = event_tx.send(AppEvent::JobFailed {
                                    asset: None,
                                    kind: "ingest_job".to_owned(),
                                    error: failure.clone(),
                                });
                            }
                        }
                        Err(UvError::Cancelled) => {
                            let _ = extra_tx.send(ServiceExtraCmd::ScanStopped {
                                library_dir: library_dir.clone(),
                                generation,
                            });
                            return;
                        }
                        Err(err) => {
                            let _ = event_tx.send(AppEvent::JobFailed {
                                asset: None,
                                kind: "resume".to_owned(),
                                error: format!("{}: {err}", root.display()),
                            });
                        }
                    }
                }
                if resumed {
                    let _ = extra_tx.send(ServiceExtraCmd::ScanCompleted {
                        library_dir,
                        generation,
                    });
                } else {
                    let _ = extra_tx.send(ServiceExtraCmd::ScanIdle {
                        library_dir,
                        generation,
                    });
                }
            })
            .map_err(|e| UvError::Platform(format!("failed to spawn resume worker: {e}")));

        match handle {
            Ok(handle) => self.scan_worker = Some(handle),
            Err(err) => {
                self.active_scan_cancel = None;
                self.emit(AppEvent::Error {
                    message: err.to_string(),
                });
            }
        }
    }

    /// Refreshes the snapshot's aggregate counts from `library.db` without reloading the catalog.
    ///
    /// Used by the early grid-ready signal (F4.2): the in-memory catalog is only rebuilt when the
    /// scan finishes, but the header counts must already reflect the rows the fast pass wrote.
    fn refresh_counts_from_db(&self) {
        let Some(store) = self.catalog_db.as_ref() else {
            return;
        };
        let Ok(conn) = store.db().read_conn() else {
            return;
        };
        let Ok(counts) = AssetRepo::counts(&conn) else {
            return;
        };
        self.snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .counts = counts;
    }

    /// F5.19: recomputes how many assets still have heavy jobs and publishes the view to the UI.
    ///
    /// The scan's own progress bar stops when the fast pass is done; without this the app looks
    /// idle while caption/tag/OCR/faces/ASR keep running for hours.
    fn refresh_heavy_progress(&self) {
        let Some(store) = self.catalog_db.as_ref() else {
            return;
        };
        let Ok(conn) = store.db().read_conn() else {
            return;
        };
        let total_assets = AssetRepo::counts(&conn).map_or(0, |counts| counts.total_assets);
        let count = |state: &str| -> u64 {
            conn.query_row(
                "SELECT COUNT(*) FROM jobs
                 WHERE kind IN ('caption','tag','ocr','faces','asr','embed_audio','embed_text')
                   AND state = ?1",
                [state],
                |row| row.get(0),
            )
            .unwrap_or(0)
        };
        let queued_jobs = count("queued");
        let running_jobs = count("running");
        let failed_jobs = count("failed");
        let blocked_assets: u64 = conn
            .query_row(
                "SELECT COUNT(DISTINCT asset_id) FROM jobs
                 WHERE asset_id IS NOT NULL
                   AND kind IN ('caption','tag','ocr','faces','asr','embed_audio','embed_text')
                   AND state IN ('queued','running')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let view = HeavyProgressView {
            total_assets,
            done_assets: total_assets.saturating_sub(blocked_assets),
            queued_jobs,
            running_jobs,
            failed_jobs,
            active: queued_jobs + running_jobs > 0,
        };
        self.snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .heavy_progress = view.clone();
        let _ = self.event_tx.send(AppEvent::HeavyProgress {
            total_assets: view.total_assets,
            done_assets: view.done_assets,
            queued_jobs: view.queued_jobs,
            running_jobs: view.running_jobs,
            failed_jobs: view.failed_jobs,
            active: view.active,
        });
    }

    /// F5.20: once every `faces` job is done, cluster the detected faces into `people`.
    ///
    /// Face detection and clustering are separate stages; without this the library shows thousands
    /// of `faces` rows and an empty "Pessoas" panel forever. Clustering runs in its own thread so a
    /// large library never blocks the service actor.
    fn maybe_start_face_clustering(&mut self) {
        if self.face_cluster_started {
            return;
        }
        let Some(store) = self.catalog_db.as_ref() else {
            return;
        };
        let Ok(conn) = store.db().read_conn() else {
            return;
        };
        let pending_faces: u64 = conn
            .query_row(
                "SELECT COUNT(*) FROM jobs WHERE kind = 'faces' AND state IN ('queued','running')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        if pending_faces > 0 {
            return;
        }
        let faces: u64 = conn
            .query_row("SELECT COUNT(*) FROM faces", [], |row| row.get(0))
            .unwrap_or(0);
        let unassigned: u64 = conn
            .query_row(
                "SELECT COUNT(*) FROM faces WHERE person_id IS NULL",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        if faces == 0 || unassigned == 0 {
            return;
        }
        let Some(library_dir) = self.active_library_dir.clone() else {
            return;
        };
        let db = store.db().clone();
        let extra_tx = self.extra_tx.clone();
        let generation = self.scan_generation;
        self.face_cluster_started = true;
        std::thread::spawn(move || {
            let result = uv_ingest::cluster_faces(&db, &FaceClusterOptions::default());
            let (people, faces, error) = match result {
                Ok(report) => (report.people_created, report.faces_assigned, None),
                Err(err) => (0, 0, Some(err.to_string())),
            };
            let _ = extra_tx.send(ServiceExtraCmd::FaceClusterFinished {
                library_dir,
                generation,
                people,
                faces,
                error,
            });
        });
    }

    /// Rebuilds the in-memory catalog and the first grid page from `library.db` (F2.8).
    fn reload_catalog_from_db(&mut self) {
        let Some(store) = self.catalog_db.as_ref() else {
            return;
        };
        match store.load() {
            Ok(catalog) => {
                self.catalog = Some(catalog);
                self.refresh_duplicate_map();
            }
            Err(err) => {
                tracing::error!(error = %err, "failed to reload the catalog from library.db");
                self.emit(AppEvent::Error {
                    message: format!("Falha ao recarregar o catálogo do banco: {err}"),
                });
                return;
            }
        }
        let Some(library) = self.catalog.as_ref().map(|cat| cat.library_id.clone()) else {
            return;
        };
        if let Err(err) =
            self.load_asset_page(library, AssetFilter::default(), None, ASSET_PAGE_SIZE)
        {
            tracing::warn!(error = %err, "failed to reload the first asset page");
        }
    }

    /// Best-effort `library.json` export in DB mode (the DB stays the source of truth).
    fn export_json_backup(&self) {
        let (Some(dir), Some(cat)) = (&self.active_library_dir, &self.catalog) else {
            return;
        };
        if let Err(err) = write_catalog_atomic(dir, cat) {
            tracing::warn!(
                error = %err,
                path = %dir.display(),
                "failed to export the library.json backup after a database scan"
            );
        }
    }

    /// Returns the real caption text produced by the VLM (F3.5).
    ///
    /// `caption_pt` is only filled by a real PT translator, which the manifest does not ship;
    /// the Florence-2 decoder produces EN text. Never synthesizes a caption from tags.
    fn real_caption_text(out: &VisualCaptionOutput) -> Option<String> {
        if out.caption_source == CaptionSource::None {
            return None;
        }
        let pt = out.caption_pt.trim();
        if !pt.is_empty() {
            return Some(pt.to_owned());
        }
        let en = out.caption_en.trim();
        if !en.is_empty() {
            return Some(en.to_owned());
        }
        None
    }

    fn ingest_single_file_with_tools(
        toolbox: &IngestToolbox,
        compute_embeddings: bool,
        settings: &RuntimeSettings,
        file: IngestFileSpec<'_>,
        cache_dir: &Path,
    ) -> Result<CatalogAsset, UvError> {
        let IngestFileSpec {
            abs_path,
            rel_path,
            file_name,
            kind,
        } = file;
        let (file_size_bytes, modified_at_ms) = if let Ok(meta) = fs::metadata(abs_path) {
            let sz = meta.len();
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            (sz, mtime)
        } else {
            (0, 0)
        };

        let info = toolbox.probe.probe(abs_path)?;
        let chash = content_hash(abs_path)?;
        let chash_hex = hex_encode(&chash);

        let mut phash = None;
        let mut thumb_256_path = None;
        let mut thumb_1024_path = None;
        let mut dominant_color = None;
        let mut aspect_ratio = None;
        let mut visual_vec_f32 = None;
        let mut ai_caption = None;
        let mut ai_tags = Vec::new();
        let mut adult_score = None;
        let mut adult_score_model = None;
        let mut transcript_segments = Vec::new();
        let mut ocr_blocks = Vec::new();
        let mut scenes = Vec::new();
        let mut face_entries = Vec::new();
        let mut ocr_done = false;
        let mut faces_done = false;
        let mut asr_done = false;
        let mut scenes_done = false;
        let mut preview_unavailable = false;
        let mut visual_done = false;
        let mut caption_done = false;

        match kind {
            AssetKind::Photo => {
                phash = phash_file(abs_path).ok().map(|v| v as i64);
                let rel_256 =
                    content_addressed_rel_path(&chash, ThumbVariant::Thumb256, None, "webp");
                let out_256 = cache_dir.join(&rel_256);
                if let Ok(details) = toolbox.thumb.generate_with_details(
                    abs_path,
                    ThumbRequest {
                        variant: ThumbVariant::Thumb256,
                        max_edge_px: 256,
                        ts_ms: None,
                        out_path: out_256,
                    },
                ) {
                    dominant_color = details.result.dominant_color;
                    aspect_ratio = Some(details.aspect_ratio);
                    thumb_256_path = Some(rel_256.to_string_lossy().replace('\\', "/"));
                }

                let rel_1024 =
                    content_addressed_rel_path(&chash, ThumbVariant::Thumb1024, None, "webp");
                let out_1024 = cache_dir.join(&rel_1024);
                let hires_ok = toolbox
                    .thumb
                    .generate_with_details(
                        abs_path,
                        ThumbRequest {
                            variant: ThumbVariant::Thumb1024,
                            max_edge_px: 1024,
                            ts_ms: None,
                            out_path: out_1024.clone(),
                        },
                    )
                    .is_ok();
                if hires_ok {
                    thumb_1024_path = Some(rel_1024.to_string_lossy().replace('\\', "/"));
                }
                preview_unavailable = thumb_256_path.is_none() && thumb_1024_path.is_none();

                if compute_embeddings && toolbox.models_ready {
                    let analysis_path = if hires_ok && out_1024.is_file() {
                        &out_1024
                    } else {
                        abs_path
                    };
                    if let Ok(img) = image::open(analysis_path) {
                        let rgba = img.to_rgba8();
                        let rgba_input = uv_core::RgbaImage {
                            width: rgba.width(),
                            height: rgba.height(),
                            data: rgba.into_raw(),
                        };

                        if settings.enable_visual_embeddings
                            && let Ok(mats) =
                                toolbox
                                    .embedder
                                    .embed_images_matryoshka(&[uv_core::ImageInput {
                                        pixels: rgba_input.clone(),
                                    }])
                            && let Some(first) = mats.first()
                            && let Ok(vec_f32) = first.full_f32.to_f32_vec()
                        {
                            visual_vec_f32 = Some(vec_f32);
                            visual_done = true;
                        }

                        let (ocr_ok, faces_ok) = extract_ocr_and_faces(
                            toolbox,
                            settings,
                            &rgba_input,
                            0,
                            &mut ocr_blocks,
                            &mut face_entries,
                        );
                        ocr_done = ocr_ok;
                        faces_done = faces_ok;

                        if let Ok(cap_out) = toolbox.captioner.caption_image(&rgba_input) {
                            // F3.8: persist the local adult score whenever the tagger ran (photo
                            // or the primary video keyframe). A scoring failure never blocks
                            // indexing; the columns stay NULL.
                            adult_score =
                                Some(adult_score_for_image(&rgba_input, &cap_out.tag_scores));
                            adult_score_model = Some(adult_score_model_id(&cap_out.model_id));
                            ai_caption = Self::real_caption_text(&cap_out);
                            ai_tags = cap_out.tags_pt;
                            caption_done = ai_caption.is_some();
                        }
                    }
                }
            }
            AssetKind::Video => {
                if let (Some(w), Some(h)) = (info.width, info.height)
                    && h > 0
                {
                    aspect_ratio = Some(w as f32 / h as f32);
                }
                let duration = info.duration_ms.unwrap_or(5_000).max(500);
                if settings.enable_scene_detection {
                    let cancel = CancelToken::new();
                    if let Ok(det) =
                        toolbox
                            .scene_detector
                            .detect(abs_path, &SceneOptions::default(), &cancel)
                    {
                        for s in det {
                            let rep = s.start_ms + (s.end_ms - s.start_ms) / 2;
                            scenes.push(SceneSnippet {
                                start_ms: s.start_ms,
                                end_ms: s.end_ms,
                                rep_ts_ms: Some(rep),
                                visual_vec_f32: Vec::new(),
                                caption: None,
                            });
                        }
                        scenes_done = true;
                    }
                }
                if scenes.is_empty() {
                    let rep = if duration > 1_000 {
                        (duration / 4).clamp(500, 3_000)
                    } else {
                        0
                    };
                    scenes.push(SceneSnippet {
                        start_ms: 0,
                        end_ms: duration,
                        rep_ts_ms: Some(rep),
                        visual_vec_f32: Vec::new(),
                        caption: None,
                    });
                }

                // Sample up to 8 representative scenes
                if scenes.len() > 8 {
                    let step = scenes.len() as f64 / 8.0;
                    let mut sampled = Vec::with_capacity(8);
                    for i in 0..8 {
                        let idx = ((i as f64 * step) as usize).min(scenes.len() - 1);
                        sampled.push(scenes[idx].clone());
                    }
                    scenes = sampled;
                }

                let primary_rep_ts = scenes.first().and_then(|s| s.rep_ts_ms).unwrap_or(0);
                let rel_256 = content_addressed_rel_path(
                    &chash,
                    ThumbVariant::Thumb256,
                    Some(primary_rep_ts),
                    "webp",
                );
                let out_256 = cache_dir.join(&rel_256);
                let thumb_res = toolbox
                    .thumb
                    .generate_with_details(
                        abs_path,
                        ThumbRequest {
                            variant: ThumbVariant::Thumb256,
                            max_edge_px: 256,
                            ts_ms: Some(primary_rep_ts),
                            out_path: out_256.clone(),
                        },
                    )
                    .or_else(|_| {
                        toolbox.thumb.generate_with_details(
                            abs_path,
                            ThumbRequest {
                                variant: ThumbVariant::Thumb256,
                                max_edge_px: 256,
                                ts_ms: Some(0),
                                out_path: out_256.clone(),
                            },
                        )
                    });

                let rel_1024 = content_addressed_rel_path(
                    &chash,
                    ThumbVariant::Thumb1024,
                    Some(primary_rep_ts),
                    "webp",
                );
                let out_1024 = cache_dir.join(&rel_1024);
                let hires_ok = toolbox
                    .thumb
                    .generate_with_details(
                        abs_path,
                        ThumbRequest {
                            variant: ThumbVariant::Thumb1024,
                            max_edge_px: 1024,
                            ts_ms: Some(primary_rep_ts),
                            out_path: out_1024.clone(),
                        },
                    )
                    .or_else(|_| {
                        toolbox.thumb.generate_with_details(
                            abs_path,
                            ThumbRequest {
                                variant: ThumbVariant::Thumb1024,
                                max_edge_px: 1024,
                                ts_ms: Some(0),
                                out_path: out_1024.clone(),
                            },
                        )
                    })
                    .is_ok();
                if hires_ok {
                    thumb_1024_path = Some(rel_1024.to_string_lossy().replace('\\', "/"));
                }
                preview_unavailable = thumb_res.is_err() && !hires_ok;

                if let Ok(details) = thumb_res {
                    dominant_color = details.result.dominant_color;
                    aspect_ratio = Some(details.aspect_ratio);
                    thumb_256_path = Some(rel_256.to_string_lossy().replace('\\', "/"));

                    let analysis_path = if hires_ok && out_1024.is_file() {
                        &out_1024
                    } else {
                        &out_256
                    };
                    if compute_embeddings
                        && toolbox.models_ready
                        && let Ok(img) = image::open(analysis_path)
                    {
                        let rgba = img.to_rgba8();
                        let rgba_input = uv_core::RgbaImage {
                            width: rgba.width(),
                            height: rgba.height(),
                            data: rgba.into_raw(),
                        };
                        if settings.enable_visual_embeddings
                            && let Ok(mats) =
                                toolbox
                                    .embedder
                                    .embed_images_matryoshka(&[uv_core::ImageInput {
                                        pixels: rgba_input.clone(),
                                    }])
                            && let Some(first) = mats.first()
                            && let Ok(vec_f32) = first.full_f32.to_f32_vec()
                        {
                            visual_vec_f32 = Some(vec_f32);
                            visual_done = true;
                        }
                        let (ocr_ok, faces_ok) = extract_ocr_and_faces(
                            toolbox,
                            settings,
                            &rgba_input,
                            primary_rep_ts,
                            &mut ocr_blocks,
                            &mut face_entries,
                        );
                        ocr_done = ocr_ok;
                        faces_done = faces_ok;
                        if let Ok(cap_out) = toolbox.captioner.caption_image(&rgba_input) {
                            // F3.8: persist the local adult score whenever the tagger ran (photo
                            // or the primary video keyframe). A scoring failure never blocks
                            // indexing; the columns stay NULL.
                            adult_score =
                                Some(adult_score_for_image(&rgba_input, &cap_out.tag_scores));
                            adult_score_model = Some(adult_score_model_id(&cap_out.model_id));
                            ai_caption = Self::real_caption_text(&cap_out);
                            ai_tags = cap_out.tags_pt;
                            caption_done = ai_caption.is_some();
                        }
                    }

                    // Multi-scene keyframe extraction & visual vectors
                    if compute_embeddings
                        && toolbox.models_ready
                        && settings.enable_visual_embeddings
                    {
                        for (sc_idx, sc) in scenes.iter_mut().enumerate() {
                            let sc_ts = sc.rep_ts_ms.unwrap_or(sc.start_ms);
                            if sc_idx == 0 && visual_vec_f32.is_some() {
                                sc.visual_vec_f32 = visual_vec_f32.clone().unwrap();
                                continue;
                            }
                            let sc_rel = content_addressed_rel_path(
                                &chash,
                                ThumbVariant::Thumb1024,
                                Some(sc_ts),
                                "webp",
                            );
                            let sc_out = cache_dir.join(&sc_rel);
                            if toolbox
                                .thumb
                                .generate_with_details(
                                    abs_path,
                                    ThumbRequest {
                                        variant: ThumbVariant::Thumb1024,
                                        max_edge_px: 1024,
                                        ts_ms: Some(sc_ts),
                                        out_path: sc_out.clone(),
                                    },
                                )
                                .is_ok()
                                && let Ok(sc_img) = image::open(&sc_out)
                            {
                                let sc_rgba = sc_img.to_rgba8();
                                let sc_rgba_in = uv_core::RgbaImage {
                                    width: sc_rgba.width(),
                                    height: sc_rgba.height(),
                                    data: sc_rgba.into_raw(),
                                };
                                if let Ok(sc_mats) = toolbox.embedder.embed_images_matryoshka(&[
                                    uv_core::ImageInput {
                                        pixels: sc_rgba_in.clone(),
                                    },
                                ]) && let Some(sc_first) = sc_mats.first()
                                    && let Ok(sc_vec) = sc_first.full_f32.to_f32_vec()
                                {
                                    sc.visual_vec_f32 = sc_vec;
                                }
                                if sc_idx <= 3
                                    && let Ok(cap) = toolbox.captioner.caption_image(&sc_rgba_in)
                                {
                                    sc.caption = Self::real_caption_text(&cap);
                                }
                            }
                        }
                    }

                    // Secondary high-res OCR check near 70% duration for videos whose text appears later.
                    if compute_embeddings
                        && toolbox.models_ready
                        && settings.enable_ocr
                        && ocr_blocks.is_empty()
                        && duration >= 4_000
                    {
                        let late_ts = (duration * 7) / 10;
                        let late_path = cache_dir.join(format!("_ocr_probe_{chash_hex}.webp"));
                        if toolbox
                            .thumb
                            .generate_with_details(
                                abs_path,
                                ThumbRequest {
                                    variant: ThumbVariant::Thumb1024,
                                    max_edge_px: 1024,
                                    ts_ms: Some(late_ts),
                                    out_path: late_path.clone(),
                                },
                            )
                            .is_ok()
                            && let Ok(img) = image::open(&late_path)
                        {
                            let rgba = img.to_rgba8();
                            let rgba_input = uv_core::RgbaImage {
                                width: rgba.width(),
                                height: rgba.height(),
                                data: rgba.into_raw(),
                            };
                            if let Ok(lines) = toolbox.ocr.recognize(&rgba_input) {
                                for line in lines {
                                    let trimmed = line.text.trim();
                                    if !trimmed.is_empty() {
                                        let next_id = (ocr_blocks.len() + 1) as i64;
                                        ocr_blocks.push(OcrSnippet {
                                            block_id: next_id,
                                            ts_ms: late_ts,
                                            text: trimmed.to_owned(),
                                            bbox: [
                                                line.bbox.x1,
                                                line.bbox.y1,
                                                line.bbox.x2,
                                                line.bbox.y2,
                                            ],
                                            confidence: Some(line.confidence),
                                            lang: line.lang.clone(),
                                        });
                                    }
                                }
                            }
                        }
                        let _ = fs::remove_file(&late_path);
                    }
                }

                if compute_embeddings && toolbox.models_ready && settings.enable_asr {
                    let audio_range = if settings.max_audio_transcribe_secs == 0 {
                        0..duration
                    } else {
                        0..duration.min((settings.max_audio_transcribe_secs as i64) * 1000)
                    };
                    let audio_samples = uv_media::FfmpegVideoDecoder::new()
                        .open(abs_path)
                        .and_then(|mut s| s.audio_samples(audio_range));
                    asr_done = match audio_samples {
                        Ok(audio) if !audio.samples.is_empty() => extract_speech_snippets(
                            &toolbox.vad,
                            &toolbox.asr,
                            &audio,
                            &mut transcript_segments,
                        ),
                        Ok(_) => true,
                        Err(_) => false,
                    };
                }
            }
            AssetKind::Audio => {
                let duration = info.duration_ms.unwrap_or(5_000).max(500);
                if compute_embeddings && toolbox.models_ready && settings.enable_asr {
                    let audio_range = if settings.max_audio_transcribe_secs == 0 {
                        0..duration
                    } else {
                        0..duration.min((settings.max_audio_transcribe_secs as i64) * 1000)
                    };
                    let audio_samples =
                        uv_core::VideoDecoder::open(&uv_media::FfmpegVideoDecoder::new(), abs_path)
                            .and_then(|mut session| session.audio_samples(audio_range));
                    asr_done = match audio_samples {
                        Ok(audio) if !audio.samples.is_empty() => extract_speech_snippets(
                            &toolbox.vad,
                            &toolbox.asr,
                            &audio,
                            &mut transcript_segments,
                        ),
                        Ok(_) => true,
                        Err(_) => false,
                    };
                }
            }
            AssetKind::Other => {}
        }

        let ai_ready = compute_embeddings && toolbox.models_ready;
        let visual_enabled = (kind == AssetKind::Photo || kind == AssetKind::Video)
            && ai_ready
            && settings.enable_visual_embeddings;
        let ocr_enabled = (kind == AssetKind::Photo || kind == AssetKind::Video)
            && ai_ready
            && settings.enable_ocr;
        let faces_enabled = (kind == AssetKind::Photo || kind == AssetKind::Video)
            && ai_ready
            && settings.enable_face_detection;
        let asr_enabled = (kind == AssetKind::Video || kind == AssetKind::Audio)
            && ai_ready
            && settings.enable_asr;
        let scenes_enabled = kind == AssetKind::Video && settings.enable_scene_detection;

        let mut stages = AssetStages {
            visual_embedding: stage_for(visual_enabled, visual_done, "embedding visual"),
            caption: stage_for(visual_enabled, caption_done, "legenda"),
            tags: stage_for(visual_enabled, caption_done, "tags"),
            ocr: stage_for(ocr_enabled, ocr_done, "OCR"),
            faces: stage_for(faces_enabled, faces_done, "rostos"),
            asr: stage_for(asr_enabled, asr_done, "fala"),
            scenes: stage_for(scenes_enabled, scenes_done, "cenas"),
        };
        if preview_unavailable {
            stages.downgrade_failures_to_skipped("sem preview decodificável");
        }
        if !toolbox.models_ready {
            stages.mark_ai_skipped("modelos de IA ausentes ou política estrita");
        }

        let ort_provider = loaded_ort_flavor().map(|flavor| format!("{flavor:?}"));
        let mode = if toolbox.models_ready {
            "real"
        } else {
            "deterministic"
        };
        stamp_stage(
            &mut stages.visual_embedding,
            &model_ids::EMBED_GEMMA2_VISION.to_string(),
            ort_provider.as_deref(),
            mode,
        );
        stamp_stage(
            &mut stages.caption,
            &model_ids::VLM_FLORENCE2_BASE.to_string(),
            ort_provider.as_deref(),
            mode,
        );
        stamp_stage(
            &mut stages.tags,
            &model_ids::VLM_FLORENCE2_BASE.to_string(),
            ort_provider.as_deref(),
            mode,
        );
        stamp_stage(
            &mut stages.ocr,
            &model_ids::OCR_PPOCRV6_SMALL.to_string(),
            ort_provider.as_deref(),
            mode,
        );
        stamp_stage(
            &mut stages.faces,
            &model_ids::FACE_SCRFD_2_5G.to_string(),
            ort_provider.as_deref(),
            mode,
        );
        stamp_stage(
            &mut stages.asr,
            &toolbox.asr.model_id().to_string(),
            ort_provider.as_deref(),
            mode,
        );
        stages.scenes.model_id = Some("ffmpeg.scene-detect".to_owned());
        stages.scenes.provider = Some("ffmpeg".to_owned());
        stages.scenes.mode = Some("real".to_owned());

        // Keep the legacy flags in sync with real success, never with configuration alone.
        let vlm_done = stages.visual_embedding.is_done();
        ocr_done = stages.ocr.is_done();
        faces_done = stages.faces.is_done();
        asr_done = stages.asr.is_done();
        scenes_done = stages.scenes.is_done();

        let mut asset = CatalogAsset {
            id: 0,
            path: abs_path.to_path_buf(),
            rel_path: rel_path.to_owned(),
            file_name: file_name.to_owned(),
            kind,
            file_size_bytes,
            modified_at_ms,
            width: info.width,
            height: info.height,
            duration_ms: info.duration_ms,
            captured_at_ms: info.captured_at_ms,
            gps_lat: info.gps_lat,
            gps_lon: info.gps_lon,
            camera_make: info.camera_make,
            camera_model: info.camera_model,
            content_hash: chash_hex,
            phash,
            dominant_color,
            aspect_ratio,
            thumb_256_path,
            thumb_1024_path,
            preview_unavailable,
            adult_score,
            adult_score_model,
            ai_caption,
            ai_tags,
            rating: 0,
            favorite: false,
            tags: Vec::new(),
            people: Vec::new(),
            faces: Vec::new(),
            transcript_segments,
            ocr_blocks,
            scenes,
            face_entries,
            duplicate_group: None,
            best_shot_score: 0.0,
            is_best_shot: false,
            text_blob: String::new(),
            visual_vec_f32,
            xmp_exported: false,
            vlm_done,
            ocr_done,
            faces_done,
            asr_done,
            scenes_done,
            stages,
        };
        asset.best_shot_score = compute_asset_quality_score(&asset);
        asset.text_blob = build_asset_text_blob(&asset, &HashMap::new(), &HashMap::new());
        Ok(asset)
    }

    fn pause_indexing(&mut self, library: LibraryId, paused: bool) -> Result<(), UvError> {
        if !paused && self.move_worker_running() {
            return Err(UvError::InvalidInput(
                "aguarde a organização de arquivos terminar antes de retomar a indexação"
                    .to_owned(),
            ));
        }
        {
            let Some(cat) = self.catalog.as_mut() else {
                return Err(UvError::InvalidInput("no library open".to_owned()));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
            cat.paused = paused;
        }
        if paused {
            if let Some(tok) = self.active_scan_cancel.take() {
                tok.cancel();
            }
            self.scan_generation = self.scan_generation.wrapping_add(1);
            let _ = self.shell.set_tray(uv_core::TrayState::Paused);
            self.persist_catalog()?;
            self.sync_snapshot();
            self.refresh_active_watcher();
        } else {
            let _ = self.shell.set_tray(uv_core::TrayState::Idle);
            self.persist_catalog()?;
            self.sync_snapshot();
            self.refresh_active_watcher();
            let has_roots = self.catalog.as_ref().is_some_and(|c| !c.roots.is_empty());
            if has_roots {
                let _ = self.scan_now(library);
            }
        }
        Ok(())
    }

    fn tokenize_search_words(input: &str) -> Vec<String> {
        normalize_ptbr(input)
            .split(|c: char| !c.is_alphanumeric())
            .filter(|tok| !tok.is_empty())
            .map(str::to_owned)
            .collect()
    }

    fn build_rich_search_doc(
        asset: &CatalogAsset,
        people_map: &HashMap<PersonId, String>,
    ) -> String {
        let mut doc = String::with_capacity(512);
        doc.push_str("Arquivo: ");
        doc.push_str(&asset.file_name);
        if let Some(cap) = &asset.ai_caption {
            doc.push_str(". Legenda: ");
            doc.push_str(cap);
        }
        if !asset.ai_tags.is_empty() {
            doc.push_str(". Tags: ");
            doc.push_str(&asset.ai_tags.join(", "));
        }
        for pid in &asset.people {
            if let Some(pname) = people_map.get(pid) {
                doc.push_str(". Pessoa: ");
                doc.push_str(pname);
            }
        }
        for scene in &asset.scenes {
            if let Some(scap) = &scene.caption {
                doc.push_str(". Cena: ");
                doc.push_str(scap);
            }
        }
        for ocr in &asset.ocr_blocks {
            doc.push_str(". Texto: ");
            doc.push_str(&ocr.text);
        }
        for seg in &asset.transcript_segments {
            doc.push_str(". Fala: ");
            doc.push_str(&seg.text);
        }
        if doc.len() < 20 && !asset.text_blob.is_empty() {
            doc.push_str(". ");
            doc.push_str(&asset.text_blob);
        }
        doc
    }

    /// Runs the DB-backed [`SearchOrchestrator`] and guarantees a terminal event.
    ///
    /// The orchestrator already emits `SearchStarted`, `SearchPartial` and (on success)
    /// `SearchFinished`. Errors and cancellations can abort it in the middle, so this wrapper
    /// forwards whatever came through and closes the token with `SearchFinished` if the
    /// orchestrator did not. A cancelled search is a normal outcome, not an error for the UI.
    fn search_through_orchestrator(
        &self,
        orchestrator: &SearchOrchestrator,
        request: &SearchRequest,
        token: SearchToken,
        cancel: &CancelToken,
        started: Instant,
    ) -> Result<(), UvError> {
        let event_tx = self.event_tx.clone();
        // Search runs inside `library.db`, so `Moment.asset` carries the DB row id. The UI keys
        // assets by the catalog id restored from `uv.catalog.asset_ids`, so remap before emitting.
        let catalog_ids = self
            .catalog_db
            .as_ref()
            .map(CatalogDbStore::asset_id_map)
            .unwrap_or_default();
        let mut saw_started = false;
        let mut saw_finished = false;
        let mut last_items: Vec<Moment> = Vec::new();
        let result = {
            let mut forward = |mut event: AppEvent| {
                let is_finished = matches!(event, AppEvent::SearchFinished { .. });
                match &mut event {
                    AppEvent::SearchStarted { .. } => saw_started = true,
                    AppEvent::SearchPartial { items, .. }
                    | AppEvent::SearchFinished { items, .. } => {
                        saw_finished = saw_finished || is_finished;
                        for moment in items.iter_mut() {
                            if let Some(catalog_id) = catalog_ids.get(&moment.asset) {
                                moment.asset = *catalog_id;
                            }
                        }
                        last_items.clone_from(items);
                    }
                    _ => {}
                }
                let _ = event_tx.send(event);
            };
            orchestrator.search(request, token, cancel, &mut forward)
        };

        if !saw_started {
            let _ = event_tx.send(AppEvent::SearchStarted { token });
        }
        if !saw_finished {
            let _ = event_tx.send(AppEvent::SearchFinished {
                token,
                items: last_items,
                took_ms: started.elapsed().as_millis() as u64,
                channels: ChannelStats::default(),
            });
        }

        match result {
            Ok(_) | Err(UvError::Cancelled) => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn search(&mut self, request: SearchRequest, token: SearchToken) -> Result<(), UvError> {
        let started = Instant::now();
        let cancel = CancelToken::new();
        self.active_searches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(token, cancel.clone());
        // The token leaves `active_searches` on every exit path, including `?`/early returns.
        let _registration = ActiveSearchGuard {
            searches: Arc::clone(&self.active_searches),
            token,
        };

        // F2.6: whenever `library.db` exists the DB `SearchOrchestrator` is the single search
        // path (FTS5 + vectors + RRF + telemetry). The legacy in-memory BM25/visual pipeline
        // below is only a fallback for JSON-only libraries without a database.
        if let Some(runtime) = &self.search_orchestrator {
            return self.search_through_orchestrator(
                runtime.orchestrator(),
                &request,
                token,
                &cancel,
                started,
            );
        }

        self.emit(AppEvent::SearchStarted { token });
        if cancel.is_cancelled() {
            self.emit(AppEvent::SearchFinished {
                token,
                items: Vec::new(),
                took_ms: started.elapsed().as_millis() as u64,
                channels: ChannelStats::default(),
            });
            return Ok(());
        }

        let Some(cat) = &self.catalog else {
            self.emit(AppEvent::SearchFinished {
                token,
                items: Vec::new(),
                took_ms: started.elapsed().as_millis() as u64,
                channels: ChannelStats::default(),
            });
            return Ok(());
        };

        let people_ctx: Vec<String> = cat.people.values().cloned().collect();
        let tags_ctx: Vec<String> = cat.tags.values().cloned().collect();
        let people_map: HashMap<String, PersonId> = cat
            .people
            .iter()
            .map(|(&id, name)| (name.clone(), id))
            .collect();
        let tags_map: HashMap<String, TagId> = cat
            .tags
            .iter()
            .map(|(&id, name)| (name.clone(), id))
            .collect();
        let ctx = uv_core::PlannerContext {
            known_people: people_ctx,
            known_places: Vec::new(),
            known_tags: tags_ctx,
            now_unix_ms: now_ms(),
        };
        let planner =
            DeterministicQueryPlanner::with_catalog_maps(people_map, HashMap::new(), tags_map);
        let plan = planner.plan(&request.query, &ctx)?;
        let semantic_text = plan
            .semantic_text
            .as_deref()
            .unwrap_or(&request.query)
            .trim();
        let query_tokens = Self::tokenize_search_words(semantic_text);
        let norm_query = normalize_ptbr(semantic_text);

        let mut partial_moments = Vec::new();
        let mut speech_hits = 0usize;
        let mut ocr_hits = 0usize;
        let mut face_hits = 0usize;

        // --- BM25 + IDF setup over the catalog (tokenization cached by revision) ---
        let total_assets = cat.assets.len();
        let revision = self.catalog_revision.load(Ordering::Relaxed);
        let (asset_tokens_list, avgdl) = match &self.search_tokens_cache {
            Some(cache) if cache.revision == revision && cache.tokens.len() == total_assets => {
                (Arc::clone(&cache.tokens), cache.avgdl)
            }
            _ => {
                let mut tokens_list: Vec<Vec<String>> = Vec::with_capacity(total_assets);
                let mut total_doc_len = 0usize;
                for asset in &cat.assets {
                    let tokens = Self::tokenize_search_words(&asset.text_blob);
                    total_doc_len += tokens.len();
                    tokens_list.push(tokens);
                }
                let avgdl = if total_assets > 0 {
                    (total_doc_len as f32 / total_assets as f32).max(1.0)
                } else {
                    1.0
                };
                let tokens = Arc::new(tokens_list);
                self.search_tokens_cache = Some(SearchTokensCache {
                    revision,
                    tokens: Arc::clone(&tokens),
                    avgdl,
                });
                (tokens, avgdl)
            }
        };

        // Compute IDF for each query token
        let mut idf_map: HashMap<&str, f32> = HashMap::with_capacity(query_tokens.len());
        for qt in &query_tokens {
            if !idf_map.contains_key(qt.as_str()) {
                let df = asset_tokens_list
                    .iter()
                    .filter(|tokens| tokens.iter().any(|t| t == qt))
                    .count();
                let idf = (((total_assets as f32 - df as f32 + 0.5) / (df as f32 + 0.5)).ln()
                    + 1.0)
                    .max(0.1);
                idf_map.insert(qt.as_str(), idf);
            }
        }

        let k1 = 1.2_f32;
        let b = 0.75_f32;

        for (asset_idx, asset) in cat.assets.iter().enumerate() {
            if cancel.is_cancelled() {
                break;
            }
            if !matches_filters(asset, &request.filters, &plan.filters) {
                continue;
            }

            let mut evidence = Vec::new();
            let mut matched_start_ms = None;
            let mut matched_end_ms = asset.duration_ms;

            if !query_tokens.is_empty() {
                for seg in &asset.transcript_segments {
                    let seg_tokens = tokenize_ptbr(&seg.text);
                    let norm_seg = normalize_ptbr(&seg.text);
                    let token_hit = query_tokens
                        .iter()
                        .any(|t| seg_tokens.iter().any(|st| st == t));
                    let phrase_hit = query_tokens.len() >= 2 && norm_seg.contains(&norm_query);
                    if token_hit || phrase_hit {
                        speech_hits += 1;
                        if matched_start_ms.is_none() {
                            matched_start_ms = Some(seg.start_ms);
                            matched_end_ms = Some(seg.end_ms);
                        }
                        evidence.push(Evidence::Speech {
                            segment: seg.segment_id,
                            text: seg.text.clone(),
                            start_ms: seg.start_ms,
                            end_ms: seg.end_ms,
                        });
                    }
                }
                for blk in &asset.ocr_blocks {
                    let blk_tokens = tokenize_ptbr(&blk.text);
                    let norm_blk = normalize_ptbr(&blk.text);
                    let token_hit = query_tokens
                        .iter()
                        .any(|t| blk_tokens.iter().any(|bt| bt == t));
                    let phrase_hit = query_tokens.len() >= 2 && norm_blk.contains(&norm_query);
                    if token_hit || phrase_hit {
                        ocr_hits += 1;
                        if matched_start_ms.is_none() {
                            matched_start_ms = Some(blk.ts_ms);
                        }
                        evidence.push(Evidence::Ocr {
                            block: blk.block_id,
                            text: blk.text.clone(),
                            ts_ms: blk.ts_ms,
                        });
                    }
                }
                if let Some(cap) = &asset.ai_caption {
                    let cap_tokens = tokenize_ptbr(cap);
                    let norm_cap = normalize_ptbr(cap);
                    let token_hit = query_tokens
                        .iter()
                        .any(|t| cap_tokens.iter().any(|ct| ct == t));
                    let phrase_hit = query_tokens.len() >= 2 && norm_cap.contains(&norm_query);
                    if token_hit || phrase_hit {
                        evidence.push(Evidence::Meta {
                            label: "legenda_ia".to_owned(),
                            value: cap.clone(),
                        });
                    }
                }
                for tag in &asset.ai_tags {
                    let tag_tokens = tokenize_ptbr(tag);
                    if query_tokens
                        .iter()
                        .any(|t| tag_tokens.iter().any(|tt| tt == t))
                    {
                        evidence.push(Evidence::Meta {
                            label: "tag_ia".to_owned(),
                            value: tag.clone(),
                        });
                    }
                }
                for s in &asset.scenes {
                    if let Some(scap) = &s.caption {
                        let scap_tokens = tokenize_ptbr(scap);
                        let norm_scap = normalize_ptbr(scap);
                        let token_hit = query_tokens
                            .iter()
                            .any(|t| scap_tokens.iter().any(|st| st == t));
                        let phrase_hit = query_tokens.len() >= 2 && norm_scap.contains(&norm_query);
                        if token_hit || phrase_hit {
                            if matched_start_ms.is_none() {
                                matched_start_ms = s.rep_ts_ms.or(Some(s.start_ms));
                                matched_end_ms = Some(s.end_ms);
                            }
                            evidence.push(Evidence::Meta {
                                label: "cena_legenda".to_owned(),
                                value: scap.clone(),
                            });
                        }
                    }
                }
            }

            for pid in &asset.people {
                if let Some(pname) = cat.people.get(pid) {
                    let p_tokens = tokenize_ptbr(pname);
                    let token_hit = query_tokens
                        .iter()
                        .any(|t| p_tokens.iter().any(|pt| pt == t));
                    if token_hit
                        || plan.filters.people.contains(pid)
                        || request.filters.people.contains(pid)
                    {
                        face_hits += 1;
                        evidence.push(Evidence::Person {
                            person: *pid,
                            name: pname.clone(),
                            score: 0.95,
                        });
                    }
                }
            }

            // Word-boundary BM25 computation
            let asset_tokens = &asset_tokens_list[asset_idx];
            let dl = asset_tokens.len() as f32;

            let mut bm25_score = 0.0_f32;
            let mut word_matches = 0usize;

            for qt in &query_tokens {
                let tf = asset_tokens.iter().filter(|t| *t == qt).count() as f32;
                if tf > 0.0 {
                    word_matches += 1;
                    let idf = idf_map.get(qt.as_str()).copied().unwrap_or(0.1);
                    let denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
                    bm25_score += idf * (tf * (k1 + 1.0) / denom);
                }
            }

            // Exact phrase match bonus (+2.0)
            let norm_blob = normalize_ptbr(&asset.text_blob);
            let phrase_matched = query_tokens.len() >= 2 && norm_blob.contains(&norm_query);
            if phrase_matched {
                bm25_score += 2.0;
            }

            // Explicit, low-weight lexical filename bonus (never part of the semantic blob).
            let norm_fn = normalize_ptbr(&asset.file_name);
            let fn_matched =
                !norm_query.is_empty() && (norm_fn == norm_query || norm_fn.contains(&norm_query));
            if fn_matched {
                bm25_score += 0.4;
                if evidence.is_empty() {
                    evidence.push(Evidence::Meta {
                        label: "arquivo".to_owned(),
                        value: asset.file_name.clone(),
                    });
                }
            }

            if query_tokens.is_empty()
                || word_matches > 0
                || phrase_matched
                || fn_matched
                || !evidence.is_empty()
            {
                let score = if query_tokens.is_empty() {
                    1.0
                } else {
                    bm25_score + (evidence.len() as f32 * 0.15)
                };
                if evidence.is_empty() {
                    evidence.push(Evidence::Meta {
                        label: "arquivo".to_owned(),
                        value: asset.file_name.clone(),
                    });
                }
                partial_moments.push(Moment {
                    asset: asset.id,
                    kind: asset.kind,
                    start_ms: matched_start_ms,
                    end_ms: matched_end_ms,
                    score,
                    evidence,
                    thumbnail: asset.thumb_256_path.clone(),
                });
            }
        }
        partial_moments.sort_by(|a, b| b.score.total_cmp(&a.score));
        partial_moments.truncate(request.limit.max(1));

        self.emit(AppEvent::SearchPartial {
            token,
            items: partial_moments.clone(),
        });

        if cancel.is_cancelled() {
            self.emit(AppEvent::SearchFinished {
                token,
                items: partial_moments,
                took_ms: started.elapsed().as_millis() as u64,
                channels: ChannelStats::default(),
            });
            return Ok(());
        }

        let mut channels = ChannelStats {
            fts_hits: partial_moments.len(),
            audio_hits: speech_hits,
            text_hits: ocr_hits,
            face_hits,
            ..ChannelStats::default()
        };

        let mut final_items = partial_moments;
        if !semantic_text.is_empty()
            && self.config.compute_embeddings
            && let Ok(mut mats) = self.toolbox.embedder.embed_text_matryoshka(&[TextInput {
                text: semantic_text.to_owned(),
                role: TextRole::Query,
            }])
            && let Some(q_mat) = mats.pop()
            && let Ok(q_full) = q_mat.full_f32.to_f32_vec()
        {
            let q_search = q_mat.search_i8.to_f32_vec().ok();
            let mut visual_candidates: Vec<(&CatalogAsset, f32, Option<&SceneSnippet>)> =
                Vec::new();
            let mut sum_sim = 0.0_f64;
            let mut sum_sq_sim = 0.0_f64;

            for asset in &cat.assets {
                if cancel.is_cancelled() {
                    break;
                }
                if !matches_filters(asset, &request.filters, &plan.filters) {
                    continue;
                }
                let visual_verified = asset.stages.visual_embedding.is_done();

                // 1) Asset-level visual cosine
                let asset_sim = if visual_verified && let Some(vis) = &asset.visual_vec_f32 {
                    if vis.len() == q_full.len() {
                        cosine_similarity_f32(&q_full, vis).unwrap_or(0.0)
                    } else if let Some(qs) = q_search.as_deref()
                        && vis.len() == qs.len()
                    {
                        cosine_similarity_f32(qs, vis).unwrap_or(0.0)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                // 2) Multi-scene keyframe visual cosine
                let mut best_scene: Option<&SceneSnippet> = None;
                let mut best_scene_sim = 0.0_f32;
                for scene in &asset.scenes {
                    if visual_verified && !scene.visual_vec_f32.is_empty() {
                        let s_sim = if scene.visual_vec_f32.len() == q_full.len() {
                            cosine_similarity_f32(&q_full, &scene.visual_vec_f32).unwrap_or(0.0)
                        } else if let Some(qs) = q_search.as_deref()
                            && scene.visual_vec_f32.len() == qs.len()
                        {
                            cosine_similarity_f32(qs, &scene.visual_vec_f32).unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        if s_sim > best_scene_sim {
                            best_scene_sim = s_sim;
                            best_scene = Some(scene);
                        }
                    }
                }

                let (final_sim, matching_scene) = if best_scene_sim > asset_sim {
                    (best_scene_sim * 1.15, best_scene)
                } else if asset_sim > 0.0 {
                    (asset_sim, None)
                } else {
                    (0.0, None)
                };

                if final_sim > 0.0 {
                    let sim_f64 = f64::from(final_sim);
                    sum_sim += sim_f64;
                    sum_sq_sim += sim_f64 * sim_f64;
                    visual_candidates.push((asset, final_sim, matching_scene));
                }
            }

            let threshold = if visual_candidates.len() >= 8 {
                let n = visual_candidates.len() as f64;
                let mean = sum_sim / n;
                let variance = (sum_sq_sim / n - mean * mean).max(0.0);
                let std_dev = variance.sqrt();
                ((mean + 1.6 * std_dev) as f32).clamp(0.075, 0.14)
            } else {
                0.075
            };

            for (asset, sim, scene_opt) in visual_candidates {
                if sim >= threshold {
                    channels.visual_hits += 1;
                    let scene_id = None;
                    let scene_ts = scene_opt
                        .and_then(|s| s.rep_ts_ms)
                        .or_else(|| scene_opt.map(|s| s.start_ms));

                    if let Some(existing) = final_items.iter_mut().find(|m| m.asset == asset.id) {
                        existing.score += sim * 2.0;
                        if let Some(ts) = scene_ts
                            && existing.start_ms.is_none()
                        {
                            existing.start_ms = Some(ts);
                            existing.end_ms = scene_opt.map(|s| s.end_ms);
                        }
                        existing.evidence.push(Evidence::Visual {
                            score: sim,
                            scene: scene_id,
                            ts_ms: scene_ts,
                        });
                        if let Some(scap) = scene_opt.and_then(|s| s.caption.as_ref()) {
                            existing.evidence.push(Evidence::Meta {
                                label: "cena_visual".to_owned(),
                                value: scap.clone(),
                            });
                        }
                    } else {
                        let mut ev = vec![Evidence::Visual {
                            score: sim,
                            scene: scene_id,
                            ts_ms: scene_ts,
                        }];
                        if let Some(scap) = scene_opt.and_then(|s| s.caption.as_ref()) {
                            ev.push(Evidence::Meta {
                                label: "cena_visual".to_owned(),
                                value: scap.clone(),
                            });
                        }
                        final_items.push(Moment {
                            asset: asset.id,
                            kind: asset.kind,
                            start_ms: scene_ts,
                            end_ms: scene_opt.map(|s| s.end_ms).or(asset.duration_ms),
                            score: sim * 2.0,
                            evidence: ev,
                            thumbnail: asset.thumb_256_path.clone(),
                        });
                    }
                }
            }
        }

        final_items.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Always-on CUDA Reranker: runs in BOTH Fast (top 20) and Deep (top 60)
        let rerank_top_n = match request.mode {
            SearchMode::Fast => final_items.len().min(20),
            SearchMode::Deep => final_items.len().min(60),
        };

        if self.config.compute_embeddings && !semantic_text.is_empty() && rerank_top_n > 0 {
            let mut doc_strings = Vec::with_capacity(rerank_top_n);
            for m in final_items.iter().take(rerank_top_n) {
                let rich_text = cat
                    .assets
                    .iter()
                    .find(|a| a.id == m.asset)
                    .map(|a| Self::build_rich_search_doc(a, &cat.people))
                    .unwrap_or_default();
                doc_strings.push(rich_text);
            }
            let docs: Vec<&str> = doc_strings.iter().map(|s| s.as_str()).collect();

            if let Ok(reranked) = self.reranker.rerank(semantic_text, &docs, rerank_top_n) {
                channels.reranked = reranked.len();
                for (idx, r_score) in reranked {
                    if let Some(m) = final_items.get_mut(idx) {
                        m.score += r_score * 0.5;
                    }
                }
                final_items.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }
        final_items.truncate(request.limit.max(1));

        self.emit(AppEvent::SearchFinished {
            token,
            items: final_items,
            took_ms: started.elapsed().as_millis() as u64,
            channels,
        });
        Ok(())
    }

    fn cancel_search(&mut self, token: SearchToken) -> Result<(), UvError> {
        if let Some(cancel) = self
            .active_searches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&token)
        {
            cancel.cancel();
        }
        Ok(())
    }

    /// Scores the catalog against one asset's visual vector (F5.9 "buscar similares").
    ///
    /// This is a pure catalog/vector operation: it never calls the search orchestrator and never
    /// reindexes. Only assets with a verified visual embedding (`stages.visual_embedding` done)
    /// are scored, so legacy/unverified artifacts cannot fake a match (D14). The source asset is
    /// always excluded from the results.
    ///
    /// DB mode uses the real [`SqliteVecIndex`] kNN (F2.7 resident `fp16` matrix, F2.15/F2.19 SQL
    /// fallback) and maps DB row ids back to catalog ids. JSON-only libraries use cosine over the
    /// in-memory `visual_vec_f32` vectors. A source without a verified vector yields an empty
    /// result plus a clear warning instead of an invented list.
    fn search_similar(
        &mut self,
        asset: AssetId,
        token: SearchToken,
        limit: usize,
    ) -> Result<(), UvError> {
        let started = Instant::now();
        self.emit(AppEvent::SearchStarted { token });
        let limit = limit.clamp(1, CUSTOM_TAG_LIMIT_MAX);
        let Some(cat) = self.catalog.as_ref() else {
            self.emit(AppEvent::SearchFinished {
                token,
                items: Vec::new(),
                took_ms: 0,
                channels: ChannelStats::default(),
            });
            return Ok(());
        };
        let source = cat
            .assets
            .iter()
            .chain(cat.detached_assets.iter())
            .find(|entry| entry.id == asset);
        let Some(source) = source else {
            self.emit(AppEvent::Error {
                message: format!("Buscar similares: mídia {asset} não está no catálogo."),
            });
            self.emit(AppEvent::SearchFinished {
                token,
                items: Vec::new(),
                took_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                channels: ChannelStats::default(),
            });
            return Ok(());
        };

        let outcome = if let Some(index) = self.similar_index.clone() {
            let id_map = self
                .catalog_db
                .as_ref()
                .map(CatalogDbStore::asset_id_map)
                .unwrap_or_default();
            search_similar_db(&index, cat, &id_map, source, limit)
        } else {
            search_similar_json(cat, source, limit)
        };

        let (items, visual_hits, warning) = match outcome {
            Ok(value) => value,
            Err(error) => {
                self.emit(AppEvent::Error {
                    message: format!("Buscar similares: {error}"),
                });
                (Vec::new(), 0, None)
            }
        };
        if let Some(message) = warning {
            self.emit(AppEvent::Error { message });
        }
        self.emit(AppEvent::SearchFinished {
            token,
            items,
            took_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            channels: ChannelStats {
                visual_hits,
                ..ChannelStats::default()
            },
        });
        Ok(())
    }

    fn open_asset(&mut self, asset: AssetId, _ts_ms: Option<TsMs>) -> Result<(), UvError> {
        let Some(cat) = &self.catalog else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let Some(entry) = cat.assets.iter().find(|a| a.id == asset) else {
            return Err(UvError::StaleAsset(format!("asset {asset} not found")));
        };
        if !self.config.headless {
            self.shell.open_with_default(&entry.path)?;
        }
        self.emit(AppEvent::AssetUpdated { asset });
        Ok(())
    }

    fn set_rating(&mut self, asset: AssetId, rating: i32) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let Some(entry) = cat.assets.iter_mut().find(|a| a.id == asset) else {
            return Err(UvError::StaleAsset(format!("asset {asset} not found")));
        };
        entry.rating = rating.clamp(0, 5);
        self.refresh_paged_assets(Some(&[asset]));
        self.persist_assets(&[asset])?;
        self.sync_snapshot();
        self.emit(AppEvent::AssetUpdated { asset });
        Ok(())
    }

    fn toggle_favorite(&mut self, asset: AssetId) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let Some(entry) = cat.assets.iter_mut().find(|a| a.id == asset) else {
            return Err(UvError::StaleAsset(format!("asset {asset} not found")));
        };
        entry.favorite = !entry.favorite;
        self.refresh_paged_assets(Some(&[asset]));
        self.persist_assets(&[asset])?;
        self.sync_snapshot();
        self.emit(AppEvent::AssetUpdated { asset });
        Ok(())
    }

    fn create_tag(&mut self, name: &str) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let normalized = name.trim().to_owned();
        if normalized.is_empty() {
            return Err(UvError::InvalidInput("tag name cannot be empty".to_owned()));
        }
        if !cat
            .tags
            .values()
            .any(|t| t.eq_ignore_ascii_case(&normalized))
        {
            let id = cat.next_tag_id;
            cat.next_tag_id += 1;
            cat.tags.insert(id, normalized);
        }
        self.persist_catalog()?;
        self.sync_snapshot();
        Ok(())
    }

    fn tag_assets(&mut self, assets: &[AssetId], tag: TagId) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let mut updated = Vec::new();
        for asset_id in assets {
            if let Some(entry) = cat.assets.iter_mut().find(|a| a.id == *asset_id) {
                if !entry.tags.contains(&tag) {
                    entry.tags.push(tag);
                    rebuild_text_blob(entry, &cat.tags, &cat.people);
                }
                updated.push(*asset_id);
            }
        }
        self.persist_assets(&updated)?;
        self.refresh_paged_assets(Some(&updated));
        self.sync_snapshot();
        for aid in updated {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    /// Sets the same rating on many assets with one persistence pass (F5.4).
    fn set_rating_many(&mut self, assets: &[AssetId], rating: i32) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let rating = rating.clamp(0, 5);
        let mut updated = Vec::new();
        for asset_id in assets {
            if let Some(entry) = cat.assets.iter_mut().find(|a| a.id == *asset_id)
                && entry.rating != rating
            {
                entry.rating = rating;
                updated.push(*asset_id);
            }
        }
        if updated.is_empty() {
            return Ok(());
        }
        self.persist_assets(&updated)?;
        self.refresh_paged_assets(Some(&updated));
        self.sync_snapshot();
        for aid in updated {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    /// F6.20: saves one human relevance judgment for the active search query.
    fn set_eval_feedback(&mut self, input: EvalFeedbackInput) -> Result<(), UvError> {
        let EvalFeedbackInput {
            query,
            asset,
            grade,
            verdict,
            terms,
            context,
            mode,
        } = input;
        let Some(cat) = self.catalog.as_ref() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        if !cat.assets.iter().any(|entry| entry.id == asset) {
            return Err(UvError::StaleAsset(format!("asset {asset} not found")));
        }
        let query_text = query.trim().to_owned();
        if query_text.is_empty() {
            return Err(UvError::InvalidInput(
                "o feedback precisa de uma consulta ativa".to_owned(),
            ));
        }
        let grade = grade.map(|value| value.min(3));
        let terms: Vec<String> = terms
            .iter()
            .map(|term| term.trim())
            .filter(|term| !term.is_empty())
            .map(str::to_owned)
            .collect();
        let terms_json = if terms.is_empty() {
            None
        } else {
            Some(
                serde_json::to_string(&terms)
                    .map_err(|error| UvError::InvalidInput(error.to_string()))?,
            )
        };
        let query_norm = normalize_ptbr(&query_text);
        let query_norm_for_event = query_norm.clone();
        let mode_label = match mode {
            SearchMode::Fast => "fast",
            SearchMode::Deep => "deep",
        }
        .to_owned();
        let now = now_ms();
        let record = NewEvalFeedback {
            query_norm,
            query_text: query_text.clone(),
            asset_id: asset,
            grade,
            verdict: verdict.as_str().to_owned(),
            terms_json,
            context: context.clone(),
            search_mode: Some(mode_label.clone()),
            model_ids_json: None,
            now_ms: now,
        };
        let view = EvalFeedbackView {
            query: query_text,
            query_norm: query_norm_for_event.clone(),
            asset,
            grade,
            verdict,
            terms,
            context,
            search_mode: Some(mode_label),
            updated_at_ms: now,
        };
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(
                "feedback exige uma biblioteca com library.db".to_owned(),
            ));
        };
        db.write_interactive(move |conn| EvalFeedbackRepo::upsert(conn, &record))?;
        self.emit(AppEvent::EvalFeedbackSaved {
            query: query_norm_for_event,
            item: view,
        });
        Ok(())
    }

    /// F6.20 phase 3: saves one judgment for several assets in a single writer transaction.
    fn set_eval_feedback_batch(
        &mut self,
        query: &str,
        updates: &[EvalFeedbackUpdate],
        mode: SearchMode,
    ) -> Result<(), UvError> {
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(
                "feedback exige uma biblioteca com library.db".to_owned(),
            ));
        };
        let query_text = query.trim().to_owned();
        if query_text.is_empty() {
            return Err(UvError::InvalidInput(
                "o feedback precisa de uma consulta ativa".to_owned(),
            ));
        }
        if updates.is_empty() {
            return Ok(());
        }
        let query_norm = normalize_ptbr(&query_text);
        let query_norm_for_event = query_norm.clone();
        let mode_label = match mode {
            SearchMode::Fast => "fast",
            SearchMode::Deep => "deep",
        }
        .to_owned();
        let now = now_ms();
        let mut rows = Vec::with_capacity(updates.len().min(500));
        let mut views = Vec::with_capacity(updates.len().min(500));
        for update in updates.iter().take(500) {
            let grade = update.grade.map(|value| value.min(3));
            let terms: Vec<String> = update
                .terms
                .iter()
                .map(|term| term.trim())
                .filter(|term| !term.is_empty())
                .map(str::to_owned)
                .collect();
            let terms_json = if terms.is_empty() {
                None
            } else {
                Some(
                    serde_json::to_string(&terms)
                        .map_err(|error| UvError::InvalidInput(error.to_string()))?,
                )
            };
            rows.push(NewEvalFeedback {
                query_norm: query_norm.clone(),
                query_text: query_text.clone(),
                asset_id: update.asset,
                grade,
                verdict: update.verdict.as_str().to_owned(),
                terms_json,
                context: update.context.clone(),
                search_mode: Some(mode_label.clone()),
                model_ids_json: None,
                now_ms: now,
            });
            views.push(EvalFeedbackView {
                query: query_text.clone(),
                query_norm: query_norm.clone(),
                asset: update.asset,
                grade,
                verdict: update.verdict,
                terms,
                context: update.context.clone(),
                search_mode: Some(mode_label.clone()),
                updated_at_ms: now,
            });
        }
        db.write_interactive(move |conn| {
            for row in &rows {
                EvalFeedbackRepo::upsert(conn, row)?;
            }
            Ok(())
        })?;
        self.emit(AppEvent::EvalFeedbackBatchSaved {
            query: query_norm_for_event,
            items: views,
        });
        Ok(())
    }

    /// F6.20 phase 3: removes several judgments in one writer transaction (batch undo).
    fn delete_eval_feedback_batch(
        &mut self,
        query: &str,
        assets: &[AssetId],
    ) -> Result<(), UvError> {
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(
                "feedback exige uma biblioteca com library.db".to_owned(),
            ));
        };
        let query_norm = normalize_ptbr(query);
        let query_norm_for_event = query_norm.clone();
        let assets: Vec<AssetId> = assets.iter().copied().take(500).collect();
        if assets.is_empty() {
            return Ok(());
        }
        let assets_for_write = assets.clone();
        db.write_interactive(move |conn| {
            for asset in &assets_for_write {
                EvalFeedbackRepo::delete(conn, &query_norm, *asset)?;
            }
            Ok(())
        })?;
        self.emit(AppEvent::EvalFeedbackBatchDeleted {
            query: query_norm_for_event,
            assets,
        });
        Ok(())
    }

    /// F6.20: removes one human judgment (session undo of a first-time feedback).
    fn delete_eval_feedback(&mut self, query: &str, asset: AssetId) -> Result<(), UvError> {
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(
                "feedback exige uma biblioteca com library.db".to_owned(),
            ));
        };
        let query_norm = normalize_ptbr(query);
        let query_norm_for_event = query_norm.clone();
        db.write_interactive(move |conn| {
            EvalFeedbackRepo::delete(conn, &query_norm, asset)?;
            Ok(())
        })?;
        self.emit(AppEvent::EvalFeedbackDeleted {
            query: query_norm_for_event,
            asset,
        });
        Ok(())
    }

    /// F6.20: loads the human judgments for one query.
    fn load_eval_feedback(&mut self, query: &str) -> Result<(), UvError> {
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(
                "feedback exige uma biblioteca com library.db".to_owned(),
            ));
        };
        let query_norm = normalize_ptbr(query);
        let conn = db.read_conn()?;
        let records = EvalFeedbackRepo::list_for_query(&conn, &query_norm)?;
        drop(conn);
        let items: Vec<EvalFeedbackView> = records.into_iter().map(eval_feedback_view).collect();
        self.emit(AppEvent::EvalFeedbackLoaded {
            query: query_norm,
            items,
        });
        Ok(())
    }

    /// Sets an explicit favorite state on many assets (F5.4/F5.5).
    fn set_favorite_many(&mut self, assets: &[AssetId], favorite: bool) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let mut updated = Vec::new();
        for asset_id in assets {
            if let Some(entry) = cat.assets.iter_mut().find(|a| a.id == *asset_id)
                && entry.favorite != favorite
            {
                entry.favorite = favorite;
                updated.push(*asset_id);
            }
        }
        if updated.is_empty() {
            return Ok(());
        }
        self.persist_assets(&updated)?;
        self.refresh_paged_assets(Some(&updated));
        self.sync_snapshot();
        for aid in updated {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    /// Removes one tag from many assets (F5.4/F5.5).
    fn untag_assets(&mut self, assets: &[AssetId], tag: TagId) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let mut updated = Vec::new();
        for asset_id in assets {
            if let Some(entry) = cat.assets.iter_mut().find(|a| a.id == *asset_id)
                && entry.tags.contains(&tag)
            {
                entry.tags.retain(|t| *t != tag);
                rebuild_text_blob(entry, &cat.tags, &cat.people);
                updated.push(*asset_id);
            }
        }
        if updated.is_empty() {
            return Ok(());
        }
        self.persist_assets(&updated)?;
        self.refresh_paged_assets(Some(&updated));
        self.sync_snapshot();
        for aid in updated {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    /// Moves assets out of the visible catalog without deleting the files (F5.4).
    ///
    /// The entries join `detached_assets`, exactly like an ejected volume, so re-adding the root
    /// restores them. The caller (UI) is responsible for confirming the destructive action.
    fn remove_assets(&mut self, assets: &[AssetId]) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let wanted: HashSet<AssetId> = assets.iter().copied().collect();
        let removed: Vec<AssetId> = cat
            .assets
            .iter()
            .filter(|asset| wanted.contains(&asset.id))
            .map(|asset| asset.id)
            .collect();
        if removed.is_empty() {
            return Ok(());
        }
        let removed_set: HashSet<AssetId> = removed.iter().copied().collect();
        move_assets_to_detached(&mut cat.assets, &mut cat.detached_assets, |asset| {
            removed_set.contains(&asset.id)
        });
        self.persist_assets(&removed)?;
        {
            let mut snap = self
                .snapshot
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            snap.paged_assets
                .retain(|asset| !removed_set.contains(&asset.id));
        }
        self.sync_snapshot();
        for aid in removed {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    /// Scores a free-text custom tag across the library (F3.4).
    ///
    /// The tag is a **saved query**, not evidence: the text is embedded with EmbeddingGemma 2 and
    /// compared with the visual vectors that already exist, so scoring never writes `asset_tags`
    /// and never needs a reindex. In DB mode the kNN runs inside `library.db` (F2.7 matrix when
    /// resident, F2.15/F2.19 SQL fallback otherwise) and the DB row ids are mapped back to catalog
    /// ids; JSON-only libraries score the in-memory `visual_vec_f32` vectors with cosine.
    fn score_custom_tag(
        &mut self,
        library: &LibraryId,
        tag: &str,
        threshold: Option<f32>,
        limit: usize,
    ) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_ref() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        if cat.library_id != *library {
            return Err(UvError::InvalidInput(format!(
                "unknown library id {library}"
            )));
        }
        let tag = tag.trim().to_owned();
        if tag.is_empty() {
            return Err(UvError::InvalidInput(
                "custom tag text cannot be empty".to_owned(),
            ));
        }
        let saved_threshold = cat
            .custom_tags
            .iter()
            .find(|saved| saved.name.eq_ignore_ascii_case(&tag))
            .map(|saved| saved.threshold);
        let threshold = CustomTag::clamped_threshold(
            threshold
                .or(saved_threshold)
                .unwrap_or(uv_core::DEFAULT_CUSTOM_TAG_THRESHOLD),
        );
        let limit = limit.clamp(1, CUSTOM_TAG_LIMIT_MAX);

        let (items, total, vector_count) = if let Some(runtime) = &self.search_orchestrator {
            let score = runtime
                .orchestrator()
                .score_custom_tag(&tag, threshold, limit)?;
            // Search runs inside `library.db`; the UI keys assets by the catalog id restored from
            // `uv.catalog.asset_ids`, so remap before building the Moments.
            let catalog_ids = self
                .catalog_db
                .as_ref()
                .map(CatalogDbStore::asset_id_map)
                .unwrap_or_default();
            let by_id: HashMap<AssetId, &CatalogAsset> = cat
                .assets
                .iter()
                .chain(cat.detached_assets.iter())
                .map(|asset| (asset.id, asset))
                .collect();
            let mut items = Vec::with_capacity(score.hits.len());
            for hit in score.hits {
                let catalog_id = catalog_ids.get(&hit.asset).copied().unwrap_or(hit.asset);
                let Some(asset) = by_id.get(&catalog_id) else {
                    continue;
                };
                items.push(custom_tag_moment(
                    asset, catalog_id, &tag, hit.score, hit.scene, hit.ts_ms,
                ));
            }
            (items, score.total, score.vector_count)
        } else {
            self.score_custom_tag_in_memory(&tag, threshold, limit)?
        };

        tracing::debug!(
            tag = %tag,
            threshold,
            total,
            vector_count,
            model = model_ids::EMBED_GEMMA2_VISION.as_str(),
            "custom tag scored without reindexing"
        );
        self.emit(AppEvent::CustomTagScored {
            library: library.clone(),
            tag,
            threshold,
            model_id: model_ids::EMBED_GEMMA2_VISION.to_string(),
            text_model_id: model_ids::EMBED_GEMMA2_TEXT.to_string(),
            items,
            total,
            vector_count,
        });
        Ok(())
    }

    /// JSON-only fallback: cosine over the catalog's in-memory visual vectors (F3.4).
    fn score_custom_tag_in_memory(
        &self,
        tag: &str,
        threshold: f32,
        limit: usize,
    ) -> Result<(Vec<Moment>, usize, usize), UvError> {
        let Some(cat) = self.catalog.as_ref() else {
            return Ok((Vec::new(), 0, 0));
        };
        let embeddings = self.toolbox.embedder.embed_text_matryoshka(&[TextInput {
            text: tag.to_owned(),
            role: TextRole::Query,
        }])?;
        let Some(first) = embeddings.into_iter().next() else {
            return Ok((Vec::new(), 0, 0));
        };
        let full = first.full_f32.to_f32_vec()?;
        let search = uv_core::dequantize_i8(&first.search_i8.to_i8_vec()?, first.scale_i8);

        let mut scored: Vec<(&CatalogAsset, f32)> = Vec::new();
        let mut vector_count = 0usize;
        for asset in cat.assets.iter().chain(cat.detached_assets.iter()) {
            // Only verified vectors: legacy/unverified artifacts never score (D14).
            if !asset.stages.visual_embedding.is_done() {
                continue;
            }
            let Some(vector) = asset.visual_vec_f32.as_deref() else {
                continue;
            };
            if vector.is_empty() {
                continue;
            }
            vector_count += 1;
            let Some(score) = custom_tag_visual_score(&full, &search, vector) else {
                continue;
            };
            if score >= threshold {
                scored.push((asset, score));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
        let total = scored.len();
        let items = scored
            .into_iter()
            .take(limit)
            .map(|(asset, score)| custom_tag_moment(asset, asset.id, tag, score, None, None))
            .collect();
        Ok((items, total, vector_count))
    }

    /// Creates or replaces a saved custom tag and persists only the catalog metadata (F3.4).
    fn save_custom_tag(&mut self, library: &LibraryId, mut tag: CustomTag) -> Result<(), UvError> {
        let library = library.clone();
        {
            let Some(cat) = self.catalog.as_mut() else {
                return Err(UvError::InvalidInput("no library open".to_owned()));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
            let name = tag.name.trim().to_owned();
            if name.is_empty() {
                return Err(UvError::InvalidInput(
                    "custom tag name cannot be empty".to_owned(),
                ));
            }
            tag.name = name;
            tag.threshold = CustomTag::clamped_threshold(tag.threshold);
            if tag.id.trim().is_empty() {
                // Saving the same free text again updates its threshold instead of creating a
                // duplicate: the UI sends an empty id for every new/edited tag (F3.4).
                tag.id = match cat
                    .custom_tags
                    .iter()
                    .find(|saved| saved.name.eq_ignore_ascii_case(&tag.name))
                {
                    Some(existing) => existing.id.clone(),
                    None => unique_custom_tag_id(&cat.custom_tags, &tag.name),
                };
            }
            if let Some(existing) = cat.custom_tags.iter().find(|saved| saved.id == tag.id)
                && tag.created_at_ms <= 0
            {
                tag.created_at_ms = existing.created_at_ms;
            }
            if tag.created_at_ms <= 0 {
                tag.created_at_ms = now_ms();
            }
            match cat.custom_tags.iter_mut().find(|saved| saved.id == tag.id) {
                Some(existing) => *existing = tag.clone(),
                None => cat.custom_tags.push(tag.clone()),
            }
            cat.custom_tags.sort_by(|a, b| {
                a.name
                    .to_lowercase()
                    .cmp(&b.name.to_lowercase())
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
        self.persist_custom_tags()?;
        self.sync_snapshot();
        self.emit(AppEvent::CustomTagSaved { library, tag });
        Ok(())
    }

    /// Removes a saved custom tag; assets and `asset_tags` are untouched (F3.4).
    fn remove_custom_tag(&mut self, library: &LibraryId, id: &str) -> Result<(), UvError> {
        {
            let Some(cat) = self.catalog.as_mut() else {
                return Err(UvError::InvalidInput("no library open".to_owned()));
            };
            if cat.library_id != *library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
            let before = cat.custom_tags.len();
            cat.custom_tags.retain(|saved| saved.id != id);
            if cat.custom_tags.len() == before {
                return Ok(());
            }
        }
        self.persist_custom_tags()?;
        self.sync_snapshot();
        self.emit(AppEvent::CustomTagRemoved {
            library: library.clone(),
            id: id.to_owned(),
        });
        Ok(())
    }

    /// Persists only the custom-tag list (F3.4).
    ///
    /// DB mode writes the `settings` `CatalogMeta` row through the shared writer; the JSON backup
    /// is debounced like every other incremental edit. JSON-only libraries rewrite the catalog.
    fn persist_custom_tags(&mut self) -> Result<(), UvError> {
        if self.catalog_db.is_some() {
            if let (Some(store), Some(cat)) = (&self.catalog_db, &self.catalog) {
                store.save_meta(cat)?;
            }
            self.mark_backup_dirty();
            return Ok(());
        }
        self.persist_catalog()
    }

    /// Re-clusters every face of the library in one batch (F3.9).
    ///
    /// Steps:
    /// 1. automatic assignments (`Pessoa N`) are cleared, so the batch re-clusters from scratch;
    ///    `locked_person` faces and faces of a user-named person keep their assignment;
    /// 2. faces below the quality gate (`min_quality`, bbox side, embedding) are left unassigned;
    /// 3. remaining faces are grouped at [`FACE_CLUSTER_GROUPING_THRESHOLD`];
    /// 4. people are never merged here: pairs above [`FACE_CLUSTER_SUGGESTION_THRESHOLD`] only
    ///    become suggestions, which the user confirms through `MergePeople`.
    ///
    /// The run is synchronous on the service thread (the catalog is owned by the actor); the
    /// progress line and the report are published through `AppEvent::ScanProgress` and
    /// `UiSnapshot::face_recluster_report`. Moving it to a worker is F4.1/F4.6.
    fn recluster_faces(
        &mut self,
        library: LibraryId,
        min_quality: Option<f32>,
    ) -> Result<(), UvError> {
        let started = Instant::now();
        let min_quality = min_quality
            .map(|quality| quality.clamp(0.0, 1.0))
            .unwrap_or(FACE_CLUSTER_MIN_QUALITY);
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput("no library open".to_owned()));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }

        let params = FaceClusterParams::for_batch(min_quality);
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let people_before = cat.people.len();
        let faces_total: usize = cat
            .assets
            .iter()
            .map(|asset| asset.face_entries.len())
            .sum();

        // 1. Drop only automatic assignments; pins and user-given names are evidence.
        let auto_named: HashSet<PersonId> = cat
            .people
            .iter()
            .filter(|(pid, name)| is_auto_person_name(**pid, name.as_str()))
            .map(|(pid, _)| *pid)
            .collect();
        for asset in &mut cat.assets {
            for face in &mut asset.face_entries {
                if face.locked_person {
                    continue;
                }
                let keep = face.person_id.is_some_and(|pid| !auto_named.contains(&pid));
                if !keep {
                    face.person_id = None;
                }
            }
        }

        // 2. Eligibility is measured after the reset, so it reflects what enters clustering.
        let mut faces_eligible = 0usize;
        let mut faces_filtered = 0usize;
        for asset in &cat.assets {
            for face in &asset.face_entries {
                if params.accepts(face) {
                    faces_eligible += 1;
                } else {
                    faces_filtered += 1;
                }
            }
        }

        // 3. Re-cluster with the gate and the documented grouping threshold.
        cluster_faces_in_catalog_with(cat, params);

        let faces_clustered = cat
            .assets
            .iter()
            .flat_map(|asset| asset.face_entries.iter())
            .filter(|face| face.person_id.is_some())
            .count();
        let people_after = cat.people.len();
        let merge_suggestions: usize = compute_person_merge_suggestions(cat)
            .values()
            .map(Vec::len)
            .sum::<usize>()
            / 2;
        let report = FaceReclusterReport {
            min_quality: params.options.min_quality,
            min_bbox_side: params.options.min_bbox_side,
            grouping_threshold: params.options.grouping_threshold,
            suggestion_threshold: params.options.suggestion_threshold,
            faces_total,
            faces_eligible,
            faces_filtered,
            faces_clustered,
            people_before,
            people_after,
            merge_suggestions,
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        };

        self.persist_catalog_or_report();
        self.refresh_paged_assets(None);
        self.face_recluster_report = Some(report.clone());
        self.sync_snapshot();
        // F4.6: the batch is already over; the line names its stage and carries no rate/ETA.
        self.scan_stage = Some("Manutenção: rostos".to_owned());
        self.publish_scan_progress(
            faces_total as u64,
            faces_total as u64,
            Some(format!(
                "Rostos: {} de {} agrupados, {} filtrados por qualidade, {} sugestão(ões) de fusão",
                report.faces_clustered,
                report.faces_total,
                report.faces_filtered,
                report.merge_suggestions
            )),
        );
        self.finish_scan_progress();
        Ok(())
    }

    /// Undoes one recorded `MergePeople` (F3.9).
    fn undo_merge(&mut self, library: LibraryId, merge_id: i64) -> Result<(), UvError> {
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput("no library open".to_owned()));
            };
            if cat.library_id != library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }
        let record = self.find_person_merge(merge_id)?;
        if record.is_undone() {
            return Err(UvError::InvalidInput(format!(
                "a fusão {merge_id} já foi desfeita"
            )));
        }

        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        // A reload from `library.db` re-creates face rows with new ids, so the log also matches by
        // bbox on the same asset. If nothing matches, the merge cannot be undone: fail before
        // touching the catalog instead of reporting a silent no-op.
        let matches_any = cat.assets.iter().any(|asset| {
            asset.face_entries.iter().any(|face| {
                record
                    .faces
                    .iter()
                    .any(|state| state.matches(asset.id, face.face_id, face.bbox))
            })
        });
        if !matches_any && !record.faces.is_empty() {
            return Err(UvError::InvalidInput(format!(
                "os rostos da fusão {merge_id} não existem mais nesta biblioteca"
            )));
        }
        // 1. Re-create the source person with its old name (suffixed only if the name is taken).
        let source_pid = if cat.people.contains_key(&record.source_person_id) {
            record.source_person_id
        } else {
            let new_id = cat.next_person_id;
            cat.next_person_id += 1;
            let name = unique_person_name(cat, &record.source_name, new_id);
            cat.people.insert(new_id, name);
            new_id
        };

        // 2. Move every recorded face back, restoring its previous pin state.
        let mut updated_assets: Vec<AssetId> = Vec::new();
        for asset in &mut cat.assets {
            let asset_id = asset.id;
            let mut changed = false;
            for face in &mut asset.face_entries {
                if let Some(state) = record
                    .faces
                    .iter()
                    .find(|state| state.matches(asset_id, face.face_id, face.bbox))
                {
                    face.person_id = Some(source_pid);
                    face.locked_person = state.locked;
                    changed = true;
                }
            }
            if changed {
                let mut pset: Vec<PersonId> = Vec::new();
                for face in &asset.face_entries {
                    if let Some(pid) = face.person_id
                        && !pset.contains(&pid)
                    {
                        pset.push(pid);
                    }
                }
                asset.people = pset;
                rebuild_text_blob(asset, &cat.tags, &cat.people);
                updated_assets.push(asset.id);
            }
        }

        // 3. Drop an automatic target that the undo left without faces; keep user-named people.
        let target = record.target_person_id;
        let target_used = cat.assets.iter().any(|asset| {
            asset.people.contains(&target)
                || asset
                    .face_entries
                    .iter()
                    .any(|face| face.person_id == Some(target))
        });
        if !target_used
            && cat
                .people
                .get(&target)
                .is_some_and(|name| is_auto_person_name(target, name))
        {
            cat.people.remove(&target);
        }

        self.persist_assets(&updated_assets)?;
        self.mark_merge_undone(merge_id)?;
        self.refresh_paged_assets(Some(&updated_assets));
        self.sync_snapshot();
        for asset in updated_assets {
            self.emit(AppEvent::AssetUpdated { asset });
        }
        Ok(())
    }

    /// Looks up one merge in the undo log, falling back to `person_merges` in DB mode (F3.9).
    fn find_person_merge(&mut self, merge_id: i64) -> Result<PersonMergeRecord, UvError> {
        if let Some(found) = self
            .person_merges
            .iter()
            .find(|record| record.id == merge_id)
        {
            return Ok(found.clone());
        }
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(format!(
                "merge {merge_id} não encontrado (bibliotecas JSON só mantêm o histórico da sessão)"
            )));
        };
        let found = {
            let conn = db.read_conn()?;
            PersonMergeRepo::get(&conn, merge_id)?
        };
        match found {
            Some(record) => {
                self.person_merges.insert(0, record.clone());
                Ok(record)
            }
            None => Err(UvError::InvalidInput(format!(
                "merge {merge_id} não encontrado"
            ))),
        }
    }

    /// Appends one merge to the undo log and keeps the in-memory log in sync (F3.9).
    ///
    /// DB libraries write the `person_merges` row through the shared writer; JSON-only libraries
    /// keep the record in memory for the session, because `library.json` has no field for it and
    /// adding one would break every `LibraryCatalog` literal outside this crate.
    fn record_person_merge(&mut self, merge: NewPersonMerge) -> Result<i64, UvError> {
        let id = if let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) {
            let for_db = merge.clone();
            db.write_interactive(move |conn| PersonMergeRepo::insert(conn, &for_db))?
        } else {
            let id = self.next_merge_id;
            self.next_merge_id += 1;
            id
        };
        self.person_merges.insert(
            0,
            PersonMergeRecord {
                id,
                target_person_id: merge.target_person_id,
                source_person_id: merge.source_person_id,
                source_name: merge.source_name,
                faces: merge.faces,
                created_at: merge.created_at,
                undone_at: None,
            },
        );
        self.person_merges.truncate(PERSON_MERGE_LOG_LIMIT);
        Ok(id)
    }

    /// Stamps `undone_at` on the merge log (F3.9).
    fn mark_merge_undone(&mut self, merge_id: i64) -> Result<(), UvError> {
        let now = now_ms();
        if let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) {
            let found = db
                .write_interactive(move |conn| PersonMergeRepo::mark_undone(conn, merge_id, now))?;
            if !found {
                return Err(UvError::InvalidInput(format!(
                    "a fusão {merge_id} já foi desfeita"
                )));
            }
        }
        if let Some(record) = self
            .person_merges
            .iter_mut()
            .find(|record| record.id == merge_id)
        {
            record.undone_at = Some(now);
        }
        Ok(())
    }

    fn rename_person(&mut self, person: PersonId, name: &str) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let trimmed = name.trim().to_owned();
        if trimmed.is_empty() {
            return Err(UvError::InvalidInput(
                "person name cannot be empty".to_owned(),
            ));
        }

        // Auto-merge if renamed to an existing non-empty person name (case-insensitive trimmed match)
        let existing_match = cat.people.iter().find_map(|(&pid, pname)| {
            if pid != person && pname.trim().eq_ignore_ascii_case(&trimmed) {
                Some(pid)
            } else {
                None
            }
        });

        if let Some(existing_pid) = existing_match {
            return self.merge_people(existing_pid, vec![person]);
        }

        cat.people.insert(person, trimmed);
        let mut affected: Vec<AssetId> = Vec::new();
        for asset in &mut cat.assets {
            if asset.people.contains(&person) {
                rebuild_text_blob(asset, &cat.tags, &cat.people);
                affected.push(asset.id);
            }
        }
        self.persist_assets(&affected)?;
        self.refresh_paged_assets(None);
        self.sync_snapshot();
        // F5.12: the inline rename must reach the UI immediately (people list and text blob).
        for asset in affected {
            self.emit(AppEvent::AssetUpdated { asset });
        }
        Ok(())
    }

    fn merge_people(&mut self, target: PersonId, sources: Vec<PersonId>) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let library = cat.library_id.clone();
        if !cat.people.contains_key(&target) {
            return Err(UvError::InvalidInput(format!(
                "target person {target} does not exist"
            )));
        }
        let source_set: HashSet<PersonId> = sources.into_iter().filter(|&s| s != target).collect();
        if source_set.is_empty() {
            return Ok(());
        }

        // F3.9: snapshot what is about to move so `UndoMerge` can restore it exactly.
        let merged_at = now_ms();
        let mut merge_log: Vec<NewPersonMerge> = Vec::new();
        for source in &source_set {
            let Some(source_name) = cat.people.get(source).cloned() else {
                continue;
            };
            let faces: Vec<MergeFaceState> = cat
                .assets
                .iter()
                .flat_map(|asset| asset.face_entries.iter().map(move |face| (asset.id, face)))
                .filter(|(_, face)| face.person_id == Some(*source))
                .map(|(asset_id, face)| MergeFaceState {
                    face_id: face.face_id,
                    asset_id: Some(asset_id),
                    bbox: face.bbox,
                    person_id: face.person_id,
                    locked: face.locked_person,
                })
                .collect();
            merge_log.push(NewPersonMerge {
                target_person_id: target,
                source_person_id: *source,
                source_name,
                faces,
                created_at: merged_at,
            });
        }

        let mut updated_assets = Vec::new();
        for asset in &mut cat.assets {
            let mut changed = false;
            for f in &mut asset.face_entries {
                if let Some(pid) = f.person_id
                    && source_set.contains(&pid)
                {
                    f.person_id = Some(target);
                    f.locked_person = true;
                    changed = true;
                }
            }
            if changed {
                let mut pset: Vec<PersonId> = Vec::new();
                for f in &asset.face_entries {
                    if let Some(pid) = f.person_id
                        && !pset.contains(&pid)
                    {
                        pset.push(pid);
                    }
                }
                asset.people = pset;
                updated_assets.push(asset.id);
            }
        }

        for s in source_set {
            cat.people.remove(&s);
        }

        for asset in &mut cat.assets {
            if updated_assets.contains(&asset.id) {
                rebuild_text_blob(asset, &cat.tags, &cat.people);
            }
        }

        self.persist_assets(&updated_assets)?;
        let mut merge_ids = Vec::new();
        for merge in merge_log {
            match self.record_person_merge(merge) {
                Ok(id) => merge_ids.push(id),
                Err(err) => {
                    self.emit(AppEvent::Error {
                        message: format!("Falha ao registrar a fusão para desfazer: {err}"),
                    });
                }
            }
        }
        if !merge_ids.is_empty() {
            // F5.5: the UI offers "Desfazer" with the exact records of this merge action.
            self.emit(AppEvent::PersonMerged { library, merge_ids });
        }
        self.refresh_paged_assets(Some(&updated_assets));
        self.sync_snapshot();
        for aid in updated_assets {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    fn assign_face_to_person(
        &mut self,
        face: i64,
        target_person: Option<PersonId>,
    ) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let pid = match target_person {
            Some(target) => {
                if !cat.people.contains_key(&target) {
                    return Err(UvError::InvalidInput(format!("person {target} not found")));
                }
                target
            }
            None => {
                let new_id = cat.next_person_id;
                cat.next_person_id += 1;
                cat.people.insert(new_id, format!("Pessoa {new_id}"));
                new_id
            }
        };

        let mut impacted_asset_id = None;
        for asset in &mut cat.assets {
            if let Some(f) = asset.face_entries.iter_mut().find(|fe| fe.face_id == face) {
                f.person_id = Some(pid);
                f.locked_person = true;
                impacted_asset_id = Some(asset.id);
                let mut pset = Vec::new();
                for fe in &asset.face_entries {
                    if let Some(p) = fe.person_id
                        && !pset.contains(&p)
                    {
                        pset.push(p);
                    }
                }
                asset.people = pset;
                break;
            }
        }

        prune_orphan_people(cat);

        if let Some(aid) = impacted_asset_id {
            if let Some(asset) = cat.assets.iter_mut().find(|a| a.id == aid) {
                rebuild_text_blob(asset, &cat.tags, &cat.people);
            }
            self.persist_assets(&[aid])?;
            self.refresh_paged_assets(Some(&[aid]));
            self.sync_snapshot();
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    fn reject_face(&mut self, face: i64, person: PersonId) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let mut updated = Vec::new();
        for asset in &mut cat.assets {
            let had_face =
                asset.faces.contains(&face) || asset.face_entries.iter().any(|f| f.face_id == face);
            if had_face {
                asset.faces.retain(|f| *f != face);
                asset.face_entries.retain(|f| f.face_id != face);
                let still_has_person = asset
                    .face_entries
                    .iter()
                    .any(|f| f.person_id == Some(person));
                if !still_has_person {
                    asset.people.retain(|p| *p != person);
                }
                rebuild_text_blob(asset, &cat.tags, &cat.people);
                updated.push(asset.id);
            }
        }
        self.persist_assets(&updated)?;
        self.refresh_paged_assets(Some(&updated));
        self.sync_snapshot();
        for aid in updated {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    fn export_xmp(&mut self, assets: &[AssetId]) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let tags_snapshot = cat.tags.clone();
        let people_snapshot = cat.people.clone();
        let mut exported_ids = Vec::new();
        let mut preserved_ids = Vec::new();
        let mut written = 0usize;
        let mut preserved = 0usize;
        let mut failed = 0usize;

        for asset_id in assets {
            if let Some(entry) = cat.assets.iter_mut().find(|a| a.id == *asset_id) {
                let sidecar_path = sidecar_xmp_path(&entry.path);
                let xml = render_xmp_sidecar(entry, &tags_snapshot, &people_snapshot);
                match write_xmp_sidecar(&sidecar_path, &xml) {
                    Ok(XmpSidecarOutcome::Written | XmpSidecarOutcome::Unchanged) => {
                        written += 1;
                        entry.xmp_exported = true;
                        exported_ids.push(*asset_id);
                    }
                    Ok(XmpSidecarOutcome::PreservedExternal) => {
                        // A sidecar owned by another tool is never overwritten (F5.8). Our payload
                        // is not in the file, so the asset is no longer reported as exported.
                        preserved += 1;
                        entry.xmp_exported = false;
                        preserved_ids.push(*asset_id);
                    }
                    Err(err) => {
                        failed += 1;
                        tracing::warn!(
                            asset = *asset_id,
                            path = %sidecar_path.display(),
                            error = %err,
                            "failed to write XMP sidecar"
                        );
                    }
                }
            }
        }

        let mut changed_ids = exported_ids.clone();
        changed_ids.extend(preserved_ids);
        if !changed_ids.is_empty() {
            self.persist_assets(&changed_ids)?;
        }
        self.refresh_paged_assets(Some(&changed_ids));
        self.sync_snapshot();
        for aid in &changed_ids {
            self.emit(AppEvent::AssetUpdated { asset: *aid });
        }
        self.emit(AppEvent::XmpExported {
            written,
            preserved,
            failed,
        });
        Ok(())
    }

    /// Removes one AI tag from one asset (F5.8).
    ///
    /// Only the matching `ai_tags` entry is removed. The remaining AI evidence, the manual tags and
    /// the stage provenance stay untouched, and the FTS row is rebuilt from the surviving tags.
    fn remove_ai_tag(&mut self, asset: AssetId, tag: &str) -> Result<(), UvError> {
        let wanted = tag.trim();
        if wanted.is_empty() {
            return Err(UvError::InvalidInput("AI tag cannot be empty".to_owned()));
        }
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let Some(entry) = cat.assets.iter_mut().find(|a| a.id == asset) else {
            return Ok(());
        };
        let before = entry.ai_tags.len();
        entry
            .ai_tags
            .retain(|existing| !existing.trim().eq_ignore_ascii_case(wanted));
        if entry.ai_tags.len() == before {
            return Ok(());
        }
        rebuild_text_blob(entry, &cat.tags, &cat.people);
        self.finish_ai_tag_edit(asset)?;
        Ok(())
    }

    /// Renames (corrects) one AI tag of one asset (F5.8).
    ///
    /// Other AI tags keep their entries. When the new name already exists on the asset the rename
    /// collapses the duplicate instead of writing two identical tags.
    fn rename_ai_tag(&mut self, asset: AssetId, from: &str, to: &str) -> Result<(), UvError> {
        let from = from.trim();
        let to = to.trim();
        if from.is_empty() || to.is_empty() {
            return Err(UvError::InvalidInput(
                "AI tag names cannot be empty".to_owned(),
            ));
        }
        if from.eq_ignore_ascii_case(to) {
            return Ok(());
        }
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let Some(entry) = cat.assets.iter_mut().find(|a| a.id == asset) else {
            return Ok(());
        };
        let Some(position) = entry
            .ai_tags
            .iter()
            .position(|existing| existing.trim().eq_ignore_ascii_case(from))
        else {
            return Ok(());
        };
        entry.ai_tags.remove(position);
        let manual_already_has = entry
            .tags
            .iter()
            .filter_map(|id| cat.tags.get(id))
            .any(|name| name.eq_ignore_ascii_case(to));
        let ai_already_has = entry
            .ai_tags
            .iter()
            .any(|name| name.eq_ignore_ascii_case(to));
        if !manual_already_has && !ai_already_has {
            let index = position.min(entry.ai_tags.len());
            entry.ai_tags.insert(index, to.to_owned());
        }
        rebuild_text_blob(entry, &cat.tags, &cat.people);
        self.finish_ai_tag_edit(asset)?;
        Ok(())
    }

    /// Promotes one AI tag of one asset to a manual tag (F5.8).
    ///
    /// The tag is added to `asset.tags` (creating the catalog tag when needed) and removed from
    /// `ai_tags`, so the persistence path writes `asset_tags.source = 'manual'`.
    fn promote_ai_tag(&mut self, asset: AssetId, tag: &str) -> Result<(), UvError> {
        let name = tag.trim();
        if name.is_empty() {
            return Err(UvError::InvalidInput("AI tag cannot be empty".to_owned()));
        }
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let Some(entry) = cat.assets.iter_mut().find(|a| a.id == asset) else {
            return Ok(());
        };
        let Some(position) = entry
            .ai_tags
            .iter()
            .position(|existing| existing.trim().eq_ignore_ascii_case(name))
        else {
            return Ok(());
        };
        entry.ai_tags.remove(position);

        let existing_id = cat
            .tags
            .iter()
            .find(|(_, existing)| existing.eq_ignore_ascii_case(name))
            .map(|(id, _)| *id);
        let tag_id = if let Some(id) = existing_id {
            id
        } else {
            let id = cat.next_tag_id;
            cat.next_tag_id += 1;
            cat.tags.insert(id, name.to_owned());
            id
        };
        if !entry.tags.contains(&tag_id) {
            entry.tags.push(tag_id);
        }
        rebuild_text_blob(entry, &cat.tags, &cat.people);
        self.finish_ai_tag_edit(asset)?;
        Ok(())
    }

    /// Persists and publishes a finished AI tag edit (F5.8).
    fn finish_ai_tag_edit(&mut self, asset: AssetId) -> Result<(), UvError> {
        self.persist_assets(&[asset])?;
        self.refresh_paged_assets(Some(&[asset]));
        self.sync_snapshot();
        self.emit(AppEvent::AssetUpdated { asset });
        Ok(())
    }

    /// F6.12/F6.13: loads the exact-duplicate map into the catalog-id space used by the UI.
    fn refresh_duplicate_map(&mut self) {
        self.duplicates.clear();
        let Some(store) = self.catalog_db.as_ref() else {
            return;
        };
        let Ok(conn) = store.db().read_conn() else {
            return;
        };
        let Ok(map) = AssetDuplicateRepo::canonical_map(&conn) else {
            return;
        };
        let id_map = store.asset_id_map();
        for (duplicate, canonical) in map {
            self.duplicates.insert(
                id_map.get(&duplicate).copied().unwrap_or(duplicate),
                id_map.get(&canonical).copied().unwrap_or(canonical),
            );
        }
    }

    fn move_worker_running(&self) -> bool {
        self.move_worker
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
    }

    fn is_current_move_event(&self, library_dir: &Path, generation: u64) -> bool {
        generation == self.move_generation
            && self.active_library_dir.as_deref() == Some(library_dir)
    }

    fn move_retention(&self) -> Duration {
        Duration::from_secs(
            self.runtime_settings
                .move_journal_retention_days
                .saturating_mul(24 * 60 * 60),
        )
    }

    /// Stops the watcher before a destructive filesystem batch and drops the buffered events that
    /// describe paths the batch is about to change. Nothing is reindexed as a side effect.
    fn pause_watcher_for_move(&mut self) {
        if let Some(mut watcher) = self.active_watcher.take() {
            let _ = watcher.stop();
        }
        if let Some(buffer) = self.watch_buffer.as_mut() {
            buffer.clear();
        }
        self.pending_watch_rescan = false;
    }

    /// F6.13: builds the dry-run plan and publishes counts/warnings without touching anything.
    fn preview_move_plan(&self, library: &LibraryId, spec: &MovePlanSpec) -> Result<(), UvError> {
        let Some(cat) = self.catalog.as_ref() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        if cat.library_id != *library {
            return Err(UvError::InvalidInput(format!(
                "unknown library id {library}"
            )));
        }
        let built = build_move_plan(&cat.assets, &cat.people, spec)?;
        let free_bytes = self
            .volumes
            .identify(&spec.destination_root)
            .ok()
            .and_then(|volume| volume.free_bytes);
        let mut warnings = built.warnings.clone();
        let registered = cat
            .roots
            .iter()
            .any(|root| same_local_path(root, &spec.destination_root));
        if !registered {
            warnings.push(
                "a pasta de destino ainda não é uma raiz registrada; ela será anexada ao executar"
                    .to_owned(),
            );
        }
        if let Some(free) = free_bytes
            && built.total_bytes > free
        {
            warnings.push(format!(
                "espaço livre insuficiente no destino: {} necessários, {} disponíveis",
                format_bytes(built.total_bytes),
                format_bytes(free)
            ));
        }
        let sample = built
            .plan
            .moves
            .iter()
            .take(8)
            .map(|planned| {
                format!(
                    "{} → {}",
                    planned.from.display(),
                    built.plan.absolute_to(planned).display()
                )
            })
            .collect();
        let cross_volume = built
            .plan
            .moves
            .iter()
            .filter(|planned| !same_volume(&planned.from, &built.plan.absolute_to(planned)))
            .count();
        self.emit(AppEvent::MovePlanPreview {
            library: library.clone(),
            moves: built.plan.moves.len(),
            skipped: built.plan.skipped.len(),
            total_bytes: built.total_bytes,
            free_bytes,
            cross_volume,
            warnings,
            sample,
        });
        Ok(())
    }

    /// F6.13: attaches the destination root, builds the plan and runs it on a worker.
    fn execute_move_plan(
        &mut self,
        library: &LibraryId,
        spec: &MovePlanSpec,
    ) -> Result<(), UvError> {
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if cat.library_id != *library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }
        if self.active_scan_cancel.is_some() {
            return Err(UvError::InvalidInput(
                "aguarde a indexação terminar antes de organizar arquivos".to_owned(),
            ));
        }
        if self.watch_worker_running() {
            return Err(UvError::InvalidInput(
                "aguarde o lote atual do monitor terminar antes de organizar arquivos".to_owned(),
            ));
        }
        if self.move_worker_running() {
            return Err(UvError::InvalidInput(
                "já existe uma organização em andamento".to_owned(),
            ));
        }
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(
                "a organização física exige uma biblioteca com library.db".to_owned(),
            ));
        };

        let destination = normalize_local_path(&spec.destination_root);
        if destination.as_os_str().is_empty() {
            return Err(UvError::InvalidInput(
                "escolha uma pasta de destino".to_owned(),
            ));
        }
        fs::create_dir_all(&destination)?;
        let canonical = normalize_local_path(
            &destination
                .canonicalize()
                .unwrap_or_else(|_| destination.clone()),
        );

        let root_added = {
            let Some(cat) = self.catalog.as_mut() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if cat.roots.iter().any(|root| {
                same_local_path(root, &destination) || same_local_path(root, &canonical)
            }) {
                false
            } else {
                cat.roots.push(canonical.clone());
                true
            }
        };
        if root_added {
            self.persist_catalog()?;
        }
        let volume_root = canonical.clone();
        db.write_interactive(move |conn| {
            uv_ingest::ensure_root_volume(conn, &volume_root).map(|_| ())
        })?;

        let built = {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            build_move_plan(&cat.assets, &cat.people, spec)?
        };
        if built.plan.moves.is_empty() {
            self.sync_snapshot();
            self.emit(AppEvent::MovePlanExecuted {
                library: library.clone(),
                moved: 0,
                copied: 0,
                failed: 0,
                skipped: built.plan.skipped.len(),
                bytes: 0,
                warnings: built.warnings,
                failures: Vec::new(),
            });
            return Ok(());
        }

        self.pause_watcher_for_move();
        self.move_generation = self.move_generation.wrapping_add(1);
        let generation = self.move_generation;
        let cancel = CancelToken::new();
        self.move_cancel = Some(cancel.clone());
        let source_roots = self
            .catalog
            .as_ref()
            .map(|cat| cat.roots.clone())
            .unwrap_or_default();
        let options = MoveExecutorOptions {
            journal_path: lib_dir.join(MOVE_JOURNAL_FILE),
            source_roots,
            verify_hash: true,
            cancel: Some(cancel),
        };
        let extra_tx = self.extra_tx.clone();
        let library_dir = lib_dir.clone();
        let plan = built.plan;
        let handle = thread::Builder::new()
            .name("uv-move-worker".to_owned())
            .spawn(move || {
                let result = execute_move_plan(&db, &plan, &options);
                let _ = extra_tx.send(ServiceExtraCmd::MovePlanFinished {
                    library_dir,
                    generation,
                    result: Box::new(result),
                });
            })
            .map_err(UvError::Io)?;
        self.move_worker = Some(handle);
        Ok(())
    }

    /// F6.13: reverses the journal entries inside the configured retention on a worker.
    fn undo_moves(&mut self, library: &LibraryId) -> Result<(), UvError> {
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if cat.library_id != *library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }
        if self.active_scan_cancel.is_some() || self.watch_worker_running() {
            return Err(UvError::InvalidInput(
                "aguarde a indexação terminar antes de desfazer a organização".to_owned(),
            ));
        }
        if self.move_worker_running() {
            return Err(UvError::InvalidInput(
                "já existe uma organização em andamento".to_owned(),
            ));
        }
        let Some(db) = self.catalog_db.as_ref().map(|store| store.db().clone()) else {
            return Err(UvError::InvalidInput(
                "desfazer organização exige uma biblioteca com library.db".to_owned(),
            ));
        };
        let journal_path = lib_dir.join(MOVE_JOURNAL_FILE);
        if !journal_path.is_file() {
            return Err(UvError::InvalidInput(
                "não há journal de organização para desfazer".to_owned(),
            ));
        }

        self.pause_watcher_for_move();
        self.move_generation = self.move_generation.wrapping_add(1);
        let generation = self.move_generation;
        let cancel = CancelToken::new();
        self.move_cancel = Some(cancel.clone());
        let options = MoveUndoOptions {
            retention: self.move_retention(),
            move_ids: None,
            cancel: Some(cancel),
        };
        let extra_tx = self.extra_tx.clone();
        let library_dir = lib_dir.clone();
        let handle = thread::Builder::new()
            .name("uv-move-undo-worker".to_owned())
            .spawn(move || {
                let result = undo_moves(&db, &journal_path, &options);
                let _ = extra_tx.send(ServiceExtraCmd::MovesUndone {
                    library_dir,
                    generation,
                    result: Box::new(result),
                });
            })
            .map_err(UvError::Io)?;
        self.move_worker = Some(handle);
        Ok(())
    }

    /// F6.13: deletes files and catalog rows, refusing to orphan exact duplicates.
    fn delete_assets(&mut self, library: &LibraryId, assets: &[AssetId]) -> Result<(), UvError> {
        if assets.is_empty() {
            return Ok(());
        }
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        {
            let Some(cat) = self.catalog.as_ref() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if cat.library_id != *library {
                return Err(UvError::InvalidInput(format!(
                    "unknown library id {library}"
                )));
            }
        }
        if self.active_scan_cancel.is_some() || self.watch_worker_running() {
            return Err(UvError::InvalidInput(
                "aguarde a indexação terminar antes de apagar arquivos".to_owned(),
            ));
        }
        if self.move_worker_running() {
            return Err(UvError::InvalidInput(
                "já existe uma organização em andamento".to_owned(),
            ));
        }
        let Some(store) = self.catalog_db.as_ref() else {
            return Err(UvError::InvalidInput(
                "apagar arquivos exige uma biblioteca com library.db".to_owned(),
            ));
        };
        let db = store.db().clone();
        let id_map = store.asset_id_map();
        let reverse: HashMap<AssetId, AssetId> = id_map
            .iter()
            .map(|(database, catalog)| (*catalog, *database))
            .collect();
        let database_ids: Vec<AssetId> = assets
            .iter()
            .map(|asset| reverse.get(asset).copied().unwrap_or(*asset))
            .collect();
        let deleting: HashSet<AssetId> = database_ids.iter().copied().collect();

        let conn = db.read_conn()?;
        let canonical_map = AssetDuplicateRepo::canonical_map(&conn)?;
        let mut blocked = Vec::new();
        for (duplicate, canonical) in &canonical_map {
            if deleting.contains(canonical) && !deleting.contains(duplicate) {
                blocked.push((*canonical, *duplicate));
            }
        }
        if !blocked.is_empty() {
            let catalog_id = |id: AssetId| id_map.get(&id).copied().unwrap_or(id);
            let details: Vec<String> = blocked
                .iter()
                .take(5)
                .map(|(canonical, duplicate)| {
                    format!(
                        "asset {} (duplicata {})",
                        catalog_id(*canonical),
                        catalog_id(*duplicate)
                    )
                })
                .collect();
            return Err(UvError::InvalidInput(format!(
                "não é possível apagar a canônica de uma duplicata: {}. Apague as duplicatas primeiro.",
                details.join(", ")
            )));
        }
        drop(conn);

        // Duplicates first, so deleting a whole exact group in one batch cannot hit the FK.
        let mut paths: Vec<(AssetId, Option<PathBuf>)> = assets
            .iter()
            .map(|asset| {
                let database = reverse.get(asset).copied().unwrap_or(*asset);
                let path = self
                    .catalog
                    .as_ref()
                    .and_then(|cat| cat.assets.iter().find(|candidate| candidate.id == *asset))
                    .map(|catalog| catalog.path.clone());
                (database, path)
            })
            .collect();
        paths.sort_by_key(|(asset, _)| u8::from(!canonical_map.contains_key(asset)));

        self.pause_watcher_for_move();
        self.move_generation = self.move_generation.wrapping_add(1);
        let generation = self.move_generation;
        let extra_tx = self.extra_tx.clone();
        let library_dir = lib_dir.clone();
        let handle = thread::Builder::new()
            .name("uv-delete-worker".to_owned())
            .spawn(move || {
                let mut deleted = 0usize;
                let mut failures = Vec::new();
                for (asset, path) in paths {
                    if let Some(path) = &path
                        && let Err(err) = fs::remove_file(path)
                        && err.kind() != std::io::ErrorKind::NotFound
                    {
                        failures.push(format!("{}: {err}", path.display()));
                        continue;
                    }
                    match db.write_interactive(move |conn| AssetRepo::delete(conn, asset)) {
                        Ok(()) => deleted += 1,
                        Err(err) => failures.push(format!(
                            "{}: {err}",
                            path.as_ref().map_or_else(
                                || format!("asset {asset}"),
                                |path| path.display().to_string()
                            )
                        )),
                    }
                }
                let _ = extra_tx.send(ServiceExtraCmd::AssetsDeleted {
                    library_dir,
                    generation,
                    deleted,
                    failures,
                });
            })
            .map_err(UvError::Io)?;
        self.move_worker = Some(handle);
        Ok(())
    }

    /// Applies "manter melhor" / "ignorar grupo" / "restaurar" to one duplicate group (F5.12).
    ///
    /// The decision is keyed by the group signature (sorted asset ids) and written to
    /// `<library>/duplicate_choices.json`, so it survives a restart and a duplicate recompute.
    /// Keeping the best asset is **not destructive**: it only marks the other members as not kept;
    /// no file is deleted or detached.
    fn resolve_duplicate_group(
        &mut self,
        library: &LibraryId,
        signature: &str,
        action: DuplicateGroupAction,
    ) -> Result<(), UvError> {
        let Some(dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput("no library open".to_owned()));
        };
        if cat.library_id != *library {
            return Err(UvError::InvalidInput(
                "duplicate group belongs to another library".to_owned(),
            ));
        }

        let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, asset) in cat.assets.iter().enumerate() {
            if let Some(gid) = &asset.duplicate_group {
                groups.entry(gid.clone()).or_default().push(idx);
            }
        }
        let found = groups.into_values().find(|members| {
            let ids: Vec<AssetId> = members.iter().map(|idx| cat.assets[*idx].id).collect();
            duplicate_group_signature(&ids) == signature
        });
        let Some(members) = found else {
            return Ok(());
        };

        let group_id = cat.assets[members[0]]
            .duplicate_group
            .clone()
            .unwrap_or_default();
        let member_ids: Vec<AssetId> = members.iter().map(|idx| cat.assets[*idx].id).collect();
        let best_id = members
            .iter()
            .copied()
            .max_by(|&a, &b| {
                // F5.12: compare the real quality score (resolution + rating + face confidence)
                // instead of the possibly stale `best_shot_score` of a freshly opened catalog.
                compute_asset_quality_score(&cat.assets[a])
                    .total_cmp(&compute_asset_quality_score(&cat.assets[b]))
            })
            .map(|idx| cat.assets[idx].id);

        if matches!(action, DuplicateGroupAction::KeepBest)
            && let Some(best) = best_id
        {
            for &idx in &members {
                cat.assets[idx].is_best_shot = cat.assets[idx].id == best;
            }
        }

        let existing = self
            .duplicate_choices
            .iter()
            .position(|choice| choice.signature == signature);
        match action {
            DuplicateGroupAction::KeepBest => {
                let choice = DuplicateGroupChoice {
                    signature: signature.to_owned(),
                    group_id,
                    best_asset_id: best_id,
                    ignored: false,
                };
                match existing {
                    Some(index) => self.duplicate_choices[index] = choice,
                    None => self.duplicate_choices.push(choice),
                }
            }
            DuplicateGroupAction::Ignore => {
                let best = existing
                    .and_then(|index| self.duplicate_choices[index].best_asset_id)
                    .or(best_id);
                let choice = DuplicateGroupChoice {
                    signature: signature.to_owned(),
                    group_id,
                    best_asset_id: best,
                    ignored: true,
                };
                match existing {
                    Some(index) => self.duplicate_choices[index] = choice,
                    None => self.duplicate_choices.push(choice),
                }
            }
            DuplicateGroupAction::Restore => {
                if let Some(index) = existing {
                    self.duplicate_choices.remove(index);
                }
            }
        }
        self.duplicate_choices
            .sort_by(|a, b| a.signature.cmp(&b.signature));
        save_duplicate_choices(&dir, &self.duplicate_choices)?;
        self.refresh_paged_assets(None);
        self.sync_snapshot();
        for id in member_ids {
            self.emit(AppEvent::AssetUpdated { asset: id });
        }
        Ok(())
    }

    fn recompute_unused_cache_bytes(&mut self) {
        if let (Some(lib_dir), Some(cat)) = (&self.active_library_dir, &self.catalog) {
            self.cached_unused_cache_bytes = calculate_unused_cache_bytes(lib_dir, &cat.assets);
        } else {
            self.cached_unused_cache_bytes = 0;
        }
    }

    fn refresh_active_watcher(&mut self) {
        if let Some(mut w) = self.active_watcher.take() {
            let _ = w.stop();
        }
        // F6.13: the move/undo/delete worker owns the paths it changes; restarting the watcher in
        // the middle of the batch would enqueue a reindex cascade for files that are being moved.
        if self.move_worker_running() {
            return;
        }

        let Some(cat) = self.catalog.as_ref() else {
            return;
        };

        if !self.runtime_settings.watch_directories_auto || cat.paused {
            return;
        }

        let existing_roots: Vec<PathBuf> =
            cat.roots.iter().filter(|r| r.is_dir()).cloned().collect();

        if existing_roots.is_empty() {
            return;
        }

        let watcher_factory = NotifyFileWatcher::new();
        match FileWatcher::watch(&watcher_factory, &existing_roots) {
            Ok(session) => {
                self.active_watcher = Some(session);
            }
            Err(err) => {
                tracing::warn!("Failed to start NotifyFileWatcher on roots: {err}");
            }
        }
    }

    /// Drains the OS watcher channel into the debounce buffer of the open library (F4.5).
    fn poll_active_watcher(&mut self) {
        let Some(watcher) = self.active_watcher.as_mut() else {
            return;
        };
        let events = match watcher.poll_events() {
            Ok(evs) => evs,
            Err(_) => return,
        };
        if events.is_empty() {
            return;
        }

        let (Some(library_dir), Some(cat)) =
            (self.active_library_dir.clone(), self.catalog.as_ref())
        else {
            return;
        };
        let library_id = cat.library_id.clone();
        let debounce = self.watch_debounce();

        let buffer = self
            .watch_buffer
            .get_or_insert_with(|| WatchEventBuffer::new(library_dir.clone(), debounce));
        if buffer.library_dir() != library_dir {
            // Defensive: a buffer from another library must never receive these events.
            tracing::warn!(
                buffered = %buffer.library_dir().display(),
                current = %library_dir.display(),
                library = %library_id,
                "dropping watcher events buffered for a previous library"
            );
            *buffer = WatchEventBuffer::new(library_dir, debounce);
        } else if buffer.debounce() != debounce {
            // A settings change must not drop the events already collected.
            buffer.set_debounce(debounce);
        }
        buffer.push_all(events);
        tracing::trace!(pending = buffer.len(), "buffered watcher events");
    }

    /// Configured debounce window of the open library's watcher (F4.5).
    fn watch_debounce(&self) -> Duration {
        debounce_from_ms(self.runtime_settings.watch_debounce_ms)
    }

    /// Applies the buffered watcher batch once the debounce window elapsed and the library is idle.
    ///
    /// A running scan (or a previous batch) keeps the events buffered instead of dropping them, so
    /// nothing written during a scan is lost.
    fn flush_watch_buffer(&mut self) {
        // Paused libraries keep collecting events: `refresh_active_watcher` stops the OS watcher
        // when the library is paused, and the buffer is applied after the resume.
        if self.catalog.as_ref().is_none_or(|cat| cat.paused) {
            return;
        }
        let due = self
            .watch_buffer
            .as_ref()
            .is_some_and(|buffer| buffer.is_due(Instant::now()));
        if !due {
            return;
        }
        if self.active_scan_cancel.is_some() || self.watch_worker_running() {
            return;
        }
        let Some(buffer) = self.watch_buffer.as_mut() else {
            return;
        };
        let events = buffer.take_due(Instant::now());
        if events.is_empty() {
            return;
        }
        if self.catalog_db.is_some() {
            self.start_watch_apply(events);
        } else {
            self.apply_json_watch_fallback(events);
        }
    }

    /// `true` while the single incremental watcher worker is still running.
    fn watch_worker_running(&self) -> bool {
        self.watch_worker
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
    }

    /// Cancels the incremental worker without waiting for it.
    ///
    /// Used when a scan takes over: the generation bump invalidates the batch completion and the
    /// queue leases keep both drains from executing the same job twice.
    fn cancel_watch_worker(&mut self) {
        if let Some(cancel) = self.watch_cancel.take() {
            cancel.cancel();
        }
        self.watch_worker = None;
    }

    /// Drops the buffered batch and asks the incremental worker to stop (library switch, shutdown).
    ///
    /// The worker handle is deliberately kept: [`Self::close_db_writer`] must still see it running
    /// and defer the writer shutdown until it exits, instead of detaching a thread mid-write.
    fn discard_watch_state(&mut self) {
        if let Some(cancel) = self.watch_cancel.take() {
            cancel.cancel();
        }
        if let Some(buffer) = self.watch_buffer.as_mut() {
            buffer.clear();
        }
        self.watch_buffer = None;
    }

    /// JSON-only fallback: keeps the documented full-library rescan (F4.5).
    ///
    /// JSON libraries have no per-path pipeline (no `jobs` queue, no asset rows addressed by
    /// `(volume_id, rel_path)`), so deletions are detached from the in-memory catalog here and any
    /// media change schedules one rescan. A rescan requested during another scan is coalesced
    /// through `pending_watch_rescan`.
    fn apply_json_watch_fallback(&mut self, events: Vec<WatchEvent>) {
        let Some(cat) = self.catalog.as_mut() else {
            return;
        };
        let lib_id = cat.library_id.clone();
        let roots = cat.roots.clone();

        let mut should_trigger_rescan = false;
        let mut removed_any = false;

        for ev in events {
            match ev.kind {
                WatchEventKind::Created | WatchEventKind::Modified | WatchEventKind::Renamed => {
                    if is_media_event(&ev) {
                        should_trigger_rescan = true;
                    }
                }
                WatchEventKind::Removed => {
                    let ev_path = &ev.path;
                    let parent_root_online = roots.iter().any(|r| {
                        let canon = r.canonicalize().unwrap_or_else(|_| r.clone());
                        (ev_path.starts_with(r) || ev_path.starts_with(&canon)) && r.is_dir()
                    });
                    if parent_root_online
                        && let Some(pos) = cat.assets.iter().position(|a| a.path == *ev_path)
                    {
                        let detached = cat.assets.remove(pos);
                        if let Some(dpos) = cat.detached_assets.iter().position(|d| {
                            d.path == detached.path
                                || (!d.content_hash.is_empty()
                                    && d.content_hash == detached.content_hash)
                        }) {
                            cat.detached_assets[dpos] = detached;
                        } else {
                            cat.detached_assets.push(detached);
                        }
                        removed_any = true;
                    }
                }
            }
        }

        if removed_any {
            cluster_faces_in_catalog(cat);
            find_duplicates_and_best_shots(cat, &self.duplicate_choices);
            for asset in &mut cat.assets {
                rebuild_text_blob(asset, &cat.tags, &cat.people);
            }
            self.persist_catalog_or_report();
            self.recompute_unused_cache_bytes();
            self.sync_snapshot();
        }

        if should_trigger_rescan {
            if self.active_scan_cancel.is_none() {
                let _ = self.scan_now_with_mode(lib_id, None, false);
            } else {
                self.pending_watch_rescan = true;
            }
        }
    }

    /// Applies the watcher batch that was buffered while a scan ran (F4.5, DB libraries).
    ///
    /// The batch is force-taken (its debounce window may not have elapsed) and applied by path;
    /// unchanged files are skipped by content hash inside the orchestrator.
    fn apply_buffered_watch_after_scan(&mut self) {
        let Some(buffer) = self.watch_buffer.as_mut() else {
            return;
        };
        if buffer.is_empty() {
            return;
        }
        let events = buffer.take_all();
        if events.is_empty() {
            return;
        }
        self.start_watch_apply(events);
    }

    /// Applies a debounced watcher batch to `library.db` by path only (F4.5).
    ///
    /// Only the paths in `events` reach the orchestrator: a created/modified file re-enqueues that
    /// file, a rename relocates the existing row (same asset id, no artifact reindex) and a removal
    /// marks the row `Missing`. Nothing else in the library is scanned or reindexed.
    fn start_watch_apply(&mut self, events: Vec<WatchEvent>) {
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return;
        };
        let Some(cat) = self.catalog.as_ref() else {
            return;
        };
        let candidates = resolve_roots(&cat.roots);

        let mut by_root: std::collections::BTreeMap<PathBuf, Vec<WatchEvent>> =
            std::collections::BTreeMap::new();
        let mut processed: u64 = 0;
        for event in events {
            if !is_media_event(&event) {
                continue;
            }
            let root = root_for_path(&candidates, &event.path)
                .or_else(|| {
                    event
                        .old_path
                        .as_deref()
                        .and_then(|old| root_for_path(&candidates, old))
                })
                .cloned();
            let Some(root) = root else {
                tracing::debug!(
                    path = %event.path.display(),
                    "ignoring watcher event outside every registered root"
                );
                continue;
            };
            by_root.entry(root).or_default().push(event);
            processed += 1;
        }
        if by_root.is_empty() {
            return;
        }

        let pipeline = match self.db_ingest_pipeline() {
            Ok(pipeline) => pipeline,
            Err(err) => {
                self.emit(AppEvent::Error {
                    message: format!("Falha ao preparar a indexação incremental: {err}"),
                });
                return;
            }
        };

        let mut batches: Vec<(PathBuf, String, Vec<WatchEvent>)> =
            Vec::with_capacity(by_root.len());
        for (root, events) in by_root {
            match self.ensure_db_volume(&root) {
                Ok(volume_id) => batches.push((root, volume_id, events)),
                Err(err) => {
                    self.emit(AppEvent::Error {
                        message: format!(
                            "Falha ao registrar o volume de {}: {err}",
                            root.display()
                        ),
                    });
                }
            }
        }
        if batches.is_empty() {
            return;
        }

        // One incremental worker at a time: the batch holds the buffer's content, so events that
        // arrive while it runs are collected for the next round.
        let cancel = CancelToken::new();
        self.watch_cancel = Some(cancel.clone());
        let generation = self.scan_generation;
        let extra_tx = self.extra_tx.clone();
        let event_tx = self.event_tx.clone();
        let library_dir = lib_dir.clone();
        let handle = thread::Builder::new()
            .name("uv-watch-worker".to_owned())
            .spawn(move || {
                let mut stats = IngestStats::default();
                let mut cancelled = false;
                for (root, volume_id, events) in batches {
                    if cancel.is_cancelled() {
                        cancelled = true;
                        break;
                    }
                    match pipeline
                        .orchestrator
                        .handle_watch_events_on_volume(&root, &volume_id, &events, &cancel, None)
                    {
                        Ok(batch) => {
                            stats.added += batch.added;
                            stats.modified += batch.modified;
                            stats.moved_or_renamed += batch.moved_or_renamed;
                            stats.missing_marked += batch.missing_marked;
                            stats.jobs_enqueued += batch.jobs_enqueued;
                            stats.jobs_executed += batch.jobs_executed;
                            stats.jobs_failed += batch.jobs_failed;
                            stats.failed_jobs.extend(batch.failed_jobs);
                        }
                        Err(UvError::Cancelled) => {
                            cancelled = true;
                            break;
                        }
                        Err(err) => {
                            let _ = event_tx.send(AppEvent::JobFailed {
                                asset: None,
                                kind: "watch".to_owned(),
                                error: format!("{}: {err}", root.display()),
                            });
                        }
                    }
                }
                for failure in &stats.failed_jobs {
                    let _ = event_tx.send(AppEvent::JobFailed {
                        asset: None,
                        kind: "ingest_job".to_owned(),
                        error: failure.clone(),
                    });
                }
                if !cancelled {
                    let _ = extra_tx.send(ServiceExtraCmd::WatchEventsApplied {
                        library_dir,
                        generation,
                        processed,
                        added: stats.added,
                        modified: stats.modified,
                        removed: stats.missing_marked,
                        moved: stats.moved_or_renamed,
                    });
                }
            })
            .map_err(|err| {
                UvError::Platform(format!("failed to spawn incremental watch worker: {err}"))
            });
        match handle {
            Ok(handle) => self.watch_worker = Some(handle),
            Err(err) => {
                self.watch_cancel = None;
                self.emit(AppEvent::Error {
                    message: err.to_string(),
                });
            }
        }
    }

    fn purge_unused_index_cache(&mut self, library: LibraryId) -> Result<(), UvError> {
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
        let Some(cat) = self.catalog.as_mut() else {
            return Err(UvError::InvalidInput(
                "no library catalog loaded".to_owned(),
            ));
        };
        if cat.library_id != library {
            return Err(UvError::InvalidInput(format!(
                "unknown library id {library}"
            )));
        }

        cat.detached_assets.clear();

        let mut used_cache_rel_paths: HashSet<String> = HashSet::new();
        for asset in &cat.assets {
            if let Some(t256) = &asset.thumb_256_path {
                used_cache_rel_paths.insert(t256.replace('\\', "/"));
            }
            if let Some(t1024) = &asset.thumb_1024_path {
                used_cache_rel_paths.insert(t1024.replace('\\', "/"));
            }
        }

        let cache_dir = lib_dir.join("cache");
        if cache_dir.is_dir() {
            fn prune_cache_files(dir: &Path, base: &Path, used: &HashSet<String>) {
                if let Ok(entries) = fs::read_dir(dir) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p.is_dir() {
                            prune_cache_files(&p, base, used);
                            let _ = fs::remove_dir(&p);
                        } else if p.is_file()
                            && let Ok(rel) = p.strip_prefix(base)
                        {
                            let rel_str = rel.to_string_lossy().replace('\\', "/");
                            if !used.contains(&rel_str) {
                                let _ = fs::remove_file(&p);
                            }
                        }
                    }
                }
            }
            prune_cache_files(&cache_dir, &cache_dir, &used_cache_rel_paths);
        }

        self.cached_unused_cache_bytes = 0;
        self.persist_catalog()?;
        self.sync_snapshot();
        Ok(())
    }

    fn persist_catalog(&mut self) -> Result<(), UvError> {
        let (Some(dir), Some(cat)) = (&self.active_library_dir, &self.catalog) else {
            return Ok(());
        };

        // DB mode (D23): SQLite is the source of truth; the JSON below is only an export/backup,
        // so a failing backup must not report the save as failed.
        if let Some(store) = &self.catalog_db {
            store.save(cat)?;
            self.record_db_save(store.last_save_stats());
            // A structural save exports the whole catalog, so any pending F2.18 debounce is
            // covered by this export.
            self.export_json_backup_now();
            return Ok(());
        }

        let mut last_error = None;
        for attempt in 0_u64..3 {
            match write_catalog_atomic(dir, cat) {
                Ok(()) => return Ok(()),
                Err(err) => {
                    last_error = Some(err);
                    if attempt < 2 {
                        std::thread::sleep(Duration::from_millis(25 * (attempt + 1)));
                    }
                }
            }
        }
        Err(last_error.unwrap_or_else(|| UvError::Platform("persist catalog failed".to_owned())))
    }

    /// Persists only the assets a user edit touched (F2.12).
    ///
    /// In DB mode this writes just `ids` through the shared writer; the whole-catalog
    /// [`ServiceActor::persist_catalog`] stays reserved for structural changes (roots, import,
    /// prune, end of scan). JSON-only libraries keep the atomic full write, since JSON has no
    /// incremental representation.
    ///
    /// F2.18: the `library.json` backup is **not** rewritten here. The DB write is already
    /// durable, so a burst of edits only marks the backup dirty and the actor exports it after
    /// [`JSON_BACKUP_DEBOUNCE`], on shutdown or on an explicit `flush_json_backup`.
    fn persist_assets(&mut self, ids: &[AssetId]) -> Result<(), UvError> {
        let (Some(_dir), Some(cat)) = (&self.active_library_dir, &self.catalog) else {
            return Ok(());
        };
        let Some(store) = &self.catalog_db else {
            return self.persist_catalog();
        };

        let stats = store.save_assets(cat, ids)?;
        self.record_db_save(stats);
        self.mark_backup_dirty();
        Ok(())
    }

    /// Records the counters of the last DB save and republishes the writer diagnostics (F2.12).
    fn record_db_save(&self, stats: SaveStats) {
        *self
            .db_save_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(stats);
        self.publish_db_writer_diag();
    }

    /// Publishes the identity/queue of the single writer that owns the open library (F2.12).
    fn publish_db_writer_diag(&self) {
        let diag = self.catalog_db.as_ref().map(|store| {
            let db = store.db();
            DbWriterDiagnostics {
                writer_id: db.writer_id(),
                ingest_writer_id: self
                    .db_ingest
                    .as_ref()
                    .map(|pipeline| pipeline.db.writer_id()),
                queue: db.writer_queue_stats(),
            }
        });
        *self
            .db_writer_diag
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = diag;
    }

    fn mark_catalog_dirty(&mut self) {
        if self.dirty_since.is_none() {
            self.dirty_since = Some(Instant::now());
        }
    }

    /// Marks the `library.json` backup as pending, preserving the first timestamp (F2.18).
    fn mark_backup_dirty(&mut self) {
        if self.backup_dirty_since.is_none() {
            self.backup_dirty_since = Some(Instant::now());
        }
    }

    /// Exports the deferred `library.json` backup if an incremental save left it dirty (F2.18).
    fn flush_json_backup(&mut self) {
        if self.backup_dirty_since.take().is_some() {
            self.export_json_backup();
        }
    }

    /// Exports `library.json` now and clears any pending debounce (F2.18).
    fn export_json_backup_now(&mut self) {
        self.backup_dirty_since = None;
        self.export_json_backup();
    }

    fn persist_catalog_or_report(&mut self) {
        if let Err(err) = self.persist_catalog() {
            tracing::error!(error = %err, "failed to persist library catalog");
            self.emit(AppEvent::Error {
                message: format!("Falha ao salvar a biblioteca: {err}"),
            });
        }
    }
}

fn extract_ocr_and_faces(
    toolbox: &IngestToolbox,
    settings: &RuntimeSettings,
    rgba_input: &uv_core::RgbaImage,
    ts_ms: TsMs,
    ocr_blocks: &mut Vec<OcrSnippet>,
    face_entries: &mut Vec<FaceSnippet>,
) -> (bool, bool) {
    let mut ocr_ok = false;
    if settings.enable_ocr {
        match toolbox.ocr.recognize(rgba_input) {
            Ok(lines) => {
                for line in lines {
                    let trimmed = line.text.trim();
                    if !trimmed.is_empty() {
                        let next_id = (ocr_blocks.len() + 1) as i64;
                        ocr_blocks.push(OcrSnippet {
                            block_id: next_id,
                            ts_ms,
                            text: trimmed.to_owned(),
                            bbox: [line.bbox.x1, line.bbox.y1, line.bbox.x2, line.bbox.y2],
                            confidence: Some(line.confidence),
                            lang: line.lang.clone(),
                        });
                    }
                }
                ocr_ok = true;
            }
            Err(err) => tracing::warn!(error = %err, "OCR stage failed"),
        }
    }

    let mut faces_ok = false;
    if settings.enable_face_detection {
        match toolbox.face_detector.detect(rgba_input) {
            Ok(boxes) => {
                for fbox in boxes {
                    let emb = toolbox
                        .face_encoder
                        .embed_aligned_face(rgba_input, &fbox)
                        .ok()
                        .and_then(|e| e.to_f32_vec().ok())
                        .unwrap_or_default();
                    let bw = (fbox.bbox.x2 - fbox.bbox.x1).max(0.0);
                    let bh = (fbox.bbox.y2 - fbox.bbox.y1).max(0.0);
                    face_entries.push(FaceSnippet {
                        face_id: 0,
                        person_id: None,
                        bbox: [fbox.bbox.x1, fbox.bbox.y1, bw, bh],
                        confidence: fbox.confidence,
                        embedding: emb,
                        locked_person: false,
                    });
                }
                faces_ok = true;
            }
            Err(err) => tracing::warn!(error = %err, "face detection stage failed"),
        }
    }

    (ocr_ok, faces_ok)
}

fn extract_speech_snippets(
    vad: &SileroVadDetector,
    asr: &ParakeetTranscriber,
    audio: &uv_core::AudioSamples,
    out: &mut Vec<TranscriptSnippet>,
) -> bool {
    let vad_segs = match vad.detect(audio, &VadOptions::default()) {
        Ok(segs) => segs,
        Err(err) => {
            tracing::warn!(error = %err, "VAD stage failed");
            return false;
        }
    };
    if vad_segs.is_empty() || audio.sample_rate_hz == 0 || audio.samples.is_empty() {
        return true;
    }

    // Merge nearby VAD segments (gap <= 1200ms) up to ~25s per chunk for coherent ASR decoding.
    let mut chunks: Vec<(TsMs, TsMs)> = Vec::new();
    for seg in vad_segs {
        let s = (seg.start_ms - 250).max(0);
        let e = seg.end_ms + 250;
        if let Some(last) = chunks.last_mut()
            && s - last.1 <= 1_200
            && (e - last.0) <= 25_000
        {
            last.1 = last.1.max(e);
        } else {
            chunks.push((s, e));
        }
    }

    let sr = audio.sample_rate_hz as i64;
    let total_samples = audio.samples.len();
    let cancel = CancelToken::new();
    let opts = TranscribeOptions::default();

    let mut all_ok = true;
    for (chunk_start_ms, chunk_end_ms) in chunks {
        let s_idx = ((chunk_start_ms * sr) / 1_000).clamp(0, total_samples as i64) as usize;
        let e_idx =
            ((chunk_end_ms * sr) / 1_000).clamp(s_idx as i64, total_samples as i64) as usize;
        if e_idx <= s_idx + (audio.sample_rate_hz as usize / 10) {
            continue;
        }
        let sub_audio = uv_core::AudioSamples {
            sample_rate_hz: audio.sample_rate_hz,
            samples: audio.samples[s_idx..e_idx].to_vec(),
        };
        match asr.transcribe(&sub_audio, &opts, &|_| {}, &cancel) {
            Ok(tx) => {
                let lang = Some(tx.lang.clone()).filter(|lang| !lang.trim().is_empty());
                let model_id = Some(asr.model_id().to_string());
                for seg in tx.segments {
                    let text = seg.text.trim();
                    if !text.is_empty() {
                        let next_id = (out.len() + 1) as i64;
                        let abs_start = chunk_start_ms + seg.start_ms.max(0);
                        let abs_end = (chunk_start_ms + seg.end_ms.max(seg.start_ms))
                            .min(chunk_end_ms.max(abs_start + 1));
                        out.push(TranscriptSnippet {
                            segment_id: next_id,
                            start_ms: abs_start,
                            end_ms: abs_end,
                            text: text.to_owned(),
                            lang: lang.clone(),
                            model_id: model_id.clone(),
                        });
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "ASR stage failed for chunk");
                all_ok = false;
            }
        }
    }
    all_ok
}

fn l2_normalize_vec(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        let inv = 1.0 / norm;
        for x in v {
            *x *= inv;
        }
    }
}

/// Maximum number of merge undo records kept in memory and published to the UI (F3.9).
const PERSON_MERGE_LOG_LIMIT: usize = 50;

/// True when `name` is the automatic `Pessoa <id>` label, i.e. the user never named that person.
///
/// Only automatic assignments are re-clustered by `ReclusterFaces`; a person the user named is
/// treated as confirmed identity and keeps its faces (F3.9).
fn is_auto_person_name(person: PersonId, name: &str) -> bool {
    let trimmed = name.trim();
    trimmed.is_empty() || trimmed == format!("Pessoa {person}")
}

/// Picks a free person name for a restored source person, suffixing only when the old name is taken.
fn unique_person_name(cat: &LibraryCatalog, wanted: &str, person: PersonId) -> String {
    let base = wanted.trim();
    let base = if base.is_empty() { "Pessoa" } else { base };
    let taken = |candidate: &str| {
        cat.people
            .iter()
            .any(|(other, name)| *other != person && name.trim().eq_ignore_ascii_case(candidate))
    };
    if !taken(base) {
        return base.to_owned();
    }
    for suffix in 2..1000 {
        let candidate = format!("{base} ({suffix})");
        if !taken(&candidate) {
            return candidate;
        }
    }
    format!("{base} ({person})")
}

/// Loads the most recent merge undo records of a DB library (F3.9).
fn load_person_merges(db: &DbHandle, limit: usize) -> Vec<PersonMergeRecord> {
    let result = db
        .read_conn()
        .and_then(|conn| PersonMergeRepo::list_recent(&conn, limit));
    match result {
        Ok(records) => records,
        Err(err) => {
            tracing::warn!(error = %err, "failed to load the person merge log");
            Vec::new()
        }
    }
}

fn prune_orphan_people(cat: &mut LibraryCatalog) -> bool {
    let mut used: HashSet<PersonId> = HashSet::new();
    for asset in &cat.assets {
        for &pid in &asset.people {
            used.insert(pid);
        }
        for f in &asset.face_entries {
            if let Some(pid) = f.person_id {
                used.insert(pid);
            }
        }
    }
    let before = cat.people.len();
    cat.people.retain(|pid, _| used.contains(pid));
    cat.people.len() != before
}

fn infer_legacy_feature_flags(asset: &mut CatalogAsset) {
    let legacy = |reason: &str| StageProvenance::legacy(reason);
    if asset.visual_vec_f32.is_some()
        && asset.stages.visual_embedding.status == StageStatus::Pending
    {
        asset.stages.visual_embedding = legacy("embedding legado sem proveniência");
    }
    if asset.ai_caption.is_some() && asset.stages.caption.status == StageStatus::Pending {
        asset.stages.caption = legacy("legenda legada sem proveniência");
    }
    if !asset.ai_tags.is_empty() && asset.stages.tags.status == StageStatus::Pending {
        asset.stages.tags = legacy("tags legadas sem proveniência");
    }
    if !asset.ocr_blocks.is_empty() && asset.stages.ocr.status == StageStatus::Pending {
        asset.stages.ocr = legacy("OCR legado sem proveniência");
    }
    if (!asset.face_entries.is_empty() || !asset.faces.is_empty())
        && asset.stages.faces.status == StageStatus::Pending
    {
        asset.stages.faces = legacy("rostos legados sem proveniência");
    }
    if !asset.transcript_segments.is_empty() && asset.stages.asr.status == StageStatus::Pending {
        asset.stages.asr = legacy("transcrição legada sem proveniência");
    }
    if !asset.scenes.is_empty() && asset.stages.scenes.status == StageStatus::Pending {
        asset.stages.scenes = legacy("cenas legadas sem proveniência");
    }

    if !asset.vlm_done && (asset.ai_caption.is_some() || asset.visual_vec_f32.is_some()) {
        asset.vlm_done = true;
    }
    if !asset.ocr_done && !asset.ocr_blocks.is_empty() {
        asset.ocr_done = true;
    }
    if !asset.faces_done && (!asset.face_entries.is_empty() || !asset.faces.is_empty()) {
        asset.faces_done = true;
    }
    if !asset.asr_done && !asset.transcript_segments.is_empty() {
        asset.asr_done = true;
    }
    if !asset.scenes_done && !asset.scenes.is_empty() {
        asset.scenes_done = true;
    }
}

fn sanitize_legacy_catalog_artifacts(cat: &mut LibraryCatalog) {
    let mut stripped_assets = 0usize;
    let mut legacy_changed = false;
    for asset in &mut cat.assets {
        let had_legacy = asset.stages.has_legacy();
        infer_legacy_feature_flags(asset);
        if !had_legacy && asset.stages.has_legacy() {
            legacy_changed = true;
        }
        if (asset.file_size_bytes == 0 || asset.modified_at_ms == 0)
            && asset.path.is_file()
            && let Ok(meta) = fs::metadata(&asset.path)
        {
            if asset.file_size_bytes == 0 {
                asset.file_size_bytes = meta.len();
            }
            if asset.modified_at_ms == 0 {
                asset.modified_at_ms = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_millis() as i64)
                    .unwrap_or(0);
            }
        }
        let before = asset.ocr_blocks.len();
        asset
            .ocr_blocks
            .retain(|b| !b.text.trim_start().starts_with("OCR-REGION-"));
        if asset.ocr_blocks.len() != before {
            stripped_assets += 1;
            rebuild_text_blob(asset, &cat.tags, &cat.people);
        }
    }
    for asset in &mut cat.detached_assets {
        infer_legacy_feature_flags(asset);
    }
    let pruned = prune_orphan_people(cat);
    if stripped_assets > 0 || pruned || legacy_changed {
        for asset in &mut cat.assets {
            rebuild_text_blob(asset, &cat.tags, &cat.people);
        }
    }
}

fn calculate_unused_cache_bytes(lib_dir: &Path, active_assets: &[CatalogAsset]) -> u64 {
    let cache_dir = lib_dir.join("cache");
    if !cache_dir.is_dir() {
        return 0;
    }
    let mut used_cache_rel_paths: HashSet<String> = HashSet::new();
    for asset in active_assets {
        if let Some(t256) = &asset.thumb_256_path {
            used_cache_rel_paths.insert(t256.replace('\\', "/"));
        }
        if let Some(t1024) = &asset.thumb_1024_path {
            used_cache_rel_paths.insert(t1024.replace('\\', "/"));
        }
    }

    let mut unused_bytes: u64 = 0;
    fn walk_cache_size(dir: &Path, base: &Path, used: &HashSet<String>, total_unused: &mut u64) {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    walk_cache_size(&p, base, used, total_unused);
                } else if p.is_file()
                    && let Ok(rel) = p.strip_prefix(base)
                {
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    if !used.contains(&rel_str)
                        && let Ok(meta) = entry.metadata()
                    {
                        *total_unused = total_unused.saturating_add(meta.len());
                    }
                }
            }
        }
    }

    walk_cache_size(
        &cache_dir,
        &cache_dir,
        &used_cache_rel_paths,
        &mut unused_bytes,
    );
    unused_bytes
}

fn move_assets_to_detached(
    assets: &mut Vec<CatalogAsset>,
    detached_assets: &mut Vec<CatalogAsset>,
    predicate: impl Fn(&CatalogAsset) -> bool,
) {
    let mut to_move = Vec::new();
    let mut remaining = Vec::with_capacity(assets.len());
    for a in assets.drain(..) {
        if predicate(&a) {
            to_move.push(a);
        } else {
            remaining.push(a);
        }
    }
    *assets = remaining;

    for item in to_move {
        if let Some(pos) = detached_assets.iter().position(|d| {
            d.path == item.path
                || (!d.content_hash.is_empty() && d.content_hash == item.content_hash)
        }) {
            detached_assets[pos] = item;
        } else {
            detached_assets.push(item);
        }
    }
}

fn restore_detached_assets_under_roots(
    roots: &[PathBuf],
    assets: &mut Vec<CatalogAsset>,
    detached_assets: &mut Vec<CatalogAsset>,
) -> usize {
    let mut restored_count = 0;
    let mut remaining_detached = Vec::new();

    for d in detached_assets.drain(..) {
        let is_under_root = roots.iter().any(|r| {
            let canon = r.canonicalize().unwrap_or_else(|_| r.clone());
            d.path.starts_with(r) || d.path.starts_with(&canon)
        });

        if is_under_root && d.path.is_file() {
            if let Some(pos) = assets.iter().position(|a| {
                a.path == d.path || (!a.content_hash.is_empty() && a.content_hash == d.content_hash)
            }) {
                assets[pos] = d;
            } else {
                assets.push(d);
            }
            restored_count += 1;
        } else {
            remaining_detached.push(d);
        }
    }

    *detached_assets = remaining_detached;
    restored_count
}

/// Quality gate and thresholds of one clustering pass (F3.9).
#[derive(Clone, Copy, Debug)]
struct FaceClusterParams {
    options: FaceReclusterOptions,
    /// `true` when a face without an embedding must be filtered out instead of becoming a person.
    require_embedding: bool,
}

impl FaceClusterParams {
    /// Incremental scan path: every detected face participates, grouped at the documented
    /// threshold. No quality gate here, so a scan never silently drops a face it just detected.
    fn for_scan() -> Self {
        Self {
            options: FaceReclusterOptions {
                min_quality: 0.0,
                min_bbox_side: 0.0,
                ..FaceReclusterOptions::default()
            },
            require_embedding: false,
        }
    }

    /// F3.9 batch command: only faces with a reliable identity enter clustering.
    fn for_batch(min_quality: f32) -> Self {
        Self {
            options: FaceReclusterOptions {
                min_quality,
                ..FaceReclusterOptions::default()
            },
            require_embedding: true,
        }
    }

    /// Whether `face` may enter the clustering input.
    ///
    /// The app face record has no blur score (`faces.blur_score` is written by `uv-ingest` but is
    /// not projected into `FaceSnippet`), so the quality gate is detector confidence + normalized
    /// bbox side + a usable embedding. `locked_person` faces always pass: the user pinned them.
    fn accepts(&self, face: &FaceSnippet) -> bool {
        if face.locked_person {
            return true;
        }
        if self.require_embedding && face.embedding.is_empty() {
            return false;
        }
        face.confidence >= self.options.min_quality
            && face.bbox[2] >= self.options.min_bbox_side
            && face.bbox[3] >= self.options.min_bbox_side
    }
}

fn cluster_faces_in_catalog(cat: &mut LibraryCatalog) {
    cluster_faces_in_catalog_with(cat, FaceClusterParams::for_scan());
}

fn cluster_faces_in_catalog_with(cat: &mut LibraryCatalog, params: FaceClusterParams) {
    const MAX_PROTOTYPES_PER_CLUSTER: usize = 5;

    struct PersonClusterModel {
        pid: PersonId,
        centroid: Vec<f32>,
        prototypes: Vec<Vec<f32>>,
        sum: Vec<f32>,
        count: usize,
    }

    let mut clusters: Vec<PersonClusterModel> = Vec::new();
    let mut pid_idx: HashMap<PersonId, usize> = HashMap::new();

    // 1. Initialize clusters with existing assignments (preserving locked faces & named people)
    for asset in &cat.assets {
        for f in &asset.face_entries {
            if let Some(pid) = f.person_id
                && !f.embedding.is_empty()
            {
                if let Some(&idx) = pid_idx.get(&pid) {
                    let c = &mut clusters[idx];
                    if c.sum.len() == f.embedding.len() {
                        for (s, &v) in c.sum.iter_mut().zip(&f.embedding) {
                            *s += v;
                        }
                        c.count += 1;
                        c.centroid = c.sum.clone();
                        l2_normalize_vec(&mut c.centroid);

                        let mut unit = f.embedding.clone();
                        l2_normalize_vec(&mut unit);
                        let max_sim = c
                            .prototypes
                            .iter()
                            .map(|p| cosine_similarity_f32(&unit, p).unwrap_or(0.0))
                            .fold(0.0_f32, f32::max);
                        if max_sim < 0.85 && c.prototypes.len() < MAX_PROTOTYPES_PER_CLUSTER {
                            c.prototypes.push(unit);
                        }
                    }
                } else {
                    let mut unit = f.embedding.clone();
                    l2_normalize_vec(&mut unit);
                    let idx = clusters.len();
                    clusters.push(PersonClusterModel {
                        pid,
                        centroid: unit.clone(),
                        prototypes: vec![unit],
                        sum: f.embedding.clone(),
                        count: 1,
                    });
                    pid_idx.insert(pid, idx);
                }
            }
        }
    }

    // 2. Assign unassigned, unlocked faces with pose-tolerant prototype matching
    for asset in &mut cat.assets {
        let mut person_set: Vec<PersonId> = Vec::new();
        for f in &mut asset.face_entries {
            if f.locked_person
                && let Some(pid) = f.person_id
            {
                if !person_set.contains(&pid) {
                    person_set.push(pid);
                }
                continue;
            }
            if let Some(pid) = f.person_id {
                if !person_set.contains(&pid) {
                    person_set.push(pid);
                }
                continue;
            }
            // F3.9: a low-quality face has no reliable identity, so it stays unassigned instead of
            // creating a person of its own. Pins and named assignments were handled above.
            if !params.accepts(f) {
                continue;
            }

            let mut matched_idx = None;
            let mut best_sim = params.options.grouping_threshold;

            if !f.embedding.is_empty() {
                let mut face_unit = f.embedding.clone();
                l2_normalize_vec(&mut face_unit);

                for (c_idx, c) in clusters.iter().enumerate() {
                    let sim_cent = cosine_similarity_f32(&face_unit, &c.centroid).unwrap_or(0.0);
                    let sim_proto = c
                        .prototypes
                        .iter()
                        .map(|p| cosine_similarity_f32(&face_unit, p).unwrap_or(0.0))
                        .fold(0.0_f32, f32::max);
                    let sim = sim_cent.max(sim_proto);

                    if sim >= best_sim {
                        best_sim = sim;
                        matched_idx = Some(c_idx);
                    }
                }
            }

            let pid = if let Some(c_idx) = matched_idx {
                let c = &mut clusters[c_idx];
                if c.sum.len() == f.embedding.len() {
                    for (s, &v) in c.sum.iter_mut().zip(&f.embedding) {
                        *s += v;
                    }
                    c.count += 1;
                    c.centroid = c.sum.clone();
                    l2_normalize_vec(&mut c.centroid);

                    let mut unit = f.embedding.clone();
                    l2_normalize_vec(&mut unit);
                    let max_sim = c
                        .prototypes
                        .iter()
                        .map(|p| cosine_similarity_f32(&unit, p).unwrap_or(0.0))
                        .fold(0.0_f32, f32::max);
                    if max_sim < 0.82 && c.prototypes.len() < MAX_PROTOTYPES_PER_CLUSTER {
                        c.prototypes.push(unit);
                    }
                }
                c.pid
            } else {
                let new_pid = cat.next_person_id;
                cat.next_person_id += 1;
                cat.people
                    .entry(new_pid)
                    .or_insert_with(|| format!("Pessoa {new_pid}"));

                if !f.embedding.is_empty() {
                    let mut unit = f.embedding.clone();
                    l2_normalize_vec(&mut unit);
                    let c_idx = clusters.len();
                    clusters.push(PersonClusterModel {
                        pid: new_pid,
                        centroid: unit.clone(),
                        prototypes: vec![unit],
                        sum: f.embedding.clone(),
                        count: 1,
                    });
                    pid_idx.insert(new_pid, c_idx);
                }
                new_pid
            };

            f.person_id = Some(pid);
            if !person_set.contains(&pid) {
                person_set.push(pid);
            }
        }

        asset.people.clear();
        for pid in person_set {
            if !asset.people.contains(&pid) {
                asset.people.push(pid);
            }
        }
    }
    prune_orphan_people(cat);
}

fn compute_person_merge_suggestions(
    cat: &LibraryCatalog,
) -> HashMap<PersonId, Vec<SimilarPersonSuggestion>> {
    struct CentroidInfo {
        pid: PersonId,
        name: String,
        centroid: Vec<f32>,
    }

    let mut centroids: Vec<CentroidInfo> = Vec::new();
    for (&pid, name) in &cat.people {
        let mut sum = Vec::new();
        let mut count = 0usize;
        for asset in &cat.assets {
            for f in &asset.face_entries {
                if f.person_id == Some(pid) && !f.embedding.is_empty() {
                    if sum.is_empty() {
                        sum = f.embedding.clone();
                    } else if sum.len() == f.embedding.len() {
                        for (s, &v) in sum.iter_mut().zip(&f.embedding) {
                            *s += v;
                        }
                    }
                    count += 1;
                }
            }
        }
        if count > 0 && !sum.is_empty() {
            l2_normalize_vec(&mut sum);
            centroids.push(CentroidInfo {
                pid,
                name: name.clone(),
                centroid: sum,
            });
        }
    }

    let mut suggestions: HashMap<PersonId, Vec<SimilarPersonSuggestion>> = HashMap::new();
    for (i, c1) in centroids.iter().enumerate() {
        for c2 in centroids.iter().skip(i + 1) {
            // F3.9: suggestions are confirmation-only and destructive to apply, so the bar is
            // higher than the grouping threshold. Nothing is merged here.
            if let Ok(sim) = cosine_similarity_f32(&c1.centroid, &c2.centroid)
                && (FACE_CLUSTER_SUGGESTION_THRESHOLD..0.999).contains(&sim)
            {
                suggestions
                    .entry(c1.pid)
                    .or_default()
                    .push(SimilarPersonSuggestion {
                        person_id: c2.pid,
                        name: c2.name.clone(),
                        similarity: sim,
                    });
                suggestions
                    .entry(c2.pid)
                    .or_default()
                    .push(SimilarPersonSuggestion {
                        person_id: c1.pid,
                        name: c1.name.clone(),
                        similarity: sim,
                    });
            }
        }
    }

    for list in suggestions.values_mut() {
        list.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
    }

    suggestions
}

fn compute_asset_quality_score(asset: &CatalogAsset) -> f32 {
    let px = f32::from((asset.width.unwrap_or(640)).min(8000) as u16)
        * f32::from((asset.height.unwrap_or(480)).min(8000) as u16);
    let res_score = (px / (1920.0 * 1080.0)).min(2.0);
    let face_conf = asset
        .face_entries
        .iter()
        .map(|f| f.confidence)
        .fold(0.0f32, f32::max);
    let fav_bonus = if asset.favorite { 1.0 } else { 0.0 };
    res_score + face_conf + (asset.rating as f32) * 0.3 + fav_bonus
}

fn find_duplicates_and_best_shots(cat: &mut LibraryCatalog, choices: &[DuplicateGroupChoice]) {
    let n = cat.assets.len();
    for a in &mut cat.assets {
        a.duplicate_group = None;
        a.is_best_shot = false;
        a.best_shot_score = compute_asset_quality_score(a);
    }

    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn unite(p: &mut [usize], a: usize, b: usize) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            p[rb] = ra;
        }
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let exact = !cat.assets[i].content_hash.is_empty()
                && cat.assets[i].content_hash == cat.assets[j].content_hash;
            let near_phash = match (cat.assets[i].phash, cat.assets[j].phash) {
                (Some(a), Some(b)) => hamming_distance_i64(a, b) <= 6,
                _ => false,
            };
            if exact || near_phash {
                unite(&mut parent, i, j);
            }
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(i);
    }

    let mut gnum = 1usize;
    for (_, members) in groups {
        if members.len() < 2 {
            continue;
        }
        let exact = members
            .windows(2)
            .all(|w| cat.assets[w[0]].content_hash == cat.assets[w[1]].content_hash);
        let label = if exact {
            format!("dup-exact-{gnum}")
        } else {
            format!("dup-near-{gnum}")
        };
        gnum += 1;

        // F5.12: a persisted "manter melhor" wins over the quality score, so the user's choice
        // survives a rescan that recomputes the groups.
        let ids: Vec<AssetId> = members.iter().map(|idx| cat.assets[*idx].id).collect();
        let signature = duplicate_group_signature(&ids);
        let chosen_best = choices
            .iter()
            .find(|choice| choice.signature == signature)
            .and_then(|choice| choice.best_asset_id)
            .filter(|best| ids.contains(best));
        let best_idx = chosen_best
            .and_then(|best| {
                members
                    .iter()
                    .copied()
                    .find(|idx| cat.assets[*idx].id == best)
            })
            .or_else(|| {
                members.iter().copied().max_by(|&a, &b| {
                    cat.assets[a]
                        .best_shot_score
                        .total_cmp(&cat.assets[b].best_shot_score)
                })
            });
        for &idx in &members {
            cat.assets[idx].duplicate_group = Some(label.clone());
            cat.assets[idx].is_best_shot = Some(idx) == best_idx;
        }
    }
}

fn build_person_views(cat: &LibraryCatalog) -> Vec<PersonClusterView> {
    struct Accum {
        face_count: usize,
        asset_ids: Vec<AssetId>,
        best_cover_score: f32,
        cover_asset_id: Option<AssetId>,
        cover_thumb_path: Option<String>,
        cover_face_bbox: Option<[f32; 4]>,
    }

    let mut map: HashMap<PersonId, Accum> = HashMap::new();
    for asset in &cat.assets {
        let thumb_path = asset
            .thumb_1024_path
            .as_ref()
            .or(asset.thumb_256_path.as_ref())
            .cloned();
        for &pid in &asset.people {
            let entry = map.entry(pid).or_insert(Accum {
                face_count: 0,
                asset_ids: Vec::new(),
                best_cover_score: -1.0,
                cover_asset_id: None,
                cover_thumb_path: None,
                cover_face_bbox: None,
            });
            let matching_faces: Vec<&FaceSnippet> = asset
                .face_entries
                .iter()
                .filter(|f| f.person_id == Some(pid))
                .collect();
            entry.face_count += matching_faces.len().max(1);
            if !entry.asset_ids.contains(&asset.id) {
                entry.asset_ids.push(asset.id);
            }
            for f in &matching_faces {
                let area = (f.bbox[2].max(0.01) * f.bbox[3].max(0.01)).sqrt();
                let thumb_bonus = if thumb_path.is_some() { 1.0 } else { 0.01 };
                let score = area * (f.confidence + 0.1) * thumb_bonus;
                if score > entry.best_cover_score {
                    entry.best_cover_score = score;
                    entry.cover_asset_id = Some(asset.id);
                    entry.cover_thumb_path = thumb_path.clone();
                    entry.cover_face_bbox = Some(f.bbox);
                }
            }
            if entry.cover_asset_id.is_none() {
                entry.cover_asset_id = Some(asset.id);
                entry.cover_thumb_path = thumb_path.clone();
            }
        }
    }

    let merge_suggestions = compute_person_merge_suggestions(cat);
    let mut views: Vec<PersonClusterView> = map
        .into_iter()
        .filter(|(_, acc)| acc.face_count > 0 && !acc.asset_ids.is_empty())
        .map(|(pid, acc)| PersonClusterView {
            person_id: pid,
            name: cat
                .people
                .get(&pid)
                .cloned()
                .unwrap_or_else(|| format!("Pessoa {pid}")),
            face_count: acc.face_count,
            asset_ids: acc.asset_ids,
            cover_asset_id: acc.cover_asset_id,
            cover_thumb_path: acc.cover_thumb_path,
            cover_face_bbox: acc.cover_face_bbox,
            suggested_merges: merge_suggestions.get(&pid).cloned().unwrap_or_default(),
        })
        .collect();
    views.sort_by(|a, b| {
        b.face_count
            .cmp(&a.face_count)
            .then(a.person_id.cmp(&b.person_id))
    });
    views
}

/// File holding the persisted duplicate decisions of a library (F5.12).
const DUPLICATE_CHOICES_FILE: &str = "duplicate_choices.json";

fn duplicate_choices_path(dir: &Path) -> PathBuf {
    dir.join(DUPLICATE_CHOICES_FILE)
}

fn load_duplicate_choices(dir: &Path) -> Vec<DuplicateGroupChoice> {
    let path = duplicate_choices_path(dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_else(|error| {
        tracing::warn!(
            path = %path.display(),
            error = %error,
            "invalid duplicate choices file; starting without decisions"
        );
        Vec::new()
    })
}

fn save_duplicate_choices(dir: &Path, choices: &[DuplicateGroupChoice]) -> Result<(), UvError> {
    write_json_atomic(&duplicate_choices_path(dir), &choices)
}

/// Stable identity of a duplicate group: its sorted asset ids (F5.12).
///
/// The display `group_id` (`dup-exact-1`, ...) depends on the hash-map iteration order of each
/// duplicate pass, so it cannot key a persisted decision. The sorted ids are stable as long as the
/// group has the same members.
#[must_use]
/// Case-insensitive path comparison on Windows, exact elsewhere.
fn same_local_path(a: &Path, b: &Path) -> bool {
    let a = normalize_local_path(a);
    let b = normalize_local_path(b);
    if cfg!(windows) {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    } else {
        a == b
    }
}

/// Compact byte count for the dry-run preview (`1,2 GB`).
fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

pub fn duplicate_group_signature(ids: &[AssetId]) -> String {
    let mut sorted: Vec<AssetId> = ids.to_vec();
    sorted.sort_unstable();
    sorted
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("-")
}

fn build_duplicate_views(
    cat: &LibraryCatalog,
    choices: &[DuplicateGroupChoice],
) -> Vec<DuplicateGroupView> {
    let mut map: HashMap<String, Vec<&CatalogAsset>> = HashMap::new();
    for a in &cat.assets {
        if let Some(gid) = &a.duplicate_group {
            map.entry(gid.clone()).or_default().push(a);
        }
    }
    let mut out: Vec<DuplicateGroupView> = map
        .into_iter()
        .map(|(gid, list)| {
            let is_exact = gid.starts_with("dup-exact-");
            let asset_ids: Vec<AssetId> = list.iter().map(|a| a.id).collect();
            let signature = duplicate_group_signature(&asset_ids);
            let choice = choices.iter().find(|c| c.signature == signature);
            let best_asset_id = choice
                .and_then(|c| c.best_asset_id)
                .filter(|best| asset_ids.contains(best))
                .or_else(|| list.iter().find(|a| a.is_best_shot).map(|a| a.id));
            DuplicateGroupView {
                group_id: gid,
                signature,
                is_exact,
                asset_ids,
                best_asset_id,
                ignored: choice.is_some_and(|c| c.ignored),
            }
        })
        .collect();
    out.sort_by(|a, b| {
        a.ignored
            .cmp(&b.ignored)
            .then_with(|| a.group_id.cmp(&b.group_id))
    });
    out
}

fn build_asset_text_blob(
    asset: &CatalogAsset,
    tags: &HashMap<TagId, String>,
    people: &HashMap<PersonId, String>,
) -> String {
    // File names and paths are not semantic evidence. They get a separate, low-weight
    // lexical bonus in `search` instead of contaminating the catalog blob.
    let mut parts = Vec::new();
    if asset.stages.caption.is_done()
        && let Some(cap) = &asset.ai_caption
    {
        parts.push(cap.clone());
    }
    if asset.stages.tags.is_done() {
        parts.extend(asset.ai_tags.iter().cloned());
    }
    if let Some(make) = &asset.camera_make {
        parts.push(make.clone());
    }
    if let Some(model) = &asset.camera_model {
        parts.push(model.clone());
    }
    for tid in &asset.tags {
        if let Some(t) = tags.get(tid) {
            parts.push(t.clone());
        }
    }
    for pid in &asset.people {
        if let Some(p) = people.get(pid) {
            parts.push(p.clone());
        }
    }
    if asset.stages.scenes.is_done() {
        for sc in &asset.scenes {
            if let Some(c) = &sc.caption {
                parts.push(c.clone());
            }
        }
    }
    if asset.stages.asr.is_done() {
        for seg in &asset.transcript_segments {
            parts.push(seg.text.clone());
        }
    }
    if asset.stages.ocr.is_done() {
        for blk in &asset.ocr_blocks {
            parts.push(blk.text.clone());
        }
    }
    normalize_ptbr(&parts.join(" "))
}

fn rebuild_text_blob(
    asset: &mut CatalogAsset,
    tags: &HashMap<TagId, String>,
    people: &HashMap<PersonId, String>,
) {
    asset.text_blob = build_asset_text_blob(asset, tags, people);
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// One scored similar-media candidate before it becomes a [`Moment`] (F5.9).
struct SimilarHit {
    asset: AssetId,
    score: f32,
    ts_ms: Option<TsMs>,
}

/// DB-mode "buscar similares": real kNN through [`SqliteVecIndex`] (F5.9).
///
/// The source vector is taken from the catalog when the asset already carries a verified
/// embedding (the DB loader keeps them in memory), and otherwise read back from `vec_visual` so a
/// video whose vectors live on scene rows still works. `knn_with_full_query` uses the resident
/// F2.7 `fp16` matrix when available and the F2.15/F2.19 SQL fallback otherwise. The source asset
/// is excluded from the results by catalog id and by DB id, so its own scene rows can never leak
/// back into the list.
fn search_similar_db(
    index: &SqliteVecIndex,
    cat: &LibraryCatalog,
    id_map: &HashMap<AssetId, AssetId>,
    source: &CatalogAsset,
    limit: usize,
) -> Result<(Vec<Moment>, usize, Option<String>), UvError> {
    // The visual space is versioned: kNN must query the same model id the app writes, never an
    // arbitrary stage string (mixing spaces would compare incompatible vectors).
    let model_id = model_ids::EMBED_GEMMA2_VISION.as_str();
    let source_db_id = id_map
        .iter()
        .find_map(|(db_id, catalog_id)| (*catalog_id == source.id).then_some(*db_id))
        .unwrap_or(source.id);

    let catalog_vector = source
        .visual_vec_f32
        .as_deref()
        .filter(|vector| !vector.is_empty() && source.stages.visual_embedding.is_done());
    let query = match catalog_vector {
        Some(vector) => vector.to_vec(),
        None => match load_similar_source_vector(index, source_db_id, model_id)? {
            Some(vector) => vector,
            None => {
                return Ok((Vec::new(), 0, Some(no_similar_vector_warning(source))));
            }
        },
    };
    if query.is_empty() {
        return Ok((Vec::new(), 0, Some(no_similar_vector_warning(source))));
    }

    let dim = query.len();
    let query_bytes: Vec<u8> = query.iter().flat_map(|value| value.to_le_bytes()).collect();
    let k = limit.saturating_mul(4).clamp(50, 20_000);
    let neighbors = index.knn_with_full_query(
        &KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &query_bytes,
            dim,
            k,
            filter: None,
        },
        Some(&query),
    )?;
    if neighbors.is_empty() {
        return Ok((Vec::new(), 0, Some(no_similar_candidates_warning())));
    }

    let rowids: Vec<i64> = neighbors
        .iter()
        .map(|neighbor| neighbor.vec_rowid)
        .collect();
    let targets = index.with_conn(|conn| load_similar_vec_targets(conn, &rowids))?;
    let mut best: HashMap<AssetId, SimilarHit> = HashMap::new();
    for neighbor in neighbors {
        let Some((db_asset, ts_ms)) = targets.get(&neighbor.vec_rowid).copied() else {
            continue;
        };
        if db_asset == source_db_id {
            continue;
        }
        let catalog_id = id_map.get(&db_asset).copied().unwrap_or(db_asset);
        if catalog_id == source.id {
            continue;
        }
        let score = (1.0 - neighbor.distance).clamp(0.0, 1.0);
        let hit = SimilarHit {
            asset: catalog_id,
            score,
            ts_ms,
        };
        match best.get_mut(&catalog_id) {
            Some(existing) if score > existing.score => *existing = hit,
            Some(_) => {}
            None => {
                best.insert(catalog_id, hit);
            }
        }
    }
    if best.is_empty() {
        return Ok((Vec::new(), 0, Some(no_similar_candidates_warning())));
    }

    let by_id: HashMap<AssetId, &CatalogAsset> = cat
        .assets
        .iter()
        .chain(cat.detached_assets.iter())
        .map(|asset| (asset.id, asset))
        .collect();
    let mut hits: Vec<SimilarHit> = best.into_values().collect();
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.asset.cmp(&b.asset))
    });
    let total = hits.len();
    let items = hits
        .into_iter()
        .take(limit)
        .filter_map(|hit| {
            by_id
                .get(&hit.asset)
                .map(|asset| similar_moment(asset, hit.score, hit.ts_ms))
        })
        .collect();
    Ok((items, total, None))
}

/// JSON-only fallback for "buscar similares": cosine over in-memory verified vectors (F5.9).
fn search_similar_json(
    cat: &LibraryCatalog,
    source: &CatalogAsset,
    limit: usize,
) -> Result<(Vec<Moment>, usize, Option<String>), UvError> {
    let query = source
        .visual_vec_f32
        .as_deref()
        .filter(|vector| !vector.is_empty() && source.stages.visual_embedding.is_done());
    let Some(query) = query else {
        return Ok((Vec::new(), 0, Some(no_similar_vector_warning(source))));
    };

    let mut scored: Vec<(&CatalogAsset, f32)> = Vec::new();
    for candidate in cat.assets.iter().chain(cat.detached_assets.iter()) {
        if candidate.id == source.id || !candidate.stages.visual_embedding.is_done() {
            continue;
        }
        let Some(vector) = candidate.visual_vec_f32.as_deref() else {
            continue;
        };
        if vector.len() != query.len() {
            continue;
        }
        if let Ok(score) = cosine_similarity_f32(query, vector) {
            scored.push((candidate, score));
        }
    }
    if scored.is_empty() {
        return Ok((Vec::new(), 0, Some(no_similar_candidates_warning())));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.id.cmp(&b.0.id)));
    let total = scored.len();
    let items = scored
        .into_iter()
        .take(limit)
        .map(|(candidate, score)| similar_moment(candidate, score, None))
        .collect();
    Ok((items, total, None))
}

/// Reads the source asset's own visual vector from `library.db` when the catalog has none (F5.9).
fn load_similar_source_vector(
    index: &SqliteVecIndex,
    db_asset_id: AssetId,
    model_id: &str,
) -> Result<Option<Vec<f32>>, UvError> {
    index.with_conn(|conn| {
        let row: Option<(i64, Vec<u8>)> = conn
            .query_row(
                "
                SELECT m.dim, v.embedding
                FROM vec_map m
                JOIN vec_visual v ON v.rowid = m.vec_rowid
                WHERE m.space = ?1 AND m.model_id = ?2 AND m.asset_id = ?3
                ORDER BY m.vec_rowid
                LIMIT 1
                ",
                params![Space::Visual.as_str(), model_id, db_asset_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .map_db()?;
        let Some((dim, bytes)) = row else {
            return Ok(None);
        };
        let dim = usize::try_from(dim.max(0)).unwrap_or(usize::MAX);
        if dim == 0 {
            return Ok(None);
        }
        let vector = decode_similar_vector(&bytes, dim);
        Ok(vector)
    })
}

/// `vec_rowid -> (asset_id, ts_ms)` for the kNN result rows (F5.9).
fn load_similar_vec_targets(
    conn: &Connection,
    rowids: &[i64],
) -> Result<HashMap<i64, (AssetId, Option<TsMs>)>, UvError> {
    let mut map = HashMap::with_capacity(rowids.len());
    let mut stmt = conn
        .prepare("SELECT asset_id, ts_ms FROM vec_map WHERE space = ?1 AND vec_rowid = ?2")
        .map_db()?;
    for &rowid in rowids {
        let row: Option<(AssetId, Option<TsMs>)> = stmt
            .query_row(params![Space::Visual.as_str(), rowid], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .optional()
            .map_db()?;
        if let Some(row) = row {
            map.insert(rowid, row);
        }
    }
    Ok(map)
}

/// Decodes a stored visual `BLOB` by byte length (`i8`, `f16` or `f32`), like the index does.
fn decode_similar_vector(bytes: &[u8], dim: usize) -> Option<Vec<f32>> {
    if dim == 0 {
        return None;
    }
    if dim.checked_mul(4) == Some(bytes.len()) {
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect(),
        )
    } else if dim.checked_mul(2) == Some(bytes.len()) {
        Some(uv_index::decode_f16_bytes(bytes))
    } else if bytes.len() == dim {
        Some(bytes.iter().map(|value| f32::from(*value as i8)).collect())
    } else {
        None
    }
}

/// Builds the [`Moment`] of one similar-media hit (F5.9).
fn similar_moment(asset: &CatalogAsset, score: f32, ts_ms: Option<TsMs>) -> Moment {
    Moment {
        asset: asset.id,
        kind: asset.kind,
        start_ms: ts_ms,
        end_ms: ts_ms,
        score,
        evidence: vec![Evidence::Visual {
            score,
            scene: None,
            ts_ms,
        }],
        thumbnail: asset
            .thumb_256_path
            .clone()
            .or_else(|| asset.thumb_1024_path.clone()),
    }
}

fn no_similar_vector_warning(source: &CatalogAsset) -> String {
    format!(
        "Buscar similares: \"{}\" não tem embedding visual verificável. Indexe ou reprocesse a mídia com o modelo visual.",
        source.file_name
    )
}

fn no_similar_candidates_warning() -> String {
    "Buscar similares: nenhuma outra mídia desta biblioteca tem embedding visual verificável."
        .to_owned()
}

/// Builds the `Moment` for one custom-tag hit (F3.4).
///
/// The `custom_tag` metadata chip makes it explicit in the inspector that the hit came from a
/// saved query, not from a real tag.
fn custom_tag_moment(
    asset: &CatalogAsset,
    catalog_id: AssetId,
    tag: &str,
    score: f32,
    scene: Option<SceneId>,
    ts_ms: Option<TsMs>,
) -> Moment {
    Moment {
        asset: catalog_id,
        kind: asset.kind,
        start_ms: ts_ms,
        end_ms: ts_ms,
        score,
        evidence: vec![
            Evidence::Visual {
                score,
                scene,
                ts_ms,
            },
            Evidence::Meta {
                label: "custom_tag".to_owned(),
                value: tag.to_owned(),
            },
        ],
        thumbnail: asset.thumb_256_path.clone(),
    }
}

/// Cosine between the tag text and one asset's visual vector in JSON mode (F3.4).
///
/// The `EMBEDDING_SEARCH_DIM` window is preferred whenever both sides have it, mirroring the DB
/// fallback (which truncates stored `f32[768]` rows to the query's `256d`). Full vectors are only
/// compared whole for short/legacy vectors.
fn custom_tag_visual_score(query_full: &[f32], query_search: &[f32], asset: &[f32]) -> Option<f32> {
    if query_full.is_empty() || query_search.is_empty() || asset.is_empty() {
        return None;
    }
    let search_dim = uv_core::EMBEDDING_SEARCH_DIM;
    let score = if asset.len() >= search_dim && query_search.len() >= search_dim {
        cosine_similarity_f32(&query_search[..search_dim], &asset[..search_dim]).ok()?
    } else if asset.len() == query_full.len() {
        cosine_similarity_f32(query_full, asset).ok()?
    } else if asset.len() == query_search.len() {
        cosine_similarity_f32(query_search, asset).ok()?
    } else if asset.len() <= query_full.len() {
        cosine_similarity_f32(&query_full[..asset.len()], asset).ok()?
    } else {
        return None;
    };
    Some(score.clamp(-1.0, 1.0))
}

/// Stable id for a custom tag, derived from its name (F3.4).
fn custom_tag_slug(name: &str) -> String {
    let mut slug = String::new();
    for ch in name.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                slug.push(lower);
            }
        } else if !slug.is_empty() && !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug = slug.trim_matches('-').to_owned();
    if slug.is_empty() {
        "tag".to_owned()
    } else {
        slug
    }
}

/// Unique custom-tag id for `name`, suffixing `.2`, `.3`, ... on collisions.
fn unique_custom_tag_id(existing: &[CustomTag], name: &str) -> String {
    let base = format!("ctag.{}", custom_tag_slug(name));
    if !existing.iter().any(|tag| tag.id == base) {
        return base;
    }
    for suffix in 2..=9_999 {
        let candidate = format!("{base}.{suffix}");
        if !existing.iter().any(|tag| tag.id == candidate) {
            return candidate;
        }
    }
    format!("{base}.{}", now_ms())
}

/// Returns the `.xmp` sidecar path for a media file (`photo.jpg` -> `photo.jpg.xmp`).
pub fn sidecar_xmp_path(media_path: &Path) -> PathBuf {
    let mut os = media_path.as_os_str().to_os_string();
    os.push(".xmp");
    PathBuf::from(os)
}

/// Namespace marker that identifies a sidecar written by this app (F5.8).
///
/// Only a sidecar that carries this marker is rewritten in place: a `.xmp` owned by another tool
/// (Lightroom, darktable, ...) is preserved untouched.
pub const XMP_NAMESPACE_MARKER: &str = "https://ultravision.local/ns/1.0/";

/// Result of writing one XMP sidecar (F5.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XmpSidecarOutcome {
    /// The sidecar was created or updated with the rendered payload.
    Written,
    /// The sidecar already held exactly this payload; nothing was rewritten.
    Unchanged,
    /// The file exists but belongs to another tool, so it was left untouched.
    PreservedExternal,
}

/// Caption that may be exported to XMP: only a verified (`done`) caption is real (F5.8).
#[must_use]
pub fn xmp_caption(asset: &CatalogAsset) -> Option<&str> {
    if !asset.stages.caption.is_done() {
        return None;
    }
    asset
        .ai_caption
        .as_deref()
        .map(str::trim)
        .filter(|caption| !caption.is_empty())
}

/// Writes `xml` to `path` without ever clobbering another tool's sidecar (F5.8).
///
/// - A missing file is written atomically (temporary sibling + `sync_all` + rename).
/// - A file carrying [`XMP_NAMESPACE_MARKER`] is updated in place, and only when its bytes differ
///   (idempotent re-export).
/// - Any other existing file is reported as [`XmpSidecarOutcome::PreservedExternal`] and is not
///   touched, so user metadata written by another application survives the export.
pub fn write_xmp_sidecar(path: &Path, xml: &str) -> Result<XmpSidecarOutcome, UvError> {
    if path.is_file() {
        let existing = fs::read_to_string(path).map_err(|error| {
            UvError::Platform(format!("read XMP sidecar {}: {error}", path.display()))
        })?;
        if !existing.contains(XMP_NAMESPACE_MARKER) {
            return Ok(XmpSidecarOutcome::PreservedExternal);
        }
        if existing == xml {
            return Ok(XmpSidecarOutcome::Unchanged);
        }
    }
    write_xmp_atomic(path, xml)?;
    Ok(XmpSidecarOutcome::Written)
}

/// Atomic sibling write used by [`write_xmp_sidecar`].
fn write_xmp_atomic(path: &Path, xml: &str) -> Result<(), UvError> {
    use std::io::Write;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);
    let result = (|| -> Result<(), UvError> {
        let mut file = fs::File::create(&tmp)?;
        file.write_all(xml.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Renders an Adobe XMP RDF XML sidecar payload on demand (Spec Section 3.4: never mutates originals).
///
/// Only fields the catalog really holds are written (F5.8): rating, favorite, media kind, GPS,
/// the verified AI caption, the manual tags, the AI tags and the named people. The file name is
/// never used as a caption. Manual tags are the `dc:subject` entries; AI tags also appear there
/// and are repeated in `ultravision:AiTags`, so a consumer can tell evidence from user data.
pub fn render_xmp_sidecar(
    asset: &CatalogAsset,
    tags: &HashMap<TagId, String>,
    people: &HashMap<PersonId, String>,
) -> String {
    let mut subjects: Vec<String> = Vec::new();
    let mut push_subject = |name: &str| {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        if !subjects
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(name))
        {
            subjects.push(name.to_owned());
        }
    };
    for tid in &asset.tags {
        if let Some(name) = tags.get(tid) {
            push_subject(name);
        }
    }
    for name in &asset.ai_tags {
        push_subject(name);
    }

    let mut subject_bag = String::new();
    for name in &subjects {
        subject_bag.push_str(&format!(
            "          <rdf:li>{}</rdf:li>\n",
            xml_escape(name)
        ));
    }
    let mut ai_bag = String::new();
    for name in &asset.ai_tags {
        let name = name.trim();
        if !name.is_empty() {
            ai_bag.push_str(&format!(
                "          <rdf:li>{}</rdf:li>\n",
                xml_escape(name)
            ));
        }
    }
    let mut person_bag = String::new();
    for pid in &asset.people {
        if let Some(name) = people.get(pid) {
            let name = name.trim();
            if !name.is_empty() {
                person_bag.push_str(&format!(
                    "          <rdf:li>{}</rdf:li>\n",
                    xml_escape(name)
                ));
            }
        }
    }
    let gps_xml = match (asset.gps_lat, asset.gps_lon) {
        (Some(lat), Some(lon)) => format!(
            "      <exif:GPSLatitude>{lat:.6}</exif:GPSLatitude>\n      <exif:GPSLongitude>{lon:.6}</exif:GPSLongitude>\n"
        ),
        _ => String::new(),
    };
    let subject_xml = if subject_bag.is_empty() {
        String::new()
    } else {
        format!(
            "      <dc:subject>\n        <rdf:Bag>\n{subject_bag}        </rdf:Bag>\n      </dc:subject>\n"
        )
    };
    let ai_xml = if ai_bag.is_empty() {
        String::new()
    } else {
        format!(
            "      <ultravision:AiTags>\n        <rdf:Bag>\n{ai_bag}        </rdf:Bag>\n      </ultravision:AiTags>\n"
        )
    };
    let person_xml = if person_bag.is_empty() {
        String::new()
    } else {
        format!(
            "      <Iptc4xmpExt:PersonInImage>\n        <rdf:Bag>\n{person_bag}        </rdf:Bag>\n      </Iptc4xmpExt:PersonInImage>\n"
        )
    };
    let caption_xml = xmp_caption(asset).map_or_else(String::new, |caption| {
        format!(
            "      <dc:description>\n        <rdf:Alt>\n          <rdf:li xml:lang=\"x-default\">{}</rdf:li>\n        </rdf:Alt>\n      </dc:description>\n",
            xml_escape(caption)
        )
    });

    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
    <rdf:Description rdf:about=\"\"\n\
      xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
      xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n\
      xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"\n\
      xmlns:Iptc4xmpExt=\"http://iptc.org/std/Iptc4xmpExt/2008-02-29/\"\n\
      xmlns:ultravision=\"{marker}\">\n\
      <xmp:Rating>{rating}</xmp:Rating>\n\
      <ultravision:Favorite>{fav}</ultravision:Favorite>\n\
      <ultravision:Kind>{kind}</ultravision:Kind>\n\
{gps_xml}\
{caption_xml}\
{subject_xml}\
{ai_xml}\
{person_xml}\
    </rdf:Description>\n\
  </rdf:RDF>\n\
</x:xmpmeta>\n\
<?xpacket end=\"w\"?>\n",
        marker = XMP_NAMESPACE_MARKER,
        rating = asset.rating,
        fav = asset.favorite,
        kind = asset.kind.as_str(),
    )
}

fn xml_escape(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn matches_filters(
    asset: &CatalogAsset,
    req_filter: &uv_core::AssetFilter,
    plan_filter: &uv_core::AssetFilter,
) -> bool {
    let min_rating = req_filter.min_rating.or(plan_filter.min_rating);
    if let Some(min_r) = min_rating
        && asset.rating < min_r
    {
        return false;
    }
    if (req_filter.favorite_only || plan_filter.favorite_only) && !asset.favorite {
        return false;
    }
    if req_filter.has_speech == Some(true) && asset.transcript_segments.is_empty() {
        return false;
    }
    if req_filter.has_text == Some(true) && asset.ocr_blocks.is_empty() {
        return false;
    }
    if let Some(kinds) = req_filter.kinds.as_ref().or(plan_filter.kinds.as_ref())
        && !kinds.is_empty()
        && !kinds.contains(&asset.kind)
    {
        return false;
    }
    for tid in req_filter.tags.iter().chain(plan_filter.tags.iter()) {
        if !asset.tags.contains(tid) {
            return false;
        }
    }
    for pid in req_filter.people.iter().chain(plan_filter.people.iter()) {
        if !asset.people.contains(pid) {
            return false;
        }
    }
    // F3.8: the query token wins over the app-level default; unscored assets are "not adult".
    if let Some(adult) = plan_filter.adult.or(req_filter.adult)
        && uv_ml::is_adult_score(asset.adult_score) != adult
    {
        return false;
    }
    true
}

fn compute_counts(cat: &LibraryCatalog) -> LibraryCounts {
    let mut counts = LibraryCounts {
        total_assets: cat.assets.len() as u64,
        ..LibraryCounts::default()
    };
    for a in &cat.assets {
        match a.kind {
            AssetKind::Photo => counts.photos += 1,
            AssetKind::Video => counts.videos += 1,
            AssetKind::Audio => counts.audios += 1,
            AssetKind::Other => {}
        }
    }
    counts
}

fn eval_feedback_view(record: EvalFeedbackRecord) -> EvalFeedbackView {
    let terms = record
        .terms_json
        .as_deref()
        .and_then(|raw| serde_json::from_str::<Vec<String>>(raw).ok())
        .unwrap_or_default();
    EvalFeedbackView {
        query: record.query_text,
        query_norm: record.query_norm,
        asset: record.asset_id,
        grade: record.grade,
        verdict: EvalFeedbackVerdict::from_db(&record.verdict)
            .unwrap_or(EvalFeedbackVerdict::Graded),
        terms,
        context: record.context,
        search_mode: record.search_mode,
        updated_at_ms: record.updated_at_ms,
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod policy_tests {
    use super::*;

    #[test]
    fn adult_filter_and_discrete_mode_are_off_by_default() {
        let settings = RuntimeSettings::default();
        assert!(
            !settings.adult_filter_default,
            "the adult filter is opt-in and must be off by default"
        );
        assert!(
            !settings.discrete_mode,
            "discrete mode is presentation-only and must be off by default"
        );

        // Round-tripping the settings keeps both flags off (the UI persists them).
        let json = serde_json::to_string(&settings).expect("serialize settings");
        let parsed: RuntimeSettings = serde_json::from_str(&json).expect("deserialize settings");
        assert!(!parsed.adult_filter_default);
        assert!(!parsed.discrete_mode);
    }

    #[test]
    fn real_caption_text_prefers_real_output_and_never_synthesizes() {
        let mut out = VisualCaptionOutput::default();
        assert_eq!(ServiceActor::real_caption_text(&out), None);

        out.caption_source = CaptionSource::Florence;
        out.caption_en = "  a dog on the beach  ".to_owned();
        assert_eq!(
            ServiceActor::real_caption_text(&out).as_deref(),
            Some("a dog on the beach")
        );

        out.caption_pt = "um cachorro na praia".to_owned();
        assert_eq!(
            ServiceActor::real_caption_text(&out).as_deref(),
            Some("um cachorro na praia")
        );

        // A source that produced no text must never fall back to tags.
        out.caption_en.clear();
        out.caption_pt.clear();
        assert_eq!(ServiceActor::real_caption_text(&out), None);
    }

    #[test]
    fn production_requires_strict_manifest_while_tests_may_fallback() {
        assert_eq!(
            model_load_policy_for(false, false),
            ModelLoadPolicy::StrictManifest
        );
        assert_eq!(
            model_load_policy_for(true, false),
            ModelLoadPolicy::DeterministicFallback
        );
        assert_eq!(
            model_load_policy_for(false, true),
            ModelLoadPolicy::DeterministicFallback
        );
    }

    #[test]
    fn text_blob_excludes_legacy_and_unverified_artifacts() {
        let mut asset = CatalogAsset {
            ai_caption: Some("legado azul".into()),
            ai_tags: vec!["praia".into()],
            ocr_blocks: vec![OcrSnippet {
                block_id: 1,
                ts_ms: 0,
                text: "placa vermelha".into(),
                ..OcrSnippet::default()
            }],
            transcript_segments: vec![TranscriptSnippet {
                segment_id: 1,
                start_ms: 0,
                end_ms: 1,
                text: "fala antiga".into(),
                ..TranscriptSnippet::default()
            }],
            ..Default::default()
        };
        asset.stages.caption = StageProvenance::legacy("legado");
        asset.stages.tags = StageProvenance::legacy("legado");
        asset.stages.ocr = StageProvenance::legacy("legado");
        asset.stages.asr = StageProvenance::legacy("legado");

        let tags = HashMap::new();
        let people = HashMap::new();
        let blob = build_asset_text_blob(&asset, &tags, &people);
        assert!(!blob.contains("legado azul"));
        assert!(!blob.contains("praia"));
        assert!(!blob.contains("placa vermelha"));
        assert!(!blob.contains("fala antiga"));

        asset.stages.caption = StageProvenance::done();
        asset.stages.tags = StageProvenance::done();
        asset.stages.ocr = StageProvenance::done();
        asset.stages.asr = StageProvenance::done();
        let blob = build_asset_text_blob(&asset, &tags, &people);
        assert!(blob.contains("legado azul"));
        assert!(blob.contains("praia"));
        assert!(blob.contains("placa vermelha"));
        assert!(blob.contains("fala antiga"));
    }

    #[test]
    fn text_blob_is_independent_of_file_names() {
        let mut first = CatalogAsset {
            file_name: "praia_secreta.jpg".into(),
            rel_path: "root/praia_secreta.jpg".into(),
            ai_caption: Some("uma legenda neutra".into()),
            ..Default::default()
        };
        first.stages.caption = StageProvenance::done();
        let mut second = first.clone();
        second.file_name = "nome_qualquer.jpg".into();
        second.rel_path = "root/nome_qualquer.jpg".into();

        let tags = HashMap::new();
        let people = HashMap::new();
        let blob_a = build_asset_text_blob(&first, &tags, &people);
        let blob_b = build_asset_text_blob(&second, &tags, &people);

        assert_eq!(blob_a, blob_b);
        assert!(!blob_a.contains("praia_secreta"));
        assert!(blob_a.contains("uma legenda neutra"));
    }

    #[test]
    fn missing_models_skip_ai_stages_without_touching_scenes() {
        let mut stages = AssetStages {
            scenes: StageProvenance::done(),
            ..Default::default()
        };
        stages.mark_ai_skipped("modelos ausentes");
        assert_eq!(stages.visual_embedding.status, StageStatus::Skipped);
        assert_eq!(stages.caption.status, StageStatus::Skipped);
        assert_eq!(stages.asr.status, StageStatus::Skipped);
        assert!(stages.scenes.is_done());
    }
}

#[cfg(test)]
mod persistence_tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("uv-persist-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn test_catalog(name: &str) -> LibraryCatalog {
        LibraryCatalog {
            library_id: LibraryId::new("lib-test"),
            name: name.to_owned(),
            roots: Vec::new(),
            paused: false,
            next_asset_id: 1,
            next_tag_id: 1,
            next_person_id: 1,
            next_face_id: 1,
            assets: Vec::new(),
            detached_assets: Vec::new(),
            tags: HashMap::new(),
            people: HashMap::new(),
            smart_folders: Vec::new(),
            custom_tags: Vec::new(),
        }
    }

    fn backup_name(dir: &Path, index: usize) -> String {
        serde_json::from_str::<LibraryCatalog>(
            &fs::read_to_string(catalog_backup_path(dir, index)).expect("read backup"),
        )
        .expect("parse backup")
        .name
    }

    #[test]
    fn atomic_write_rotates_three_backups() {
        let dir = temp_dir("rotate");
        let names = ["one", "two", "three", "four"];
        for (index, name) in names.iter().enumerate() {
            write_catalog_atomic(&dir, &test_catalog(name)).expect("write");
            assert_eq!(
                read_catalog_with_recovery(&dir)
                    .expect("read")
                    .expect("catalog")
                    .name,
                *name
            );
            if index >= 1 {
                assert_eq!(backup_name(&dir, 1), names[index - 1]);
            }
        }
        assert_eq!(backup_name(&dir, 2), "two");
        assert_eq!(backup_name(&dir, 3), "one");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_main_recovers_from_backup() {
        let dir = temp_dir("truncated");
        write_catalog_atomic(&dir, &test_catalog("first")).expect("first");
        write_catalog_atomic(&dir, &test_catalog("second")).expect("second");
        fs::write(catalog_json_path(&dir), "{\"assets\": [").expect("corrupt main");

        let recovered = read_catalog_with_recovery(&dir)
            .expect("recover")
            .expect("catalog");
        assert_eq!(recovered.name, "first");
        let main = fs::read_to_string(catalog_json_path(&dir)).expect("read restored main");
        assert!(serde_json::from_str::<LibraryCatalog>(&main).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_main_without_backup_reports_error() {
        let dir = temp_dir("no-backup");
        fs::write(catalog_json_path(&dir), "{\"assets\": [").expect("corrupt main");
        assert!(read_catalog_with_recovery(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_tmp_is_recovered_and_promoted() {
        let dir = temp_dir("orphan-tmp");
        let json = serde_json::to_string_pretty(&test_catalog("tmp-only")).expect("serialize");
        fs::write(catalog_tmp_path(&dir), json).expect("write tmp");

        let recovered = read_catalog_with_recovery(&dir)
            .expect("recover")
            .expect("catalog");
        assert_eq!(recovered.name, "tmp-only");
        assert!(catalog_json_path(&dir).is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recovery_restores_missing_main_from_backup() {
        let dir = temp_dir("missing-main");
        write_catalog_atomic(&dir, &test_catalog("backup")).expect("write");
        fs::rename(catalog_json_path(&dir), catalog_backup_path(&dir, 1))
            .expect("move main to backup");

        let recovered = read_catalog_with_recovery(&dir)
            .expect("recover")
            .expect("catalog");
        assert_eq!(recovered.name, "backup");
        assert!(catalog_json_path(&dir).is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_failure_is_reported() {
        let dir = temp_dir("write-fail");
        fs::create_dir(catalog_tmp_path(&dir)).expect("block tmp path");
        assert!(write_catalog_atomic(&dir, &test_catalog("fail")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_failure_is_reported() {
        let dir = temp_dir("rename-fail");
        fs::create_dir(catalog_json_path(&dir)).expect("block main path");
        assert!(write_catalog_atomic(&dir, &test_catalog("fail")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod model_runtime_inventory_tests {
    use super::*;
    use uv_core::ModelRole;

    fn runtime_info(
        model_id: &str,
        provider: uv_ml::ExecutionProviderKind,
        dtype: &str,
        load_ms: Option<u64>,
    ) -> uv_ml::ModelRuntimeInfo {
        uv_ml::ModelRuntimeInfo {
            model_id: model_id.to_owned(),
            role: ModelRole::EmbedVision,
            provider,
            dtype: dtype.to_owned(),
            compact: false,
            loaded_at_ms: 1,
            load_ms,
            vram_bytes: None,
        }
    }

    /// F4.4: a model that is not loaded must report `unknown`, never a guessed provider.
    #[test]
    fn unloaded_models_report_unknown_provider() {
        assert_eq!(
            summarize_runtime_for(&[], "siglip2-base-vision"),
            ("unknown".to_owned(), "unknown".to_owned(), None)
        );
    }

    /// F4.4: a model with several sessions keeps every distinct provider/dtype and sums its load.
    #[test]
    fn runtime_summary_joins_providers_and_sums_load_time() {
        let runtime = vec![
            runtime_info(
                "florence2",
                uv_ml::ExecutionProviderKind::Cuda,
                "int8",
                Some(120),
            ),
            runtime_info(
                "florence2",
                uv_ml::ExecutionProviderKind::Cpu,
                "int8",
                Some(30),
            ),
            runtime_info("other", uv_ml::ExecutionProviderKind::Cpu, "fp16", Some(5)),
        ];
        assert_eq!(
            summarize_runtime_for(&runtime, "florence2"),
            ("cuda + cpu".to_owned(), "int8".to_owned(), Some(150))
        );
        // A missing measurement keeps the whole model at `None` instead of inventing zero.
        let partial = vec![
            runtime_info(
                "florence2",
                uv_ml::ExecutionProviderKind::Cuda,
                "int8",
                Some(120),
            ),
            runtime_info(
                "florence2",
                uv_ml::ExecutionProviderKind::Cuda,
                "int8",
                None,
            ),
        ];
        assert_eq!(summarize_runtime_for(&partial, "florence2").2, None);
    }

    /// F4.4: the dependency summary dedupes providers and stays empty before any model loads.
    #[test]
    fn providers_in_use_are_deduplicated() {
        let manager = OrtModelManager::new(ModelManagerConfig::default());
        assert!(runtime_providers_in_use(None).is_empty());
        assert!(runtime_providers_in_use(Some(&manager)).is_empty());
        {
            let _text = manager
                .acquire_at(ModelRole::EmbedText, Instant::now())
                .unwrap();
            let _vision = manager
                .acquire_at(ModelRole::EmbedVision, Instant::now())
                .unwrap();
            assert_eq!(
                runtime_providers_in_use(Some(&manager)),
                vec!["deterministic-offline".to_owned()],
                "two models on the same provider must appear once"
            );
        }
        let deps = probe_dependencies_with(None, None);
        assert!(deps.providers_in_use.is_empty());
    }

    /// F4.4: persisted snapshots from before this change still deserialize with `unknown`.
    #[test]
    fn inventory_and_dependencies_stay_backwards_compatible() {
        let item: ModelInventoryItem = serde_json::from_str(
            r#"{"id":"m","name":"M","role":"Ocr","files_present":true,"total_bytes":1,"mode_label":"ONNX Ativo"}"#,
        )
        .expect("legacy inventory item");
        assert_eq!(item.active_provider, "unknown");
        assert_eq!(item.dtype, "unknown");
        assert_eq!(item.load_ms, None);

        let legacy = serde_json::to_value(DependencyStatus::default())
            .expect("serialize default dependency status");
        let mut legacy = legacy.as_object().expect("object").clone();
        legacy.remove("providers_in_use");
        let deps: DependencyStatus = serde_json::from_value(serde_json::Value::Object(legacy))
            .expect("legacy dependency status");
        assert!(deps.providers_in_use.is_empty());
    }
}

#[cfg(test)]
mod progress_service_tests {
    use super::*;
    use uv_ingest::job_kinds;

    /// F4.6: synthetic ticks fed through the same estimator/view the actor uses produce a positive
    /// rate and a finite ETA; finishing the run drops both (no frozen estimate).
    #[test]
    fn synthetic_ticks_measure_rate_and_eta_then_clear_them_on_finish() {
        let base = Instant::now();
        let mut tracker = ScanProgressTracker::new();
        tracker.begin(base);

        let first = ProgressView::from_estimate(
            Some("Rápido: thumb"),
            0,
            100,
            None,
            tracker.observe(base, 0, 100),
        );
        assert_eq!(first.rate_per_sec, None, "one sample is not a measurement");
        assert_eq!(first.eta_ms, None);
        assert!(first.active);

        let mid = ProgressView::from_estimate(
            Some("Rápido: thumb"),
            20,
            100,
            Some("fotos/a.png".to_owned()),
            tracker.observe(base + Duration::from_secs(2), 20, 100),
        );
        let rate = mid.rate_per_sec.expect("2 s of samples is a valid window");
        assert!(rate > 0.0, "rate = {rate}");
        let eta = mid.eta_ms.expect("a measured rate yields a finite ETA");
        assert!(eta > 0 && eta <= MAX_ETA_MS, "eta = {eta}");
        assert_eq!(mid.elapsed_ms, 2_000);
        assert_eq!(mid.stage.as_deref(), Some("Rápido: thumb"));
        assert_eq!(mid.current.as_deref(), Some("fotos/a.png"));

        let last = ProgressView::from_estimate(
            Some("Pesado: caption"),
            40,
            100,
            None,
            tracker.observe(base + Duration::from_secs(3), 40, 100),
        );
        assert!(last.eta_ms.is_some());
        assert!(last.active);

        // Completion path of `finish_scan_progress`: no rate/ETA and no active bar.
        tracker.finish();
        let finished = last.finished();
        assert_eq!(finished.rate_per_sec, None);
        assert_eq!(finished.eta_ms, None);
        assert!(!finished.active);
    }

    /// F4.6: a run without a known total never divides by zero and publishes no ETA.
    #[test]
    fn unknown_total_produces_no_eta() {
        let base = Instant::now();
        let mut tracker = ScanProgressTracker::new();
        tracker.begin(base);
        tracker.observe(base, 0, 0);
        let view = ProgressView::from_estimate(
            None,
            0,
            0,
            None,
            tracker.observe(base + Duration::from_secs(2), 0, 0),
        );
        assert_eq!(view.rate_per_sec, None);
        assert_eq!(view.eta_ms, None);
        assert!(!view.active);
        assert!(!view.summary_line().is_empty());
    }

    /// F4.6: the stage label comes from the pipeline job class, not from a fixed UI label.
    #[test]
    fn stage_label_follows_the_job_class() {
        assert_eq!(stage_label(job_kinds::THUMB), "Rápido: thumb");
        assert_eq!(stage_label(job_kinds::CAPTION), "Pesado: caption");
        assert_eq!(
            stage_label(job_kinds::CLUSTER_FACES),
            "Manutenção: cluster_faces"
        );
        // Unknown kinds are leased as Heavy by `StageClass::of`.
        assert_eq!(stage_label("future_kind"), "Pesado: future_kind");
    }
}

#[cfg(test)]
mod onboarding_tests {
    use super::*;

    fn model(name: &str, present: bool) -> ModelInventoryItem {
        ModelInventoryItem {
            id: name.to_lowercase(),
            name: name.to_owned(),
            role: "tagger".to_owned(),
            files_present: present,
            total_bytes: 1024,
            mode_label: if present { "ONNX Ativo" } else { "Fallback" }.to_owned(),
            active_provider: "unknown".to_owned(),
            dtype: "unknown".to_owned(),
            load_ms: None,
            license: "Apache-2.0".to_owned(),
        }
    }

    /// F5.14: a first run always shows the welcome screen, even when a stale library exists.
    #[test]
    fn onboarding_decision_separates_first_run_from_an_existing_installation() {
        assert_eq!(
            onboarding_decision(false, false),
            OnboardingDecision::FirstRun
        );
        assert_eq!(
            onboarding_decision(false, true),
            OnboardingDecision::FirstRun
        );
        assert_eq!(
            onboarding_decision(true, true),
            OnboardingDecision::ExistingLibrary
        );
        assert_eq!(
            onboarding_decision(true, false),
            OnboardingDecision::NeedsLibrary
        );
    }

    /// F5.14: "continuar sem IA" never attaches a root, so no scan starts by accident.
    #[test]
    fn continue_without_ai_skips_the_root_and_disables_ai() {
        let root = PathBuf::from("D:/fotos");
        let plan = plan_onboarding(OnboardingChoice::ContinueWithoutAi, Some(&root));
        assert!(plan.onboarding_completed);
        assert_eq!(plan.add_root, None, "no root means no automatic scan");
        assert!(!plan.ai_enabled);

        let plan = plan_onboarding(OnboardingChoice::StartWithAi, Some(&root));
        assert!(plan.onboarding_completed);
        assert_eq!(plan.add_root, Some(root));
        assert!(plan.ai_enabled);

        let plan = plan_onboarding(OnboardingChoice::StartWithAi, None);
        assert_eq!(plan.add_root, None);
    }

    /// F5.14: missing models produce a persistent, honest warning that never promises AI.
    #[test]
    fn degraded_mode_reports_missing_models_without_promising_ai() {
        let deps = DependencyStatus {
            ffmpeg_ok: true,
            ffprobe_ok: true,
            models_manifest_ok: true,
            models_total: 2,
            models_present: 1,
            ..DependencyStatus::default()
        };
        let models = vec![model("SigLIP", true), model("Florence-2", false)];
        let status = degraded_mode_status(&deps, &models);
        assert!(status.active);
        assert!(!status.ai_available);
        assert_eq!(status.missing_models, vec!["Florence-2".to_owned()]);
        assert!(
            status.message.contains("não está disponível"),
            "{}",
            status.message
        );
        assert!(status.message.contains("FFmpeg") || status.message.contains("modelos"));
        assert!(
            !status.message.contains("IA disponível") && !status.message.contains("IA ativa"),
            "the banner must not promise an AI pipeline: {}",
            status.message
        );
        assert!(
            status.message.contains("grade") && status.message.contains("FTS"),
            "basic features must be listed: {}",
            status.message
        );

        // No manifest at all: still a degraded, AI-free state.
        let status = degraded_mode_status(&DependencyStatus::default(), &[]);
        assert!(status.active);
        assert!(!status.ai_available);
        assert!(
            status.message.contains("manifesto ausente"),
            "{}",
            status.message
        );

        // Everything present: no banner.
        let deps = DependencyStatus {
            ffmpeg_ok: true,
            ffprobe_ok: true,
            models_manifest_ok: true,
            models_total: 2,
            models_present: 2,
            ..DependencyStatus::default()
        };
        let status = degraded_mode_status(&deps, &[model("SigLIP", true), model("BGE", true)]);
        assert!(!status.active);
        assert!(status.ai_available);
        assert!(status.message.is_empty());
    }

    /// F5.14: missing FFmpeg alone is degraded but AI stays available.
    #[test]
    fn degraded_mode_without_ffmpeg_keeps_ai_available() {
        let deps = DependencyStatus {
            ffmpeg_ok: false,
            ffprobe_ok: false,
            models_manifest_ok: true,
            models_total: 1,
            models_present: 1,
            ..DependencyStatus::default()
        };
        let status = degraded_mode_status(&deps, &[model("SigLIP", true)]);
        assert!(status.active);
        assert!(status.ai_available);
        assert!(status.message.contains("FFmpeg"), "{}", status.message);
        assert!(
            !status.message.contains("A IA não está disponível"),
            "{}",
            status.message
        );
    }
}
