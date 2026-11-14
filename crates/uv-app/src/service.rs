//! Asynchronous command/event boundary (`AppService`) isolating UI views from SQL/core storage.
//!
//! Consumes `uv-ingest`, `uv-search`, `uv-media`, `uv-ml`, `uv-index`, and `uv-platform` via
//! non-blocking `flume` channels (`AppCommand` -> `AppEvent`) with zero direct SQL dependencies.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use flume::{Receiver, RecvTimeoutError, Sender};
use serde::{Deserialize, Serialize};
use uv_core::{
    AppCommand, AppEvent, AssetId, AssetKind, CancelToken, ChannelStats, Evidence, FaceDetector,
    LibraryCounts, LibraryId, MediaProbe, ModelState, Moment, Ocr, PersonId, QueryPlanner,
    Reranker, SceneDetector, SceneOptions, SearchMode, SearchRequest, SearchToken,
    ShellIntegration, TagId, TextInput, TextRole, ThumbRequest, ThumbVariant, TranscribeOptions,
    Transcriber, TsMs, UvError, VadDetector, VadOptions, VideoDecoder, VolumeInfo, VolumeProvider,
    VolumeState, cosine_similarity_f32, model_ids,
};
use uv_index::SqliteVecIndex;
use uv_ingest::scan_directory;
use uv_media::{
    DefaultMediaProbe, DefaultThumbnailer, FfmpegSceneDetector, content_addressed_rel_path,
    content_hash, hamming_distance_i64, phash_file,
};
use uv_ml::{
    ArcFaceEncoder, BgeReranker, EmbeddingGemma2Embedder,
    LoadedOrtFlavor, ModelManagerConfig, ModelManifest, NvidiaHardwareProbe, OrtModelManager,
    ParakeetTranscriber, PpOcrRecognizer, ScrfdFaceDetector, SileroVadDetector,
    detect_nvidia_cuda_hardware, ensure_cuda_runtime_provisioned, inspect_cuda_runtime,
    is_ort_env_initialized, loaded_ort_flavor,
};
use uv_platform::{WindowsShellIntegration, WindowsVolumeProvider};
use uv_search::{DeterministicQueryPlanner, SearchOrchestrator, normalize_ptbr, tokenize_ptbr};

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
}

/// Time-aligned OCR text block attached to an asset.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcrSnippet {
    pub block_id: i64,
    pub ts_ms: TsMs,
    pub text: String,
}

/// Detected video scene boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneSnippet {
    pub start_ms: TsMs,
    pub end_ms: TsMs,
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
}

/// Exact or near-duplicate group exposed to the UI.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateGroupView {
    pub group_id: String,
    pub is_exact: bool,
    pub asset_ids: Vec<AssetId>,
    pub best_asset_id: Option<AssetId>,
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
            max_audio_transcribe_secs: 120,
        }
    }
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
    #[serde(default)]
    pub cuda_provisioning: bool,
    #[serde(default)]
    pub cuda_restart_required: bool,
    #[serde(default)]
    pub cuda_notice: Option<String>,
    pub checked_at_unix_ms: i64,
}

/// Serializable catalog entry maintained by `AppService`'s core actor (never exposed as SQL to views).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CatalogAsset {
    pub id: AssetId,
    pub path: PathBuf,
    pub rel_path: String,
    pub file_name: String,
    pub kind: AssetKind,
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
}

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
    pub tags: HashMap<TagId, String>,
    pub people_names: HashMap<PersonId, String>,
    pub people: Vec<PersonClusterView>,
    pub duplicate_groups: Vec<DuplicateGroupView>,
    pub smart_folders: Vec<SmartFolder>,
    pub volumes: Vec<VolumeInfo>,
    pub dependencies: DependencyStatus,
    pub runtime_settings: RuntimeSettings,
    pub model_inventory: Vec<ModelInventoryItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LibraryCatalog {
    library_id: LibraryId,
    name: String,
    roots: Vec<PathBuf>,
    paused: bool,
    next_asset_id: AssetId,
    next_tag_id: TagId,
    #[serde(default = "default_one")]
    next_person_id: PersonId,
    #[serde(default = "default_one")]
    next_face_id: i64,
    assets: Vec<CatalogAsset>,
    tags: HashMap<TagId, String>,
    people: HashMap<PersonId, String>,
    #[serde(default = "default_smart_folders")]
    smart_folders: Vec<SmartFolder>,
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

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct AppStateFile {
    last_library_dir: Option<PathBuf>,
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

/// Resolves the last opened library directory if present, otherwise `default_library_dir()`.
#[must_use]
pub fn resolve_startup_library_dir() -> PathBuf {
    let state_path = default_app_data_dir().join("app_state.json");
    if let Ok(raw) = fs::read_to_string(&state_path)
        && let Ok(state) = serde_json::from_str::<AppStateFile>(&raw)
        && let Some(dir) = state.last_library_dir
    {
        return dir;
    }
    default_library_dir()
}

fn persist_last_library_dir(dir: &Path) {
    let app_dir = default_app_data_dir();
    if fs::create_dir_all(&app_dir).is_err() {
        return;
    }
    let state = AppStateFile {
        last_library_dir: Some(dir.to_path_buf()),
    };
    if let Ok(json) = serde_json::to_string_pretty(&state) {
        let _ = fs::write(app_dir.join("app_state.json"), json);
    }
}

/// Probes `ffmpeg`, `ffprobe`, `models/manifest.json`, and library writability.
#[must_use]
pub fn probe_dependencies(library_dir: Option<&Path>) -> DependencyStatus {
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
        cuda_provisioning: false,
        cuda_restart_required: false,
        cuda_notice: None,
        checked_at_unix_ms: now_ms(),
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
                let restart = is_ort_env_initialized()
                    && loaded_ort_flavor() != Some(LoadedOrtFlavor::Cuda);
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
                let restart = is_ort_env_initialized()
                    && loaded_ort_flavor() != Some(LoadedOrtFlavor::Cuda);
                deps.cuda_restart_required = restart;
                deps.cuda_notice = if restart {
                    Some("CUDA 13 disponível! Reinicie para priorizar CUDA na próxima sessão.".to_owned())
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
                    ModelInventoryItem {
                        id: m.id.clone(),
                        name: m.name.clone(),
                        role: format!("{:?}", m.role),
                        files_present: all_present,
                        total_bytes,
                        mode_label,
                    }
                })
                .collect();
        }
    }
    Vec::new()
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
}

enum ServiceExtraCmd {
    RefreshEnvironment,
    ProvisionDependencies,
    CudaProvisionProgress(String),
    CudaProvisionFinished { ok: bool, message: String },
    AddSmartFolder(SmartFolder),
    RemoveSmartFolder(String),
    UpdateSettings(RuntimeSettings),
    ClearThumbCache,
    RebuildSearchIndex,
    ReprocessAllAi,
    ScanAssetIngested {
        generation: u64,
        asset: Box<CatalogAsset>,
        done: u64,
        total: u64,
        rel_path: String,
        replace_existing: bool,
    },
    ScanProgressTick {
        generation: u64,
        done: u64,
        total: u64,
        rel_path: Option<String>,
    },
    ScanStopped {
        generation: u64,
    },
    ScanCompleted {
        generation: u64,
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

    /// Updates and persists runtime hardware/pipeline settings.
    pub fn update_settings(&self, settings: RuntimeSettings) {
        let _ = self.extra_tx.send(ServiceExtraCmd::UpdateSettings(settings));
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
}

impl IngestToolbox {
    fn new(settings: &RuntimeSettings) -> Self {
        let models_dir = uv_ml::default_models_dir();
        let manifest_path = models_dir.join("manifest.json");
        let manifest = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|raw| ModelManifest::parse_str(&raw).ok())
            .or_else(|| {
                ModelManifest::parse_str(uv_ml::embedded_default_manifest_json()).ok()
            });
        let mm_cfg = ModelManagerConfig {
            ep_preference: settings.execution_provider,
            intra_threads: settings.intra_threads.max(1),
            vram_budget_bytes: ((settings.vram_budget_gb.max(1.0) as u64) * 1024 * 1024 * 1024),
            models_dir: Some(models_dir),
            manifest,
            ..ModelManagerConfig::default()
        };
        let manager = Arc::new(OrtModelManager::new(mm_cfg));
        Self {
            manager: Arc::clone(&manager),
            probe: DefaultMediaProbe::new(),
            thumb: DefaultThumbnailer::new(),
            scene_detector: FfmpegSceneDetector::default(),
            embedder: Arc::new(EmbeddingGemma2Embedder::new(Arc::clone(&manager))),
            ocr: PpOcrRecognizer::new(Arc::clone(&manager)),
            face_detector: ScrfdFaceDetector::new(Arc::clone(&manager)),
            face_encoder: ArcFaceEncoder::new(Arc::clone(&manager)),
            vad: SileroVadDetector::new(Arc::clone(&manager)),
            asr: ParakeetTranscriber::new(manager),
        }
    }
}

struct ServiceActor {
    config: AppServiceConfig,
    event_tx: Sender<AppEvent>,
    extra_tx: Sender<ServiceExtraCmd>,
    shell: Arc<WindowsShellIntegration>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    volumes: WindowsVolumeProvider,
    toolbox: Arc<IngestToolbox>,
    reranker: BgeReranker,
    active_library_dir: Option<PathBuf>,
    catalog: Option<LibraryCatalog>,
    search_orchestrator: Option<SearchOrchestrator>,
    active_searches: Arc<Mutex<HashMap<SearchToken, CancelToken>>>,
    active_scan_cancel: Option<CancelToken>,
    scan_worker: Option<JoinHandle<()>>,
    scan_generation: u64,
    ingested_since_persist: usize,
    last_volumes: Vec<VolumeInfo>,
    last_dependencies: DependencyStatus,
    runtime_settings: RuntimeSettings,
    model_inventory: Vec<ModelInventoryItem>,
}

impl ServiceActor {
    fn new(
        config: AppServiceConfig,
        event_tx: Sender<AppEvent>,
        extra_tx: Sender<ServiceExtraCmd>,
        shell: Arc<WindowsShellIntegration>,
        snapshot: Arc<RwLock<UiSnapshot>>,
    ) -> Self {
        let volumes = WindowsVolumeProvider::new();
        let last_volumes = volumes.enumerate().unwrap_or_default();
        let runtime_settings = if config.headless {
            RuntimeSettings::default()
        } else {
            load_runtime_settings()
        };
        let mut last_dependencies = if config.compute_embeddings {
            probe_dependencies(None)
        } else {
            DependencyStatus::default()
        };
        if config.compute_embeddings {
            apply_cuda_policy_to_deps(&mut last_dependencies, runtime_settings.execution_provider);
        }
        let model_inventory = if config.compute_embeddings {
            probe_model_inventory()
        } else {
            Vec::new()
        };
        let toolbox = Arc::new(IngestToolbox::new(&runtime_settings));
        Self {
            config,
            event_tx,
            extra_tx,
            shell,
            snapshot,
            volumes,
            toolbox: Arc::clone(&toolbox),
            reranker: BgeReranker::new(Arc::clone(&toolbox.manager)),
            active_library_dir: None,
            catalog: None,
            search_orchestrator: None,
            active_searches: Arc::new(Mutex::new(HashMap::new())),
            active_scan_cancel: None,
            scan_worker: None,
            scan_generation: 0,
            ingested_since_persist: 0,
            last_volumes,
            last_dependencies,
            runtime_settings,
            model_inventory,
        }
    }

    fn emit(&self, ev: AppEvent) {
        let _ = self.event_tx.send(ev);
    }

    fn refresh_dependencies_preserving_cuda(&mut self, library_dir: Option<&Path>) {
        let was_prov = self.last_dependencies.cuda_provisioning;
        let prev_notice = self.last_dependencies.cuda_notice.clone();
        self.last_dependencies = probe_dependencies(library_dir);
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
        self.last_dependencies.cuda_notice =
            Some("Detectada GPU NVIDIA! Iniciando download exclusivo CUDA 13 + cuDNN 9...".to_owned());
        let extra_tx = self.extra_tx.clone();
        let models_dir = uv_ml::default_models_dir();
        let _ = thread::Builder::new()
            .name("uv-cuda-provision".to_owned())
            .spawn(move || {
                match ensure_cuda_runtime_provisioned(
                    Some(&models_dir),
                    false,
                    true,
                    &|msg| {
                        let _ = extra_tx.send(ServiceExtraCmd::CudaProvisionProgress(msg.to_owned()));
                    },
                ) {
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
        loop {
            for _ in 0..32 {
                match extra_rx.try_recv() {
                    Ok(extra) => self.handle_extra(extra),
                    Err(_) => break,
                }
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

    fn handle_extra(&mut self, extra: ServiceExtraCmd) {
        match extra {
            ServiceExtraCmd::RefreshEnvironment => {
                self.last_volumes = self.volumes.enumerate().unwrap_or_default();
                let was_prov = self.last_dependencies.cuda_provisioning;
                let prev_notice = self.last_dependencies.cuda_notice.clone();
                self.last_dependencies = probe_dependencies(self.active_library_dir.as_deref());
                if was_prov {
                    self.last_dependencies.cuda_provisioning = true;
                    self.last_dependencies.cuda_notice = prev_notice;
                } else {
                    apply_cuda_policy_to_deps(
                        &mut self.last_dependencies,
                        self.runtime_settings.execution_provider,
                    );
                }
                self.model_inventory = probe_model_inventory();
                self.sync_snapshot();
            }
            ServiceExtraCmd::ProvisionDependencies => {
                match uv_ml::ensure_default_models_provisioned() {
                    Ok(report) => {
                        self.last_volumes = self.volumes.enumerate().unwrap_or_default();
                        let was_prov = self.last_dependencies.cuda_provisioning;
                        self.last_dependencies =
                            probe_dependencies(self.active_library_dir.as_deref());
                        self.model_inventory = probe_model_inventory();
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
                self.last_dependencies = probe_dependencies(self.active_library_dir.as_deref());
                self.last_dependencies.cuda_provisioning = false;
                if ok {
                    apply_cuda_policy_to_deps(
                        &mut self.last_dependencies,
                        self.runtime_settings.execution_provider,
                    );
                    if !self.last_dependencies.cuda_restart_required {
                        self.last_dependencies.cuda_notice = Some(format!("✅ {message}"));
                    }
                    self.toolbox = Arc::new(IngestToolbox::new(&self.runtime_settings));
                    self.reranker = BgeReranker::new(Arc::clone(&self.toolbox.manager));
                } else {
                    self.last_dependencies.cuda_restart_required = false;
                    self.last_dependencies.cuda_notice = Some(format!(
                        "⚠ Falha ao baixar runtime CUDA ({message}). Fallback ativo: DirectML → CPU."
                    ));
                    self.emit(AppEvent::Error { message });
                }
                self.model_inventory = probe_model_inventory();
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
                    let _ = self.persist_catalog();
                    self.sync_snapshot();
                }
            }
            ServiceExtraCmd::RemoveSmartFolder(id) => {
                if let Some(cat) = self.catalog.as_mut() {
                    cat.smart_folders.retain(|f| f.id != id);
                    let _ = self.persist_catalog();
                    self.sync_snapshot();
                }
            }
            ServiceExtraCmd::UpdateSettings(settings) => {
                self.runtime_settings = settings.clone();
                if !self.config.headless {
                    save_runtime_settings(&settings);
                }
                self.toolbox = Arc::new(IngestToolbox::new(&settings));
                self.reranker = BgeReranker::new(Arc::clone(&self.toolbox.manager));
                let was_prov = self.last_dependencies.cuda_provisioning;
                let prev_notice = self.last_dependencies.cuda_notice.clone();
                self.last_dependencies = probe_dependencies(self.active_library_dir.as_deref());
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
                        let _ = self.persist_catalog();
                    }
                    self.sync_snapshot();
                }
            }
            ServiceExtraCmd::RebuildSearchIndex => {
                if let Some(cat) = self.catalog.as_mut() {
                    cluster_faces_in_catalog(cat);
                    find_duplicates_and_best_shots(cat);
                    for asset in &mut cat.assets {
                        rebuild_text_blob(asset, &cat.tags, &cat.people);
                    }
                    let _ = self.persist_catalog();
                    self.sync_snapshot();
                }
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
                    let _ = self.scan_now_with_mode(lib_id, true);
                }
            }
            ServiceExtraCmd::ScanAssetIngested {
                generation,
                mut asset,
                done,
                total,
                rel_path,
                replace_existing,
            } => {
                if generation != self.scan_generation {
                    return;
                }
                let mut added_id = None;
                if let Some(cat_mut) = self.catalog.as_mut() {
                    if let Some(existing) = replace_existing
                        .then(|| cat_mut.assets.iter_mut().find(|a| a.path == asset.path))
                        .flatten()
                    {
                        existing.width = asset.width;
                        existing.height = asset.height;
                        existing.duration_ms = asset.duration_ms;
                        existing.dominant_color = asset.dominant_color.take();
                        existing.aspect_ratio = asset.aspect_ratio;
                        existing.thumb_256_path = asset.thumb_256_path.take();
                        existing.thumb_1024_path = asset.thumb_1024_path.take();
                        existing.phash = asset.phash;
                        existing.visual_vec_f32 = asset.visual_vec_f32.take();
                        existing.transcript_segments = std::mem::take(&mut asset.transcript_segments);
                        existing.ocr_blocks = std::mem::take(&mut asset.ocr_blocks);
                        existing.scenes = std::mem::take(&mut asset.scenes);
                        existing.faces.clear();
                        existing.people.clear();
                        let mut new_faces = std::mem::take(&mut asset.face_entries);
                        for f in &mut new_faces {
                            f.face_id = cat_mut.next_face_id;
                            cat_mut.next_face_id += 1;
                            existing.faces.push(f.face_id);
                        }
                        existing.face_entries = new_faces;
                        rebuild_text_blob(existing, &cat_mut.tags, &cat_mut.people);
                        added_id = Some(existing.id);
                        self.ingested_since_persist += 1;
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
                        self.ingested_since_persist += 1;
                    }
                }
                if self.ingested_since_persist >= 10 {
                    self.ingested_since_persist = 0;
                    let _ = self.persist_catalog();
                }
                self.sync_snapshot();
                if let Some(aid) = added_id {
                    self.emit(AppEvent::AssetUpdated { asset: aid });
                }
                let _ = self
                    .shell
                    .set_tray(uv_core::TrayState::Indexing { done, total });
                self.emit(AppEvent::ScanProgress {
                    done,
                    total,
                    current: Some(rel_path),
                });
            }
            ServiceExtraCmd::ScanProgressTick {
                generation,
                done,
                total,
                rel_path,
            } => {
                if generation != self.scan_generation {
                    return;
                }
                let _ = self
                    .shell
                    .set_tray(uv_core::TrayState::Indexing { done, total });
                self.emit(AppEvent::ScanProgress {
                    done,
                    total,
                    current: rel_path,
                });
            }
            ServiceExtraCmd::ScanStopped { generation } => {
                if generation != self.scan_generation {
                    return;
                }
                self.active_scan_cancel = None;
                self.scan_worker = None;
                self.ingested_since_persist = 0;
                let _ = self.persist_catalog();
                self.sync_snapshot();
            }
            ServiceExtraCmd::ScanCompleted { generation } => {
                if generation != self.scan_generation {
                    return;
                }
                self.active_scan_cancel = None;
                self.scan_worker = None;
                self.ingested_since_persist = 0;
                if let Some(cat_mut) = self.catalog.as_mut() {
                    cluster_faces_in_catalog(cat_mut);
                    find_duplicates_and_best_shots(cat_mut);
                    for asset in &mut cat_mut.assets {
                        rebuild_text_blob(asset, &cat_mut.tags, &cat_mut.people);
                    }
                }
                let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                let _ = self.persist_catalog();
                self.sync_snapshot();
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
            AppCommand::PauseIndexing { library, paused } => self.pause_indexing(library, paused),
            AppCommand::Search { request, token } => self.search(request, token),
            AppCommand::CancelSearch { token } => self.cancel_search(token),
            AppCommand::OpenAsset { asset, ts_ms } => self.open_asset(asset, ts_ms),
            AppCommand::SetRating { asset, rating } => self.set_rating(asset, rating),
            AppCommand::ToggleFavorite { asset } => self.toggle_favorite(asset),
            AppCommand::CreateTag { name } => self.create_tag(&name),
            AppCommand::TagAssets { assets, tag } => self.tag_assets(&assets, tag),
            AppCommand::RenamePerson { person, name } => self.rename_person(person, &name),
            AppCommand::RejectFace { face, person } => self.reject_face(face, person),
            AppCommand::ExportXmp { assets } => self.export_xmp(&assets),
            AppCommand::Shutdown => {
                if let Some(tok) = self.active_scan_cancel.take() {
                    tok.cancel();
                }
                if let Some(handle) = self.scan_worker.take() {
                    let _ = handle.join();
                }
                let _ = self.shell.set_tray(uv_core::TrayState::Idle);
                self.persist_catalog()
            }
        }
    }

    fn sync_snapshot(&self) {
        let mut snap = self
            .snapshot
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cat) = &self.catalog {
            snap.library_id = Some(cat.library_id.clone());
            snap.library_name = cat.name.clone();
            snap.library_dir = self.active_library_dir.clone();
            snap.cache_dir = self.active_library_dir.as_ref().map(|d| d.join("cache"));
            snap.roots = cat.roots.clone();
            snap.paused = cat.paused;
            snap.counts = compute_counts(cat);
            snap.assets = cat.assets.clone();
            snap.tags = cat.tags.clone();
            snap.people_names = cat.people.clone();
            snap.people = build_person_views(cat);
            snap.duplicate_groups = build_duplicate_views(cat);
            snap.smart_folders = cat.smart_folders.clone();
        }
        snap.volumes = self.last_volumes.clone();
        snap.dependencies = self.last_dependencies.clone();
        snap.runtime_settings = self.runtime_settings.clone();
        snap.model_inventory = self.model_inventory.clone();
    }

    fn create_library(&mut self, path: &Path, name: &str) -> Result<(), UvError> {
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
            tags: HashMap::new(),
            people: HashMap::new(),
            smart_folders: default_smart_folders(),
        };

        self.active_library_dir = Some(path.to_path_buf());
        self.catalog = Some(catalog);
        self.search_orchestrator = None;
        if !self.config.headless {
            persist_last_library_dir(path);
        }
        if self.config.compute_embeddings {
            self.refresh_dependencies_preserving_cuda(Some(path));
        }
        let should_auto_resume = self
            .catalog
            .as_ref()
            .is_some_and(|c| !c.paused && !c.roots.is_empty());
        let lib_id_for_resume = self.catalog.as_ref().map(|c| c.library_id.clone());

        self.persist_catalog()?;
        self.sync_snapshot();
        self.emit_model_loaded();
        self.emit_library_opened();
        if should_auto_resume && let Some(lib_id) = lib_id_for_resume {
            let _ = self.scan_now(lib_id);
        }
        Ok(())
    }

    fn open_library(&mut self, path: &Path) -> Result<(), UvError> {
        let lib_dir = if path.is_file() {
            path.parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        } else {
            path.to_path_buf()
        };
        fs::create_dir_all(&lib_dir)?;
        fs::create_dir_all(lib_dir.join("cache"))?;

        let json_path = lib_dir.join("library.json");
        let mut catalog = if json_path.is_file() {
            let raw = fs::read_to_string(&json_path)?;
            serde_json::from_str::<LibraryCatalog>(&raw).map_err(|e| {
                UvError::InvalidInput(format!(
                    "corrupt library catalog {}: {e}",
                    json_path.display()
                ))
            })?
        } else {
            LibraryCatalog {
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
                tags: HashMap::new(),
                people: HashMap::new(),
                smart_folders: default_smart_folders(),
            }
        };
        if catalog.smart_folders.is_empty() {
            catalog.smart_folders = default_smart_folders();
        }
        sanitize_legacy_catalog_artifacts(&mut catalog);

        let db_candidate =
            if path.is_file() && path.extension().and_then(|e| e.to_str()) == Some("db") {
                Some(path.to_path_buf())
            } else {
                let default_db = lib_dir.join("library.db");
                default_db.is_file().then_some(default_db)
            };
        self.search_orchestrator = db_candidate.and_then(|db_path| {
            SqliteVecIndex::open(&db_path).ok().map(|idx| {
                SearchOrchestrator::new(Arc::new(idx), Arc::clone(&self.toolbox.embedder), None)
            })
        });

        self.active_library_dir = Some(lib_dir.clone());
        self.catalog = Some(catalog);
        if !self.config.headless {
            persist_last_library_dir(&lib_dir);
        }
        if self.config.compute_embeddings {
            self.refresh_dependencies_preserving_cuda(Some(&lib_dir));
        }
        let should_auto_resume = self
            .catalog
            .as_ref()
            .is_some_and(|c| !c.paused && !c.roots.is_empty());
        let lib_id_for_resume = self.catalog.as_ref().map(|c| c.library_id.clone());

        self.persist_catalog()?;
        self.sync_snapshot();
        self.emit_model_loaded();
        self.emit_library_opened();
        if should_auto_resume && let Some(lib_id) = lib_id_for_resume {
            let _ = self.scan_now(lib_id);
        }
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

        let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let paused = {
            let Some(cat) = self.catalog.as_mut() else {
                return Err(UvError::InvalidInput(
                    "no library is currently open".to_owned(),
                ));
            };
            if !cat.roots.iter().any(|r| r == &canon) {
                cat.roots.push(canon);
            }
            cat.paused
        };
        self.persist_catalog()?;
        self.sync_snapshot();
        if !paused {
            self.scan_now(library)?;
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
        if let Some(cat) = self.catalog.as_mut() {
            cat.roots.retain(|r| r != path && r != &canon);
            if remove_assets {
                cat.assets
                    .retain(|a| !a.path.starts_with(path) && !a.path.starts_with(&canon));
                cluster_faces_in_catalog(cat);
                find_duplicates_and_best_shots(cat);
                for asset in &mut cat.assets {
                    rebuild_text_blob(asset, &cat.tags, &cat.people);
                }
            }
        }
        self.persist_catalog()?;
        self.sync_snapshot();
        Ok(())
    }

    fn eject_volume(&mut self, mount_path: &Path) -> Result<(), UvError> {
        let mount_str = mount_path.to_string_lossy().replace('\'', "''");
        let drive_letter = mount_str
            .trim()
            .trim_end_matches(['\\', '/'])
            .to_owned();
        if drive_letter.len() == 2 && drive_letter.ends_with(':') {
            #[cfg(target_os = "windows")]
            {
                let script = format!(
                    "$shell = New-Object -ComObject Shell.Application; \
                     $item = $shell.Namespace(17).ParseName('{drive_letter}\\'); \
                     if ($item) {{ $item.InvokeVerb('Eject') }}"
                );
                let status = Command::new("powershell")
                    .args(["-NoProfile", "-Command", &script])
                    .output();
                if let Err(err) = status {
                    return Err(UvError::Platform(format!(
                        "Falha ao ejetar volume {drive_letter}: {err}"
                    )));
                }
            }
        }
        self.last_volumes = self.volumes.enumerate().unwrap_or_default();
        self.sync_snapshot();
        Ok(())
    }

    fn scan_now(&mut self, library: LibraryId) -> Result<(), UvError> {
        self.scan_now_with_mode(library, false)
    }

    fn scan_now_with_mode(
        &mut self,
        library: LibraryId,
        force_reprocess: bool,
    ) -> Result<(), UvError> {
        let Some(lib_dir) = self.active_library_dir.clone() else {
            return Err(UvError::InvalidInput(
                "no library is currently open".to_owned(),
            ));
        };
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

        if let Some(prev_cancel) = self.active_scan_cancel.take() {
            prev_cancel.cancel();
        }
        self.scan_generation = self.scan_generation.wrapping_add(1);
        let generation = self.scan_generation;

        let roots = cat.roots.clone();
        let existing_paths: HashSet<PathBuf> = if force_reprocess {
            HashSet::new()
        } else {
            cat.assets.iter().map(|a| a.path.clone()).collect()
        };
        let cancel = CancelToken::new();
        self.active_scan_cancel = Some(cancel.clone());

        let event_tx = self.event_tx.clone();
        let extra_tx = self.extra_tx.clone();
        let toolbox = Arc::clone(&self.toolbox);
        let compute_embeddings = self.config.compute_embeddings;
        let settings = self.runtime_settings.clone();
        let cache_dir = lib_dir.join("cache");

        let handle = thread::Builder::new()
            .name("uv-scan-worker".to_owned())
            .spawn(move || {
                let mut all_files = Vec::new();
                for root in &roots {
                    if cancel.is_cancelled() {
                        let _ = extra_tx.send(ServiceExtraCmd::ScanStopped { generation });
                        return;
                    }
                    match scan_directory(root, &cancel) {
                        Ok(mut files) => all_files.append(&mut files),
                        Err(UvError::Cancelled) => {
                            let _ = extra_tx.send(ServiceExtraCmd::ScanStopped { generation });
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
                let _ = extra_tx.send(ServiceExtraCmd::ScanProgressTick {
                    generation,
                    done: 0,
                    total,
                    rel_path: None,
                });

                for (idx, file) in all_files.into_iter().enumerate() {
                    if cancel.is_cancelled() {
                        let _ = extra_tx.send(ServiceExtraCmd::ScanStopped { generation });
                        return;
                    }
                    let done = (idx + 1) as u64;
                    if !existing_paths.contains(&file.abs_path) {
                        match ServiceActor::ingest_single_file_with_tools(
                            &toolbox,
                            compute_embeddings,
                            &settings,
                            &file.abs_path,
                            &file.rel_path,
                            &file.file_name,
                            file.kind,
                            &cache_dir,
                        ) {
                            Ok(asset) => {
                                let _ = extra_tx.send(ServiceExtraCmd::ScanAssetIngested {
                                    generation,
                                    asset: Box::new(asset),
                                    done,
                                    total,
                                    rel_path: file.rel_path,
                                    replace_existing: force_reprocess,
                                });
                            }
                            Err(err) => {
                                let _ = event_tx.send(AppEvent::JobFailed {
                                    asset: None,
                                    kind: "ingest_asset".to_owned(),
                                    error: format!("{}: {err}", file.rel_path),
                                });
                                let _ = extra_tx.send(ServiceExtraCmd::ScanProgressTick {
                                    generation,
                                    done,
                                    total,
                                    rel_path: Some(file.rel_path),
                                });
                            }
                        }
                    } else {
                        let _ = extra_tx.send(ServiceExtraCmd::ScanProgressTick {
                            generation,
                            done,
                            total,
                            rel_path: Some(file.rel_path),
                        });
                    }
                }

                let _ = extra_tx.send(ServiceExtraCmd::ScanCompleted { generation });
            })
            .map_err(|e| UvError::Platform(format!("failed to spawn scan worker: {e}")))?;

        self.scan_worker = Some(handle);
        Ok(())
    }

    fn ingest_single_file_with_tools(
        toolbox: &IngestToolbox,
        compute_embeddings: bool,
        settings: &RuntimeSettings,
        abs_path: &Path,
        rel_path: &str,
        file_name: &str,
        kind: AssetKind,
        cache_dir: &Path,
    ) -> Result<CatalogAsset, UvError> {
        let info = toolbox.probe.probe(abs_path)?;
        let chash = content_hash(abs_path)?;
        let chash_hex = hex_encode(&chash);

        let mut phash = None;
        let mut thumb_256_path = None;
        let mut thumb_1024_path = None;
        let mut dominant_color = None;
        let mut aspect_ratio = None;
        let mut visual_vec_f32 = None;
        let mut transcript_segments = Vec::new();
        let mut ocr_blocks = Vec::new();
        let mut scenes = Vec::new();
        let mut face_entries = Vec::new();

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
                if toolbox
                    .thumb
                    .generate_with_details(
                        abs_path,
                        ThumbRequest {
                            variant: ThumbVariant::Thumb1024,
                            max_edge_px: 1024,
                            ts_ms: None,
                            out_path: out_1024,
                        },
                    )
                    .is_ok()
                {
                    thumb_1024_path = Some(rel_1024.to_string_lossy().replace('\\', "/"));
                }

                if compute_embeddings && let Ok(img) = image::open(abs_path) {
                    let rgba = img.to_rgba8();
                    let rgba_input = uv_core::RgbaImage {
                        width: rgba.width(),
                        height: rgba.height(),
                        data: rgba.into_raw(),
                    };

                    if settings.enable_visual_embeddings
                        && let Ok(mats) = toolbox.embedder.embed_images_matryoshka(&[
                            uv_core::ImageInput {
                                pixels: rgba_input.clone(),
                            },
                        ])
                        && let Some(first) = mats.first()
                        && let Ok(vec_f32) = first.full_f32.to_f32_vec()
                    {
                        visual_vec_f32 = Some(vec_f32);
                    }

                    extract_ocr_and_faces(
                        toolbox,
                        settings,
                        &rgba_input,
                        0,
                        &mut ocr_blocks,
                        &mut face_entries,
                    );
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
                            scenes.push(SceneSnippet {
                                start_ms: s.start_ms,
                                end_ms: s.end_ms,
                            });
                        }
                    }
                }
                if scenes.is_empty() {
                    scenes.push(SceneSnippet {
                        start_ms: 0,
                        end_ms: duration,
                    });
                }

                let rep_ts = if duration > 1_000 {
                    (duration / 4).clamp(500, 3_000)
                } else {
                    0
                };
                let rel_256 = content_addressed_rel_path(
                    &chash,
                    ThumbVariant::Thumb256,
                    Some(rep_ts),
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
                            ts_ms: Some(rep_ts),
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
                    Some(rep_ts),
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
                            ts_ms: Some(rep_ts),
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

                if let Ok(details) = thumb_res {
                    dominant_color = details.result.dominant_color;
                    aspect_ratio = Some(details.aspect_ratio);
                    thumb_256_path = Some(rel_256.to_string_lossy().replace('\\', "/"));

                    let analysis_path = if hires_ok && out_1024.is_file() {
                        &out_1024
                    } else {
                        &out_256
                    };
                    if compute_embeddings && let Ok(img) = image::open(analysis_path) {
                        let rgba = img.to_rgba8();
                        let rgba_input = uv_core::RgbaImage {
                            width: rgba.width(),
                            height: rgba.height(),
                            data: rgba.into_raw(),
                        };
                        if settings.enable_visual_embeddings
                            && let Ok(mats) = toolbox.embedder.embed_images_matryoshka(&[
                                uv_core::ImageInput {
                                    pixels: rgba_input.clone(),
                                },
                            ])
                            && let Some(first) = mats.first()
                            && let Ok(vec_f32) = first.full_f32.to_f32_vec()
                        {
                            visual_vec_f32 = Some(vec_f32);
                        }
                        extract_ocr_and_faces(
                            toolbox,
                            settings,
                            &rgba_input,
                            rep_ts,
                            &mut ocr_blocks,
                            &mut face_entries,
                        );
                    }

                    // Secondary high-res OCR check near 70% duration for videos whose text appears later.
                    if compute_embeddings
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
                                        });
                                    }
                                }
                            }
                        }
                        let _ = fs::remove_file(&late_path);
                    }
                }

                if compute_embeddings && settings.enable_asr {
                    let max_audio_ms = (settings.max_audio_transcribe_secs.max(1) as i64) * 1000;
                    let audio_samples = uv_media::FfmpegVideoDecoder::new()
                        .open(abs_path)
                        .and_then(|mut s| s.audio_samples(0..duration.min(max_audio_ms)));
                    if let Ok(audio) = audio_samples
                        && !audio.samples.is_empty()
                    {
                        extract_speech_snippets(
                            &toolbox.vad,
                            &toolbox.asr,
                            &audio,
                            &mut transcript_segments,
                        );
                    }
                }
            }
            AssetKind::Audio => {
                let duration = info.duration_ms.unwrap_or(5_000).max(500);
                if compute_embeddings
                    && settings.enable_asr
                    && let Ok(mut session) =
                        uv_core::VideoDecoder::open(&uv_media::FfmpegVideoDecoder::new(), abs_path)
                    && let Ok(audio) = session.audio_samples(
                        0..duration.min((settings.max_audio_transcribe_secs.max(5) as i64) * 1000),
                    )
                    && !audio.samples.is_empty()
                {
                    extract_speech_snippets(
                        &toolbox.vad,
                        &toolbox.asr,
                        &audio,
                        &mut transcript_segments,
                    );
                }
            }
            AssetKind::Other => {}
        }

        let mut asset = CatalogAsset {
            id: 0,
            path: abs_path.to_path_buf(),
            rel_path: rel_path.to_owned(),
            file_name: file_name.to_owned(),
            kind,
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
        };
        asset.best_shot_score = compute_asset_quality_score(&asset);
        asset.text_blob = build_asset_text_blob(&asset, &HashMap::new(), &HashMap::new());
        Ok(asset)
    }

    fn pause_indexing(&mut self, library: LibraryId, paused: bool) -> Result<(), UvError> {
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
        } else {
            let _ = self.shell.set_tray(uv_core::TrayState::Idle);
            self.persist_catalog()?;
            self.sync_snapshot();
            let has_roots = self
                .catalog
                .as_ref()
                .is_some_and(|c| !c.roots.is_empty());
            if has_roots {
                let _ = self.scan_now(library);
            }
        }
        Ok(())
    }

    fn search(&mut self, request: SearchRequest, token: SearchToken) -> Result<(), UvError> {
        let started = Instant::now();
        let cancel = CancelToken::new();
        self.active_searches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(token, cancel.clone());

        if let Some(orch) = &self.search_orchestrator
            && self.catalog.as_ref().is_none_or(|c| c.assets.is_empty())
        {
            let mut forward = |ev: AppEvent| {
                let _ = self.event_tx.send(ev);
            };
            let res = orch.search(&request, token, &cancel, &mut forward);
            self.active_searches
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&token);
            return res.map(|_| ());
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
        let query_tokens = tokenize_ptbr(semantic_text);

        let mut partial_moments = Vec::new();
        let mut speech_hits = 0usize;
        let mut ocr_hits = 0usize;
        let mut face_hits = 0usize;

        for asset in &cat.assets {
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
                    let norm_seg = normalize_ptbr(&seg.text);
                    if query_tokens.iter().any(|t| norm_seg.contains(t.as_str())) {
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
                    let norm_blk = normalize_ptbr(&blk.text);
                    if query_tokens.iter().any(|t| norm_blk.contains(t.as_str())) {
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
            }

            for pid in &asset.people {
                if let Some(pname) = cat.people.get(pid) {
                    let norm_p = normalize_ptbr(pname);
                    if query_tokens.iter().any(|t| norm_p.contains(t.as_str()))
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

            let lex_hits = query_tokens
                .iter()
                .filter(|t| asset.text_blob.contains(t.as_str()))
                .count();
            if query_tokens.is_empty() || lex_hits > 0 || !evidence.is_empty() {
                let score = if query_tokens.is_empty() {
                    1.0
                } else {
                    ((lex_hits as f32) / (query_tokens.len() as f32))
                        + (evidence.len() as f32 * 0.25)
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
            self.active_searches
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&token);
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
            let mut visual_candidates: Vec<(&CatalogAsset, f32)> = Vec::new();
            let mut sum_sim = 0.0_f64;
            let mut sum_sq_sim = 0.0_f64;

            for asset in &cat.assets {
                if cancel.is_cancelled() {
                    break;
                }
                if !matches_filters(asset, &request.filters, &plan.filters) {
                    continue;
                }
                if let Some(vis) = &asset.visual_vec_f32 {
                    let sim = if vis.len() == q_full.len() {
                        cosine_similarity_f32(&q_full, vis).unwrap_or(0.0)
                    } else if let Some(qs) = q_search.as_deref()
                        && vis.len() == qs.len()
                    {
                        cosine_similarity_f32(qs, vis).unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let sim_f64 = f64::from(sim);
                    sum_sim += sim_f64;
                    sum_sq_sim += sim_f64 * sim_f64;
                    visual_candidates.push((asset, sim));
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

            for (asset, sim) in visual_candidates {
                if sim >= threshold {
                    channels.visual_hits += 1;
                    if let Some(existing) = final_items.iter_mut().find(|m| m.asset == asset.id) {
                        existing.score += sim;
                        existing.evidence.push(Evidence::Visual {
                            score: sim,
                            scene: None,
                            ts_ms: None,
                        });
                    } else {
                        final_items.push(Moment {
                            asset: asset.id,
                            kind: asset.kind,
                            start_ms: None,
                            end_ms: asset.duration_ms,
                            score: sim,
                            evidence: vec![Evidence::Visual {
                                score: sim,
                                scene: None,
                                ts_ms: None,
                            }],
                            thumbnail: asset.thumb_256_path.clone(),
                        });
                    }
                }
            }
        }

        final_items.sort_by(|a, b| b.score.total_cmp(&a.score));
        if request.mode == SearchMode::Deep && !semantic_text.is_empty() && !final_items.is_empty() {
            let top_n = final_items.len().min(50);
            let mut docs = Vec::with_capacity(top_n);
            for m in final_items.iter().take(top_n) {
                let text = cat
                    .assets
                    .iter()
                    .find(|a| a.id == m.asset)
                    .map(|a| a.text_blob.as_str())
                    .unwrap_or("");
                docs.push(text);
            }
            if let Ok(reranked) = self.reranker.rerank(semantic_text, &docs, top_n) {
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

        self.active_searches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&token);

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
        self.persist_catalog()?;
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
        self.persist_catalog()?;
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
        self.persist_catalog()?;
        self.sync_snapshot();
        for aid in updated {
            self.emit(AppEvent::AssetUpdated { asset: aid });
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
        cat.people.insert(person, trimmed);
        for asset in &mut cat.assets {
            if asset.people.contains(&person) {
                rebuild_text_blob(asset, &cat.tags, &cat.people);
            }
        }
        self.persist_catalog()?;
        self.sync_snapshot();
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
        self.persist_catalog()?;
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

        for asset_id in assets {
            if let Some(entry) = cat.assets.iter_mut().find(|a| a.id == *asset_id) {
                let sidecar_path = sidecar_xmp_path(&entry.path);
                let xml = render_xmp_sidecar(entry, &tags_snapshot, &people_snapshot);
                if let Some(parent) = sidecar_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&sidecar_path, xml)?;
                entry.xmp_exported = true;
                exported_ids.push(*asset_id);
            }
        }

        self.persist_catalog()?;
        self.sync_snapshot();
        for aid in exported_ids {
            self.emit(AppEvent::AssetUpdated { asset: aid });
        }
        Ok(())
    }

    fn persist_catalog(&self) -> Result<(), UvError> {
        let (Some(dir), Some(cat)) = (&self.active_library_dir, &self.catalog) else {
            return Ok(());
        };
        let json_path = dir.join("library.json");
        let tmp_path = dir.join("library.json.tmp");
        let serialized = serde_json::to_string_pretty(cat)
            .map_err(|e| UvError::Platform(format!("serialize catalog: {e}")))?;
        fs::write(&tmp_path, serialized)?;
        fs::rename(tmp_path, json_path)?;
        Ok(())
    }
}

fn extract_ocr_and_faces(
    toolbox: &IngestToolbox,
    settings: &RuntimeSettings,
    rgba_input: &uv_core::RgbaImage,
    ts_ms: TsMs,
    ocr_blocks: &mut Vec<OcrSnippet>,
    face_entries: &mut Vec<FaceSnippet>,
) {
    if settings.enable_ocr
        && let Ok(lines) = toolbox.ocr.recognize(rgba_input)
    {
        for line in lines {
            let trimmed = line.text.trim();
            if !trimmed.is_empty() {
                let next_id = (ocr_blocks.len() + 1) as i64;
                ocr_blocks.push(OcrSnippet {
                    block_id: next_id,
                    ts_ms,
                    text: trimmed.to_owned(),
                });
            }
        }
    }

    if settings.enable_face_detection
        && let Ok(boxes) = toolbox.face_detector.detect(rgba_input)
    {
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
            });
        }
    }
}

fn extract_speech_snippets(
    vad: &SileroVadDetector,
    asr: &ParakeetTranscriber,
    audio: &uv_core::AudioSamples,
    out: &mut Vec<TranscriptSnippet>,
) {
    let vad_segs = vad
        .detect(audio, &VadOptions::default())
        .unwrap_or_default();
    if vad_segs.is_empty() || audio.sample_rate_hz == 0 || audio.samples.is_empty() {
        return;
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

    for (chunk_start_ms, chunk_end_ms) in chunks {
        let s_idx = ((chunk_start_ms * sr) / 1_000).clamp(0, total_samples as i64) as usize;
        let e_idx = ((chunk_end_ms * sr) / 1_000).clamp(s_idx as i64, total_samples as i64) as usize;
        if e_idx <= s_idx + (audio.sample_rate_hz as usize / 10) {
            continue;
        }
        let sub_audio = uv_core::AudioSamples {
            sample_rate_hz: audio.sample_rate_hz,
            samples: audio.samples[s_idx..e_idx].to_vec(),
        };
        if let Ok(tx) = asr.transcribe(&sub_audio, &opts, &|_| {}, &cancel) {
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
                    });
                }
            }
        }
    }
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

fn sanitize_legacy_catalog_artifacts(cat: &mut LibraryCatalog) {
    let mut stripped_assets = 0usize;
    for asset in &mut cat.assets {
        let before = asset.ocr_blocks.len();
        asset
            .ocr_blocks
            .retain(|b| !b.text.trim_start().starts_with("OCR-REGION-"));
        if asset.ocr_blocks.len() != before {
            stripped_assets += 1;
            rebuild_text_blob(asset, &cat.tags, &cat.people);
        }
    }
    let pruned = prune_orphan_people(cat);
    if stripped_assets > 0 || pruned {
        for asset in &mut cat.assets {
            rebuild_text_blob(asset, &cat.tags, &cat.people);
        }
    }
}

fn cluster_faces_in_catalog(cat: &mut LibraryCatalog) {
    const FACE_CLUSTER_SIM_THRESHOLD: f32 = 0.40;
    struct Centroid {
        pid: PersonId,
        sum: Vec<f32>,
        unit: Vec<f32>,
        count: usize,
    }
    let mut centroids: Vec<Centroid> = Vec::new();
    let mut pid_idx: HashMap<PersonId, usize> = HashMap::new();

    for asset in &cat.assets {
        for f in &asset.face_entries {
            if let Some(pid) = f.person_id
                && !f.embedding.is_empty()
            {
                if let Some(&idx) = pid_idx.get(&pid) {
                    let c = &mut centroids[idx];
                    if c.sum.len() == f.embedding.len() {
                        for (s, &v) in c.sum.iter_mut().zip(&f.embedding) {
                            *s += v;
                        }
                        c.count += 1;
                        c.unit = c.sum.clone();
                        l2_normalize_vec(&mut c.unit);
                    }
                } else {
                    let mut unit = f.embedding.clone();
                    l2_normalize_vec(&mut unit);
                    let idx = centroids.len();
                    centroids.push(Centroid {
                        pid,
                        sum: f.embedding.clone(),
                        unit,
                        count: 1,
                    });
                    pid_idx.insert(pid, idx);
                }
            }
        }
    }

    for asset in &mut cat.assets {
        let mut person_set: Vec<PersonId> = Vec::new();
        for f in &mut asset.face_entries {
            if let Some(pid) = f.person_id {
                if !person_set.contains(&pid) {
                    person_set.push(pid);
                }
                continue;
            }
            let mut matched_idx = None;
            let mut best_sim = FACE_CLUSTER_SIM_THRESHOLD;
            if !f.embedding.is_empty() {
                for (c_idx, c) in centroids.iter().enumerate() {
                    if let Ok(sim) = cosine_similarity_f32(&f.embedding, &c.unit)
                        && sim >= best_sim
                    {
                        best_sim = sim;
                        matched_idx = Some(c_idx);
                    }
                }
            }
            let pid = if let Some(c_idx) = matched_idx {
                let c = &mut centroids[c_idx];
                if c.sum.len() == f.embedding.len() {
                    for (s, &v) in c.sum.iter_mut().zip(&f.embedding) {
                        *s += v;
                    }
                    c.count += 1;
                    c.unit = c.sum.clone();
                    l2_normalize_vec(&mut c.unit);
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
                    let c_idx = centroids.len();
                    centroids.push(Centroid {
                        pid: new_pid,
                        sum: f.embedding.clone(),
                        unit,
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

fn find_duplicates_and_best_shots(cat: &mut LibraryCatalog) {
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

        let best_idx = members.iter().copied().max_by(|&a, &b| {
            cat.assets[a]
                .best_shot_score
                .total_cmp(&cat.assets[b].best_shot_score)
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
        })
        .collect();
    views.sort_by(|a, b| {
        b.face_count
            .cmp(&a.face_count)
            .then(a.person_id.cmp(&b.person_id))
    });
    views
}

fn build_duplicate_views(cat: &LibraryCatalog) -> Vec<DuplicateGroupView> {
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
            let best_asset_id = list.iter().find(|a| a.is_best_shot).map(|a| a.id);
            DuplicateGroupView {
                group_id: gid,
                is_exact,
                asset_ids: list.iter().map(|a| a.id).collect(),
                best_asset_id,
            }
        })
        .collect();
    out.sort_by(|a, b| a.group_id.cmp(&b.group_id));
    out
}

fn build_asset_text_blob(
    asset: &CatalogAsset,
    tags: &HashMap<TagId, String>,
    people: &HashMap<PersonId, String>,
) -> String {
    let mut parts = vec![asset.file_name.clone(), asset.rel_path.clone()];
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
        if let Some(p) = people.get(pid)
            && p != &format!("Pessoa {pid}")
        {
            parts.push(p.clone());
        }
    }
    for seg in &asset.transcript_segments {
        parts.push(seg.text.clone());
    }
    for blk in &asset.ocr_blocks {
        parts.push(blk.text.clone());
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

/// Returns the `.xmp` sidecar path for a media file (`photo.jpg` -> `photo.jpg.xmp`).
pub fn sidecar_xmp_path(media_path: &Path) -> PathBuf {
    let mut os = media_path.as_os_str().to_os_string();
    os.push(".xmp");
    PathBuf::from(os)
}

/// Renders an Adobe XMP RDF XML sidecar payload on demand (Spec Section 3.4: never mutates originals).
pub fn render_xmp_sidecar(
    asset: &CatalogAsset,
    tags: &HashMap<TagId, String>,
    people: &HashMap<PersonId, String>,
) -> String {
    let mut subjects = String::new();
    for tid in &asset.tags {
        if let Some(name) = tags.get(tid) {
            subjects.push_str(&format!(
                "          <rdf:li>{}</rdf:li>\n",
                xml_escape(name)
            ));
        }
    }
    let mut person_bag = String::new();
    for pid in &asset.people {
        if let Some(name) = people.get(pid) {
            person_bag.push_str(&format!(
                "          <rdf:li>{}</rdf:li>\n",
                xml_escape(name)
            ));
        }
    }
    let gps_xml = match (asset.gps_lat, asset.gps_lon) {
        (Some(lat), Some(lon)) => format!(
            "      <exif:GPSLatitude>{lat:.6}</exif:GPSLatitude>\n      <exif:GPSLongitude>{lon:.6}</exif:GPSLongitude>\n"
        ),
        _ => String::new(),
    };

    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n\
  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
    <rdf:Description rdf:about=\"\"\n\
      xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
      xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n\
      xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"\n\
      xmlns:Iptc4xmpExt=\"http://iptc.org/std/Iptc4xmpExt/2008-02-29/\"\n\
      xmlns:ultravision=\"https://ultravision.local/ns/1.0/\">\n\
      <xmp:Rating>{rating}</xmp:Rating>\n\
      <ultravision:Favorite>{fav}</ultravision:Favorite>\n\
      <ultravision:Kind>{kind}</ultravision:Kind>\n\
{gps_xml}\
      <dc:title>\n\
        <rdf:Alt>\n\
          <rdf:li xml:lang=\"x-default\">{title}</rdf:li>\n\
        </rdf:Alt>\n\
      </dc:title>\n\
      <dc:subject>\n\
        <rdf:Bag>\n\
{subjects}\
        </rdf:Bag>\n\
      </dc:subject>\n\
      <Iptc4xmpExt:PersonInImage>\n\
        <rdf:Bag>\n\
{person_bag}\
        </rdf:Bag>\n\
      </Iptc4xmpExt:PersonInImage>\n\
    </rdf:Description>\n\
  </rdf:RDF>\n\
</x:xmpmeta>\n\
<?xpacket end=\"w\"?>\n",
        rating = asset.rating,
        fav = asset.favorite,
        kind = asset.kind.as_str(),
        title = xml_escape(&asset.file_name),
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

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}
