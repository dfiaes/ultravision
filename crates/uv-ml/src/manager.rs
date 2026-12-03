//! VRAM budget enforcement (F4.8).
//!
//! # Approved 6 GB combinations (D3/D17, RTX 3060 6 GB reference)
//!
//! The budget is an **estimate**, not a driver measurement: every loaded ONNX session is priced
//! at its declared weight bytes × [`VRAM_OVERHEAD_PERCENT`] (activations, CUDA/DirectML context,
//! workspace and allocator fragmentation). With the default 5 GiB budget the approved
//! combinations are:
//!
//! - Resident, always allowed: SigLIP 2 text (`EmbedText`) + BGE reranker (`Rerank`), the pair
//!   `preload_resident` keeps warm (~1.0–1.3 GiB estimated together, depending on dtype).
//! - One heavy job at a time (`max_concurrent_heavy_jobs = 1`): SigLIP 2 vision, Parakeet ASR,
//!   PP-OCR, SCRFD + ArcFace, Florence-2 VLM or EmbeddingGemma audio. A second heavy model is
//!   only *kept* loaded when the budget still has room; execution is always serialized.
//! - Idle heavy sessions are unloaded in LRU order when a new heavy model would not fit, and a
//!   model with an active `acquire` lease is never unloaded.
//!
//! Out of scope on 6 GB: two heavy models executing concurrently, Florence-2 decoder + ASR
//! resident on top of the resident pair, and any model whose declared weights alone exceed the
//! budget while a GPU provider is in use (refused with `VramExhausted`). CPU-only execution
//! fail-opens instead, because it does not consume VRAM.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tracing::{debug, info, warn};
use uv_core::{
    ModelGuard, ModelId, ModelManager, ModelRelease, ModelRole, ModelStats, UvError, model_ids,
};

use crate::manifest::{
    ModelManifest, VerifiedModel, model_ids_for_role, primary_model_id_for_role,
};
use crate::ort_runtime::{
    ExecutionProviderKind, ExecutionProviderPreference, OrtSessionHandle,
    detect_nvidia_cuda_hardware,
};

/// Default VRAM budget: 5 GiB of the 6 GiB RTX 3060 reference card.
///
/// The remaining ~1 GiB is deliberately reserved for the Windows desktop/WDDM, driver
/// allocations and allocator fragmentation, so a model that fits this budget still has headroom
/// against a real out-of-memory event.
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// Overhead reserved on top of the declared ONNX weight bytes: 115% of the on-disk size.
///
/// Covers activation buffers, the execution-provider context/workspace and allocator
/// fragmentation. It is a documented estimate, not a measurement.
pub const VRAM_OVERHEAD_PERCENT: u64 = 115;

/// Applies [`VRAM_OVERHEAD_PERCENT`] to a declared ONNX weight size.
pub const fn apply_vram_overhead(weight_bytes: u64) -> u64 {
    weight_bytes.saturating_mul(VRAM_OVERHEAD_PERCENT) / 100
}

/// Default idle timeout before unloading non-resident models: 60 seconds.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Policy controlling how `OrtModelManager` handles unpinned or missing ONNX weight files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelLoadPolicy {
    /// Require valid pinned SHA-256 weights on disk and an ONNX Runtime session.
    StrictManifest,
    /// Verify weights strictly whenever pinned, and fall back to deterministic offline execution
    /// when weights are missing or unpinned (`"TODO"`). Divergent checksums are ALWAYS rejected.
    #[default]
    DeterministicFallback,
}

/// Configuration for [`OrtModelManager`].
#[derive(Clone, Debug)]
pub struct ModelManagerConfig {
    /// Estimated VRAM ceiling shared by all loaded sessions.
    pub vram_budget_bytes: u64,
    /// Roles treated as heavy GPU jobs: serialized to `max_concurrent_heavy_jobs` at a time and
    /// the only roles evicted to make room for another heavy model.
    pub heavy_roles: Vec<ModelRole>,
    /// Maximum number of heavy GPU jobs executing at the same time (default `1`).
    pub max_concurrent_heavy_jobs: usize,
    pub idle_timeout: Duration,
    pub resident_roles: Vec<ModelRole>,
    pub ep_preference: ExecutionProviderPreference,
    pub intra_threads: usize,
    pub load_policy: ModelLoadPolicy,
    pub models_dir: Option<PathBuf>,
    pub manifest: Option<ModelManifest>,
    /// Explicit ASR selection; otherwise prefer installed PT-BR weights.
    pub asr_model_id: Option<ModelId>,
    /// Per-role estimated VRAM footprint in bytes. Overrides the manifest-derived estimate.
    pub role_vram_overrides: HashMap<ModelRole, u64>,
}

impl Default for ModelManagerConfig {
    fn default() -> Self {
        Self {
            vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
            heavy_roles: vec![
                ModelRole::EmbedVision,
                ModelRole::EmbedAudio,
                ModelRole::Asr,
                ModelRole::Ocr,
                ModelRole::Face,
                ModelRole::Llm,
                ModelRole::Vlm,
            ],
            max_concurrent_heavy_jobs: 1,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            resident_roles: vec![ModelRole::EmbedText, ModelRole::Rerank],
            ep_preference: ExecutionProviderPreference::Auto,
            intra_threads: 4,
            load_policy: ModelLoadPolicy::DeterministicFallback,
            models_dir: None,
            manifest: None,
            asr_model_id: None,
            role_vram_overrides: HashMap::new(),
        }
    }
}

impl ModelManagerConfig {
    /// Selects the installed ASR model, preserving the legacy model when PT-BR is absent.
    pub fn selected_asr_model_id(&self) -> ModelId {
        if let Some(id) = self.asr_model_id {
            return id;
        }
        if let (Some(manifest), Some(dir)) = (&self.manifest, &self.models_dir)
            && let Some(model) = manifest.find(model_ids::ASR_PARAKEET_PTBR.as_str())
            && !model.files.is_empty()
            && model
                .files
                .iter()
                .all(|file| dir.join(&file.path).is_file())
        {
            return model_ids::ASR_PARAKEET_PTBR;
        }
        model_ids::ASR_PARAKEET_V3
    }

    /// Estimated VRAM footprint of `role` in bytes, or `None` when the size is unknown.
    ///
    /// Resolution order:
    /// 1. `role_vram_overrides` — explicit operator override, always trusted;
    /// 2. manifest `.onnx` weight `bytes` for the dtype variant that would actually be selected
    ///    (the `fp16` variant when the provider prefers it and its files are installed, else the
    ///    baseline files), multiplied by [`VRAM_OVERHEAD_PERCENT`];
    /// 3. `None` — no trustworthy size, so the role is **not** counted against the budget.
    pub fn estimated_vram_bytes(&self, role: ModelRole) -> Option<u64> {
        if let Some(bytes) = self.role_vram_overrides.get(&role) {
            return Some(*bytes);
        }
        self.manifest_estimated_vram_bytes(role)
    }

    /// Returns `true` when `role` is configured as a heavy GPU job.
    pub fn is_heavy(&self, role: ModelRole) -> bool {
        self.heavy_roles.contains(&role)
    }

    pub fn is_resident(&self, role: ModelRole) -> bool {
        self.resident_roles.contains(&role)
    }

    /// Returns `true` when the configured execution provider can execute fp16 weights.
    ///
    /// `Auto`/`Cuda`/`DirectML` are GPU-capable providers; `Cpu` stays on the int8 baseline.
    pub fn prefers_fp16(&self) -> bool {
        !matches!(self.ep_preference, ExecutionProviderPreference::Cpu)
    }

    /// Sums the declared ONNX weight bytes of every manifest model mapped to `role`.
    fn manifest_estimated_vram_bytes(&self, role: ModelRole) -> Option<u64> {
        let manifest = self.manifest.as_ref()?;
        let models = if role == ModelRole::Asr {
            manifest
                .find(self.selected_asr_model_id().as_str())
                .into_iter()
                .collect()
        } else {
            manifest.find_by_role(role)
        };
        if models.is_empty() {
            return None;
        }

        let prefer_fp16 = self.prefers_fp16();
        let mut total_onnx_bytes = 0u64;
        for model in models {
            // Mirror `verify_model_preferring`: the fp16 variant only counts when every file is
            // already installed; otherwise the baseline files are what would load.
            let variant_files = if prefer_fp16 {
                self.models_dir.as_deref().and_then(|dir| {
                    model
                        .variants
                        .iter()
                        .find(|variant| {
                            variant.dtype.eq_ignore_ascii_case("fp16")
                                && !variant.files.is_empty()
                                && variant
                                    .files
                                    .iter()
                                    .all(|file| dir.join(&file.path).is_file())
                        })
                        .map(|variant| variant.files.as_slice())
                })
            } else {
                None
            };
            let files = variant_files.unwrap_or(model.files.as_slice());
            let mut model_onnx_bytes = 0u64;
            for file in files {
                if file.path.ends_with(".onnx") {
                    model_onnx_bytes = model_onnx_bytes.saturating_add(file.bytes);
                }
            }
            if model_onnx_bytes == 0 {
                return None;
            }
            total_onnx_bytes = total_onnx_bytes.saturating_add(model_onnx_bytes);
        }

        Some(apply_vram_overhead(total_onnx_bytes))
    }
}

/// Rough VRAM footprint (in bytes) per M0 model role.
///
/// Kept for callers that have no manifest to price models from. [`OrtModelManager`] no longer
/// uses it implicitly: it prices each role from the manifest weight bytes and treats an unknown
/// size as "not counted" ([`ModelManagerConfig::estimated_vram_bytes`]).
pub const fn default_role_vram_bytes(role: ModelRole) -> u64 {
    match role {
        ModelRole::EmbedText => 650 * 1024 * 1024, // ~650 MiB (resident)
        ModelRole::Rerank => 550 * 1024 * 1024,    // ~550 MiB (resident)
        ModelRole::EmbedVision => 900 * 1024 * 1024, // ~900 MiB (on-demand)
        ModelRole::EmbedAudio => 800 * 1024 * 1024, // ~800 MiB (on-demand)
        ModelRole::Vad => 4 * 1024 * 1024,         // ~4 MiB (CPU)
        ModelRole::Asr => 1_200 * 1024 * 1024,     // ~1.2 GiB (on-demand)
        ModelRole::Ocr => 300 * 1024 * 1024,       // ~300 MiB (on-demand)
        ModelRole::Face => 450 * 1024 * 1024,      // ~450 MiB (on-demand)
        ModelRole::Llm => 2_500 * 1024 * 1024,     // ~2.5 GiB (on-demand)
        ModelRole::Vlm => 3_000 * 1024 * 1024,     // ~3.0 GiB (on-demand)
    }
}

/// Returns `true` for heavy GPU roles serialized to at most 1 concurrent execution.
pub const fn is_heavy_gpu_role(role: ModelRole) -> bool {
    matches!(
        role,
        ModelRole::EmbedVision
            | ModelRole::EmbedAudio
            | ModelRole::Asr
            | ModelRole::Ocr
            | ModelRole::Face
            | ModelRole::Llm
            | ModelRole::Vlm
    )
}

/// One ONNX session committed for a loaded role, tagged with the manifest model that owns it.
#[derive(Clone, Debug)]
struct LoadedSession {
    /// Manifest model id that produced this session (`siglip2-base-vision`, ...).
    model_id: String,
    /// Dtype of the weights actually selected on disk for `model_id`.
    dtype: String,
    /// Measured build time of this model's sessions, when the clock was available.
    load_ms: Option<u64>,
    handle: OrtSessionHandle,
}

/// Outcome of verifying weights and committing ONNX sessions for one role.
struct PreparedBackend {
    backend: ExecutionProviderKind,
    sessions: Vec<LoadedSession>,
    used_cpu_fallback: bool,
    dtype: Option<String>,
    /// Estimated VRAM of the verified `.onnx` files that were committed, or `None` when the
    /// deterministic offline backend was used (no session, no VRAM).
    estimated_vram_bytes: Option<u64>,
}

#[derive(Clone, Debug)]
struct LoadedSlot {
    /// Estimated VRAM for this slot, `None` when no trustworthy size is known (the role then
    /// does not count against the budget).
    vram_bytes: Option<u64>,
    resident: bool,
    active_leases: usize,
    last_used_at: Instant,
    last_used_unix_ms: i64,
    /// Wall-clock time (Unix ms) at which the slot was committed.
    loaded_at_ms: i64,
    lru_seq: u64,
    backend: ExecutionProviderKind,
    /// Dtype of the weights actually loaded (`fp16`, `int8`, ...), if any.
    dtype: Option<String>,
    sessions: Vec<LoadedSession>,
}

#[derive(Debug, Default)]
struct ManagerState {
    slots: HashMap<ModelRole, LoadedSlot>,
    next_seq: u64,
    eviction_count: u64,
    idle_eviction_count: u64,
    cpu_fallback_count: u64,
}

impl ManagerState {
    fn resident_bytes(&self) -> u64 {
        self.slots.values().filter_map(|slot| slot.vram_bytes).sum()
    }

    fn last_used_ms(&self) -> Option<i64> {
        self.slots.values().map(|s| s.last_used_unix_ms).max()
    }

    fn evict_idle_at(&mut self, now: Instant, timeout: Duration) -> usize {
        let expired: Vec<ModelRole> = self
            .slots
            .iter()
            .filter(|(_, slot)| {
                !slot.resident
                    && slot.active_leases == 0
                    && now.saturating_duration_since(slot.last_used_at) >= timeout
            })
            .map(|(role, _)| *role)
            .collect();

        let count = expired.len();
        for role in expired {
            if let Some(slot) = self.slots.remove(&role) {
                self.idle_eviction_count += 1;
                info!(
                    role = ?role,
                    freed_bytes = slot.vram_bytes,
                    "unloaded idle model after timeout"
                );
            }
        }
        count
    }

    /// Evicts idle LRU slots until `needed_bytes` fits the budget.
    ///
    /// A slot with an active lease is never a candidate. When `only_roles` is set, only those
    /// roles may be evicted (heavy jobs making room for another heavy job).
    fn evict_lru_for(
        &mut self,
        needed_bytes: u64,
        budget_bytes: u64,
        only_roles: Option<&[ModelRole]>,
    ) -> Result<(), UvError> {
        while self.resident_bytes().saturating_add(needed_bytes) > budget_bytes {
            let candidate = self
                .slots
                .iter()
                .filter(|(role, slot)| {
                    !slot.resident
                        && slot.active_leases == 0
                        && only_roles.is_none_or(|roles| roles.contains(role))
                })
                .min_by_key(|(_, slot)| (slot.last_used_at, slot.lru_seq))
                .map(|(role, _)| *role);

            match candidate {
                Some(role) => {
                    if let Some(slot) = self.slots.remove(&role) {
                        self.eviction_count += 1;
                        info!(
                            role = ?role,
                            freed_bytes = slot.vram_bytes,
                            "evicted LRU model to respect VRAM budget"
                        );
                    }
                }
                None => {
                    return Err(UvError::VramExhausted);
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
struct HeavyGpuGate {
    owner: Option<ModelRole>,
    active_count: usize,
    max_concurrent: usize,
    max_concurrent_observed: usize,
}

impl Default for HeavyGpuGate {
    fn default() -> Self {
        Self {
            owner: None,
            active_count: 0,
            max_concurrent: 1,
            max_concurrent_observed: 0,
        }
    }
}

/// Diagnostic telemetry snapshot for [`OrtModelManager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagerDiagnostics {
    pub stats: ModelStats,
    pub eviction_count: u64,
    pub idle_eviction_count: u64,
    pub cpu_fallback_count: u64,
    /// Configured maximum of concurrent heavy GPU jobs (`ModelManagerConfig`).
    pub max_concurrent_heavy_jobs: usize,
    /// Highest number of heavy GPU jobs observed executing at the same time.
    pub observed_max_concurrent_heavy_jobs: usize,
    pub active_heavy_owner: Option<ModelRole>,
    pub backends: HashMap<ModelRole, ExecutionProviderKind>,
}

/// Estimated VRAM accounting snapshot (F4.8).
///
/// These are **estimates** derived from the manifest weight bytes × [`VRAM_OVERHEAD_PERCENT`],
/// never measurements of the driver's reported usage. Roles without a trustworthy size are not
/// counted at all, so `current_estimated_vram_bytes` can under-report an unknown model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramStats {
    pub budget_bytes: u64,
    pub current_estimated_vram_bytes: u64,
    pub peak_estimated_vram_bytes: u64,
    pub eviction_count: u64,
    pub idle_eviction_count: u64,
}

/// What a loaded model is **really** running on (F4.4).
///
/// One entry per committed ONNX session (or per deterministic slot when no session exists).
/// `provider` is the execution provider that committed the session, never the requested
/// preference; `dtype` is the weight variant actually selected on disk. `compact` records
/// whether the committed session is an UltraVision compact placeholder (generated when real
/// weights are unavailable), so callers can refuse to treat it as real evidence. `vram_bytes`
/// stays `None` until a real measurement exists — the manager's budget estimates are
/// deliberately not reported as measurements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRuntimeInfo {
    pub model_id: String,
    pub role: ModelRole,
    pub provider: ExecutionProviderKind,
    pub dtype: String,
    /// `true` when the committed ONNX session is a compact placeholder, not real weights.
    pub compact: bool,
    pub loaded_at_ms: i64,
    pub load_ms: Option<u64>,
    pub vram_bytes: Option<u64>,
}

/// VRAM-aware ONNX Runtime model orchestrator with LRU eviction, 60s idle unloading,
/// heavy GPU job serialization (default max 1 at a time), and automatic CPU fallback.
pub struct OrtModelManager {
    config: ModelManagerConfig,
    state: Mutex<ManagerState>,
    heavy_gate: Mutex<HeavyGpuGate>,
    heavy_cv: Condvar,
    current_estimated_vram_bytes: AtomicU64,
    peak_estimated_vram_bytes: AtomicU64,
}

impl std::fmt::Debug for OrtModelManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrtModelManager")
            .field("vram_budget_bytes", &self.config.vram_budget_bytes)
            .field("idle_timeout", &self.config.idle_timeout)
            .field("ep_preference", &self.config.ep_preference)
            .finish_non_exhaustive()
    }
}

impl OrtModelManager {
    pub fn new(mut config: ModelManagerConfig) -> Self {
        config.asr_model_id = Some(config.selected_asr_model_id());
        let max_concurrent = config.max_concurrent_heavy_jobs.max(1);
        Self {
            config,
            state: Mutex::new(ManagerState::default()),
            heavy_gate: Mutex::new(HeavyGpuGate {
                max_concurrent,
                ..HeavyGpuGate::default()
            }),
            heavy_cv: Condvar::new(),
            current_estimated_vram_bytes: AtomicU64::new(0),
            peak_estimated_vram_bytes: AtomicU64::new(0),
        }
    }

    /// Creates a manager using the workspace's `models/manifest.json` path if present.
    pub fn from_manifest_file(
        manifest_path: &std::path::Path,
        models_dir: PathBuf,
        mut config: ModelManagerConfig,
    ) -> Result<Self, UvError> {
        let manifest = ModelManifest::load(manifest_path).map_err(UvError::from)?;
        config.manifest = Some(manifest);
        config.models_dir = Some(models_dir);
        Ok(Self::new(config))
    }

    /// Creates a manager bound to `default_models_dir()` and its `manifest.json` (or embedded
    /// default manifest), enabling real ONNX inference whenever pinned weights exist on disk.
    pub fn from_default_models(mut config: ModelManagerConfig) -> Self {
        let models_dir = crate::default_models_dir();
        let manifest_path = models_dir.join("manifest.json");
        let manifest = std::fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|raw| ModelManifest::parse_str(&raw).ok())
            .or_else(|| ModelManifest::parse_str(crate::embedded_default_manifest_json()).ok());
        config.models_dir = Some(models_dir);
        config.manifest = manifest;
        Self::new(config)
    }

    pub fn config(&self) -> &ModelManagerConfig {
        &self.config
    }

    /// Preloads all configured resident roles (`EmbedText`, `Rerank`) into VRAM.
    pub fn preload_resident(&self) -> Result<(), UvError> {
        for role in self.config.resident_roles.clone() {
            let _guard = self.acquire(role)?;
        }
        Ok(())
    }

    /// Evicts all non-resident idle models whose `idle_timeout` has elapsed relative to `now`.
    pub fn evict_idle_at(&self, now: Instant) -> usize {
        if let Ok(mut guard) = self.state.lock() {
            let count = guard.evict_idle_at(now, self.config.idle_timeout);
            self.publish_estimated_vram(&guard);
            count
        } else {
            0
        }
    }

    /// Evicts expired idle models using the current wall-clock `Instant::now()`.
    pub fn evict_idle(&self) -> usize {
        self.evict_idle_at(Instant::now())
    }

    /// Returns the estimated VRAM accounting snapshot (F4.8).
    ///
    /// `current_estimated_vram_bytes` is the sum of the loaded slots' estimates;
    /// `peak_estimated_vram_bytes` is the highest value observed since the manager was created.
    /// Both are estimates from manifest weight bytes, never driver measurements.
    pub fn vram_stats(&self) -> VramStats {
        let (current, eviction_count, idle_eviction_count) = match self.state.lock() {
            Ok(state) => {
                self.publish_estimated_vram(&state);
                (
                    state.resident_bytes(),
                    state.eviction_count,
                    state.idle_eviction_count,
                )
            }
            Err(_) => (0, 0, 0),
        };
        VramStats {
            budget_bytes: self.config.vram_budget_bytes,
            current_estimated_vram_bytes: current,
            peak_estimated_vram_bytes: self.peak_estimated_vram_bytes.load(Ordering::Relaxed),
            eviction_count,
            idle_eviction_count,
        }
    }

    /// Acquires `role` using an explicit timestamp `now` (primarily for deterministic timeout tests).
    pub fn acquire_at(&self, role: ModelRole, now: Instant) -> Result<ModelGuard<'_>, UvError> {
        let heavy = self.config.is_heavy(role);
        if heavy {
            self.lock_heavy_gpu_slot(role)?;
        }

        match self.load_or_lease(role, now) {
            Ok(()) => Ok(ModelGuard::new(role, self)),
            Err(err) => {
                if heavy {
                    self.unlock_heavy_gpu_slot();
                }
                Err(err)
            }
        }
    }

    /// Non-blocking variant of [`ModelManager::acquire`] returning `Ok(None)` when the heavy GPU
    /// execution slots are all busy.
    pub fn try_acquire(&self, role: ModelRole) -> Result<Option<ModelGuard<'_>>, UvError> {
        let heavy = self.config.is_heavy(role);
        if heavy && !self.try_lock_heavy_gpu_slot(role)? {
            return Ok(None);
        }

        match self.load_or_lease(role, Instant::now()) {
            Ok(()) => Ok(Some(ModelGuard::new(role, self))),
            Err(err) => {
                if heavy {
                    self.unlock_heavy_gpu_slot();
                }
                Err(err)
            }
        }
    }

    /// Returns the verified ONNX session handles currently loaded for `role`, if any.
    pub fn sessions_for(&self, role: ModelRole) -> Vec<OrtSessionHandle> {
        self.state
            .lock()
            .ok()
            .and_then(|s| {
                s.slots
                    .get(&role)
                    .map(|slot| slot.sessions.iter().map(|s| s.handle.clone()).collect())
            })
            .unwrap_or_default()
    }

    /// Returns one [`ModelRuntimeInfo`] per loaded ONNX session, plus one per deterministic slot.
    ///
    /// Roles whose weights are missing or failed to load have no session at all: they report a
    /// single `deterministic-offline` entry keyed by the role's primary manifest id, so callers
    /// never mistake a fallback for GPU execution. Entries are sorted by role and model id.
    pub fn runtime_inventory(&self) -> Vec<ModelRuntimeInfo> {
        let Ok(state) = self.state.lock() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (role, slot) in &state.slots {
            if slot.sessions.is_empty() {
                out.push(ModelRuntimeInfo {
                    model_id: (if *role == ModelRole::Asr {
                        Some(self.config.selected_asr_model_id())
                    } else {
                        primary_model_id_for_role(*role)
                    })
                    .map_or_else(|| "unknown".to_owned(), |id| id.0.to_owned()),
                    role: *role,
                    provider: slot.backend,
                    dtype: slot
                        .dtype
                        .clone()
                        .unwrap_or_else(|| "deterministic".to_owned()),
                    compact: false,
                    loaded_at_ms: slot.loaded_at_ms,
                    load_ms: None,
                    vram_bytes: None,
                });
                continue;
            }
            for session in &slot.sessions {
                out.push(ModelRuntimeInfo {
                    model_id: session.model_id.clone(),
                    role: *role,
                    provider: session.handle.provider(),
                    dtype: session.dtype.clone(),
                    compact: session.handle.is_compact_model(),
                    loaded_at_ms: slot.loaded_at_ms,
                    load_ms: session.load_ms,
                    vram_bytes: None,
                });
            }
        }
        out.sort_by(|a, b| {
            format!("{:?}", a.role)
                .cmp(&format!("{:?}", b.role))
                .then_with(|| a.model_id.cmp(&b.model_id))
        });
        out
    }

    /// Returns the active [`ExecutionProviderKind`] for a loaded role.
    pub fn backend_for(&self, role: ModelRole) -> Option<ExecutionProviderKind> {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.slots.get(&role).map(|slot| slot.backend))
    }

    /// Returns the dtype of the weights actually loaded for `role` (`fp16`, `int8`, ...).
    ///
    /// `None` means the role is not loaded (or ran through the deterministic offline backend),
    /// which lets provenance report the real mode instead of the requested one.
    pub fn loaded_dtype(&self, role: ModelRole) -> Option<String> {
        self.state
            .lock()
            .ok()
            .and_then(|s| s.slots.get(&role).and_then(|slot| slot.dtype.clone()))
    }

    /// Returns `true` when the configured execution provider can execute fp16 weights.
    ///
    /// `Auto`/`Cuda`/`DirectML` are GPU-capable providers; `Cpu` stays on the int8 baseline.
    fn prefers_fp16(&self) -> bool {
        self.config.prefers_fp16()
    }

    /// Returns detailed diagnostics including LRU evictions, idle unloads, CPU fallbacks, and
    /// maximum concurrent heavy GPU jobs observed.
    pub fn diagnostics(&self) -> ManagerDiagnostics {
        let now = Instant::now();
        let (stats, eviction_count, idle_eviction_count, cpu_fallback_count, backends) = {
            let mut state = self.state.lock().expect("model manager state poisoned");
            state.evict_idle_at(now, self.config.idle_timeout);
            self.publish_estimated_vram(&state);
            let mut resident_roles: Vec<ModelRole> = state.slots.keys().copied().collect();
            resident_roles.sort_by_key(|r| format!("{r:?}"));
            let backends = state
                .slots
                .iter()
                .map(|(role, slot)| (*role, slot.backend))
                .collect();
            let stats = ModelStats {
                resident_roles,
                resident_bytes: state.resident_bytes(),
                vram_budget_bytes: self.config.vram_budget_bytes,
                last_used_ms: state.last_used_ms(),
            };
            (
                stats,
                state.eviction_count,
                state.idle_eviction_count,
                state.cpu_fallback_count,
                backends,
            )
        };

        let gate = self.heavy_gate.lock().expect("heavy gpu gate poisoned");
        ManagerDiagnostics {
            stats,
            eviction_count,
            idle_eviction_count,
            cpu_fallback_count,
            max_concurrent_heavy_jobs: gate.max_concurrent,
            observed_max_concurrent_heavy_jobs: gate.max_concurrent_observed,
            active_heavy_owner: gate.owner,
            backends,
        }
    }

    fn lock_heavy_gpu_slot(&self, role: ModelRole) -> Result<(), UvError> {
        let mut gate = self
            .heavy_gate
            .lock()
            .map_err(|_| UvError::Inference("heavy GPU gate mutex poisoned".to_owned()))?;
        while gate.active_count >= gate.max_concurrent {
            gate = self
                .heavy_cv
                .wait(gate)
                .map_err(|_| UvError::Inference("heavy GPU gate condvar poisoned".to_owned()))?;
        }
        gate.active_count += 1;
        gate.owner = Some(role);
        gate.max_concurrent_observed = gate.max_concurrent_observed.max(gate.active_count);
        Ok(())
    }

    fn try_lock_heavy_gpu_slot(&self, role: ModelRole) -> Result<bool, UvError> {
        let mut gate = self
            .heavy_gate
            .lock()
            .map_err(|_| UvError::Inference("heavy GPU gate mutex poisoned".to_owned()))?;
        if gate.active_count >= gate.max_concurrent {
            return Ok(false);
        }
        gate.active_count += 1;
        gate.owner = Some(role);
        gate.max_concurrent_observed = gate.max_concurrent_observed.max(gate.active_count);
        Ok(true)
    }

    fn unlock_heavy_gpu_slot(&self) {
        if let Ok(mut gate) = self.heavy_gate.lock() {
            gate.active_count = gate.active_count.saturating_sub(1);
            if gate.active_count == 0 {
                gate.owner = None;
            }
            self.heavy_cv.notify_one();
        }
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, ManagerState>, UvError> {
        self.state
            .lock()
            .map_err(|_| UvError::Inference("model manager state poisoned".to_owned()))
    }

    /// Publishes the current estimated VRAM total and keeps the peak monotonic.
    fn publish_estimated_vram(&self, state: &ManagerState) {
        let current = state.resident_bytes();
        self.current_estimated_vram_bytes
            .store(current, Ordering::Relaxed);
        self.peak_estimated_vram_bytes
            .fetch_max(current, Ordering::Relaxed);
    }

    /// Returns `true` when a GPU provider is in use and VRAM is therefore a hard limit.
    ///
    /// `DirectML` always targets GPU memory; `Cuda`/`Auto` only when an NVIDIA GPU is present.
    /// `Cpu` never consumes VRAM, so the budget is advisory there.
    fn gpu_vram_enforced(&self) -> bool {
        match self.config.ep_preference {
            ExecutionProviderPreference::Cpu => false,
            ExecutionProviderPreference::DirectML => true,
            ExecutionProviderPreference::Cuda | ExecutionProviderPreference::Auto => {
                detect_nvidia_cuda_hardware().nvidia_gpu_present
            }
        }
    }

    /// Applies the VRAM budget before loading `role`.
    ///
    /// Unknown sizes are not counted. A model larger than the whole budget is refused with
    /// `VramExhausted` only when a GPU provider is in use; CPU-only execution fail-opens with a
    /// warning because it does not consume VRAM. Idle heavy slots are evicted LRU first; a slot
    /// with an active lease is never evicted.
    fn enforce_vram_budget(
        &self,
        state: &mut ManagerState,
        role: ModelRole,
        needed: Option<u64>,
    ) -> Result<(), UvError> {
        let Some(needed) = needed else {
            debug!(
                role = ?role,
                "no declared ONNX weight size for role; not counted against the VRAM budget"
            );
            return Ok(());
        };

        let budget = self.config.vram_budget_bytes;
        if needed > budget {
            if self.gpu_vram_enforced() {
                warn!(
                    role = ?role,
                    needed_bytes = needed,
                    budget_bytes = budget,
                    "model alone exceeds the VRAM budget; refusing to load on a GPU provider"
                );
                return Err(UvError::VramExhausted);
            }
            warn!(
                role = ?role,
                needed_bytes = needed,
                budget_bytes = budget,
                "model alone exceeds the VRAM budget; loading fail-open because the provider does not use VRAM"
            );
            return Ok(());
        }

        let only_roles = self
            .config
            .is_heavy(role)
            .then_some(self.config.heavy_roles.as_slice());
        state.evict_lru_for(needed, budget, only_roles)
    }

    fn load_or_lease(&self, role: ModelRole, now: Instant) -> Result<(), UvError> {
        let unix_ms = now_unix_ms();

        // Fast path if already resident in memory: it already passed the budget check.
        {
            let mut state = self.lock_state()?;
            state.evict_idle_at(now, self.config.idle_timeout);
            self.publish_estimated_vram(&state);
            if state.slots.contains_key(&role) {
                state.next_seq += 1;
                let seq = state.next_seq;
                if let Some(slot) = state.slots.get_mut(&role) {
                    slot.active_leases += 1;
                    slot.last_used_at = now;
                    slot.last_used_unix_ms = unix_ms;
                    slot.lru_seq = seq;
                }
                debug!(role = ?role, "reused loaded model slot");
                return Ok(());
            }
        }

        // Ensure there is enough estimated VRAM before loading weights from disk.
        {
            let needed_bytes = self.config.estimated_vram_bytes(role);
            let mut state = self.lock_state()?;
            let result = self.enforce_vram_budget(&mut state, role, needed_bytes);
            self.publish_estimated_vram(&state);
            result?;
        }

        // Verify manifest checksums and load ONNX sessions outside the manager mutex.
        let prepared = self.prepare_backend(role)?;
        // Price the slot from the sessions actually committed. An explicit operator override is
        // still honoured for roles without a session (deterministic offline fallback).
        let slot_vram_bytes = prepared
            .estimated_vram_bytes
            .or_else(|| self.config.role_vram_overrides.get(&role).copied());

        // Re-check the budget with the size of the sessions actually loaded and commit the slot.
        let mut state = self.lock_state()?;
        if prepared.used_cpu_fallback {
            state.cpu_fallback_count += 1;
        }

        if state.slots.contains_key(&role) {
            state.next_seq += 1;
            let seq = state.next_seq;
            if let Some(slot) = state.slots.get_mut(&role) {
                slot.active_leases += 1;
                slot.last_used_at = now;
                slot.last_used_unix_ms = unix_ms;
                slot.lru_seq = seq;
            }
            self.publish_estimated_vram(&state);
            return Ok(());
        }

        if let Err(err) = self.enforce_vram_budget(&mut state, role, slot_vram_bytes) {
            self.publish_estimated_vram(&state);
            return Err(err);
        }
        state.next_seq += 1;
        let seq = state.next_seq;
        let dtype_label = prepared
            .dtype
            .as_deref()
            .unwrap_or("deterministic")
            .to_owned();
        state.slots.insert(
            role,
            LoadedSlot {
                vram_bytes: slot_vram_bytes,
                resident: self.config.is_resident(role),
                active_leases: 1,
                last_used_at: now,
                last_used_unix_ms: unix_ms,
                loaded_at_ms: unix_ms,
                lru_seq: seq,
                backend: prepared.backend,
                dtype: prepared.dtype,
                sessions: prepared.sessions,
            },
        );
        self.publish_estimated_vram(&state);
        info!(
            role = ?role,
            vram_bytes = ?slot_vram_bytes,
            backend = prepared.backend.as_str(),
            dtype = %dtype_label,
            "loaded model slot"
        );
        Ok(())
    }

    fn prepare_backend(&self, role: ModelRole) -> Result<PreparedBackend, UvError> {
        let verified_models = self.verify_role_models(role)?;
        if verified_models.is_empty() {
            let cpu_fallback = self.config.ep_preference != ExecutionProviderPreference::Cpu;
            info!(
                role = ?role,
                provider = ExecutionProviderKind::DeterministicOffline.as_str(),
                "no verified ONNX weights; using deterministic offline backend"
            );
            return Ok(PreparedBackend {
                backend: ExecutionProviderKind::DeterministicOffline,
                sessions: Vec::new(),
                used_cpu_fallback: cpu_fallback,
                dtype: None,
                estimated_vram_bytes: None,
            });
        }

        let estimated_vram_bytes = estimate_verified_vram(&verified_models);
        let loaded_dtype = verified_models.first().map(|model| model.dtype.clone());
        let mut sessions = Vec::with_capacity(verified_models.len());
        let mut chosen_ep = None;
        let mut used_cpu_fallback = false;
        let models_dir = self.config.models_dir.as_deref();

        for verified in &verified_models {
            let model_started = Instant::now();
            let mut model_sessions = Vec::new();
            for file in verified
                .files
                .iter()
                .filter(|f| f.rel_path.ends_with(".onnx"))
            {
                match OrtSessionHandle::load(
                    &file.abs_path,
                    self.config.ep_preference,
                    self.config.intra_threads,
                    models_dir,
                ) {
                    Ok(handle) => {
                        let ep = handle.provider();
                        if self.config.ep_preference != ExecutionProviderPreference::Cpu
                            && ep == ExecutionProviderKind::Cpu
                        {
                            used_cpu_fallback = true;
                        }
                        chosen_ep = Some(ep);
                        // F4.4: one line per loaded model with the provider that really committed.
                        info!(
                            model_id = %verified.entry.id,
                            role = ?role,
                            provider = ep.as_str(),
                            dtype = %verified.dtype,
                            file = %file.rel_path,
                            "model session loaded"
                        );
                        model_sessions.push(LoadedSession {
                            model_id: verified.entry.id.clone(),
                            dtype: verified.dtype.clone(),
                            load_ms: None,
                            handle,
                        });
                    }
                    Err(err) => match self.config.load_policy {
                        ModelLoadPolicy::StrictManifest => return Err(err),
                        ModelLoadPolicy::DeterministicFallback => {
                            warn!(
                                role = ?role,
                                path = %file.abs_path.display(),
                                error = %err,
                                "ONNX Runtime unavailable or invalid ONNX; falling back to deterministic CPU backend"
                            );
                            return Ok(PreparedBackend {
                                backend: ExecutionProviderKind::DeterministicOffline,
                                sessions: Vec::new(),
                                used_cpu_fallback: true,
                                dtype: None,
                                estimated_vram_bytes: None,
                            });
                        }
                    },
                }
            }
            let load_ms = u64::try_from(model_started.elapsed().as_millis()).ok();
            for session in &mut model_sessions {
                session.load_ms = load_ms;
            }
            sessions.extend(model_sessions);
        }

        let final_ep = chosen_ep.unwrap_or(ExecutionProviderKind::Cpu);
        Ok(PreparedBackend {
            backend: final_ep,
            sessions,
            used_cpu_fallback,
            dtype: loaded_dtype,
            estimated_vram_bytes,
        })
    }

    fn verify_role_models(&self, role: ModelRole) -> Result<Vec<VerifiedModel>, UvError> {
        let Some(manifest) = &self.config.manifest else {
            return match self.config.load_policy {
                ModelLoadPolicy::StrictManifest => Err(primary_model_id_for_role(role)
                    .map(UvError::ModelUnavailable)
                    .unwrap_or_else(|| UvError::Inference("no manifest configured".to_owned()))),
                ModelLoadPolicy::DeterministicFallback => Ok(Vec::new()),
            };
        };

        let Some(models_dir) = &self.config.models_dir else {
            return match self.config.load_policy {
                ModelLoadPolicy::StrictManifest => Err(primary_model_id_for_role(role)
                    .map(UvError::ModelUnavailable)
                    .unwrap_or_else(|| UvError::Inference("no models_dir configured".to_owned()))),
                ModelLoadPolicy::DeterministicFallback => Ok(Vec::new()),
            };
        };

        let selected_asr = [self.config.selected_asr_model_id()];
        let ids = if role == ModelRole::Asr {
            &selected_asr[..]
        } else {
            model_ids_for_role(role)
        };
        let preferred_dtypes: &[&str] = if self.prefers_fp16() { &["fp16"] } else { &[] };
        let mut verified = Vec::new();
        for &id in ids {
            match manifest.verify_model_preferring(id.as_str(), models_dir, preferred_dtypes) {
                Ok(ok) => verified.push(ok),
                Err(err) => {
                    // Divergent checksums / tampered file sizes must ALWAYS be refused.
                    if err.is_integrity_failure() {
                        return Err(err.into_uv_error(Some(id)));
                    }
                    match self.config.load_policy {
                        ModelLoadPolicy::StrictManifest => {
                            return Err(err.into_uv_error(Some(id)));
                        }
                        ModelLoadPolicy::DeterministicFallback => {
                            debug!(
                                model = %id,
                                reason = %err,
                                "model weights not installed; using deterministic offline backend"
                            );
                            return Ok(Vec::new());
                        }
                    }
                }
            }
        }
        Ok(verified)
    }
}

/// Sums the verified `.onnx` bytes of `models` and applies [`VRAM_OVERHEAD_PERCENT`].
///
/// Returns `None` when no ONNX weight file was verified, so a deterministic offline slot is not
/// charged against the budget.
fn estimate_verified_vram(models: &[VerifiedModel]) -> Option<u64> {
    let mut onnx_bytes = 0u64;
    for model in models {
        for file in &model.files {
            if file.rel_path.ends_with(".onnx") {
                onnx_bytes = onnx_bytes.saturating_add(file.bytes);
            }
        }
    }
    (onnx_bytes > 0).then(|| apply_vram_overhead(onnx_bytes))
}

impl ModelRelease for OrtModelManager {
    fn release(&self, role: ModelRole) {
        let now = Instant::now();
        if let Ok(mut state) = self.state.lock() {
            state.next_seq += 1;
            let seq = state.next_seq;
            if let Some(slot) = state.slots.get_mut(&role) {
                slot.active_leases = slot.active_leases.saturating_sub(1);
                slot.last_used_at = slot.last_used_at.max(now);
                slot.last_used_unix_ms = now_unix_ms();
                slot.lru_seq = seq;
            }
            state.evict_idle_at(now, self.config.idle_timeout);
            self.publish_estimated_vram(&state);
        }

        if self.config.is_heavy(role) {
            self.unlock_heavy_gpu_slot();
        }
    }
}

impl ModelManager for OrtModelManager {
    fn acquire(&self, role: ModelRole) -> Result<ModelGuard<'_>, UvError> {
        self.acquire_at(role, Instant::now())
    }

    fn unload_all(&self) -> Result<(), UvError> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| UvError::Inference("model manager state poisoned".to_owned()))?;
        if state.slots.values().any(|slot| slot.active_leases > 0) {
            return Err(UvError::Inference(
                "cannot unload_all while model leases are still active".to_owned(),
            ));
        }
        state.slots.clear();
        self.publish_estimated_vram(&state);
        Ok(())
    }

    fn stats(&self) -> ModelStats {
        let mut state = self.state.lock().expect("model manager state poisoned");
        state.evict_idle_at(Instant::now(), self.config.idle_timeout);
        self.publish_estimated_vram(&state);
        let mut resident_roles: Vec<ModelRole> = state.slots.keys().copied().collect();
        resident_roles.sort_by_key(|r| format!("{r:?}"));
        ModelStats {
            resident_roles,
            resident_bytes: state.resident_bytes(),
            vram_budget_bytes: self.config.vram_budget_bytes,
            last_used_ms: state.last_used_ms(),
        }
    }
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
