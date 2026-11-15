use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::SessionInputValue;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};
use uv_core::UvError;

/// `(shape, data)` pairs returned by multi-output ONNX runs.
pub type OutputTensors = Vec<(Vec<i64>, Vec<f32>)>;

/// Hardware capability summary for NVIDIA CUDA acceleration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvidiaHardwareProbe {
    pub nvidia_gpu_present: bool,
    pub gpu_name: Option<String>,
    pub vram_mb: Option<u64>,
    pub driver_version: Option<String>,
    pub detail: String,
}

/// Completeness check for local CUDA ONNX Runtime + cuDNN + CUDA 13 libraries.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaRuntimeStatus {
    pub ready: bool,
    pub cuda_dir: Option<PathBuf>,
    pub has_ort_cuda_dlls: bool,
    pub has_cudnn_dlls: bool,
    pub has_cuda_toolkit_dlls: bool,
    pub missing_dlls: Vec<String>,
}

/// Flavor of `onnxruntime.dll` currently bound to the process-wide `OnceLock`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoadedOrtFlavor {
    Cuda,
    DirectML,
    System,
}

pub const CUDNN_REQUIRED_DLLS: &[&str] = &[
    "cudnn64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_heuristic64_9.dll",
];

pub const CUDA_TOOLKIT_REQUIRED_DLLS: &[&str] = &[
    "cudart64_13.dll",
    "cublasLt64_13.dll",
    "cublas64_13.dll",
    "cufft64_12.dll",
];

pub const ORT_CUDA_REQUIRED_DLLS: &[&str] = &[
    "onnxruntime.dll",
    "onnxruntime_providers_shared.dll",
    "onnxruntime_providers_cuda.dll",
];

/// Probes whether the host PC has an NVIDIA GPU and driver capable of running CUDA.
pub fn detect_nvidia_cuda_hardware() -> NvidiaHardwareProbe {
    let nvcuda_ok = Path::new(r"C:\Windows\System32\nvcuda.dll").is_file();
    let smi_candidates = [
        PathBuf::from("nvidia-smi"),
        PathBuf::from(r"C:\Windows\System32\nvidia-smi.exe"),
        PathBuf::from(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
    ];

    for exe in smi_candidates {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]);
        uv_platform::configure_no_window(&mut cmd);

        if let Ok(out) = cmd.output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(first_line) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
                let parts: Vec<&str> = first_line.split(',').map(str::trim).collect();
                let gpu_name = parts.first().map(|s| (*s).to_owned());
                let vram_mb = parts.get(1).and_then(|s| {
                    s.split_whitespace()
                        .next()
                        .and_then(|n| n.parse::<u64>().ok())
                });
                let driver_version = parts.get(2).map(|s| (*s).to_owned());
                let detail = match (&gpu_name, vram_mb, &driver_version) {
                    (Some(n), Some(v), Some(d)) => {
                        format!("{n} ({v} MiB, driver {d})")
                    }
                    (Some(n), _, _) => n.clone(),
                    _ => "GPU NVIDIA detectada".to_owned(),
                };
                return NvidiaHardwareProbe {
                    nvidia_gpu_present: true,
                    gpu_name,
                    vram_mb,
                    driver_version,
                    detail,
                };
            }
        }
    }

    if nvcuda_ok {
        return NvidiaHardwareProbe {
            nvidia_gpu_present: true,
            gpu_name: Some("NVIDIA GPU (nvcuda.dll)".to_owned()),
            vram_mb: None,
            driver_version: None,
            detail: "Driver NVIDIA detectado (nvcuda.dll presente)".to_owned(),
        };
    }

    NvidiaHardwareProbe {
        nvidia_gpu_present: false,
        gpu_name: None,
        vram_mb: None,
        driver_version: None,
        detail: "Nenhuma GPU NVIDIA / driver CUDA detectado neste computador".to_owned(),
    }
}

fn system_cuda_search_dirs(extra_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = extra_dir {
        dirs.push(d.to_path_buf());
    }
    for var in [
        "CUDA_PATH",
        "CUDA_PATH_V13_2",
        "CUDA_PATH_V13_1",
        "CUDA_PATH_V13_0",
    ] {
        if let Some(root) = std::env::var_os(var) {
            let p = PathBuf::from(root);
            let x64 = p.join("bin").join("x64");
            if x64.is_dir() {
                dirs.push(x64);
            }
            let bin = p.join("bin");
            if bin.is_dir() {
                dirs.push(bin);
            }
        }
    }
    for fixed in [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64",
    ] {
        let p = PathBuf::from(fixed);
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    if let Some(path_env) = std::env::var_os("PATH") {
        for entry in std::env::split_paths(&path_env) {
            if entry.is_dir() && !dirs.contains(&entry) {
                dirs.push(entry);
            }
        }
    }
    dirs
}

fn find_dll_in_dirs(dll_name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    dirs.iter().find_map(|d| {
        let cand = d.join(dll_name);
        cand.is_file().then_some(cand)
    })
}

/// Candidate `cuda/` runtime directories relative to `models_dir`, default models dir, and exe dir.
pub fn cuda_runtime_dir_candidates(models_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(dir) = models_dir {
        out.push(dir.join("cuda"));
    }
    let default_cuda = crate::default_models_dir().join("cuda");
    if !out.contains(&default_cuda) {
        out.push(default_cuda);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for sub in [exe_dir.join("models").join("cuda"), exe_dir.join("cuda")] {
            if !out.contains(&sub) {
                out.push(sub);
            }
        }
    }
    out
}

/// Checks whether a directory contains complete ORT CUDA + cuDNN 9 + CUDA 13 DLLs (or system CUDA).
pub fn inspect_cuda_runtime_in_dir(cuda_dir: &Path) -> CudaRuntimeStatus {
    let mut missing = Vec::new();
    let has_ort_cuda_dlls = ORT_CUDA_REQUIRED_DLLS.iter().all(|dll| {
        let ok = cuda_dir.join(dll).is_file();
        if !ok {
            missing.push((*dll).to_owned());
        }
        ok
    });

    let dirs = system_cuda_search_dirs(Some(cuda_dir));
    let mut has_cudnn_dlls = true;
    for &dll in CUDNN_REQUIRED_DLLS {
        if find_dll_in_dirs(dll, &dirs).is_none() {
            has_cudnn_dlls = false;
            missing.push(dll.to_owned());
        }
    }

    let mut has_cuda_toolkit_dlls = true;
    for &dll in CUDA_TOOLKIT_REQUIRED_DLLS {
        if find_dll_in_dirs(dll, &dirs).is_none() {
            has_cuda_toolkit_dlls = false;
            missing.push(dll.to_owned());
        }
    }

    CudaRuntimeStatus {
        ready: has_ort_cuda_dlls && has_cudnn_dlls && has_cuda_toolkit_dlls,
        cuda_dir: Some(cuda_dir.to_path_buf()),
        has_ort_cuda_dlls,
        has_cudnn_dlls,
        has_cuda_toolkit_dlls,
        missing_dlls: missing,
    }
}

/// Inspects whether the local CUDA runtime (`models/cuda/` + cuDNN 9 + CUDA 13) is ready to load.
pub fn inspect_cuda_runtime(models_dir: Option<&Path>) -> CudaRuntimeStatus {
    let candidates = cuda_runtime_dir_candidates(models_dir);
    for dir in &candidates {
        let st = inspect_cuda_runtime_in_dir(dir);
        if st.ready {
            return st;
        }
    }
    for dir in &candidates {
        if dir.join("onnxruntime.dll").is_file()
            || dir.join("onnxruntime_providers_cuda.dll").is_file()
        {
            return inspect_cuda_runtime_in_dir(dir);
        }
    }
    candidates
        .first()
        .map(|d| inspect_cuda_runtime_in_dir(d))
        .unwrap_or_default()
}

fn preload_cuda_and_cudnn(cuda_dir: &Path) {
    uv_platform::set_dll_directory(cuda_dir);

    let dirs = system_cuda_search_dirs(Some(cuda_dir));
    let cuda_root =
        find_dll_in_dirs("cudart64_13.dll", &dirs).and_then(|p| p.parent().map(Path::to_path_buf));
    let cudnn_root =
        find_dll_in_dirs("cudnn64_9.dll", &dirs).and_then(|p| p.parent().map(Path::to_path_buf));

    if let Err(err) = ep::cuda::preload_dylibs(cuda_root.as_deref(), cudnn_root.as_deref()) {
        warn!(error = %err, cuda_dir = %cuda_dir.display(), "partial preload of CUDA/cuDNN dylibs");
    } else {
        info!(
            cuda_dir = %cuda_dir.display(),
            cuda_root = ?cuda_root,
            cudnn_root = ?cudnn_root,
            "preloaded CUDA 13 & cuDNN 9 libraries"
        );
    }
}

/// Hardware execution provider preference for ONNX Runtime sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionProviderPreference {
    /// Automatically try CUDA -> DirectML -> CPU fallback.
    #[default]
    Auto,
    /// Prefer NVIDIA CUDA, falling back to CPU when unavailable.
    Cuda,
    /// Prefer DirectML, falling back to CPU when unavailable.
    DirectML,
    /// Force CPU execution provider.
    Cpu,
}

/// Active execution backend backing a loaded model slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionProviderKind {
    Cuda,
    DirectML,
    Cpu,
    DeterministicOffline,
}

impl ExecutionProviderKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::DirectML => "directml",
            Self::Cpu => "cpu",
            Self::DeterministicOffline => "deterministic-offline",
        }
    }
}

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
static LOADED_ORT_INFO: OnceLock<(LoadedOrtFlavor, PathBuf)> = OnceLock::new();

/// Returns `true` once the process-wide ONNX Runtime dynamic library has been initialized.
pub fn is_ort_env_initialized() -> bool {
    ORT_ENV.get().is_some()
}

/// Returns the loaded ONNX Runtime flavor (`Cuda`, `DirectML`, or `System`) if initialized.
pub fn loaded_ort_flavor() -> Option<LoadedOrtFlavor> {
    LOADED_ORT_INFO.get().map(|(f, _)| *f)
}

/// Returns the path of the `onnxruntime` dynamic library bound to this process, if initialized.
pub fn loaded_ort_path() -> Option<PathBuf> {
    LOADED_ORT_INFO.get().map(|(_, p)| p.clone())
}

fn candidate_is_cuda_flavor(candidate: &Path) -> bool {
    candidate
        .parent()
        .is_some_and(|dir| dir.join("onnxruntime_providers_cuda.dll").is_file())
}

fn candidate_flavor(candidate: &Path) -> LoadedOrtFlavor {
    if candidate_is_cuda_flavor(candidate) {
        LoadedOrtFlavor::Cuda
    } else if candidate.parent().is_some_and(|p| p.exists()) {
        LoadedOrtFlavor::DirectML
    } else {
        LoadedOrtFlavor::System
    }
}

/// Attempts to initialize the global ONNX Runtime environment using `load-dynamic`.
///
/// Looks up `ORT_DYLIB_PATH`, CUDA runtime in `models/cuda/` (when NVIDIA hardware is present
/// and `preference` allows CUDA), DirectML in `models/`, and standard platform library names.
pub(crate) fn ensure_ort_environment(
    models_dir: Option<&Path>,
    preference: ExecutionProviderPreference,
) -> Result<Environment, UvError> {
    let candidates = collect_dylib_candidates(models_dir, preference);
    let result = ORT_ENV.get_or_init(|| {
        let mut errors: Vec<String> = Vec::new();
        for candidate in &candidates {
            if candidate_is_cuda_flavor(candidate)
                && let Some(dir) = candidate.parent()
            {
                let status = inspect_cuda_runtime_in_dir(dir);
                if !status.ready {
                    errors.push(format!(
                        "{}: runtime CUDA incompleto (faltam: {})",
                        candidate.display(),
                        status.missing_dlls.join(", ")
                    ));
                    continue;
                }
                preload_cuda_and_cudnn(dir);
            }
            match ort::init_from(candidate) {
                Ok(builder) => match builder
                    .with_name("ultravision")
                    .with_telemetry(false)
                    .build()
                {
                    Ok(env) => {
                        let flavor = candidate_flavor(candidate);
                        let _ = LOADED_ORT_INFO.set((flavor, candidate.clone()));
                        info!(
                            dylib = %candidate.display(),
                            flavor = ?flavor,
                            "initialized ONNX Runtime environment"
                        );
                        return Ok(env);
                    }
                    Err(err) => {
                        errors.push(format!("{}: {err}", candidate.display()));
                    }
                },
                Err(err) => {
                    errors.push(format!("{}: {err}", candidate.display()));
                }
            }
        }
        Err(if errors.is_empty() {
            "ONNX Runtime shared library not found".to_owned()
        } else {
            errors.join(" | ")
        })
    });

    result
        .clone()
        .map_err(|msg| UvError::Inference(format!("ONNX Runtime unavailable: {msg}")))
}

fn collect_dylib_candidates(
    models_dir: Option<&Path>,
    preference: ExecutionProviderPreference,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if !list.contains(&p) {
            list.push(p);
        }
    };

    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH")
        && !env_path.trim().is_empty()
    {
        push_unique(&mut out, PathBuf::from(env_path));
    }

    let lib_names = [
        "onnxruntime.dll",
        "libonnxruntime.so",
        "libonnxruntime.dylib",
    ];

    let wants_cuda = matches!(
        preference,
        ExecutionProviderPreference::Auto | ExecutionProviderPreference::Cuda
    );
    if wants_cuda && detect_nvidia_cuda_hardware().nvidia_gpu_present {
        let cuda_st = inspect_cuda_runtime(models_dir);
        if cuda_st.ready
            && let Some(cuda_dir) = cuda_st.cuda_dir
        {
            for name in lib_names {
                let candidate = cuda_dir.join(name);
                if candidate.is_file() {
                    push_unique(&mut out, candidate);
                }
            }
        }
    }

    if let Some(dir) = models_dir {
        for name in lib_names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                push_unique(&mut out, candidate);
            }
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for name in lib_names {
            let candidate = exe_dir.join(name);
            if candidate.is_file() {
                push_unique(&mut out, candidate);
            }
        }
    }

    for name in lib_names {
        push_unique(&mut out, PathBuf::from(name));
    }
    out
}

/// Florence-2 base decoder geometry declared by `models/vlm/config.json`
/// (`text_config.decoder_layers = 6`, `decoder_attention_heads = 12`, `d_model = 768`).
pub const FLORENCE2_DECODER_LAYERS: usize = 6;
/// Number of Florence-2 decoder attention heads.
pub const FLORENCE2_ATTENTION_HEADS: usize = 12;
/// Per-head dimension of the Florence-2 decoder (`768 / 12`).
pub const FLORENCE2_HEAD_DIM: usize = 64;
/// Florence-2 decoder hidden size (`text_config.d_model`).
pub const FLORENCE2_HIDDEN: usize = 768;

/// Thread-safe wrapper around an ONNX Runtime [`Session`] hiding all `ort` types from callers.
#[derive(Clone, Debug)]
pub struct OrtSessionHandle {
    session: Arc<Mutex<Session>>,
    provider: ExecutionProviderKind,
    model_path: PathBuf,
    compact_model: bool,
}

fn detect_compact_onnx_file(model_path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(model_path) else {
        return false;
    };
    if meta.len() < 16 * 1024 {
        if let Ok(bytes) = std::fs::read(model_path) {
            return bytes
                .windows(b"ultravision-compact-onnx".len())
                .any(|w| w == b"ultravision-compact-onnx");
        }
        return true;
    }
    false
}

impl OrtSessionHandle {
    /// Loads `model_path` using the requested [`ExecutionProviderPreference`], automatically
    /// falling back to DirectML / CPU when GPU providers fail or are unavailable.
    pub fn load(
        model_path: &Path,
        preference: ExecutionProviderPreference,
        intra_threads: usize,
        models_dir: Option<&Path>,
    ) -> Result<Self, UvError> {
        let env = ensure_ort_environment(models_dir, preference)?;
        let order = ep_fallback_chain(preference);
        let compact_model = detect_compact_onnx_file(model_path);
        let mut last_error = String::new();

        for &kind in &order {
            match try_build_session(&env, model_path, kind, intra_threads) {
                Ok(session) => {
                    info!(
                        model = %model_path.display(),
                        ep = kind.as_str(),
                        compact_model,
                        "loaded ONNX session"
                    );
                    return Ok(Self {
                        session: Arc::new(Mutex::new(session)),
                        provider: kind,
                        model_path: model_path.to_path_buf(),
                        compact_model,
                    });
                }
                Err(err) => {
                    warn!(
                        model = %model_path.display(),
                        ep = kind.as_str(),
                        error = %err,
                        "execution provider failed; trying fallback"
                    );
                    last_error = err.to_string();
                }
            }
        }

        Err(UvError::Inference(format!(
            "failed to load ONNX model {}: {last_error}",
            model_path.display()
        )))
    }

    pub fn provider(&self) -> ExecutionProviderKind {
        self.provider
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn is_compact_model(&self) -> bool {
        self.compact_model
    }

    /// Returns the input tensor names declared by the ONNX model.
    pub fn input_names(&self) -> Vec<String> {
        self.session
            .lock()
            .map(|s| s.inputs().iter().map(|i| i.name().to_owned()).collect())
            .unwrap_or_default()
    }

    /// Returns the output tensor names declared by the ONNX model.
    pub fn output_names(&self) -> Vec<String> {
        self.session
            .lock()
            .map(|s| s.outputs().iter().map(|o| o.name().to_owned()).collect())
            .unwrap_or_default()
    }

    /// Runs a single `f32` tensor input and returns the flattened `f32` vector and shape of
    /// `output_index` (or output `0` if `output_index` is out of bounds).
    pub fn run_f32_output(
        &self,
        shape: &[usize],
        data: &[f32],
        output_index: usize,
    ) -> Result<(Vec<i64>, Vec<f32>), UvError> {
        let input = TensorRef::from_array_view((shape, data))
            .map_err(|e| UvError::Inference(format!("failed to create f32 input tensor: {e}")))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| UvError::Inference(format!("ONNX inference failed: {e}")))?;
        let idx = if output_index < outputs.len() {
            output_index
        } else {
            0
        };
        let (out_shape, out_slice) = outputs[idx]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("failed to extract f32 output tensor: {e}")))?;
        Ok((out_shape.to_vec(), out_slice.to_vec()))
    }

    /// Runs a single `f32` tensor input and returns all `f32` output tensors `(shape, data)`.
    pub fn run_f32_all_outputs(
        &self,
        shape: &[usize],
        data: &[f32],
    ) -> Result<OutputTensors, UvError> {
        let input = TensorRef::from_array_view((shape, data))
            .map_err(|e| UvError::Inference(format!("failed to create f32 input tensor: {e}")))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| UvError::Inference(format!("ONNX inference failed: {e}")))?;
        let mut out = Vec::with_capacity(outputs.len());
        for i in 0..outputs.len() {
            let (out_shape, out_slice) = outputs[i].try_extract_tensor::<f32>().map_err(|e| {
                UvError::Inference(format!("failed to extract f32 output tensor {i}: {e}"))
            })?;
            out.push((out_shape.to_vec(), out_slice.to_vec()));
        }
        Ok(out)
    }

    /// Runs a single `i64` tensor input (e.g. `input_ids` for SigLIP2 text) and returns `output_index`.
    pub fn run_i64_output(
        &self,
        shape: &[usize],
        data: &[i64],
        output_index: usize,
    ) -> Result<(Vec<i64>, Vec<f32>), UvError> {
        let input = TensorRef::from_array_view((shape, data))
            .map_err(|e| UvError::Inference(format!("failed to create i64 input tensor: {e}")))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![input])
            .map_err(|e| UvError::Inference(format!("ONNX inference failed: {e}")))?;
        let idx = if output_index < outputs.len() {
            output_index
        } else {
            0
        };
        let (out_shape, out_slice) = outputs[idx]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("failed to extract f32 output tensor: {e}")))?;
        Ok((out_shape.to_vec(), out_slice.to_vec()))
    }

    /// Runs Silero VAD v5 (`input: [1, 576]` = 64 context + 512 samples at 16 kHz, `state: [2, 1, 128]`, `sr: []`) and updates `state`.
    pub fn run_silero_vad(
        &self,
        pcm_with_context: &[f32],
        state: &mut [f32],
    ) -> Result<f32, UvError> {
        let t_in = TensorRef::from_array_view(([1usize, pcm_with_context.len()], pcm_with_context))
            .map_err(|e| UvError::Inference(format!("VAD input tensor error: {e}")))?;
        let t_state = TensorRef::from_array_view(([2usize, 1usize, 128usize], &*state))
            .map_err(|e| UvError::Inference(format!("VAD state tensor error: {e}")))?;
        let sr_val = [16_000_i64];
        let sr_shape: &[usize] = &[];
        let t_sr = TensorRef::from_array_view((sr_shape, &sr_val[..]))
            .map_err(|e| UvError::Inference(format!("VAD sr tensor error: {e}")))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![
                "input" => t_in,
                "state" => t_state,
                "sr" => t_sr,
            ])
            .map_err(|e| UvError::Inference(format!("Silero VAD inference failed: {e}")))?;
        let (_, out_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("VAD output extract failed: {e}")))?;
        let prob = out_slice.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
        if outputs.len() > 1
            && let Ok((_, next_state)) = outputs[1].try_extract_tensor::<f32>()
            && next_state.len() == state.len()
        {
            state.copy_from_slice(next_state);
        }
        Ok(prob)
    }

    /// Runs a two-input `(f32_data, i64_len)` model (used by NeMo `nemo128` preprocessor and
    /// Parakeet `encoder-model.int8.onnx`) and returns the first `f32` output tensor + shape + output length.
    pub fn run_f32_with_i64_len(
        &self,
        shape: &[usize],
        data: &[f32],
        len_val: i64,
    ) -> Result<(Vec<i64>, Vec<f32>, usize), UvError> {
        let t_data = TensorRef::from_array_view((shape, data))
            .map_err(|e| UvError::Inference(format!("ONNX f32 tensor error: {e}")))?;
        let lens = [len_val];
        let t_len = TensorRef::from_array_view(([1usize], &lens[..]))
            .map_err(|e| UvError::Inference(format!("ONNX len tensor error: {e}")))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let in0 = session
            .inputs()
            .first()
            .map(|i| i.name().to_owned())
            .unwrap_or_else(|| "audio_signal".to_owned());
        let in1 = session
            .inputs()
            .get(1)
            .map(|i| i.name().to_owned())
            .unwrap_or_else(|| "length".to_owned());
        let outputs = session
            .run(ort::inputs![
                in0.as_str() => t_data,
                in1.as_str() => t_len,
            ])
            .map_err(|e| UvError::Inference(format!("ONNX f32+len inference failed: {e}")))?;
        let (out_shape, out_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("ONNX output extract failed: {e}")))?;
        let out_len = if outputs.len() > 1
            && let Ok((_, l_slice)) = outputs[1].try_extract_tensor::<i64>()
        {
            l_slice.first().copied().unwrap_or(0).max(0) as usize
        } else {
            out_shape.last().copied().unwrap_or(0).max(0) as usize
        };
        Ok((out_shape.to_vec(), out_slice.to_vec(), out_len))
    }

    /// Runs the Florence-2 `encoder_model` over merged image + prompt embeddings.
    ///
    /// The Florence-2 encoder consumes the vision encoder output concatenated with the task
    /// prompt embeddings (image tokens first, exactly like `Florence2ForConditionalGeneration`),
    /// so the sequence length is `num_image_tokens + prompt_tokens`.
    pub fn run_florence2_encoder(
        &self,
        inputs_embeds: &[f32],
        sequence_len: usize,
        attention_mask: &[i64],
    ) -> Result<(Vec<i64>, Vec<f32>), UvError> {
        let t_embeds =
            TensorRef::from_array_view(([1usize, sequence_len, FLORENCE2_HIDDEN], inputs_embeds))
                .map_err(|e| {
                UvError::Inference(format!("Florence-2 encoder inputs_embeds error: {e}"))
            })?;
        let t_mask = TensorRef::from_array_view(([1usize, sequence_len], attention_mask))
            .map_err(|e| UvError::Inference(format!("Florence-2 encoder mask error: {e}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![
                "attention_mask" => t_mask,
                "inputs_embeds" => t_embeds,
            ])
            .map_err(|e| UvError::Inference(format!("Florence-2 encoder failed: {e}")))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("Florence-2 encoder output error: {e}")))?;
        Ok((shape.to_vec(), data.to_vec()))
    }

    /// Runs one Florence-2 `decoder_model_merged` step **without** the KV-cache branch and
    /// returns the `logits` tensor `[1, decoder_sequence_len, vocab]`.
    ///
    /// The merged decoder requires every `past_key_values.*` input even when the cache branch is
    /// off; they are passed as zero-length tensors and `use_cache_branch = false`, which selects
    /// the branch that recomputes cross-attention from `encoder_hidden_states`.
    pub fn run_florence2_decoder(
        &self,
        encoder_hidden_states: &[f32],
        encoder_sequence_len: usize,
        decoder_inputs_embeds: &[f32],
        decoder_sequence_len: usize,
    ) -> Result<(Vec<i64>, Vec<f32>), UvError> {
        let empty_past: [f32; 0] = [];
        let use_cache = [false];
        let encoder_mask = vec![1_i64; encoder_sequence_len];

        let t_encoder = TensorRef::from_array_view((
            [1usize, encoder_sequence_len, FLORENCE2_HIDDEN],
            encoder_hidden_states,
        ))
        .map_err(|e| {
            UvError::Inference(format!(
                "Florence-2 decoder encoder_hidden_states error: {e}"
            ))
        })?;
        let t_embeds = TensorRef::from_array_view((
            [1usize, decoder_sequence_len, FLORENCE2_HIDDEN],
            decoder_inputs_embeds,
        ))
        .map_err(|e| UvError::Inference(format!("Florence-2 decoder inputs_embeds error: {e}")))?;
        let t_mask =
            TensorRef::from_array_view(([1usize, encoder_sequence_len], encoder_mask.as_slice()))
                .map_err(|e| {
                UvError::Inference(format!("Florence-2 decoder encoder mask error: {e}"))
            })?;
        let t_use_cache = TensorRef::from_array_view(([1usize], &use_cache[..]))
            .map_err(|e| UvError::Inference(format!("Florence-2 decoder use_cache error: {e}")))?;

        let mut feeds: Vec<(String, SessionInputValue)> =
            Vec::with_capacity(4 + 4 * FLORENCE2_DECODER_LAYERS);
        feeds.push(("encoder_attention_mask".to_owned(), t_mask.into()));
        feeds.push(("encoder_hidden_states".to_owned(), t_encoder.into()));
        feeds.push(("inputs_embeds".to_owned(), t_embeds.into()));
        for layer in 0..FLORENCE2_DECODER_LAYERS {
            for kind in [
                "decoder.key",
                "decoder.value",
                "encoder.key",
                "encoder.value",
            ] {
                let past = TensorRef::from_array_view((
                    [
                        1usize,
                        FLORENCE2_ATTENTION_HEADS,
                        0usize,
                        FLORENCE2_HEAD_DIM,
                    ],
                    &empty_past[..],
                ))
                .map_err(|e| {
                    UvError::Inference(format!("Florence-2 decoder past_key_values error: {e}"))
                })?;
                feeds.push((format!("past_key_values.{layer}.{kind}"), past.into()));
            }
        }
        feeds.push(("use_cache_branch".to_owned(), t_use_cache.into()));

        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(feeds)
            .map_err(|e| UvError::Inference(format!("Florence-2 decoder failed: {e}")))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("Florence-2 decoder output error: {e}")))?;
        Ok((shape.to_vec(), data.to_vec()))
    }

    /// Runs one greedy decoding step of Parakeet TDT `decoder_joint-model.int8.onnx` and updates
    /// `state1` and `state2` (`[2, 1, 640]`) in-place when `update_state` is true.
    pub fn run_parakeet_decoder_step(
        &self,
        enc_frame_1024: &[f32],
        last_token: i32,
        state1: &mut [f32],
        state2: &mut [f32],
        blank_id: usize,
    ) -> Result<(usize, usize), UvError> {
        let t_enc = TensorRef::from_array_view(([1usize, 1024usize, 1usize], enc_frame_1024))
            .map_err(|e| UvError::Inference(format!("ASR encoder frame error: {e}")))?;
        let tgt = [last_token];
        let t_tgt = TensorRef::from_array_view(([1usize, 1usize], &tgt[..]))
            .map_err(|e| UvError::Inference(format!("ASR target tensor error: {e}")))?;
        let tgt_len = [1_i32];
        let t_tlen = TensorRef::from_array_view(([1usize], &tgt_len[..]))
            .map_err(|e| UvError::Inference(format!("ASR target_length error: {e}")))?;
        let t_s1 = TensorRef::from_array_view(([2usize, 1usize, 640usize], &*state1))
            .map_err(|e| UvError::Inference(format!("ASR state1 error: {e}")))?;
        let t_s2 = TensorRef::from_array_view(([2usize, 1usize, 640usize], &*state2))
            .map_err(|e| UvError::Inference(format!("ASR state2 error: {e}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![
                "encoder_outputs" => t_enc,
                "targets" => t_tgt,
                "target_length" => t_tlen,
                "input_states_1" => t_s1,
                "input_states_2" => t_s2,
            ])
            .map_err(|e| UvError::Inference(format!("Parakeet decoder step failed: {e}")))?;

        let (_, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("ASR logits extract failed: {e}")))?;

        let vocab_end = (blank_id + 1).min(logits.len());
        let mut best_tok = blank_id;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits[..vocab_end].iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_tok = idx;
            }
        }

        let mut dur_step = 0usize;
        if logits.len() > vocab_end {
            let mut best_dur_val = f32::NEG_INFINITY;
            for (d_idx, &v) in logits[vocab_end..].iter().enumerate() {
                if v > best_dur_val {
                    best_dur_val = v;
                    dur_step = d_idx;
                }
            }
        }

        if best_tok != blank_id && outputs.len() >= 4 {
            if let Ok((_, ns1)) = outputs[2].try_extract_tensor::<f32>()
                && ns1.len() == state1.len()
            {
                state1.copy_from_slice(ns1);
            }
            if let Ok((_, ns2)) = outputs[3].try_extract_tensor::<f32>()
                && ns2.len() == state2.len()
            {
                state2.copy_from_slice(ns2);
            }
        }

        Ok((best_tok, dur_step))
    }

    /// Runs a single `f32` tensor input and returns the flattened `f32` vector and shape of the
    /// first output tensor.
    pub fn run_f32(&self, shape: &[usize], data: &[f32]) -> Result<(Vec<i64>, Vec<f32>), UvError> {
        self.run_f32_output(shape, data, 0)
    }

    /// Runs a two-input `i64` model (e.g. `input_ids` + `attention_mask`) and returns the first
    /// `f32` output tensor.
    pub fn run_i64_pair(
        &self,
        shape: &[usize],
        first: &[i64],
        second: &[i64],
    ) -> Result<(Vec<i64>, Vec<f32>), UvError> {
        self.run_i64_pair_output(shape, first, second, 0)
    }

    /// Runs a two-input `i64` model (e.g. `input_ids` + `attention_mask`) and returns the `f32`
    /// output tensor at `output_index`.
    pub fn run_i64_pair_output(
        &self,
        shape: &[usize],
        first: &[i64],
        second: &[i64],
        output_index: usize,
    ) -> Result<(Vec<i64>, Vec<f32>), UvError> {
        let t1 = TensorRef::from_array_view((shape, first))
            .map_err(|e| UvError::Inference(format!("failed to create first i64 tensor: {e}")))?;
        let t2 = TensorRef::from_array_view((shape, second))
            .map_err(|e| UvError::Inference(format!("failed to create second i64 tensor: {e}")))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| UvError::Inference("ONNX session mutex poisoned".to_owned()))?;
        let outputs = session
            .run(ort::inputs![t1, t2])
            .map_err(|e| UvError::Inference(format!("ONNX inference failed: {e}")))?;
        let idx = if output_index < outputs.len() {
            output_index
        } else {
            0
        };
        let (out_shape, out_slice) = outputs[idx]
            .try_extract_tensor::<f32>()
            .map_err(|e| UvError::Inference(format!("failed to extract f32 output tensor: {e}")))?;
        Ok((out_shape.to_vec(), out_slice.to_vec()))
    }
}

/// Pools a hidden state tensor `[batch, seq_len, dim]` using masked mean pooling,
/// completely ignoring padding tokens where `mask == 0`.
pub fn pool_masked_hidden_state(
    shape: &[i64],
    raw: &[f32],
    dim: usize,
    mask: Option<&[i64]>,
) -> Result<Vec<f32>, UvError> {
    if raw.len() < dim {
        return Err(UvError::Inference(format!(
            "hidden state output has {} elements, expected at least {dim}",
            raw.len()
        )));
    }

    if shape.len() == 2 && shape[1] as usize == dim {
        let mut out = raw[..dim].to_vec();
        let _ = l2_normalize_in_place(&mut out);
        return Ok(out);
    }

    if shape.len() == 3 && shape[0] >= 1 && shape[1] > 0 && shape[2] as usize == dim {
        let tokens = shape[1] as usize;
        let mut pooled = vec![0.0_f64; dim];
        let mut valid_count = 0usize;

        for t in 0..tokens {
            let is_valid = match mask {
                Some(m) => m.get(t).copied().unwrap_or(0) != 0,
                None => true,
            };
            if is_valid {
                valid_count += 1;
                let row = &raw[t * dim..(t + 1) * dim];
                for (acc, &v) in pooled.iter_mut().zip(row.iter()) {
                    *acc += v as f64;
                }
            }
        }

        let denom = (valid_count.max(1)) as f64;
        let inv = 1.0 / denom;
        let mut out: Vec<f32> = pooled.into_iter().map(|v| (v * inv) as f32).collect();
        let _ = l2_normalize_in_place(&mut out);
        return Ok(out);
    }

    let mut out = raw[..dim].to_vec();
    let _ = l2_normalize_in_place(&mut out);
    Ok(out)
}

/// Returns the ordered execution provider fallback chain for a given preference, always ending
/// with CPU fallback.
pub fn ep_fallback_chain(preference: ExecutionProviderPreference) -> Vec<ExecutionProviderKind> {
    match preference {
        ExecutionProviderPreference::Auto => vec![
            ExecutionProviderKind::Cuda,
            ExecutionProviderKind::DirectML,
            ExecutionProviderKind::Cpu,
        ],
        ExecutionProviderPreference::Cuda => vec![
            ExecutionProviderKind::Cuda,
            ExecutionProviderKind::DirectML,
            ExecutionProviderKind::Cpu,
        ],
        ExecutionProviderPreference::DirectML => {
            vec![ExecutionProviderKind::DirectML, ExecutionProviderKind::Cpu]
        }
        ExecutionProviderPreference::Cpu => vec![ExecutionProviderKind::Cpu],
    }
}

fn try_build_session(
    env: &Environment,
    model_path: &Path,
    kind: ExecutionProviderKind,
    intra_threads: usize,
) -> Result<Session, UvError> {
    let mut builder = Session::builder(env)
        .map_err(|e| UvError::Inference(format!("Session::builder failed: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| UvError::Inference(format!("with_optimization_level failed: {e}")))?
        .with_intra_threads(intra_threads.max(1))
        .map_err(|e| UvError::Inference(format!("with_intra_threads failed: {e}")))?;

    builder = match kind {
        ExecutionProviderKind::Cuda => {
            use ort::ep::ExecutionProvider as _;
            if !ep::CUDA::is_available().unwrap_or(false) {
                return Err(UvError::Inference(
                    "CUDAExecutionProvider is not enabled in this onnxruntime build".to_owned(),
                ));
            }
            if let Some(ort_path) = loaded_ort_path()
                && let Some(dir) = ort_path.parent()
                && !inspect_cuda_runtime_in_dir(dir).ready
            {
                return Err(UvError::Inference(
                    "CUDA/cuDNN 9 runtime libraries are incomplete next to onnxruntime.dll"
                        .to_owned(),
                ));
            }
            builder
                .with_execution_providers([ep::CUDA::default().build().error_on_failure()])
                .map_err(|e| UvError::Inference(format!("CUDA EP failed: {e}")))?
        }
        ExecutionProviderKind::DirectML => {
            use ort::ep::ExecutionProvider as _;
            if !ep::DirectML::is_available().unwrap_or(false) {
                return Err(UvError::Inference(
                    "DmlExecutionProvider is not enabled in this onnxruntime build".to_owned(),
                ));
            }
            builder
                .with_execution_providers([ep::DirectML::default().build().error_on_failure()])
                .map_err(|e| UvError::Inference(format!("DirectML EP failed: {e}")))?
        }
        ExecutionProviderKind::Cpu => builder
            .with_execution_providers([ep::CPU::default().build()])
            .map_err(|e| UvError::Inference(format!("CPU EP failed: {e}")))?,
        ExecutionProviderKind::DeterministicOffline => {
            return Err(UvError::Inference(
                "DeterministicOffline is not an ONNX execution provider".to_owned(),
            ));
        }
    };

    debug!(
        model = %model_path.display(),
        ep = kind.as_str(),
        "committing ONNX session"
    );

    builder
        .commit_from_file(model_path)
        .map_err(|e| UvError::Inference(format!("commit_from_file failed: {e}")))
}

/// L2-normalizes a mutable `f32` vector in place. Returns `Err` if the vector is empty or zero.
pub fn l2_normalize_in_place(vec: &mut [f32]) -> Result<(), UvError> {
    if vec.is_empty() {
        return Err(UvError::InvalidInput(
            "cannot L2-normalize an empty vector".to_owned(),
        ));
    }
    let mut sum_sq = 0.0_f64;
    for &x in vec.iter() {
        if !x.is_finite() {
            return Err(UvError::InvalidInput(
                "non-finite value in embedding vector".to_owned(),
            ));
        }
        let xf = x as f64;
        sum_sq += xf * xf;
    }
    let norm = sum_sq.sqrt();
    if norm <= 1e-12 {
        return Err(UvError::InvalidInput(
            "zero-norm embedding vector cannot be L2-normalized".to_owned(),
        ));
    }
    let inv = 1.0 / norm;
    for x in vec.iter_mut() {
        *x = ((*x as f64) * inv) as f32;
    }
    Ok(())
}

/// Converts a single IEEE-754 `f32` to binary16 (`f16`) bits (round-to-nearest-even).
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mantissa >> 13) as u16).max(1);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half
        let shift = (-14 - unbiased) as u32;
        let full_mantissa = mantissa | 0x0080_0000;
        let sub = full_mantissa >> (13 + shift + 1);
        return sign | (sub as u16);
    }

    let half_exp = ((unbiased + 15) as u16) << 10;
    let half_mantissa = (mantissa >> 13) as u16;
    let round_bit = (mantissa >> 12) & 1;
    let sticky = mantissa & 0x0fff;
    let mut result = sign | half_exp | half_mantissa;
    if round_bit == 1 && (sticky != 0 || (result & 1) == 1) {
        result += 1;
    }
    result
}

/// Converts an `f32` slice into little-endian `fp16` bytes (`2 * values.len()`).
pub fn f32_slice_to_f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

/// Deterministic unit-norm `dim`-dimensional projection seeded by `blake3` hashes of arbitrary
/// byte chunks with weights. Shared across offline/smoke-test adapters.
pub fn blake3_weighted_projection(domain: &str, chunks: &[(&[u8], f32)], dim: usize) -> Vec<f32> {
    let mut acc = vec![0.0_f64; dim];
    for &(chunk, weight) in chunks {
        let mut hasher = blake3::Hasher::new();
        hasher.update(domain.as_bytes());
        hasher.update(&[0u8]);
        hasher.update(chunk);
        let mut reader = hasher.finalize_xof();
        let mut buf = [0u8; 4];
        for slot in &mut acc {
            reader.fill(&mut buf);
            let raw = i32::from_le_bytes(buf) as f64 / (i32::MAX as f64);
            *slot += raw * (weight as f64);
        }
    }

    let mut out: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
    if l2_normalize_in_place(&mut out).is_err() && !out.is_empty() {
        out[0] = 1.0;
    }
    out
}
