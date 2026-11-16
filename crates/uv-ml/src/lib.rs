//! ONNX Runtime (`ort`) inference, model manifest management, and VRAM LRU orchestrator.
//!
//! `uv-ml` implements the ML domain traits from `uv-core` without leaking any `ort` types
//! across crate boundaries.

pub mod adult;
pub mod asr;
pub mod downloader;
pub mod embed_gemma2;
pub mod face;
pub mod manager;
pub mod manifest;
pub mod ocr;
pub mod ort_runtime;
pub mod rerank;
pub mod semantics;
pub mod siglip;
pub mod vad;
pub mod vlm;

pub use adult::{
    ADULT_SCORE_VERSION, ADULT_SKIN_WEIGHT, ADULT_TAG_WEIGHT, adult_score, adult_score_for_image,
    adult_score_model_id, adult_tag_score, is_adult_score,
};
pub use asr::ParakeetTranscriber;
pub use downloader::{
    CudaProvisionReport, ProvisionAction, ProvisionOptions, ProvisionReport, ProvisionedFileStatus,
    build_compact_onnx_model, default_models_dir, download_file_resumable,
    embedded_default_manifest_json, ensure_cuda_runtime_provisioned,
    ensure_default_models_provisioned, ensure_directml_runtime_provisioned,
    ensure_models_provisioned, extract_matching_dlls_from_zip,
};
pub use embed_gemma2::{
    EmbeddingGemma2Embedder, GEMMA2_DEFAULT_DOC_TITLE, GEMMA2_QUERY_PREFIX, MatryoshkaEmbedding,
    format_gemma2_prompt,
};
pub use face::{ARCFACE_DIM, ArcFaceEncoder, ScrfdFaceDetector};
pub use manager::{
    DEFAULT_IDLE_TIMEOUT, DEFAULT_VRAM_BUDGET_BYTES, ManagerDiagnostics, ModelLoadPolicy,
    ModelManagerConfig, ModelRuntimeInfo, OrtModelManager, VRAM_OVERHEAD_PERCENT, VramStats,
    apply_vram_overhead, default_role_vram_bytes, is_heavy_gpu_role,
};
pub use manifest::{
    DEFAULT_BASELINE_DTYPE, FileDigests, MANIFEST_SCHEMA_VERSION, ManifestError, ManifestFile,
    ManifestModel, ModelCalibration, ModelManifest, ModelVariant, TextPrefixes, VerifiedFile,
    VerifiedModel, VisionInputSpec, compute_file_digests, is_valid_digest_hex, model_ids_for_role,
    primary_model_id_for_role,
};
pub use ocr::{
    PpOcrRecognizer, SystemOcrEngine, check_system_ocr_available, render_ascii_text_rgba,
};
pub use ort_runtime::{
    CudaRuntimeStatus, ExecutionProviderKind, ExecutionProviderPreference, LoadedOrtFlavor,
    NvidiaHardwareProbe, OrtSessionHandle, detect_nvidia_cuda_hardware, f32_slice_to_f16_bytes,
    f32_to_f16_bits, inspect_cuda_runtime, is_ort_env_initialized, loaded_ort_flavor,
    loaded_ort_path,
};
pub use rerank::BgeReranker;
pub use semantics::{fold_ptbr_ascii, skin_ratio, tokenize_normalized};
pub use siglip::{
    DEFAULT_LOGIT_BIAS, DEFAULT_LOGIT_SCALE, DEFAULT_TAG_SCORE_THRESHOLD, SIGLIP2_BASE_FAMILY,
    SIGLIP2_CALIBRATION_VERSION, SiglipVariant, caption_confidence, siglip_model_id, siglip_score,
    sigmoid,
};
pub use vad::SileroVadDetector;
pub use vlm::{
    CaptionSource, HYBRID_DEFAULT_TOP_K, TagEvidence, TagScore, TagThresholdOverrides,
    UncensoredCaptioner, VLM_FREE_TAG_WEIGHT, VisualCaptionOutput, classify_tag, display_tag,
    normalize_tag_key,
};
