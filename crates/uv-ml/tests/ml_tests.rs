use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use uv_core::{
    AudioInput, AudioSamples, CancelToken, DType, EMBEDDING_FULL_DIM, EMBEDDING_SEARCH_DIM,
    Embedder, FaceBox, FaceDetector, FaceEncoder, ImageInput, ModelManager, ModelRole, Ocr, Rect,
    Reranker, RgbaImage, Space, TextInput, TextRole, TranscribeOptions, Transcriber, VadDetector,
    VadOptions, VideoInput, cosine_similarity_f32, dequantize_i8, l2_norm_f32, model_ids,
    truncate_and_l2_normalize,
};
use uv_ml::{
    ARCFACE_DIM, ArcFaceEncoder, BgeReranker, CaptionSource, DEFAULT_IDLE_TIMEOUT,
    DEFAULT_LOGIT_BIAS, DEFAULT_LOGIT_SCALE, DEFAULT_TAG_SCORE_THRESHOLD,
    DEFAULT_VRAM_BUDGET_BYTES, EmbeddingGemma2Embedder, ExecutionProviderKind,
    ExecutionProviderPreference, LoadedOrtFlavor, MANIFEST_SCHEMA_VERSION, ManifestError,
    ManifestFile, ManifestModel, ModelCalibration, ModelLoadPolicy, ModelManagerConfig,
    ModelManifest, ModelVariant, OrtModelManager, ParakeetTranscriber, PpOcrRecognizer,
    ProvisionAction, ProvisionOptions, SIGLIP2_CALIBRATION_VERSION, ScrfdFaceDetector,
    SiglipVariant, SileroVadDetector, TagEvidence, TagScore, UncensoredCaptioner,
    VLM_FREE_TAG_WEIGHT, VRAM_OVERHEAD_PERCENT, apply_vram_overhead, caption_confidence,
    compute_file_digests, detect_nvidia_cuda_hardware, download_file_resumable,
    ensure_models_provisioned, extract_matching_dlls_from_zip, format_gemma2_prompt,
    inspect_cuda_runtime, loaded_ort_flavor, normalize_tag_key,
    ort_runtime::{ep_fallback_chain, inspect_cuda_runtime_in_dir},
    render_ascii_text_rgba, siglip_model_id, siglip_score,
};

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("uv-ml-test-{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_manifest_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("models")
        .join("manifest.json")
}

fn dummy_rgba(width: u32, height: u32, r: u8, g: u8, b: u8) -> RgbaImage {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for _ in 0..(width * height) {
        data.extend_from_slice(&[r, g, b, 255]);
    }
    RgbaImage {
        width,
        height,
        data,
    }
}

/// Captioner backed by the deterministic offline backend (no manifest, no weights on disk).
///
/// Keeps the F3.3/F3.5 contract tests hermetic: they exercise the tag fusion, dedup and the
/// "no caption without a real decoder" path without requiring a GPU or model files.
fn deterministic_captioner() -> UncensoredCaptioner {
    let config = ModelManagerConfig {
        load_policy: ModelLoadPolicy::DeterministicFallback,
        ..Default::default()
    };
    let manager = Arc::new(OrtModelManager::new(config));
    let embedder = Arc::new(EmbeddingGemma2Embedder::new(manager.clone()));
    UncensoredCaptioner::new(manager, embedder)
}

#[test]
fn parses_workspace_manifest_and_validates_entries() {
    let manifest = ModelManifest::load(&workspace_manifest_path())
        .expect("workspace models/manifest.json should parse and validate");

    assert_eq!(manifest.schema, 1);
    assert!(manifest.models.len() >= 8);

    let text = manifest
        .find(uv_ml::siglip::model_ids::SIGLIP2_BASE_TEXT.as_str())
        .expect("SigLIP 2 text entry must exist");
    assert_eq!(text.dim, Some(EMBEDDING_FULL_DIM));
    assert_eq!(text.search_dim, Some(EMBEDDING_SEARCH_DIM));
    let prefixes = text.prefixes.as_ref().expect("prefixes required");
    assert_eq!(prefixes.query, "");
    assert_eq!(prefixes.document, "");
    assert_eq!(text.version, "1.1.0");
    assert_eq!(text.family.as_deref(), Some("siglip2-base-224"));

    assert!(
        manifest
            .find(model_ids::VLM_FLORENCE2_BASE.as_str())
            .is_some()
    );
    let vision = manifest
        .find(uv_ml::siglip::model_ids::SIGLIP2_BASE_VISION.as_str())
        .expect("SigLIP 2 vision entry must exist");
    assert_eq!(vision.version, "1.1.0");
    let calibration = vision
        .calibration
        .as_ref()
        .expect("SigLIP 2 vision calibration block");
    assert_eq!(calibration.version, SIGLIP2_CALIBRATION_VERSION);
    assert_eq!(calibration.logit_scale, DEFAULT_LOGIT_SCALE);
    assert_eq!(calibration.logit_bias, DEFAULT_LOGIT_BIAS);
    assert_eq!(calibration.threshold, DEFAULT_TAG_SCORE_THRESHOLD);
    assert!(manifest.find(model_ids::VAD_SILERO_V5.as_str()).is_some());
    assert!(manifest.find(model_ids::ASR_PARAKEET_V3.as_str()).is_some());
    assert!(
        manifest
            .find(model_ids::OCR_PPOCRV6_SMALL.as_str())
            .is_some()
    );
    assert!(manifest.find(model_ids::FACE_SCRFD_2_5G.as_str()).is_some());
    assert!(
        manifest
            .find(model_ids::FACE_ARCFACE_R100.as_str())
            .is_some()
    );
    assert!(
        manifest
            .find(model_ids::RERANK_BGE_V2_M3.as_str())
            .is_some()
    );
}

#[test]
fn manifest_rejects_bad_schema_duplicate_ids_and_path_traversal() {
    let bad_schema = r#"{"schema": 99, "models": []}"#;
    assert!(matches!(
        ModelManifest::parse_str(bad_schema),
        Err(ManifestError::UnsupportedSchema(99))
    ));

    let traversal = r#"{
        "schema": 1,
        "models": [{
            "id": "vad.silero@5.0@fp32",
            "role": "vad",
            "name": "Silero",
            "version": "5.0.0",
            "license": "MIT",
            "files": [{ "path": "../escape.onnx", "bytes": 4, "sha256": "TODO" }]
        }]
    }"#;
    assert!(matches!(
        ModelManifest::parse_str(traversal),
        Err(ManifestError::UnsafePath { .. })
    ));
}

/// UV2-105: only the InsightFace *code* is MIT; the `buffalo_l` weights (SCRFD + ArcFace) are
/// released for non-commercial research only. The manifest must never label a face weight with a
/// permissive license again.
#[test]
fn manifest_face_weights_are_not_labeled_permissive() {
    let manifest = ModelManifest::load(&workspace_manifest_path())
        .expect("workspace models/manifest.json should parse and validate");

    const PERMISSIVE: &[&str] = &[
        "MIT",
        "MIT-0",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "Unlicense",
        "CC0-1.0",
        "MPL-2.0",
    ];

    let face_models: Vec<&ManifestModel> = manifest
        .models
        .iter()
        .filter(|m| m.role == "face_det" || m.role == "face_emb")
        .collect();
    assert_eq!(
        face_models.len(),
        2,
        "manifest must declare both face roles (face_det + face_emb)"
    );

    for model in face_models {
        let license = model.license.trim();
        assert!(
            !PERMISSIVE
                .iter()
                .any(|candidate| candidate.eq_ignore_ascii_case(license)),
            "{} ({}) is labeled '{license}', but the buffalo_l weights are non-commercial research only",
            model.id,
            model.role
        );
        assert!(
            license.starts_with("LicenseRef-")
                && license.to_ascii_lowercase().contains("noncommercial"),
            "{} ({}) must carry an explicit non-commercial LicenseRef, got '{license}'",
            model.id,
            model.role
        );
    }
}

/// UV2-105: every entry must state a license, and the manifest embedded into the binary
/// (`include_str!` in `uv-ml/src/downloader.rs`) must not drift from the workspace copy.
#[test]
fn manifest_declares_a_license_for_every_model_entry() {
    let manifest = ModelManifest::load(&workspace_manifest_path())
        .expect("workspace models/manifest.json should parse and validate");

    for model in &manifest.models {
        assert!(
            !model.license.trim().is_empty(),
            "{} ({}) declares an empty license",
            model.id,
            model.role
        );
    }

    let embedded = ModelManifest::parse_str(uv_ml::embedded_default_manifest_json())
        .expect("embedded manifest must parse and validate");
    assert_eq!(
        embedded, manifest,
        "embedded manifest drifted from models/manifest.json"
    );
}

const LEGACY_PARAKEET_ID: &str = "asr.parakeet-tdt-0.6b-v3@1.0@int8";
const PTBR_PARAKEET_ID: &str = "asr.parakeet-tdt-ptbr-30s@1.0@int8";

/// Shared support assets currently live beside each model's ONNX files because runtime loading
/// resolves the ASR vocabulary beside its encoder. Keep this allowlist exact: it is not permission
/// for arbitrary model payload duplication.
const APPROVED_SHARED_ASR_PAYLOADS: [(&str, &str, &str, &str, &str); 2] = [
    (
        LEGACY_PARAKEET_ID,
        "asr/nemo128.onnx",
        PTBR_PARAKEET_ID,
        "asr-ptbr/nemo128.onnx",
        "a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f",
    ),
    (
        LEGACY_PARAKEET_ID,
        "asr/vocab.txt",
        PTBR_PARAKEET_ID,
        "asr-ptbr/vocab.txt",
        "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
    ),
];

fn approved_shared_payload_duplicate_index(
    first: (&str, &str),
    second: (&str, &str),
    sha256: &str,
) -> Option<usize> {
    APPROVED_SHARED_ASR_PAYLOADS.iter().enumerate().find_map(
        |(index, (first_model, first_path, second_model, second_path, expected_sha256))| {
            (*expected_sha256 == sha256
                && ((first == (*first_model, *first_path)
                    && second == (*second_model, *second_path))
                    || (first == (*second_model, *second_path)
                        && second == (*first_model, *first_path))))
                .then_some(index)
        },
    )
}

fn reject_unapproved_duplicate_payloads<'a>(
    payloads: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>,
) -> Result<[bool; 2], String> {
    let mut seen: HashMap<&str, Vec<(&str, &str)>> = HashMap::new();
    let mut approved_duplicates = [false; 2];
    for (model_id, path, sha256) in payloads {
        match seen.entry(sha256) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(vec![(model_id, path)]);
            }
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let previous = entry.get_mut();
                let Some(first) = previous.first().copied() else {
                    return Err(format!(
                        "duplicate payload SHA-256 {sha256} has no first entry"
                    ));
                };
                if previous.len() > 1 {
                    if approved_shared_payload_duplicate_index(first, (model_id, path), sha256)
                        .is_some()
                    {
                        return Err(format!(
                            "approved shared payload SHA-256 {sha256} was declared more than twice"
                        ));
                    }
                    return Err(format!(
                        "duplicate payload SHA-256 {sha256}: {} ({}) and {model_id} ({path})",
                        first.0, first.1
                    ));
                }
                let approved_index = if previous.len() == 1 {
                    approved_shared_payload_duplicate_index(first, (model_id, path), sha256)
                } else {
                    None
                };
                let Some(approved_index) = approved_index else {
                    return Err(format!(
                        "duplicate payload SHA-256 {sha256}: {} ({}) and {model_id} ({path})",
                        first.0, first.1
                    ));
                };
                debug_assert!(!approved_duplicates[approved_index]);
                approved_duplicates[approved_index] = true;
                previous.push((model_id, path));
            }
        }
    }
    Ok(approved_duplicates)
}

/// UV2-105: packs must not ship duplicate weight payloads (e.g. CPU and GPU copies). The two
/// identical Parakeet support assets listed above are the only reviewed, path-specific exceptions.
#[test]
fn manifest_packs_do_not_declare_duplicate_weight_payloads() {
    let manifest = ModelManifest::load(&workspace_manifest_path())
        .expect("workspace models/manifest.json should parse and validate");

    let payloads = manifest.models.iter().flat_map(|model| {
        let baseline = model
            .files
            .iter()
            .map(move |file| (model.id.as_str(), file.path.as_str(), file.sha256.as_str()));
        let variants = model.variants.iter().flat_map(move |variant| {
            variant
                .files
                .iter()
                .map(move |file| (model.id.as_str(), file.path.as_str(), file.sha256.as_str()))
        });
        baseline.chain(variants)
    });

    let approved = reject_unapproved_duplicate_payloads(payloads)
        .expect("only explicitly approved shared ASR support assets may repeat");
    assert_eq!(approved, [true, true], "each approved pair must occur once");
}

#[test]
fn manifest_duplicate_payload_guard_rejects_unapproved_duplicates() {
    let shared_sha = APPROVED_SHARED_ASR_PAYLOADS[0].4;
    let payloads = [
        (LEGACY_PARAKEET_ID, "asr/nemo128.onnx", shared_sha),
        (
            PTBR_PARAKEET_ID,
            "asr-ptbr/renamed-nemo128.onnx",
            shared_sha,
        ),
    ];

    let error = reject_unapproved_duplicate_payloads(payloads)
        .expect_err("a changed path must not inherit the shared-asset exception");
    assert!(error.contains("duplicate payload SHA-256"));
}

#[test]
fn manifest_duplicate_payload_guard_rejects_third_approved_declaration() {
    let (first_model, first_path, second_model, second_path, shared_sha) =
        APPROVED_SHARED_ASR_PAYLOADS[0];
    let payloads = [
        (first_model, first_path, shared_sha),
        (second_model, second_path, shared_sha),
        (second_model, second_path, shared_sha),
    ];

    let error = reject_unapproved_duplicate_payloads(payloads)
        .expect_err("an approved pair must not authorize a third declaration");
    assert!(error.contains("more than twice"));
}

#[test]
fn manifest_strictly_verifies_sha256_and_blake3_and_refuses_mismatch() {
    let temp = TempTestDir::new("sha256");
    let models_dir = temp.path();
    fs::create_dir_all(models_dir.join("vad")).unwrap();
    let model_file = models_dir.join("vad/silero_vad.onnx");
    fs::write(&model_file, b"fake-onnx-weights-payload-v5").unwrap();

    let digests = compute_file_digests(&model_file).unwrap();
    let manifest = ModelManifest {
        schema: 1,
        models: vec![ManifestModel {
            id: model_ids::VAD_SILERO_V5.as_str().to_owned(),
            role: "vad".to_owned(),
            name: "Silero VAD v5".to_owned(),
            version: "5.0.0".to_owned(),
            family: None,
            dim: None,
            search_dim: None,
            dtype: Some("fp32".to_owned()),
            license: "MIT".to_owned(),
            max_tokens: None,
            prefixes: None,
            input: None,
            languages: None,
            files: vec![ManifestFile {
                path: "vad/silero_vad.onnx".to_owned(),
                bytes: digests.bytes,
                sha256: digests.sha256.clone(),
                blake3: Some(digests.blake3.clone()),
                url: None,
            }],
            variants: Vec::new(),
            calibration: None,
        }],
    };
    manifest.validate().unwrap();

    // Exact match passes.
    let verified = manifest
        .verify_model(model_ids::VAD_SILERO_V5.as_str(), models_dir)
        .expect("matching SHA-256 and BLAKE3 must pass");
    assert_eq!(verified.files[0].sha256, digests.sha256);
    assert_eq!(verified.files[0].blake3, digests.blake3);

    // Same byte count, 1 flipped byte -> ChecksumMismatch!
    fs::write(&model_file, b"fake-onnx-weights-payload-v6").unwrap();
    let err = manifest
        .verify_model(model_ids::VAD_SILERO_V5.as_str(), models_dir)
        .expect_err("divergent SHA-256 must fail");
    assert!(matches!(
        err,
        ManifestError::ChecksumMismatch {
            algorithm: "SHA-256",
            ..
        }
    ));

    // OrtModelManager refuses to load a model with divergent checksum even under DeterministicFallback!
    let manager = OrtModelManager::new(ModelManagerConfig {
        models_dir: Some(models_dir.to_path_buf()),
        manifest: Some(manifest),
        load_policy: ModelLoadPolicy::DeterministicFallback,
        ..Default::default()
    });
    let load_res = manager.acquire(ModelRole::Vad);
    assert!(
        load_res.is_err(),
        "OrtModelManager must refuse to load model with divergent checksum"
    );
}

fn siglip_variant_manifest(
    int8: &uv_ml::FileDigests,
    fp16_sha: &str,
    fp16_bytes: u64,
) -> ModelManifest {
    ModelManifest {
        schema: 1,
        models: vec![ManifestModel {
            id: uv_ml::siglip::model_ids::SIGLIP2_BASE_VISION
                .as_str()
                .to_owned(),
            role: "embed".to_owned(),
            name: "SigLIP 2 Base 224 (vision)".to_owned(),
            version: "1.1.0".to_owned(),
            family: Some("siglip2-base-224".to_owned()),
            dim: Some(EMBEDDING_FULL_DIM),
            search_dim: Some(EMBEDDING_SEARCH_DIM),
            dtype: Some("int8".to_owned()),
            license: "Apache-2.0".to_owned(),
            max_tokens: None,
            prefixes: None,
            input: None,
            languages: None,
            files: vec![ManifestFile {
                path: "vision/model.onnx".to_owned(),
                bytes: int8.bytes,
                sha256: int8.sha256.clone(),
                blake3: Some(int8.blake3.clone()),
                url: None,
            }],
            variants: vec![ModelVariant {
                dtype: "fp16".to_owned(),
                files: vec![ManifestFile {
                    path: "vision/vision_model_fp16.onnx".to_owned(),
                    bytes: fp16_bytes,
                    sha256: fp16_sha.to_owned(),
                    blake3: None,
                    url: None,
                }],
            }],
            calibration: Some(ModelCalibration::default()),
        }],
    }
}

#[test]
fn manifest_prefers_fp16_variant_only_when_installed_and_never_hides_corruption() {
    let temp = TempTestDir::new("siglip-variant");
    let models_dir = temp.path();
    fs::create_dir_all(models_dir.join("vision")).unwrap();
    let int8_path = models_dir.join("vision/model.onnx");
    let fp16_path = models_dir.join("vision/vision_model_fp16.onnx");
    fs::write(&int8_path, b"int8-weights-payload").unwrap();
    let int8 = compute_file_digests(&int8_path).unwrap();
    let model_id = uv_ml::siglip::model_ids::SIGLIP2_BASE_VISION.as_str();

    // fp16 not installed -> baseline int8 even when fp16 is preferred.
    let manifest = siglip_variant_manifest(&int8, "TODO", 0);
    manifest.validate().unwrap();
    let verified = manifest
        .verify_model_preferring(model_id, models_dir, &["fp16"])
        .expect("baseline must verify when fp16 is absent");
    assert_eq!(verified.dtype, "int8");
    assert_eq!(
        verified.primary_onnx().unwrap().rel_path,
        "vision/model.onnx"
    );

    // fp16 installed with a pinned checksum -> fp16 is selected.
    fs::write(&fp16_path, b"fp16-weights-payload").unwrap();
    let fp16 = compute_file_digests(&fp16_path).unwrap();
    let manifest = siglip_variant_manifest(&int8, &fp16.sha256, fp16.bytes);
    manifest.validate().unwrap();
    let verified = manifest
        .verify_model_preferring(model_id, models_dir, &["fp16"])
        .expect("installed fp16 variant must verify");
    assert_eq!(verified.dtype, "fp16");
    assert_eq!(
        verified.primary_onnx().unwrap().rel_path,
        "vision/vision_model_fp16.onnx"
    );

    // CPU providers ask for no variant -> int8 baseline even with fp16 installed.
    let verified = manifest
        .verify_model_preferring(model_id, models_dir, &[])
        .expect("baseline must verify");
    assert_eq!(verified.dtype, "int8");

    // Corrupted fp16 must fail loudly instead of silently downgrading to int8.
    fs::write(&fp16_path, b"tampered-fp16-payload").unwrap();
    let err = manifest
        .verify_model_preferring(model_id, models_dir, &["fp16"])
        .expect_err("corrupted fp16 must be refused");
    assert!(
        err.is_integrity_failure(),
        "expected integrity failure: {err}"
    );
}

#[test]
fn workspace_manifest_declares_pinned_fp16_siglip_variant_and_calibration() {
    let manifest = ModelManifest::load(&workspace_manifest_path()).unwrap();
    let vision = manifest
        .find(uv_ml::siglip::model_ids::SIGLIP2_BASE_VISION.as_str())
        .expect("SigLIP 2 vision entry");

    let fp16 = vision
        .variants
        .iter()
        .find(|variant| variant.dtype == "fp16")
        .expect("fp16 variant declared in the manifest");
    assert_eq!(fp16.files.len(), 1);
    let file = &fp16.files[0];
    assert!(
        uv_ml::is_valid_digest_hex(&file.sha256),
        "fp16 checksum must be pinned, got {}",
        file.sha256
    );
    assert_eq!(file.bytes, 186_039_516);
    assert!(
        file.url
            .as_deref()
            .unwrap_or_default()
            .ends_with("onnx/vision_model_fp16.onnx")
    );

    // The provenance id used by the tagger carries family, calibration and variant.
    assert_eq!(
        siglip_model_id(SiglipVariant::Fp16, SIGLIP2_CALIBRATION_VERSION),
        "siglip2-base-224@1.1@fp16"
    );
    assert_eq!(
        siglip_model_id(SiglipVariant::Int8, SIGLIP2_CALIBRATION_VERSION),
        "siglip2-base-224@1.1@int8"
    );
    assert!(siglip_model_id(SiglipVariant::Fp16, "1.1").contains('@'));
}

#[test]
fn calibrated_tag_scores_and_confidence_are_evidence_based() {
    // A raw cosine of 0.05 (the old cut) is no longer accepted by the calibrated threshold.
    let old_cut = siglip_score(0.05, DEFAULT_LOGIT_SCALE, DEFAULT_LOGIT_BIAS);
    assert!(old_cut < DEFAULT_TAG_SCORE_THRESHOLD);
    // Scores stay bounded and ordered.
    assert!(siglip_score(0.0, DEFAULT_LOGIT_SCALE, DEFAULT_LOGIT_BIAS) < old_cut);
    assert!(siglip_score(0.3, DEFAULT_LOGIT_SCALE, DEFAULT_LOGIT_BIAS) > old_cut);

    assert_eq!(caption_confidence(&[], DEFAULT_TAG_SCORE_THRESHOLD), 0.0);
    let evidence = caption_confidence(&[0.7, 0.8, 0.9], DEFAULT_TAG_SCORE_THRESHOLD);
    assert!(evidence > 0.0 && evidence < 1.0);
    assert!((evidence - 0.92).abs() > 1e-6);
}

#[test]
fn model_manager_enforces_vram_budget_resident_roles_and_lru_eviction() {
    const MIB: u64 = 1024 * 1024;
    let mut role_vram_overrides = std::collections::HashMap::new();
    role_vram_overrides.insert(ModelRole::Vad, 900 * MIB);
    role_vram_overrides.insert(ModelRole::EmbedText, 650 * MIB);
    role_vram_overrides.insert(ModelRole::Rerank, 550 * MIB);
    role_vram_overrides.insert(ModelRole::EmbedVision, 900 * MIB);
    role_vram_overrides.insert(ModelRole::EmbedAudio, 800 * MIB);
    let cfg = ModelManagerConfig {
        vram_budget_bytes: 2_200 * MIB, // 2200 MiB (resident EmbedText+Rerank = 1200 MiB)
        idle_timeout: DEFAULT_IDLE_TIMEOUT,
        role_vram_overrides,
        ..Default::default()
    };
    assert_eq!(
        ModelManagerConfig::default().vram_budget_bytes,
        DEFAULT_VRAM_BUDGET_BYTES
    );
    assert_eq!(DEFAULT_VRAM_BUDGET_BYTES, 5 * 1024 * 1024 * 1024);

    let manager = OrtModelManager::new(cfg);
    manager.preload_resident().unwrap();

    let t0 = Instant::now();
    // 1200 + 900 (EmbedVision) = 2100 <= 2200 MiB -> fits!
    {
        let _vision = manager.acquire_at(ModelRole::EmbedVision, t0).unwrap();
        assert_eq!(manager.stats().resident_bytes, 2_100 * MIB);
        // Non-blocking try_acquire on another heavy GPU role returns Ok(None) while busy.
        assert!(manager.try_acquire(ModelRole::Ocr).unwrap().is_none());
    }

    // Acquire EmbedAudio (800 MiB): 2100 + 800 > 2200 -> evicts EmbedVision (LRU), keeping
    // EmbedText & Rerank resident!
    {
        let _audio = manager
            .acquire_at(ModelRole::EmbedAudio, t0 + Duration::from_secs(1))
            .unwrap();
        let diag = manager.diagnostics();
        assert_eq!(diag.eviction_count, 1);
        assert!(diag.stats.resident_roles.contains(&ModelRole::EmbedText));
        assert!(diag.stats.resident_roles.contains(&ModelRole::Rerank));
        assert!(diag.stats.resident_roles.contains(&ModelRole::EmbedAudio));
        assert!(!diag.stats.resident_roles.contains(&ModelRole::EmbedVision));
        assert_eq!(diag.stats.resident_bytes, 2_000 * MIB);

        // Acquiring Vad (overridden to 900 MiB, non-heavy-GPU) while EmbedAudio is actively leased
        // needs 2000 + 900 > 2200 and cannot evict EmbedAudio -> must fail with VramExhausted!
        let err = manager
            .acquire_at(ModelRole::Vad, t0 + Duration::from_secs(2))
            .err()
            .expect("must exhaust VRAM when active lease blocks eviction");
        assert!(matches!(err, uv_core::UvError::VramExhausted));
    }
}

#[test]
fn vram_budget_evicts_the_idle_lru_heavy_model_first() {
    const MIB: u64 = 1024 * 1024;
    let mut role_vram_overrides = std::collections::HashMap::new();
    role_vram_overrides.insert(ModelRole::Ocr, 400 * MIB);
    role_vram_overrides.insert(ModelRole::Face, 400 * MIB);
    role_vram_overrides.insert(ModelRole::Vlm, 600 * MIB);

    let manager = OrtModelManager::new(ModelManagerConfig {
        vram_budget_bytes: 700 * MIB,
        ep_preference: ExecutionProviderPreference::Cpu,
        role_vram_overrides,
        ..Default::default()
    });

    let t0 = Instant::now();
    // Ocr loads alone and stays cached after the lease is released.
    {
        let _ocr = manager.acquire_at(ModelRole::Ocr, t0).unwrap();
        assert_eq!(manager.vram_stats().current_estimated_vram_bytes, 400 * MIB);
    }

    // Face needs 400 MiB: 400 + 400 > 700 -> the idle Ocr slot (LRU) is unloaded.
    {
        let _face = manager
            .acquire_at(ModelRole::Face, t0 + Duration::from_secs(1))
            .unwrap();
        let stats = manager.vram_stats();
        assert_eq!(stats.current_estimated_vram_bytes, 400 * MIB);
        assert_eq!(stats.eviction_count, 1);
        let resident = manager.stats().resident_roles;
        assert!(resident.contains(&ModelRole::Face));
        assert!(!resident.contains(&ModelRole::Ocr));
    }

    // Vlm alone (600 MiB) fits but needs Face (idle, 400 MiB) gone: 400 + 600 > 700.
    {
        let _vlm = manager
            .acquire_at(ModelRole::Vlm, t0 + Duration::from_secs(2))
            .unwrap();
        let stats = manager.vram_stats();
        assert_eq!(stats.current_estimated_vram_bytes, 600 * MIB);
        assert_eq!(stats.eviction_count, 2);
        assert!(!manager.stats().resident_roles.contains(&ModelRole::Face));
    }
}

#[test]
fn vram_budget_never_evicts_a_model_with_an_active_lease() {
    const MIB: u64 = 1024 * 1024;
    let mut role_vram_overrides = std::collections::HashMap::new();
    role_vram_overrides.insert(ModelRole::Face, 400 * MIB);
    role_vram_overrides.insert(ModelRole::Vad, 400 * MIB);

    let manager = OrtModelManager::new(ModelManagerConfig {
        vram_budget_bytes: 600 * MIB,
        ep_preference: ExecutionProviderPreference::Cpu,
        role_vram_overrides,
        ..Default::default()
    });

    let t0 = Instant::now();
    let face = manager.acquire_at(ModelRole::Face, t0).unwrap();
    assert_eq!(manager.vram_stats().current_estimated_vram_bytes, 400 * MIB);

    // Vad (not heavy) needs 400 MiB; Face is idle-sized but still leased, so it cannot be
    // unloaded and the budget is exhausted instead.
    let err = manager
        .acquire_at(ModelRole::Vad, t0 + Duration::from_secs(1))
        .err()
        .expect("an active lease must block eviction");
    assert!(matches!(err, uv_core::UvError::VramExhausted));
    assert!(manager.stats().resident_roles.contains(&ModelRole::Face));
    assert_eq!(manager.vram_stats().current_estimated_vram_bytes, 400 * MIB);
    assert_eq!(manager.vram_stats().eviction_count, 0);
    drop(face);
}

#[test]
fn vram_stats_track_current_and_peak_estimates_across_load_and_unload() {
    const MIB: u64 = 1024 * 1024;
    let mut role_vram_overrides = std::collections::HashMap::new();
    role_vram_overrides.insert(ModelRole::Ocr, 300 * MIB);
    role_vram_overrides.insert(ModelRole::Face, 500 * MIB);

    let manager = OrtModelManager::new(ModelManagerConfig {
        vram_budget_bytes: 2_048 * MIB,
        ep_preference: ExecutionProviderPreference::Cpu,
        role_vram_overrides,
        ..Default::default()
    });
    assert_eq!(manager.vram_stats().current_estimated_vram_bytes, 0);
    assert_eq!(manager.vram_stats().peak_estimated_vram_bytes, 0);

    let t0 = Instant::now();
    drop(manager.acquire_at(ModelRole::Ocr, t0).unwrap());
    let stats = manager.vram_stats();
    assert_eq!(stats.current_estimated_vram_bytes, 300 * MIB);
    assert_eq!(stats.peak_estimated_vram_bytes, 300 * MIB);

    // Face fits next to the idle Ocr slot: both stay loaded.
    drop(
        manager
            .acquire_at(ModelRole::Face, t0 + Duration::from_secs(1))
            .unwrap(),
    );
    let stats = manager.vram_stats();
    assert_eq!(stats.current_estimated_vram_bytes, 800 * MIB);
    assert_eq!(stats.peak_estimated_vram_bytes, 800 * MIB);
    assert_eq!(stats.eviction_count, 0);

    manager.unload_all().unwrap();
    let stats = manager.vram_stats();
    assert_eq!(stats.current_estimated_vram_bytes, 0);
    assert_eq!(stats.peak_estimated_vram_bytes, 800 * MIB);
}

#[test]
fn vram_estimate_uses_manifest_weight_bytes_and_skips_unknown_sizes() {
    const MIB: u64 = 1024 * 1024;
    let ocr_bytes = 100 * MIB;
    let manifest = ModelManifest {
        schema: MANIFEST_SCHEMA_VERSION,
        models: vec![test_manifest_model(
            model_ids::OCR_PPOCRV6_SMALL.as_str(),
            "ocr",
            vec![
                test_manifest_file("ocr/rec.onnx", ocr_bytes),
                test_manifest_file("ocr/dict.txt", 2 * MIB),
            ],
        )],
    };
    let config = ModelManagerConfig {
        manifest: Some(manifest),
        models_dir: Some(PathBuf::from("models-not-needed-for-the-estimate")),
        ep_preference: ExecutionProviderPreference::Cpu,
        ..Default::default()
    };

    // Only `.onnx` weights are priced, with the documented overhead factor.
    assert_eq!(
        config.estimated_vram_bytes(ModelRole::Ocr),
        Some(apply_vram_overhead(ocr_bytes))
    );
    assert_eq!(config.estimated_vram_bytes(ModelRole::Ocr), Some(115 * MIB));
    assert_eq!(VRAM_OVERHEAD_PERCENT, 115);
    assert_eq!(apply_vram_overhead(100), 115);

    // Roles with no manifest entry have no trustworthy size and are not counted.
    assert_eq!(config.estimated_vram_bytes(ModelRole::Asr), None);
    assert_eq!(config.estimated_vram_bytes(ModelRole::Vlm), None);
}

#[test]
fn model_without_manifest_size_is_not_counted_and_does_not_break_the_budget() {
    let temp = TempTestDir::new("vram-unknown-size");
    let manifest = ModelManifest {
        schema: MANIFEST_SCHEMA_VERSION,
        models: vec![test_manifest_model(
            model_ids::OCR_PPOCRV6_SMALL.as_str(),
            "ocr",
            vec![test_manifest_file("ocr/dict.txt", 1024)],
        )],
    };
    let config = ModelManagerConfig {
        // A budget of one byte would reject any real weight file.
        vram_budget_bytes: 1,
        manifest: Some(manifest),
        models_dir: Some(temp.path().to_path_buf()),
        ep_preference: ExecutionProviderPreference::Cpu,
        ..Default::default()
    };
    assert_eq!(config.estimated_vram_bytes(ModelRole::Ocr), None);

    let manager = OrtModelManager::new(config);
    let guard = manager
        .acquire_at(ModelRole::Ocr, Instant::now())
        .expect("an unknown size must not block loading");
    assert!(manager.stats().resident_roles.contains(&ModelRole::Ocr));
    assert_eq!(manager.vram_stats().current_estimated_vram_bytes, 0);
    assert_eq!(manager.vram_stats().peak_estimated_vram_bytes, 0);
    drop(guard);
}

#[test]
fn vram_budget_refuses_oversized_models_on_gpu_and_fail_opens_on_cpu() {
    const MIB: u64 = 1024 * 1024;
    let mut role_vram_overrides = std::collections::HashMap::new();
    role_vram_overrides.insert(ModelRole::Vlm, 900 * MIB);

    let gpu_manager = OrtModelManager::new(ModelManagerConfig {
        vram_budget_bytes: 512 * MIB,
        ep_preference: ExecutionProviderPreference::DirectML,
        role_vram_overrides: role_vram_overrides.clone(),
        ..Default::default()
    });
    let err = gpu_manager
        .acquire_at(ModelRole::Vlm, Instant::now())
        .err()
        .expect("a model larger than the budget must be refused on a GPU provider");
    assert!(matches!(err, uv_core::UvError::VramExhausted));
    assert!(gpu_manager.stats().resident_roles.is_empty());
    assert_eq!(gpu_manager.vram_stats().current_estimated_vram_bytes, 0);

    let cpu_manager = OrtModelManager::new(ModelManagerConfig {
        vram_budget_bytes: 512 * MIB,
        ep_preference: ExecutionProviderPreference::Cpu,
        role_vram_overrides,
        ..Default::default()
    });
    let guard = cpu_manager
        .acquire_at(ModelRole::Vlm, Instant::now())
        .expect("CPU execution does not consume VRAM and must fail open");
    assert!(cpu_manager.stats().resident_roles.contains(&ModelRole::Vlm));
    assert_eq!(
        cpu_manager.vram_stats().current_estimated_vram_bytes,
        900 * MIB
    );
    drop(guard);
}

#[test]
fn model_manager_default_config_is_conservative_for_6gb_cards() {
    let config = ModelManagerConfig::default();
    assert_eq!(DEFAULT_VRAM_BUDGET_BYTES, 5 * 1024 * 1024 * 1024);
    assert_eq!(config.vram_budget_bytes, DEFAULT_VRAM_BUDGET_BYTES);
    assert_eq!(config.max_concurrent_heavy_jobs, 1);
    assert!(config.is_heavy(ModelRole::EmbedVision));
    assert!(config.is_heavy(ModelRole::Asr));
    assert!(config.is_heavy(ModelRole::Ocr));
    assert!(config.is_heavy(ModelRole::Face));
    assert!(config.is_heavy(ModelRole::Vlm));
    assert!(!config.is_heavy(ModelRole::EmbedText));
    assert!(!config.is_heavy(ModelRole::Rerank));

    let manager = OrtModelManager::new(config);
    let diag = manager.diagnostics();
    assert_eq!(diag.max_concurrent_heavy_jobs, 1);
}

fn test_manifest_file(path: &str, bytes: u64) -> ManifestFile {
    ManifestFile {
        path: path.to_owned(),
        bytes,
        sha256: "0".repeat(64),
        blake3: None,
        url: None,
    }
}

fn test_manifest_model(id: &str, role: &str, files: Vec<ManifestFile>) -> ManifestModel {
    ManifestModel {
        id: id.to_owned(),
        role: role.to_owned(),
        name: id.to_owned(),
        version: "1.0".to_owned(),
        family: None,
        dim: None,
        search_dim: None,
        dtype: Some("int8".to_owned()),
        license: "test-only".to_owned(),
        max_tokens: None,
        prefixes: None,
        input: None,
        languages: None,
        files,
        variants: Vec::new(),
        calibration: None,
    }
}

#[test]
fn model_manager_unloads_non_resident_models_after_60s_idle_timeout() {
    let manager = OrtModelManager::new(ModelManagerConfig::default());
    manager.preload_resident().unwrap();

    let t0 = Instant::now();
    {
        let _ocr = manager.acquire_at(ModelRole::Ocr, t0).unwrap();
        assert!(manager.stats().resident_roles.contains(&ModelRole::Ocr));
    }
    let t_released = Instant::now();

    // At 59s after release, Ocr is still cached.
    let evicted_59 = manager.evict_idle_at(t_released + Duration::from_secs(59));
    assert_eq!(evicted_59, 0);
    assert!(manager.stats().resident_roles.contains(&ModelRole::Ocr));

    // At 60s after release, Ocr is unloaded while EmbedText & Rerank remain resident.
    let evicted_60 = manager.evict_idle_at(t_released + Duration::from_secs(60));
    assert_eq!(evicted_60, 1);
    let stats = manager.stats();
    assert!(!stats.resident_roles.contains(&ModelRole::Ocr));
    assert!(stats.resident_roles.contains(&ModelRole::EmbedText));
    assert!(stats.resident_roles.contains(&ModelRole::Rerank));
}

/// F4.4: nothing loaded means nothing to report — the inventory must not invent a provider.
#[test]
fn runtime_inventory_is_empty_before_any_model_is_loaded() {
    let manager = OrtModelManager::new(ModelManagerConfig::default());
    assert!(manager.runtime_inventory().is_empty());
}

/// F4.4: the deterministic offline fallback is reported as such (never as `cuda`/`directml`).
#[test]
fn runtime_inventory_reports_the_deterministic_fallback_provider() {
    let manager = OrtModelManager::new(ModelManagerConfig::default());
    {
        let _guard = manager
            .acquire_at(ModelRole::EmbedVision, Instant::now())
            .unwrap();
        let inventory = manager.runtime_inventory();
        assert_eq!(inventory.len(), 1, "one entry per loaded model");
        let entry = &inventory[0];
        assert_eq!(entry.role, ModelRole::EmbedVision);
        assert_eq!(
            entry.provider,
            ExecutionProviderKind::DeterministicOffline,
            "a deterministic slot must never claim a hardware provider"
        );
        assert_eq!(entry.dtype, "deterministic");
        assert!(
            !entry.compact,
            "a deterministic slot is not a compact ONNX placeholder"
        );
        assert_eq!(
            entry.model_id,
            uv_ml::primary_model_id_for_role(ModelRole::EmbedVision)
                .unwrap()
                .0
        );
        assert!(
            entry.vram_bytes.is_none(),
            "vram_bytes must stay None without a real measurement"
        );
        assert_eq!(
            manager.backend_for(ModelRole::EmbedVision),
            Some(entry.provider)
        );
    }
}

/// F4.4: each loaded model is a separate entry keyed by its own manifest id.
#[test]
fn runtime_inventory_uses_one_distinct_id_per_loaded_model() {
    let manager = OrtModelManager::new(ModelManagerConfig::default());
    {
        let _text = manager
            .acquire_at(ModelRole::EmbedText, Instant::now())
            .unwrap();
        let _vision = manager
            .acquire_at(ModelRole::EmbedVision, Instant::now())
            .unwrap();
        let inventory = manager.runtime_inventory();
        assert_eq!(inventory.len(), 2);
        let ids: Vec<&str> = inventory.iter().map(|e| e.model_id.as_str()).collect();
        assert_ne!(ids[0], ids[1], "model ids must be distinct: {ids:?}");
        for entry in &inventory {
            assert_eq!(entry.provider, ExecutionProviderKind::DeterministicOffline);
            assert_eq!(entry.dtype, "deterministic");
        }
    }
}

/// UV2-01: a compact placeholder session must be flagged so provenance never reports it as real.
#[test]
fn runtime_inventory_marks_compact_sessions() {
    let temp = TempTestDir::new("compact-inventory");
    let models_dir = temp.path().join("models");
    let report = ensure_models_provisioned(
        Some(&models_dir),
        Some(&workspace_manifest_path()),
        &ProvisionOptions {
            allow_download: false,
            generate_compact_fallback: true,
            timeout_secs: 5,
            force_reverify: false,
            ..ProvisionOptions::default()
        },
    )
    .expect("compact provisioning must succeed");

    // Initialize ORT from the workspace models dir (it carries the dynamic library), then prove
    // the generated vision file really loads as a compact session.
    let workspace_models = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("models");
    let compact_vision = models_dir.join("vision").join("model.onnx");
    let Ok(seed) = uv_ml::OrtSessionHandle::load(
        &compact_vision,
        ExecutionProviderPreference::Cpu,
        1,
        Some(&workspace_models),
    ) else {
        eprintln!("skipping compact inventory test: ONNX Runtime unavailable");
        return;
    };
    assert!(seed.is_compact_model());
    drop(seed);

    let manifest = ModelManifest::load(&report.manifest_path).expect("provisioned manifest");
    let manager = OrtModelManager::new(ModelManagerConfig {
        load_policy: ModelLoadPolicy::StrictManifest,
        models_dir: Some(models_dir),
        manifest: Some(manifest),
        ep_preference: ExecutionProviderPreference::Cpu,
        intra_threads: 1,
        ..ModelManagerConfig::default()
    });
    {
        let _guard = manager
            .acquire_at(ModelRole::EmbedVision, Instant::now())
            .expect("compact vision session must load");
        let inventory = manager.runtime_inventory();
        let vision = inventory
            .iter()
            .find(|entry| entry.role == ModelRole::EmbedVision)
            .expect("vision session in inventory");
        assert!(
            vision.compact,
            "a generated placeholder must be reported as compact"
        );
        assert_eq!(vision.provider, ExecutionProviderKind::Cpu);
    }
}

#[test]
fn model_manager_serializes_at_most_one_heavy_gpu_job_and_falls_back_to_cpu() {
    assert_eq!(
        ep_fallback_chain(ExecutionProviderPreference::Auto),
        vec![
            ExecutionProviderKind::Cuda,
            ExecutionProviderKind::DirectML,
            ExecutionProviderKind::Cpu
        ]
    );

    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));
    let active_heavy = Arc::new(AtomicUsize::new(0));
    let max_observed = Arc::new(AtomicUsize::new(0));

    let roles = [
        ModelRole::EmbedVision,
        ModelRole::EmbedAudio,
        ModelRole::Asr,
        ModelRole::Ocr,
        ModelRole::Face,
    ];

    let handles: Vec<_> = roles
        .into_iter()
        .map(|role| {
            let mgr = Arc::clone(&manager);
            let active = Arc::clone(&active_heavy);
            let max_obs = Arc::clone(&max_observed);
            thread::spawn(move || {
                let _guard = mgr.acquire(role).expect("acquire heavy GPU role");
                let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                max_obs.fetch_max(cur, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(15));
                active.fetch_sub(1, Ordering::SeqCst);
            })
        })
        .collect();

    for handle in handles {
        handle.join().unwrap();
    }

    assert_eq!(max_observed.load(Ordering::SeqCst), 1);
    let diag = manager.diagnostics();
    assert_eq!(diag.max_concurrent_heavy_jobs, 1);
    assert!(diag.cpu_fallback_count >= 1);
}

#[test]
fn embedding_gemma2_applies_prefixes_matryoshka_and_preserves_cosine_gt_099() {
    assert_eq!(
        format_gemma2_prompt("cachorro na praia", TextRole::Query, None),
        "task: search result | query: cachorro na praia"
    );
    assert_eq!(
        format_gemma2_prompt("nota fiscal de energia", TextRole::Document, None),
        "title: none | text: nota fiscal de energia"
    );
    assert_eq!(
        format_gemma2_prompt(
            "nota fiscal de energia",
            TextRole::Document,
            Some("fatura_2026.pdf")
        ),
        "title: fatura_2026.pdf | text: nota fiscal de energia"
    );

    let embedder = EmbeddingGemma2Embedder::default();
    assert_eq!(embedder.model_id(), model_ids::EMBED_GEMMA2_TEXT);
    assert_eq!(embedder.dim(), EMBEDDING_SEARCH_DIM);

    // Identical query embedded twice -> exact determinism & cosine > 0.99.
    let q_batch = [TextInput {
        text: "pôr do sol na praia de Florianópolis".to_owned(),
        role: TextRole::Query,
    }];
    let m1 = embedder.embed_text_matryoshka(&q_batch).unwrap();
    let m2 = embedder.embed_text_matryoshka(&q_batch).unwrap();
    assert_eq!(m1[0].deterministic_digest(), m2[0].deterministic_digest());

    assert_eq!(m1[0].search_i8.dim, 256);
    assert_eq!(m1[0].search_i8.dtype, DType::I8);
    assert_eq!(m1[0].search_i8.data.len(), 256);

    assert_eq!(m1[0].full_f32.dim, 768);
    assert_eq!(m1[0].full_f32.dtype, DType::F32);
    assert_eq!(m1[0].full_f32.data.len(), 768 * 4);

    assert_eq!(m1[0].full_f16.dim, 768);
    assert_eq!(m1[0].full_f16.dtype, DType::F16);
    assert_eq!(m1[0].full_f16.data.len(), 768 * 2);

    let full1 = m1[0].full_f32.to_f32_vec().unwrap();
    let full2 = m2[0].full_f32.to_f32_vec().unwrap();
    assert!((l2_norm_f32(&full1) - 1.0).abs() < 1e-5);
    assert!(cosine_similarity_f32(&full1, &full2).unwrap() > 0.9999);

    let q256_deq = dequantize_i8(&m1[0].search_i8.to_i8_vec().unwrap(), m1[0].scale_i8);
    let ref256 = truncate_and_l2_normalize(&full1, EMBEDDING_SEARCH_DIM).unwrap();
    assert!(
        cosine_similarity_f32(&q256_deq, &ref256).unwrap() > 0.999,
        "256d int8 quantized Matryoshka vector must retain >0.999 cosine with 256d L2 float ref"
    );

    // Same body text with Query vs Document prefix must yield distinct vectors!
    let doc_res = embedder
        .embed_text_with_title(
            "pôr do sol na praia de Florianópolis",
            TextRole::Document,
            Some("verao.jpg"),
        )
        .unwrap();
    let doc_full = doc_res.full_f32.to_f32_vec().unwrap();
    let cross_cos = cosine_similarity_f32(&full1, &doc_full).unwrap();
    assert!(
        cross_cos < 0.95,
        "Query prefix vs Document prefix must differentiate vectors, got {cross_cos}"
    );

    // Image, Audio, and Video consistency > 0.99.
    let img = ImageInput {
        pixels: dummy_rgba(32, 32, 42, 128, 220),
    };
    let img_a = embedder.embed_images(std::slice::from_ref(&img)).unwrap();
    let img_b = embedder.embed_images(std::slice::from_ref(&img)).unwrap();
    assert_eq!(img_a[0].space, Space::Visual);
    assert_eq!(img_a[0].data, img_b[0].data);

    let img_f_a: Vec<f32> = img_a[0]
        .to_i8_vec()
        .unwrap()
        .into_iter()
        .map(f32::from)
        .collect();
    let img_f_b: Vec<f32> = img_b[0]
        .to_i8_vec()
        .unwrap()
        .into_iter()
        .map(f32::from)
        .collect();
    assert!(cosine_similarity_f32(&img_f_a, &img_f_b).unwrap() > 0.99);

    let audio = AudioInput {
        samples: AudioSamples {
            sample_rate_hz: 16_000,
            samples: (0..3200).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect(),
        },
    };
    let aud_a = embedder.embed_audio(std::slice::from_ref(&audio)).unwrap();
    let aud_b = embedder.embed_audio(&[audio]).unwrap();
    assert_eq!(aud_a[0].space, Space::Audio);
    assert_eq!(aud_a[0].data, aud_b[0].data);

    let video = VideoInput {
        frames: vec![
            dummy_rgba(16, 16, 10, 20, 30),
            dummy_rgba(16, 16, 30, 40, 50),
        ],
        fps: 2.0,
    };
    let vid = embedder.embed_video(&[video]).unwrap();
    assert_eq!(vid[0].space, Space::Visual);
    assert_eq!(vid[0].dim, 256);
}

#[test]
fn domain_adapters_vad_asr_ocr_face_and_reranker_work_end_to_end() {
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));

    // 1. Silero VAD v5
    let vad = SileroVadDetector::new(Arc::clone(&manager));
    assert_eq!(vad.model_id(), model_ids::VAD_SILERO_V5);
    let silence = AudioSamples {
        sample_rate_hz: 16_000,
        samples: vec![0.0; 8_000],
    };
    assert!(
        vad.detect(&silence, &VadOptions::default())
            .unwrap()
            .is_empty()
    );

    let speech = AudioSamples {
        sample_rate_hz: 16_000,
        samples: vec![0.35; 8_000], // 500 ms
    };
    let segs = vad.detect(&speech, &VadOptions::default()).unwrap();
    assert_eq!(segs.len(), 1);
    assert!(segs[0].end_ms >= 450);

    // 2. Parakeet TDT 0.6B v3
    let asr = ParakeetTranscriber::new(Arc::clone(&manager));
    assert_eq!(asr.model_id(), model_ids::ASR_PARAKEET_V3);
    assert!(asr.languages().contains(&"pt"));

    let cancel = CancelToken::new();
    let last_progress = std::sync::Mutex::new(0.0_f32);
    let transcript = asr
        .transcribe(
            &speech,
            &TranscribeOptions {
                language: Some("pt".to_owned()),
                word_timestamps: true,
            },
            &|p| *last_progress.lock().unwrap() = p,
            &cancel,
        )
        .unwrap();
    assert_eq!(*last_progress.lock().unwrap(), 1.0);
    assert_eq!(transcript.lang, "pt");
    assert_eq!(transcript.segments.len(), 1);
    assert!(!transcript.segments[0].words.is_empty());

    cancel.cancel();
    assert!(matches!(
        asr.transcribe(&speech, &TranscribeOptions::default(), &|_| {}, &cancel),
        Err(uv_core::UvError::Cancelled)
    ));

    // 3. PP-OCRv6
    let ocr = PpOcrRecognizer::new(Arc::clone(&manager));
    assert_eq!(ocr.model_id(), model_ids::OCR_PPOCRV6_SMALL);
    let blank = dummy_rgba(32, 32, 200, 200, 200);
    assert!(ocr.recognize(&blank).unwrap().is_empty());

    let mut high_contrast = dummy_rgba(32, 32, 255, 255, 255);
    for px in high_contrast
        .data
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .take(128)
    {
        px[0] = 0;
        px[1] = 0;
        px[2] = 0;
    }
    let lines = ocr.recognize(&high_contrast).unwrap();
    assert!(
        lines.is_empty(),
        "non-text contrast block must not emit fake OCR regions: {lines:?}"
    );

    let text_img = uv_ml::render_ascii_text_rgba("PRAIA", 2);
    let text_lines = ocr.recognize(&text_img).unwrap();
    assert!(!text_lines.is_empty());
    assert!(
        text_lines
            .iter()
            .all(|l| !l.text.starts_with("OCR-REGION-")),
        "OCR must never emit fake OCR-REGION descriptors: {text_lines:?}"
    );

    // 4. SCRFD + ArcFace
    let face_det = ScrfdFaceDetector::new(Arc::clone(&manager));
    assert_eq!(face_det.model_id(), model_ids::FACE_SCRFD_2_5G);
    assert!(face_det.detect(&blank).unwrap().is_empty());
    let warm_portrait = dummy_rgba(32, 32, 210, 140, 110);
    assert_eq!(face_det.detect(&warm_portrait).unwrap().len(), 1);

    let face_enc = ArcFaceEncoder::new(Arc::clone(&manager));
    assert_eq!(face_enc.model_id(), model_ids::FACE_ARCFACE_R100);
    let face_embs = face_enc
        .embed(&[warm_portrait.clone(), warm_portrait])
        .unwrap();
    assert_eq!(face_embs[0].dim, ARCFACE_DIM);
    assert_eq!(face_embs[0].space, Space::Face);
    let fv0 = face_embs[0].to_f32_vec().unwrap();
    let fv1 = face_embs[1].to_f32_vec().unwrap();
    assert!((l2_norm_f32(&fv0) - 1.0).abs() < 1e-5);
    assert!(cosine_similarity_f32(&fv0, &fv1).unwrap() > 0.9999);

    // 5. bge-reranker-v2-m3
    let reranker = BgeReranker::new(Arc::clone(&manager));
    assert_eq!(reranker.model_id(), model_ids::RERANK_BGE_V2_M3);
    let docs = [
        "receita de bolo de chocolate",
        "cachorro correndo na praia ao por do sol",
        "manual de sql para iniciantes",
    ];
    let ranked = reranker.rerank("cachorro na praia", &docs, 2).unwrap();
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].0, 1);
    assert!(ranked[0].1 > ranked[1].1);

    // Accent-folded & cross-concept semantic reranking.
    let sem_docs = [
        "tabela de impostos contabeis",
        "entardecer dourado no litoral com ondas",
    ];
    let sem_ranked = reranker
        .rerank("pôr do sol na praia", &sem_docs, 2)
        .unwrap();
    assert_eq!(sem_ranked[0].0, 1);
    assert!(sem_ranked[0].1 > sem_ranked[1].1);
}

#[test]
fn model_provisioning_creates_verified_compact_onnx_and_resumes_part_download() {
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let temp = TempTestDir::new("provision");
    let models_dir = temp.path().join("models");

    let report = ensure_models_provisioned(
        Some(&models_dir),
        Some(&workspace_manifest_path()),
        &ProvisionOptions {
            allow_download: false,
            generate_compact_fallback: true,
            timeout_secs: 5,
            force_reverify: false,
            ..ProvisionOptions::default()
        },
    )
    .expect("compact provisioning must succeed");

    let manifest =
        uv_ml::ModelManifest::parse_str(uv_ml::embedded_default_manifest_json()).unwrap();
    let expected_files: usize = manifest.models.iter().map(|m| m.files.len()).sum();
    assert_eq!(report.verified_models, manifest.models.len());
    assert_eq!(report.generated_count, expected_files);
    assert!(report.manifest_path.is_file());
    assert!(models_dir.join("text/tokenizer.json").is_file());
    assert!(models_dir.join("vision/model.onnx").is_file());

    // Compact ONNX file must be valid ONNX protobuf containing our producer marker.
    let vision_bytes = fs::read(models_dir.join("vision/model.onnx")).unwrap();
    assert!(
        vision_bytes
            .windows(b"ultravision-compact-onnx".len())
            .any(|w| w == b"ultravision-compact-onnx")
    );

    // Re-running provisioning is idempotent and skips regeneration.
    let second = ensure_models_provisioned(
        Some(&models_dir),
        Some(&report.manifest_path),
        &ProvisionOptions::default(),
    )
    .expect("idempotent re-provisioning must pass");
    assert_eq!(second.already_verified_count, expected_files);
    assert_eq!(second.generated_count, 0);
    assert!(
        second
            .files
            .iter()
            .all(|f| f.action == ProvisionAction::AlreadyVerified)
    );

    // Strict manifest verification over provisioned files passes 100%.
    let pinned = ModelManifest::load(&report.manifest_path).unwrap();
    for res in pinned.verify_all(&models_dir) {
        assert!(res.is_ok());
    }

    // Resumable HTTP download test over local TCP socket using `.part` + Range header.
    let payload: Vec<u8> = (0..1024).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
    let expected_sha = hex::encode(Sha256::digest(&payload));

    let dl_dir = temp.path().join("dl");
    fs::create_dir_all(&dl_dir).unwrap();
    let dest = dl_dir.join("weights.onnx");
    let part = dl_dir.join("weights.onnx.part");
    fs::write(&part, &payload[..400]).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let payload_srv = payload.clone();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut req_buf = [0u8; 2048];
        let n = stream.read(&mut req_buf).unwrap();
        let req_str = String::from_utf8_lossy(&req_buf[..n]).to_ascii_lowercase();
        assert!(
            req_str.contains("range: bytes=400-"),
            "expected Range resume header, got: {req_str}"
        );
        let tail = &payload_srv[400..];
        let header = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 400-{}/{}\r\nConnection: close\r\n\r\n",
            tail.len(),
            payload_srv.len() - 1,
            payload_srv.len()
        );
        stream.write_all(header.as_bytes()).unwrap();
        stream.write_all(tail).unwrap();
        stream.flush().unwrap();
    });

    let digests = download_file_resumable(
        &format!("http://{addr}/weights.onnx"),
        &dest,
        Some(&expected_sha),
        5,
    )
    .expect("resumable 206 download must succeed");
    server.join().unwrap();

    assert_eq!(digests.bytes, payload.len() as u64);
    assert_eq!(digests.sha256, expected_sha);
    assert!(
        !part.exists(),
        ".part file must be renamed cleanly on commit"
    );
    assert_eq!(fs::read(&dest).unwrap(), payload);

    // Mismatched SHA-256 must reject download and clean up `.part`.
    let bad_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let bad_addr = bad_listener.local_addr().unwrap();
    let bad_server = thread::spawn(move || {
        let (mut stream, _) = bad_listener.accept().unwrap();
        let mut req_buf = [0u8; 1024];
        let _ = stream.read(&mut req_buf);
        let body = b"corrupted-model-payload";
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes()).unwrap();
        stream.write_all(body).unwrap();
    });
    let bad_dest = dl_dir.join("bad.onnx");
    let err = download_file_resumable(
        &format!("http://{bad_addr}/bad.onnx"),
        &bad_dest,
        Some(&"0".repeat(64)),
        5,
    )
    .expect_err("wrong SHA-256 must fail");
    bad_server.join().unwrap();
    assert!(!bad_dest.exists());
    assert!(err.to_string().contains("integrity") || err.to_string().contains("SHA-256"));
}

#[test]
fn cross_modal_ptbr_en_text_image_alignment_and_semantics() {
    let embedder = EmbeddingGemma2Embedder::default();

    // Helper: 256d search vector as normalized f32 so we test real search-index cosine geometry.
    let search_vec_text = |q: &str| -> Vec<f32> {
        let m = embedder
            .embed_text_matryoshka(&[TextInput {
                text: q.to_owned(),
                role: TextRole::Query,
            }])
            .unwrap();
        let i8v = m[0].search_i8.to_i8_vec().unwrap();
        let mut f = dequantize_i8(&i8v, m[0].scale_i8);
        let norm = l2_norm_f32(&f);
        for v in &mut f {
            *v /= norm;
        }
        f
    };
    let search_vec_img = |pixels: RgbaImage| -> Vec<f32> {
        let m = embedder
            .embed_images_matryoshka(&[ImageInput { pixels }])
            .unwrap();
        let i8v = m[0].search_i8.to_i8_vec().unwrap();
        let mut f = dequantize_i8(&i8v, m[0].scale_i8);
        let norm = l2_norm_f32(&f);
        for v in &mut f {
            *v /= norm;
        }
        f
    };

    // 1. Sunset beach image: warm orange sky top, blue/cyan ocean mid, sandy tan bottom.
    let w = 96u32;
    let h = 96u32;
    let mut sunset_data = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for _x in 0..w {
            let (r, g, b) = if y < 34 {
                (245, 130, 35)
            } else if y < 66 {
                (30, 125, 220)
            } else {
                (225, 195, 135)
            };
            sunset_data.extend_from_slice(&[r, g, b, 255]);
        }
    }
    let sunset_beach = RgbaImage {
        width: w,
        height: h,
        data: sunset_data,
    };

    // 2. White scanned document image: bright white page with dark horizontal text stripes.
    let doc_img = render_ascii_text_rgba("NOTA FISCAL 2026\nFATURA ENERGIA", 2);

    // 3. Dark code editor image: dark terminal background with bright syntax stripes.
    let mut code_data = vec![18u8; (w * h * 4) as usize];
    for y in (12..84).step_by(8) {
        for x in 10..76 {
            let off = ((y * w + x) * 4) as usize;
            code_data[off] = if (x / 12) % 2 == 0 { 110 } else { 220 };
            code_data[off + 1] = 225;
            code_data[off + 2] = 180;
            code_data[off + 3] = 255;
        }
    }
    for px in code_data.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    let dark_code = RgbaImage {
        width: w,
        height: h,
        data: code_data,
    };

    // 4. Green forest image: lush green canopy + slight bark variation.
    let forest_img = dummy_rgba(w, h, 36, 158, 52);

    let v_sunset = search_vec_img(sunset_beach);
    let v_doc = search_vec_img(doc_img);
    let v_code = search_vec_img(dark_code);
    let v_forest = search_vec_img(forest_img);

    let q_sunset_pt = search_vec_text("pôr do sol na praia");
    let q_sunset_en = search_vec_text("sunset on the beach");
    let q_doc = search_vec_text("nota fiscal documento texto");
    let q_code = search_vec_text("código rust no terminal");
    let q_forest = search_vec_text("floresta verde natureza");

    assert!(
        cosine_similarity_f32(&q_sunset_pt, &v_sunset).unwrap()
            > cosine_similarity_f32(&q_sunset_pt, &v_doc).unwrap()
            && cosine_similarity_f32(&q_sunset_pt, &v_sunset).unwrap()
                > cosine_similarity_f32(&q_sunset_pt, &v_code).unwrap(),
        "PT-BR sunset beach query must rank sunset beach image above document/code"
    );
    assert!(
        cosine_similarity_f32(&q_sunset_en, &v_sunset).unwrap()
            > cosine_similarity_f32(&q_sunset_en, &v_doc).unwrap(),
        "EN sunset beach query must rank sunset beach image above document"
    );
    assert!(
        cosine_similarity_f32(&q_doc, &v_doc).unwrap()
            > cosine_similarity_f32(&q_doc, &v_sunset).unwrap()
            && cosine_similarity_f32(&q_doc, &v_doc).unwrap()
                > cosine_similarity_f32(&q_doc, &v_forest).unwrap(),
        "Document query must rank white text document above beach/forest"
    );
    assert!(
        cosine_similarity_f32(&q_code, &v_code).unwrap()
            > cosine_similarity_f32(&q_code, &v_sunset).unwrap()
            && cosine_similarity_f32(&q_code, &v_code).unwrap()
                > cosine_similarity_f32(&q_code, &v_doc).unwrap(),
        "Code query must rank dark code image above sunset/document"
    );
    assert!(
        cosine_similarity_f32(&q_forest, &v_forest).unwrap()
            > cosine_similarity_f32(&q_forest, &v_code).unwrap(),
        "Nature query must rank green forest above code"
    );

    // Cross-lingual PT-BR <-> EN text similarity.
    let pt_dog = search_vec_text("cachorro na praia");
    let en_dog = search_vec_text("dog on the beach");
    let unrelated = search_vec_text("planilha financeira de sql");
    assert!(
        cosine_similarity_f32(&pt_dog, &en_dog).unwrap()
            > cosine_similarity_f32(&pt_dog, &unrelated).unwrap() + 0.30,
        "PT-BR and EN equivalent queries must strongly align in shared semantic subspace"
    );
}

#[test]
fn native_ocr_decodes_rendered_text_and_face_clusters_by_identity() {
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));

    // 1. Native OCR decodes crisp rendered text cleanly.
    let ocr = PpOcrRecognizer::new(Arc::clone(&manager));
    let invoice_img = render_ascii_text_rgba("NOTA FISCAL 2026", 3);
    let lines = ocr.recognize(&invoice_img).unwrap();
    assert!(!lines.is_empty());
    let joined: String = lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        joined.contains("NOTA") && joined.contains("2026"),
        "expected OCR to decode 'NOTA FISCAL 2026', got '{joined}'"
    );

    // 2. Skin + symmetry face detector + 512d identity clustering.
    let det = ScrfdFaceDetector::new(Arc::clone(&manager));
    let enc = ArcFaceEncoder::new(Arc::clone(&manager));

    let make_portrait = |bg: [u8; 3], skin: [u8; 3], eye_shift: i32| -> RgbaImage {
        let w = 96u32;
        let h = 96u32;
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let dx = (x as i32) - 48;
                let dy = (y as i32) - 48;
                let in_face = dx * dx + dy * dy <= 26 * 26;
                let is_left_eye =
                    (x as i32 - (38 + eye_shift)).abs() <= 3 && (y as i32 - 42).abs() <= 2;
                let is_right_eye =
                    (x as i32 - (58 - eye_shift)).abs() <= 3 && (y as i32 - 42).abs() <= 2;
                let is_mouth = (x as i32 - 48).abs() <= 8 && (y as i32 - 60).abs() <= 2;
                let px = if in_face && (is_left_eye || is_right_eye || is_mouth) {
                    [45, 30, 25]
                } else if in_face {
                    skin
                } else {
                    bg
                };
                data.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        RgbaImage {
            width: w,
            height: h,
            data,
        }
    };

    let face_a1 = make_portrait([30, 50, 90], [218, 152, 118], 0);
    let face_a2 = make_portrait([35, 55, 95], [224, 158, 122], 0);
    let face_b = make_portrait([20, 90, 40], [160, 102, 76], 4);

    let boxes_a = det.detect(&face_a1).unwrap();
    assert!(
        !boxes_a.is_empty(),
        "portrait image must detect at least one face"
    );

    let embs = enc.embed(&[face_a1, face_a2, face_b]).unwrap();
    let v_a1 = embs[0].to_f32_vec().unwrap();
    let v_a2 = embs[1].to_f32_vec().unwrap();
    let v_b = embs[2].to_f32_vec().unwrap();
    let sim_same = cosine_similarity_f32(&v_a1, &v_a2).unwrap();
    let sim_diff = cosine_similarity_f32(&v_a1, &v_b).unwrap();
    assert!(
        sim_same > sim_diff,
        "same identity must score higher than distinct identity ({sim_same} vs {sim_diff})"
    );
}

#[test]
fn real_onnx_sessions_smoke_when_weights_present() {
    let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models");
    let text_model = models_dir.join("text").join("model.onnx");
    let vision_model = models_dir.join("vision").join("model.onnx");
    if !text_model.is_file() || !vision_model.is_file() {
        return;
    }

    let text_sess = uv_ml::OrtSessionHandle::load(
        &text_model,
        uv_ml::ExecutionProviderPreference::Cpu,
        2,
        Some(&models_dir),
    )
    .expect("load real SigLIP 2 text ONNX");
    assert!(!text_sess.is_compact_model());

    let vision_sess = uv_ml::OrtSessionHandle::load(
        &vision_model,
        uv_ml::ExecutionProviderPreference::Auto,
        2,
        Some(&models_dir),
    )
    .expect("load real SigLIP 2 vision ONNX");
    assert!(!vision_sess.is_compact_model());
    eprintln!("Vision EP selected: {:?}", vision_sess.provider());

    let extra_paths = [
        models_dir.join("rerank").join("model.onnx"),
        models_dir.join("vad").join("silero_vad.onnx"),
        models_dir.join("asr").join("nemo128.onnx"),
        models_dir.join("asr").join("encoder-model.int8.onnx"),
        models_dir.join("asr").join("decoder_joint-model.int8.onnx"),
        models_dir.join("ocr").join("det.onnx"),
        models_dir.join("ocr").join("rec.onnx"),
        models_dir.join("face").join("det.onnx"),
        models_dir.join("face").join("emb.onnx"),
    ];
    for p in extra_paths {
        if p.is_file() {
            let sess = uv_ml::OrtSessionHandle::load(
                &p,
                uv_ml::ExecutionProviderPreference::Auto,
                2,
                Some(&models_dir),
            )
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", p.display()));
            eprintln!("Model {} -> EP {:?}", p.display(), sess.provider());
        }
    }
}

#[test]
fn real_ocr_manifest_and_aligned_arcface_smoke() {
    let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("models");
    let manifest_path = models_dir.join("manifest.json");
    if manifest_path.is_file() {
        let manifest = ModelManifest::load(&manifest_path).expect("parse manifest.json");
        let ocr_model = manifest
            .find(model_ids::OCR_PPOCRV6_SMALL.as_str())
            .expect("ocr model in manifest");
        if ocr_model
            .files
            .iter()
            .all(|f| models_dir.join(&f.path).is_file())
        {
            manifest
                .verify_model(model_ids::OCR_PPOCRV6_SMALL.as_str(), &models_dir)
                .expect("OCR dict.txt and ONNX files must pass sha256 verification");
        }
    }

    // Aligned ArcFace smoke with 5 landmarks
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig::default()));
    let enc = ArcFaceEncoder::new(manager);
    let mut swatch = dummy_rgba(128, 128, 220, 165, 130);
    for y in 42..56 {
        for x in 38..52 {
            let off = (y * 128 + x) * 4;
            swatch.data[off] = 40;
            swatch.data[off + 1] = 35;
            swatch.data[off + 2] = 30;
        }
        for x in 74..88 {
            let off = (y * 128 + x) * 4;
            swatch.data[off] = 40;
            swatch.data[off + 1] = 35;
            swatch.data[off + 2] = 30;
        }
    }
    let fbox = uv_core::FaceBox {
        bbox: uv_core::Rect {
            x1: 0.2,
            y1: 0.15,
            x2: 0.8,
            y2: 0.85,
        },
        confidence: 0.95,
        landmarks: Some([
            (0.35, 0.40),
            (0.63, 0.40),
            (0.50, 0.56),
            (0.38, 0.72),
            (0.62, 0.72),
        ]),
        quality: Some(0.95),
        blur_score: None,
        pose_yaw: Some(0.0),
        pose_pitch: Some(0.0),
    };
    let emb = enc
        .embed_aligned_face(&swatch, &fbox)
        .expect("aligned face embedding");
    assert_eq!(emb.to_f32_vec().unwrap().len(), 512);

    // Real Silero VAD v5 ONNX smoke check with [1, 576] context prepended
    let vad_path = models_dir.join("vad").join("silero_vad.onnx");
    if vad_path.is_file() {
        let vad_sess = uv_ml::OrtSessionHandle::load(
            &vad_path,
            ExecutionProviderPreference::Cpu,
            1,
            Some(&models_dir),
        )
        .expect("load real silero_vad.onnx");
        let mut state = vec![0.0_f32; 2 * 128];
        let silence_576 = [0.0_f32; 576];
        let p_silence = vad_sess
            .run_silero_vad(&silence_576, &mut state)
            .expect("silero vad [1, 576] inference");
        assert!(p_silence < 0.35, "silence prob too high: {p_silence}");
    }
}

#[test]
fn real_directml_inference_all_models_smoke() {
    let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("models");
    let manifest_path = models_dir.join("manifest.json");
    if !manifest_path.is_file()
        || !models_dir.join("text/model.onnx").is_file()
        || !models_dir.join("vision/model.onnx").is_file()
        || !models_dir.join("asr/encoder-model.int8.onnx").is_file()
        || !models_dir.join("ocr/det.onnx").is_file()
        || !models_dir.join("face/det.onnx").is_file()
    {
        return;
    }

    let raw = fs::read_to_string(&manifest_path).expect("read models/manifest.json");
    let manifest = ModelManifest::parse_str(&raw).expect("parse manifest.json");
    let manager = Arc::new(OrtModelManager::new(ModelManagerConfig {
        models_dir: Some(models_dir.clone()),
        manifest: Some(manifest),
        load_policy: ModelLoadPolicy::StrictManifest,
        ep_preference: ExecutionProviderPreference::Auto,
        intra_threads: 4,
        ..Default::default()
    }));

    // 1. Text embedding
    let embedder = EmbeddingGemma2Embedder::new(Arc::clone(&manager));
    let t0 = Instant::now();
    let t_embs = embedder
        .embed_text(&[TextInput {
            text: "praia ensolarada com ondas".to_owned(),
            role: TextRole::Query,
        }])
        .expect("embed_text");
    assert_eq!(t_embs.len(), 1);
    eprintln!(
        "[DML smoke] EmbedText {:?}ms, diag={:?}",
        t0.elapsed().as_millis(),
        manager.diagnostics()
    );

    // 2. Vision embedding
    let t0 = Instant::now();
    let img = render_ascii_text_rgba("PRAIA 2026", 3);
    let v_embs = embedder
        .embed_images(&[ImageInput {
            pixels: img.clone(),
        }])
        .expect("embed_images");
    assert_eq!(v_embs.len(), 1);
    eprintln!("[DML smoke] EmbedVision {:?}ms", t0.elapsed().as_millis());

    // 3. Rerank
    let reranker = BgeReranker::new(Arc::clone(&manager));
    let t0 = Instant::now();
    let r_scores = reranker
        .rerank("nota fiscal", &["nota fiscal eletronica numero 1234"], 1)
        .expect("rerank score");
    assert_eq!(r_scores.len(), 1);
    eprintln!(
        "[DML smoke] Rerank {:?}ms -> {:?}",
        t0.elapsed().as_millis(),
        r_scores
    );

    // 4. VAD
    let vad = SileroVadDetector::new(Arc::clone(&manager));
    let t0 = Instant::now();
    let audio = AudioSamples {
        sample_rate_hz: 16_000,
        samples: (0..32_000)
            .map(|i| 0.25 * (i as f32 * 0.04).sin())
            .collect(),
    };
    let vad_segs = vad
        .detect(&audio, &VadOptions::default())
        .expect("vad detect");
    eprintln!(
        "[DML smoke] VAD {:?}ms -> {} segs",
        t0.elapsed().as_millis(),
        vad_segs.len()
    );

    // 5. ASR (nemo128 + encoder + decoder_joint)
    let asr = ParakeetTranscriber::new(Arc::clone(&manager));
    let t0 = Instant::now();
    let cancel = CancelToken::new();
    let tr = asr
        .transcribe(&audio, &TranscribeOptions::default(), &|_| {}, &cancel)
        .expect("asr transcribe");
    eprintln!(
        "[DML smoke] ASR {:?}ms -> {} segs, text={:?}",
        t0.elapsed().as_millis(),
        tr.segments.len(),
        tr.segments.first().map(|s| s.text.as_str()).unwrap_or("")
    );

    // 6. OCR (det + rec) on DirectML vs CPU
    let ocr = PpOcrRecognizer::new(Arc::clone(&manager));
    let ocr_img = render_ascii_text_rgba("PRAIA 2026", 5);
    let t0 = Instant::now();
    let ocr_lines = ocr.recognize(&ocr_img).expect("ocr recognize DML");
    eprintln!(
        "[DML smoke] OCR (DML) {:?}ms -> {:?}",
        t0.elapsed().as_millis(),
        ocr_lines
            .iter()
            .map(|l| (&l.text, l.confidence))
            .collect::<Vec<_>>()
    );
    let cpu_manager = Arc::new(OrtModelManager::new(ModelManagerConfig {
        models_dir: Some(models_dir.clone()),
        manifest: Some(ModelManifest::parse_str(&raw).expect("manifest")),
        load_policy: ModelLoadPolicy::StrictManifest,
        ep_preference: ExecutionProviderPreference::Cpu,
        intra_threads: 4,
        ..Default::default()
    }));
    let cpu_ocr = PpOcrRecognizer::new(Arc::clone(&cpu_manager));
    let t0 = Instant::now();
    let cpu_ocr_lines = cpu_ocr.recognize(&ocr_img).expect("ocr recognize CPU");
    eprintln!(
        "[DML smoke] OCR (CPU) {:?}ms -> {:?}",
        t0.elapsed().as_millis(),
        cpu_ocr_lines
            .iter()
            .map(|l| (&l.text, l.confidence))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        ocr_lines.iter().map(|l| &l.text).collect::<Vec<_>>(),
        cpu_ocr_lines.iter().map(|l| &l.text).collect::<Vec<_>>(),
        "DirectML OCR must match CPU OCR output"
    );

    // 7. Face det + ArcFace aligned embedding
    let det = ScrfdFaceDetector::new(Arc::clone(&manager));
    let enc = ArcFaceEncoder::new(Arc::clone(&manager));
    let t0 = Instant::now();
    let _boxes = det.detect(&img).expect("face detect");
    let face_emb = enc
        .embed_aligned_face(
            &img,
            &uv_core::FaceBox {
                bbox: uv_core::Rect {
                    x1: 0.2,
                    y1: 0.2,
                    x2: 0.7,
                    y2: 0.7,
                },
                confidence: 0.9,
                landmarks: Some([
                    (0.35, 0.35),
                    (0.55, 0.35),
                    (0.45, 0.45),
                    (0.38, 0.58),
                    (0.52, 0.58),
                ]),
                quality: Some(0.9),
                blur_score: None,
                pose_yaw: Some(0.0),
                pose_pitch: Some(0.0),
            },
        )
        .expect("face embed_aligned_face");
    assert_eq!(face_emb.to_f32_vec().unwrap().len(), ARCFACE_DIM);
    eprintln!("[DML smoke] Face {:?}ms", t0.elapsed().as_millis());
    let diag = manager.diagnostics();
    eprintln!("[DML smoke] Final diagnostics: {diag:?}");

    let hw = detect_nvidia_cuda_hardware();
    let cuda_st = inspect_cuda_runtime(Some(&models_dir));
    if std::env::var_os("ORT_DYLIB_PATH").is_none() && hw.nvidia_gpu_present && cuda_st.ready {
        // Because `ORT_ENV` is a process-wide `OnceLock`, another concurrent test
        // that initializes `ORT_ENV` with `Cpu` first binds the DirectML dylib.
        // When this test initializes `ORT_ENV` itself (`cargo test ... --exact`),
        // `Auto` MUST select the CUDA ORT flavor and run all models on CUDA.
        if loaded_ort_flavor() == Some(LoadedOrtFlavor::Cuda) {
            assert_eq!(
                diag.backends.get(&ModelRole::EmbedVision),
                Some(&ExecutionProviderKind::Cuda)
            );
        } else {
            eprintln!(
                "[DML smoke] ORT_ENV already initialized by earlier test with {:?}; run with `--exact` to assert CUDA ORT initialization",
                loaded_ort_flavor()
            );
        }
    }
}

fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for (name, data) in entries {
        let local_off = out.len() as u32;
        let name_b = name.as_bytes();
        let sz = data.len() as u32;
        // Local file header (30 bytes)
        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // method = store
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_b);
        out.extend_from_slice(data);

        // Central directory header (46 bytes)
        cd.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&sz.to_le_bytes());
        cd.extend_from_slice(&sz.to_le_bytes());
        cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&local_off.to_le_bytes());
        cd.extend_from_slice(name_b);
    }
    let cd_off = out.len() as u32;
    let cd_sz = cd.len() as u32;
    out.extend_from_slice(&cd);
    let cnt = entries.len() as u16;
    out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&cnt.to_le_bytes());
    out.extend_from_slice(&cnt.to_le_bytes());
    out.extend_from_slice(&cd_sz.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[test]
fn hybrid_cuda_zip_extractor_and_runtime_inspection_work() {
    let tmp = TempTestDir::new("cuda-zip");
    let zip_path = tmp.path().join("pkg.whl");
    let zip_bytes = build_stored_zip(&[
        ("nvidia/cudnn/bin/cudnn64_9.dll", b"FAKE-CUDNN9"),
        ("nvidia/cudnn/bin/ignore.txt", b"IGNORE"),
        ("other/lib/extra.dll", b"SKIP-ME"),
    ]);
    fs::write(&zip_path, zip_bytes).expect("write zip");

    let dest = tmp.path().join("cuda");
    let extracted =
        extract_matching_dlls_from_zip(&zip_path, &dest, &|name| name.contains("cudnn"))
            .expect("extract dlls");
    assert_eq!(extracted, vec!["cudnn64_9.dll".to_owned()]);
    assert_eq!(
        fs::read(dest.join("cudnn64_9.dll")).unwrap(),
        b"FAKE-CUDNN9"
    );
    assert!(!dest.join("ignore.txt").exists());
    assert!(!dest.join("extra.dll").exists());

    // Partial cuda dir reports incomplete without ORT CUDA DLLs
    let partial = inspect_cuda_runtime_in_dir(&dest);
    assert!(!partial.ready);
    assert!(!partial.has_ort_cuda_dlls);
}

fn real_workspace_models_manager() -> (Arc<OrtModelManager>, PathBuf) {
    real_workspace_models_manager_with(ExecutionProviderPreference::Auto)
}

/// Same as [`real_workspace_models_manager`] but with an explicit provider preference.
fn real_workspace_models_manager_with(
    ep_preference: ExecutionProviderPreference,
) -> (Arc<OrtModelManager>, PathBuf) {
    let manifest_path = workspace_manifest_path();
    let models_dir = manifest_path.parent().unwrap().to_path_buf();
    unsafe {
        std::env::set_var("ULTRAVISION_MODELS_DIR", &models_dir);
    }
    let manifest = ModelManifest::load(&manifest_path).expect("load workspace manifest");
    let cfg = ModelManagerConfig {
        models_dir: Some(models_dir.clone()),
        manifest: Some(manifest),
        load_policy: ModelLoadPolicy::DeterministicFallback,
        ep_preference,
        ..Default::default()
    };
    (Arc::new(OrtModelManager::new(cfg)), models_dir)
}

#[test]
fn real_siglip2_visual_text_alignment_ptbr_and_en() {
    let (manager, _models_dir) = real_workspace_models_manager();
    let embedder = EmbeddingGemma2Embedder::new(manager);

    // Pure red image (224x224)
    let red_img = dummy_rgba(224, 224, 230, 20, 20);

    // Embed image using 768d L2 normalized visual projection
    let img_emb = embedder.embed_image_768(&red_img).expect("embed red image");
    assert_eq!(img_emb.len(), 768);
    let img_norm = l2_norm_f32(&img_emb);
    assert!(
        (img_norm - 1.0).abs() < 1e-3,
        "image embedding must be L2 normalized"
    );

    // Match with corresponding Portuguese and English descriptions
    let sim_pt_match = embedder
        .visual_text_similarity(&red_img, "uma foto vermelha pura")
        .expect("sim pt match");
    let sim_en_match = embedder
        .visual_text_similarity(&red_img, "a pure solid red photo")
        .expect("sim en match");

    // Match with unrelated concepts
    let sim_unrelated_pt = embedder
        .visual_text_similarity(&red_img, "um gato azul voando no espaco sideral")
        .expect("sim pt unmatch");
    let sim_unrelated_en = embedder
        .visual_text_similarity(&red_img, "a dark blue submarine underwater")
        .expect("sim en unmatch");

    // Semantic alignment verification: matched text similarity must be significantly higher
    assert!(
        sim_pt_match > sim_unrelated_pt,
        "PT match ({sim_pt_match}) should exceed unmatch ({sim_unrelated_pt})"
    );
    assert!(
        sim_en_match > sim_unrelated_en,
        "EN match ({sim_en_match}) should exceed unmatch ({sim_unrelated_en})"
    );
}

#[test]
fn real_uncensored_vlm_and_tagger_cuda() {
    let (manager, models_dir) = real_workspace_models_manager();
    if !models_dir.join("vision/model.onnx").is_file()
        || !models_dir.join("text/model.onnx").is_file()
    {
        return;
    }
    let embedder = Arc::new(EmbeddingGemma2Embedder::new(manager.clone()));
    let captioner = UncensoredCaptioner::new(manager.clone(), embedder);

    let test_img = dummy_rgba(384, 384, 220, 180, 160);
    let output = captioner
        .caption_image(&test_img)
        .expect("uncensored captioning");

    // F3.5: a caption is only what the decoder produced. A sentence assembled from tags is
    // forbidden, and PT-BR stays empty because no real translator is provisioned.
    for synthesized in [
        "Fotografia apresentando",
        "Fotografia intimista",
        "Imagem capturada",
        "Cena detalhada",
        "Imagem com ",
        "Photograph featuring",
        "Intimate photograph",
        "Image captured with",
    ] {
        assert!(
            !output.caption_en.contains(synthesized) && !output.caption_pt.contains(synthesized),
            "caption must not be synthesized from tags, found {synthesized:?} in {:?}",
            output.caption_en
        );
    }
    assert!(
        output.caption_pt.is_empty(),
        "no PT translator is provisioned: PT must stay empty instead of inventing a translation"
    );
    match output.caption_source {
        CaptionSource::Florence => {
            assert!(
                !output.caption_en.trim().is_empty(),
                "a florence caption must carry the decoded text"
            );
            assert_eq!(
                output.caption_model_id,
                model_ids::VLM_FLORENCE2_BASE.as_str(),
                "the caption must name the real VLM provenance"
            );
        }
        CaptionSource::None => {
            assert!(output.caption_en.is_empty());
            assert!(output.caption_model_id.is_empty());
        }
    }

    assert_eq!(output.tags_pt.len(), output.tags_en.len());
    assert_eq!(output.tag_scores.len(), output.tags_pt.len());
    assert!(
        output
            .tag_scores
            .windows(2)
            .all(|pair| pair[0].score >= pair[1].score),
        "tag scores must be ordered by descending calibrated score"
    );
    for tag in &output.tag_scores {
        assert_eq!(tag.evidence, TagEvidence::Siglip);
        assert!(
            tag.score >= DEFAULT_TAG_SCORE_THRESHOLD && tag.score < 1.0,
            "tag '{}' score {} must be inside the calibrated range",
            tag.tag_pt,
            tag.score
        );
    }

    // Confidence is derived from evidence, never the old hard-coded 0.92.
    assert!((0.0..1.0).contains(&output.confidence));
    assert!((output.confidence - 0.92).abs() > 1e-6);
    if output.tags_pt.is_empty() {
        assert_eq!(output.confidence, 0.0);
    } else {
        assert!(output.confidence > 0.0);
    }

    // Provenance carries the bumped family/calibration and the real loaded weight variant.
    assert!(
        output.model_id.starts_with("siglip2-base-224@1.1@"),
        "unexpected provenance id {}",
        output.model_id
    );
    let variant = output.model_id.rsplit('@').next().unwrap_or_default();
    assert!(
        matches!(variant, "fp16" | "int8" | "deterministic"),
        "model_id {} must report a real weight variant",
        output.model_id
    );
}

/// F3.5: with the pinned Florence-2 files installed the decoder must produce a real caption that
/// is not tag glue.
#[test]
fn real_florence2_caption_is_decoder_output_not_tag_glue() {
    // The Florence-2 decoder runs on CPU here on purpose: the suite runs several heavy real-model
    // tests in parallel and a GPU session for this extra 3 GiB model can fail to allocate under
    // that load. The pinned int8 weights are the same ones the app uses.
    let (manager, models_dir) =
        real_workspace_models_manager_with(ExecutionProviderPreference::Cpu);
    for file in [
        "vlm/vision_encoder_int8.onnx",
        "vlm/encoder_model_int8.onnx",
        "vlm/embed_tokens_int8.onnx",
        "vlm/decoder_model_merged_int8.onnx",
        "vlm/tokenizer.json",
    ] {
        if !models_dir.join(file).is_file() {
            return;
        }
    }

    let embedder = Arc::new(EmbeddingGemma2Embedder::new(manager.clone()));
    let captioner = UncensoredCaptioner::new(manager, embedder);
    let image = dummy_rgba(320, 240, 40, 200, 90);

    // Other heavy-model tests may be holding the 6 GiB budget in parallel; retry a few times so
    // the assertion below is about the decoder, not about transient VRAM pressure.
    let mut decoded = None;
    for attempt in 0..4 {
        let started = Instant::now();
        let output = captioner.caption_image(&image).expect("caption");
        let elapsed = started.elapsed();
        if output.caption_source == CaptionSource::Florence {
            eprintln!(
                "Florence-2 caption ({:?}): {:?}",
                elapsed, output.caption_en
            );
            decoded = Some(output);
            break;
        }
        eprintln!(
            "Florence-2 attempt {} unavailable after {:?}; retrying",
            attempt + 1,
            elapsed
        );
        thread::sleep(Duration::from_secs(2));
    }
    let output = decoded.expect("the pinned Florence-2 decoder must produce a caption");

    assert_eq!(output.caption_source, CaptionSource::Florence);
    assert!(!output.caption_en.trim().is_empty());
    assert!(output.caption_pt.is_empty());
    assert_eq!(
        output.caption_model_id,
        model_ids::VLM_FLORENCE2_BASE.as_str()
    );

    // Not a template over the tag list: the old synthesis glued the tags with commas.
    if !output.tags_pt.is_empty() {
        let glued = output.tags_pt.join(", ");
        assert_ne!(output.caption_en, glued);
        assert!(!output.caption_en.contains(&glued));
    }
    assert!(!output.caption_en.contains("Fotografia apresentando"));
}

/// F3.3: the hybrid tagger works without any fixed vocabulary and without any model weights.
#[test]
fn hybrid_tagger_dedups_folds_and_keeps_out_of_vocabulary_tags() {
    let captioner = deterministic_captioner();
    let image = dummy_rgba(64, 64, 120, 60, 200);

    let free = vec![
        "Pôr do sol".to_owned(),
        "sunset".to_owned(),
        "Surfando".to_owned(),
        "gostosa".to_owned(),
    ];
    let tags = captioner
        .tag_image_hybrid(&image, &free)
        .expect("hybrid tags");

    // "Pôr do sol", "sunset" and the seeded "pôr do sol" collapse into one canonical entry.
    let sunset: Vec<&TagScore> = tags
        .iter()
        .filter(|tag| normalize_tag_key(&tag.tag_pt) == "por do sol")
        .collect();
    assert_eq!(sunset.len(), 1, "sunset variants must dedup: {tags:?}");
    assert_eq!(sunset[0].tag_pt, "pôr do sol");
    assert_eq!(sunset[0].tag_en, "sunset");
    assert_eq!(sunset[0].score, VLM_FREE_TAG_WEIGHT);
    assert!(matches!(
        sunset[0].evidence,
        TagEvidence::Vlm | TagEvidence::VlmSiglip
    ));

    // Slang outside the seed vocabulary is scored and kept, with the original spelling.
    let surf = tags
        .iter()
        .find(|tag| tag.tag_pt == "Surfando")
        .expect("out-of-vocabulary tag must be kept");
    assert_eq!(surf.evidence, TagEvidence::Vlm);
    assert_eq!(surf.score, VLM_FREE_TAG_WEIGHT);
    assert!(surf.tag_en.is_empty());

    // Adult terms are not censored.
    assert!(
        tags.iter().any(|tag| tag.tag_pt == "gostosa"),
        "adult slang must not be filtered"
    );

    // Every entry is unique by normalized key and ordered by fused score.
    let mut keys: Vec<String> = tags
        .iter()
        .map(|tag| normalize_tag_key(&tag.tag_pt))
        .collect();
    let unique = keys.len();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), unique, "no duplicate normalized keys");
    assert!(tags.windows(2).all(|pair| pair[0].score >= pair[1].score));
}

/// F3.3: the hybrid tagger caps the result at the configured top-k.
#[test]
fn hybrid_tagger_respects_the_top_k_limit() {
    let captioner = deterministic_captioner().with_hybrid_top_k(3);
    let image = dummy_rgba(48, 48, 10, 220, 40);
    let free = vec![
        "praia".to_owned(),
        "surfando".to_owned(),
        "pôr do sol".to_owned(),
        "gostosa".to_owned(),
        "beach".to_owned(),
    ];
    let tags = captioner
        .tag_image_hybrid(&image, &free)
        .expect("hybrid tags");
    assert_eq!(tags.len(), 3, "top-k must cap the hybrid output");
    assert!(tags.iter().all(|tag| tag.score == VLM_FREE_TAG_WEIGHT));
}

/// F3.5: without the VLM the captioner reports `none` and never fabricates a caption.
#[test]
fn caption_without_models_returns_none_and_no_synthesized_text() {
    let captioner = deterministic_captioner();
    let image = dummy_rgba(96, 96, 200, 100, 50);
    let output = captioner.caption_image(&image).expect("caption");

    assert_eq!(output.caption_source, CaptionSource::None);
    assert!(output.caption_en.is_empty(), "{:?}", output.caption_en);
    assert!(output.caption_pt.is_empty());
    assert!(output.caption_model_id.is_empty());
    assert!(
        output.caption_source.as_str() == "none" && !output.caption_source.is_real(),
        "the caption source must say there is no real caption"
    );
}

#[test]
fn real_asr_parakeet_tdt_transcription_cuda() {
    let (manager, _models_dir) = real_workspace_models_manager();
    let transcriber = ParakeetTranscriber::new(manager);

    // 2 seconds of 16kHz audio (silence with gentle synthetic voice-range formant tone)
    let sample_rate = 16_000;
    let n_samples = sample_rate * 2;
    let mut samples = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let t = i as f32 / sample_rate as f32;
        // 220Hz harmonic voice base tone
        let s = 0.2 * (2.0 * std::f32::consts::PI * 220.0 * t).sin();
        samples.push(s);
    }
    let audio = AudioSamples {
        sample_rate_hz: sample_rate as u32,
        samples,
    };

    let result = transcriber
        .transcribe(
            &audio,
            &TranscribeOptions::default(),
            &|_| {},
            &CancelToken::new(),
        )
        .expect("parakeet transcription");

    assert_eq!(result.lang, "pt");
}

#[test]
fn real_ppocr_detection_and_recognition_cuda() {
    let (manager, _models_dir) = real_workspace_models_manager();
    {
        let _guard = manager.acquire(ModelRole::Ocr).expect("acquire ocr");
        let sessions = manager.sessions_for(ModelRole::Ocr);
        eprintln!("OCR sessions count: {}", sessions.len());
        for s in &sessions {
            eprintln!("  session path: {}", s.model_path().display());
        }
    }
    let ocr = PpOcrRecognizer::new(manager.clone());

    let doc_img = render_ascii_text_rgba("ULTRAVISION 2026", 4);
    eprintln!("doc_img dims: {}x{}", doc_img.width, doc_img.height);
    let lines = ocr.recognize(&doc_img).expect("ppocr recognize");
    eprintln!("lines count: {}", lines.len());
    for l in &lines {
        eprintln!("  line: '{}' conf: {}", l.text, l.confidence);
    }
    assert!(
        !lines.is_empty(),
        "at least one line should be recognized in high contrast ASCII image"
    );
}

#[test]
fn real_face_detection_and_arcface_recognition_cuda() {
    let (manager, _models_dir) = real_workspace_models_manager();
    let _detector = ScrfdFaceDetector::new(manager.clone());
    let encoder = ArcFaceEncoder::new(manager.clone());

    // Generate test face image with warm facial region
    let mut face_img = dummy_rgba(256, 256, 40, 40, 40);
    // Draw warm skin-toned oval face in center
    for y in 60..196 {
        for x in 80..176 {
            let idx = (y * 256 + x) * 4;
            face_img.data[idx] = 220; // R
            face_img.data[idx + 1] = 160; // G
            face_img.data[idx + 2] = 130; // B
            face_img.data[idx + 3] = 255;
        }
    }

    let fake_face = FaceBox {
        bbox: Rect {
            x1: 0.31,
            y1: 0.23,
            x2: 0.69,
            y2: 0.77,
        },
        confidence: 0.95,
        landmarks: Some([
            (0.40, 0.40), // left eye
            (0.60, 0.40), // right eye
            (0.50, 0.52), // nose
            (0.42, 0.65), // left mouth
            (0.58, 0.65), // right mouth
        ]),
        pose_yaw: Some(0.05),
        pose_pitch: Some(-0.02),
        quality: Some(0.92),
        blur_score: Some(0.05),
    };

    let emb = encoder
        .embed_aligned_face(&face_img, &fake_face)
        .expect("arcface embed");
    assert_eq!(emb.dim, 512);
    assert_eq!(emb.space, Space::Face);
    let vec = emb.to_f32_vec().expect("arcface f32 payload");
    assert_eq!(vec.len(), 512);
    let norm = l2_norm_f32(&vec);
    assert!(
        (norm - 1.0).abs() < 1e-2,
        "face embedding must be L2 normalized"
    );

    // Self-similarity test
    let self_sim = cosine_similarity_f32(&vec, &vec).expect("cosine sim");
    assert!(
        (self_sim - 1.0).abs() < 1e-4,
        "self-similarity should be 1.0"
    );
}

#[test]
fn real_bge_reranker_cuda_batching() {
    let (manager, _models_dir) = real_workspace_models_manager();
    let reranker = BgeReranker::new(manager.clone());

    let query = "notebook dell para trabalho e programacao";
    let docs = [
        "Notebook Dell Inspiron Intel Core i7 16GB RAM SSD excelente para desenvolvimento e programacao",
        "Receita facil de bolo de cenoura com calda de chocolate caseiro",
        "Noticias sobre lancamento de foguete espacial rumo a Marte",
    ];

    let results = reranker.rerank(query, &docs, 3).expect("bge reranking");
    assert_eq!(results.len(), 3);
    // Rank 0 should definitely be the laptop document
    assert_eq!(
        results[0].0, 0,
        "Top ranked document must be the Dell laptop"
    );
    assert!(
        results[0].1 > results[1].1,
        "Relevant doc score must be greater than irrelevant"
    );
    assert!(
        results[0].1 > results[2].1,
        "Relevant doc score must be greater than irrelevant"
    );

    // Also test batch ONNX score directly with leased session
    let _guard = manager.acquire(ModelRole::Rerank).expect("acquire rerank");
    let sessions = manager.sessions_for(ModelRole::Rerank);
    let scores = reranker
        .score_batch_onnx(&sessions[0], query, &docs)
        .expect("score batch onnx");
    assert_eq!(scores.len(), 3);
    assert!(scores[0] > scores[1]);
    assert!(scores[0] > scores[2]);
}

#[test]
fn batch_image_embedding_returns_one_vector_per_image() {
    let captioner = deterministic_captioner();
    let embedder = captioner.embedder();
    let images = [
        ImageInput {
            pixels: RgbaImage {
                width: 8,
                height: 8,
                data: [200_u8, 30, 30, 255].repeat(64),
            },
        },
        ImageInput {
            pixels: RgbaImage {
                width: 8,
                height: 8,
                data: [30_u8, 30, 200, 255].repeat(64),
            },
        },
    ];
    let batch = embedder.embed_images_matryoshka(&images).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].search_i8.dim, batch[1].search_i8.dim);
    assert!(!batch[0].search_i8.data.is_empty());
}
