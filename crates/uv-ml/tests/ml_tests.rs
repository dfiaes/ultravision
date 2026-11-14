use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use uv_core::{
    AudioInput, AudioSamples, CancelToken, DType, EMBEDDING_FULL_DIM, EMBEDDING_SEARCH_DIM,
    Embedder, FaceDetector, FaceEncoder, ImageInput, ModelManager, ModelRole, Ocr, Reranker,
    RgbaImage, Space, TextInput, TextRole, TranscribeOptions, Transcriber, VadDetector, VadOptions,
    VideoInput, cosine_similarity_f32, dequantize_i8, l2_norm_f32, model_ids,
    truncate_and_l2_normalize,
};
use uv_ml::{
    ARCFACE_DIM, ArcFaceEncoder, BgeReranker, DEFAULT_IDLE_TIMEOUT, DEFAULT_VRAM_BUDGET_BYTES,
    EmbeddingGemma2Embedder, ExecutionProviderKind, ExecutionProviderPreference, LoadedOrtFlavor,
    ManifestError, ManifestFile, ManifestModel, ModelLoadPolicy, ModelManagerConfig, ModelManifest,
    OrtModelManager, ParakeetTranscriber, PpOcrRecognizer, ProvisionAction, ProvisionOptions,
    ScrfdFaceDetector, SileroVadDetector, compute_file_digests, detect_nvidia_cuda_hardware,
    download_file_resumable, ensure_models_provisioned, extract_matching_dlls_from_zip,
    format_gemma2_prompt, inspect_cuda_runtime, loaded_ort_flavor,
    ort_runtime::{ep_fallback_chain, inspect_cuda_runtime_in_dir},
    render_ascii_text_rgba,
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

#[test]
fn parses_workspace_manifest_and_validates_entries() {
    let manifest = ModelManifest::load(&workspace_manifest_path())
        .expect("workspace models/manifest.json should parse and validate");

    assert_eq!(manifest.schema, 1);
    assert!(manifest.models.len() >= 8);

    let text = manifest
        .find(model_ids::EMBED_GEMMA2_TEXT.as_str())
        .expect("EmbeddingGemma 2 text entry must exist");
    assert_eq!(text.dim, Some(EMBEDDING_FULL_DIM));
    assert_eq!(text.search_dim, Some(EMBEDDING_SEARCH_DIM));
    let prefixes = text.prefixes.as_ref().expect("prefixes required");
    assert_eq!(prefixes.query, "task: search result | query: ");
    assert_eq!(prefixes.document, "title: none | text: ");

    assert!(
        manifest
            .find(model_ids::EMBED_GEMMA2_VISION.as_str())
            .is_some()
    );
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

#[test]
fn model_manager_enforces_vram_budget_resident_roles_and_lru_eviction() {
    let mut role_vram_overrides = std::collections::HashMap::new();
    role_vram_overrides.insert(ModelRole::Vad, 900 * 1024 * 1024);
    let cfg = ModelManagerConfig {
        vram_budget_bytes: 2_200 * 1024 * 1024, // 2200 MiB (resident EmbedText+Rerank = 1200 MiB)
        idle_timeout: DEFAULT_IDLE_TIMEOUT,
        role_vram_overrides,
        ..Default::default()
    };
    assert_eq!(
        ModelManagerConfig::default().vram_budget_bytes,
        DEFAULT_VRAM_BUDGET_BYTES
    );
    assert_eq!(DEFAULT_VRAM_BUDGET_BYTES, 6 * 1024 * 1024 * 1024);

    let manager = OrtModelManager::new(cfg);
    manager.preload_resident().unwrap();

    let t0 = Instant::now();
    // 1200 + 900 (EmbedVision) = 2100 <= 2200 MiB -> fits!
    {
        let _vision = manager.acquire_at(ModelRole::EmbedVision, t0).unwrap();
        assert_eq!(manager.stats().resident_bytes, 2_100 * 1024 * 1024);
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
        assert_eq!(diag.stats.resident_bytes, 2_000 * 1024 * 1024);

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
    assert!(lines.is_empty(), "non-text contrast block must not emit fake OCR regions: {lines:?}");

    let text_img = uv_ml::render_ascii_text_rgba("PRAIA", 2);
    let text_lines = ocr.recognize(&text_img).unwrap();
    assert!(!text_lines.is_empty());
    assert!(
        text_lines.iter().all(|l| !l.text.starts_with("OCR-REGION-")),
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

    let expected_files: usize =
        uv_ml::ModelManifest::parse_str(uv_ml::embedded_default_manifest_json())
            .unwrap()
            .models
            .iter()
            .map(|m| m.files.len())
            .sum();
    assert_eq!(report.verified_models, 8);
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
        let mut state = vec![0.0_f32; 2 * 1 * 128];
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
    eprintln!("[DML smoke] EmbedText {:?}ms, diag={:?}", t0.elapsed().as_millis(), manager.diagnostics());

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
    eprintln!("[DML smoke] Rerank {:?}ms -> {:?}", t0.elapsed().as_millis(), r_scores);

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
    eprintln!("[DML smoke] VAD {:?}ms -> {} segs", t0.elapsed().as_millis(), vad_segs.len());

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
        ocr_lines.iter().map(|l| (&l.text, l.confidence)).collect::<Vec<_>>()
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
        cpu_ocr_lines.iter().map(|l| (&l.text, l.confidence)).collect::<Vec<_>>()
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
    let extracted = extract_matching_dlls_from_zip(&zip_path, &dest, &|name| {
        name.contains("cudnn")
    })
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
