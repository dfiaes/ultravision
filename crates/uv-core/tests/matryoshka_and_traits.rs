use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetId, AssetKind, AudioInput, AudioSamples, CancelToken,
    ChannelStats, DType, DateRange, EMBEDDING_FULL_DIM, EMBEDDING_SEARCH_DIM, Embedder, Embedding,
    Evidence, FaceBox, FaceDetector, FaceEncoder, FileWatcher, FrameRef, ImageInput, IndexStats,
    InstanceGuard, KnnQuery, LibraryCounts, LibraryId, MediaInfo, MediaProbe, ModelGuard, ModelId,
    ModelManager, ModelRelease, ModelRole, ModelState, ModelStats, Moment, Neighbor,
    NoopProgressSink, Ocr, OcrLine, PersonId, PixelFormat, PlannerContext, ProgressSink, QueryPlan,
    QueryPlanner, Rect, RefKind, Reranker, RgbaImage, SceneDetector, SceneId, SceneOptions,
    SceneSpan, SearchMode, SearchRequest, SearchToken, Segment, ShellIntegration, Space,
    SpeechSegment, TextInput, TextRole, ThumbRequest, ThumbResult, ThumbVariant, Thumbnailer,
    TranscribeOptions, Transcriber, Transcript, TrayState, TsMs, UvError, VadDetector, VadOptions,
    VectorIndex, VectorItem, VideoDecoder, VideoInput, VideoSession, VolumeInfo, VolumeKind,
    VolumeProvider, VolumeState, WatchEvent, WatchEventKind, WatchSession, Word,
    cosine_similarity_f32, dequantize_i8, l2_norm_f32, model_ids, truncate_and_l2_normalize,
    truncate_l2_normalize_and_quantize_i8, try_truncate_l2_normalize_and_quantize_i8,
};

fn make_non_unit_768_vector(seed: f32) -> Vec<f32> {
    // Construct a 768d unit vector whose first 256 elements deliberately do NOT have unit norm
    // (roughly half of the energy is in dimensions 256..768).
    let raw: Vec<f32> = (0..EMBEDDING_FULL_DIM)
        .map(|i| {
            let x = (i as f32 + 1.0) * 0.037 + seed;
            x.sin() + 0.25 * (x * 1.7).cos()
        })
        .collect();
    let norm = l2_norm_f32(&raw);
    raw.into_iter().map(|v| v / norm).collect()
}

#[test]
fn matryoshka_truncation_restores_unit_l2_norm_and_preserves_cosine() {
    let v768 = make_non_unit_768_vector(0.42);
    assert!((l2_norm_f32(&v768) - 1.0).abs() < 1e-5);

    // Raw 256d slice is NOT unit normalized before re-normalization.
    let raw_256_norm = l2_norm_f32(&v768[..EMBEDDING_SEARCH_DIM]);
    assert!(
        raw_256_norm < 0.85,
        "expected raw 256d slice norm < 0.85, got {raw_256_norm}"
    );

    let unit_256 = truncate_and_l2_normalize(&v768, EMBEDDING_SEARCH_DIM)
        .expect("truncation and L2 normalization should succeed");
    assert_eq!(unit_256.len(), EMBEDDING_SEARCH_DIM);
    let renorm = l2_norm_f32(&unit_256);
    assert!(
        (renorm - 1.0).abs() <= 1e-5,
        "expected L2 norm = 1.0 +/- 1e-5, got {renorm}"
    );

    let (quantized, scale) = truncate_l2_normalize_and_quantize_i8(&v768, EMBEDDING_SEARCH_DIM);
    assert_eq!(quantized.len(), EMBEDDING_SEARCH_DIM);
    assert!(scale > 0.0);

    let dequantized = dequantize_i8(&quantized, scale);
    let cos =
        cosine_similarity_f32(&unit_256, &dequantized).expect("cosine similarity should succeed");
    assert!(
        cos > 0.999,
        "expected quantized cosine similarity > 0.999 against float reference, got {cos}"
    );
}

#[test]
fn matryoshka_handles_invalid_and_degenerate_inputs_safely() {
    assert!(matches!(
        try_truncate_l2_normalize_and_quantize_i8(&[1.0; 128], 256),
        Err(UvError::InvalidInput(_))
    ));
    assert!(matches!(
        try_truncate_l2_normalize_and_quantize_i8(&[1.0; 256], 0),
        Err(UvError::InvalidInput(_))
    ));
    assert!(matches!(
        try_truncate_l2_normalize_and_quantize_i8(&[0.0; 768], 256),
        Err(UvError::InvalidInput(_))
    ));
    let mut with_nan = vec![1.0_f32; 768];
    with_nan[10] = f32::NAN;
    assert!(matches!(
        try_truncate_l2_normalize_and_quantize_i8(&with_nan, 256),
        Err(UvError::InvalidInput(_))
    ));

    // Infallible wrapper must never panic on degenerate inputs.
    let (zeros, scale) = truncate_l2_normalize_and_quantize_i8(&[0.0; 768], 256);
    assert_eq!(zeros.len(), 256);
    assert_eq!(scale, 0.0);
    assert!(zeros.iter().all(|&x| x == 0));

    let (short, short_scale) = truncate_l2_normalize_and_quantize_i8(&[1.0; 10], 256);
    assert!(short.is_empty());
    assert_eq!(short_scale, 0.0);
}

#[test]
fn embedding_payload_roundtrip_and_validation() {
    let v768 = make_non_unit_768_vector(1.23);
    let (q, _scale) = truncate_l2_normalize_and_quantize_i8(&v768, EMBEDDING_SEARCH_DIM);

    let emb_i8 = Embedding::from_i8(Space::Visual, model_ids::EMBED_GEMMA2_VISION, &q);
    assert!(emb_i8.has_valid_byte_len());
    assert_eq!(emb_i8.dtype, DType::I8);
    assert_eq!(emb_i8.to_i8_vec().unwrap(), q);
    assert!(matches!(emb_i8.to_f32_vec(), Err(UvError::InvalidInput(_))));

    let unit_256 = truncate_and_l2_normalize(&v768, EMBEDDING_SEARCH_DIM).unwrap();
    let emb_f32 = Embedding::from_f32(Space::Text, model_ids::EMBED_GEMMA2_TEXT, &unit_256);
    assert!(emb_f32.has_valid_byte_len());
    assert_eq!(emb_f32.to_f32_vec().unwrap(), unit_256);
    assert!(matches!(emb_f32.to_i8_vec(), Err(UvError::InvalidInput(_))));
}

#[test]
fn cancel_token_and_service_contracts_are_well_formed() {
    let token = CancelToken::new();
    let cloned = token.clone();
    assert!(!token.is_cancelled());
    assert!(token.check().is_ok());

    cloned.cancel();
    assert!(token.is_cancelled());
    assert!(matches!(token.check(), Err(UvError::Cancelled)));

    let sink = NoopProgressSink;
    sink.report(1, 10, Some("indexing"));

    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    assert_serde::<AppCommand>();
    assert_serde::<AppEvent>();
    assert_serde::<SearchRequest>();
    assert_serde::<AssetFilter>();
    assert_serde::<Moment>();
    assert_serde::<Evidence>();

    let lib = LibraryId::from("lib-001");
    assert_eq!(lib.to_string(), "lib-001");
    let st = SearchToken(42);
    assert_eq!(st.to_string(), "search:42");

    let req = SearchRequest {
        query: "cachorro na praia".to_owned(),
        mode: SearchMode::Fast,
        filters: AssetFilter {
            kinds: Some(vec![AssetKind::Photo, AssetKind::Video]),
            date: Some(DateRange {
                start_ms: Some(1_700_000_000_000),
                end_ms: None,
            }),
            people: vec![1 as PersonId],
            favorite_only: true,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(req.limit, 100);
    assert!(req.group_into_moments);

    let cmd = AppCommand::Search {
        request: req,
        token: st,
    };
    let evt = AppEvent::SearchFinished {
        token: st,
        items: vec![Moment {
            asset: 7 as AssetId,
            kind: AssetKind::Video,
            start_ms: Some(1200),
            end_ms: Some(4500),
            score: 0.91,
            evidence: vec![
                Evidence::Visual {
                    score: 0.89,
                    scene: Some(3 as SceneId),
                    ts_ms: Some(1500),
                },
                Evidence::Speech {
                    segment: 11,
                    text: "olha o cachorro".to_owned(),
                    start_ms: 1300,
                    end_ms: 2600,
                },
                Evidence::Ocr {
                    block: 4,
                    text: "PRAIA".to_owned(),
                    ts_ms: 1400,
                },
                Evidence::Person {
                    person: 1,
                    name: "Ana".to_owned(),
                    score: 0.95,
                },
                Evidence::Place {
                    name: "Florianópolis".to_owned(),
                    distance_m: Some(120),
                },
                Evidence::Meta {
                    label: "camera".to_owned(),
                    value: "Sony A7IV".to_owned(),
                },
            ],
            thumbnail: Some("aa/bb/thumb_256.webp".to_owned()),
        }],
        took_ms: 41,
        channels: ChannelStats {
            visual_hits: 25,
            fts_hits: 3,
            ..Default::default()
        },
    };
    assert!(matches!(cmd, AppCommand::Search { .. }));
    assert!(matches!(evt, AppEvent::SearchFinished { .. }));

    let _opened = AppEvent::LibraryOpened {
        library: lib,
        counts: LibraryCounts::default(),
    };
    let _model_evt = AppEvent::ModelStateChanged {
        model: model_ids::EMBED_GEMMA2_TEXT.to_string(),
        state: ModelState::Loaded,
    };
}

// ---------------------------------------------------------------------------
// Mock implementations covering ALL 17 domain traits in uv-core
// ---------------------------------------------------------------------------

struct MockEmbedder;

impl Embedder for MockEmbedder {
    fn model_id(&self) -> ModelId {
        model_ids::EMBED_GEMMA2_TEXT
    }

    fn dim(&self) -> usize {
        EMBEDDING_SEARCH_DIM
    }

    fn embed_text(&self, batch: &[TextInput]) -> Result<Vec<Embedding>, UvError> {
        Ok(batch
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let seed = (idx as f32)
                    + if item.role == TextRole::Query {
                        0.1
                    } else {
                        0.2
                    };
                let full = make_non_unit_768_vector(seed);
                let (q, _) = truncate_l2_normalize_and_quantize_i8(&full, self.dim());
                Embedding::from_i8(Space::Text, self.model_id(), &q)
            })
            .collect())
    }

    fn embed_images(&self, batch: &[ImageInput]) -> Result<Vec<Embedding>, UvError> {
        Ok(batch
            .iter()
            .enumerate()
            .map(|(idx, _)| {
                let full = make_non_unit_768_vector(10.0 + idx as f32);
                let (q, _) = truncate_l2_normalize_and_quantize_i8(&full, self.dim());
                Embedding::from_i8(Space::Visual, model_ids::EMBED_GEMMA2_VISION, &q)
            })
            .collect())
    }

    fn embed_audio(&self, batch: &[AudioInput]) -> Result<Vec<Embedding>, UvError> {
        Ok(batch
            .iter()
            .enumerate()
            .map(|(idx, _)| {
                let full = make_non_unit_768_vector(20.0 + idx as f32);
                let (q, _) = truncate_l2_normalize_and_quantize_i8(&full, self.dim());
                Embedding::from_i8(Space::Audio, model_ids::EMBED_GEMMA2_AUDIO, &q)
            })
            .collect())
    }

    fn embed_video(&self, batch: &[VideoInput]) -> Result<Vec<Embedding>, UvError> {
        Ok(batch
            .iter()
            .enumerate()
            .map(|(idx, _)| {
                let full = make_non_unit_768_vector(30.0 + idx as f32);
                let (q, _) = truncate_l2_normalize_and_quantize_i8(&full, self.dim());
                Embedding::from_i8(Space::Visual, model_ids::EMBED_GEMMA2_VISION, &q)
            })
            .collect())
    }
}

struct MockVad;

impl VadDetector for MockVad {
    fn model_id(&self) -> ModelId {
        model_ids::VAD_SILERO_V5
    }

    fn detect(
        &self,
        audio: &AudioSamples,
        opts: &VadOptions,
    ) -> Result<Vec<SpeechSegment>, UvError> {
        if audio.samples.iter().any(|&s| s.abs() >= opts.threshold) {
            Ok(vec![SpeechSegment {
                start_ms: 0,
                end_ms: ((audio.samples.len() as i64) * 1000)
                    / (audio.sample_rate_hz.max(1) as i64),
                confidence: 0.98,
            }])
        } else {
            Ok(Vec::new())
        }
    }
}

struct MockTranscriber;

impl Transcriber for MockTranscriber {
    fn model_id(&self) -> ModelId {
        model_ids::ASR_PARAKEET_V3
    }

    fn languages(&self) -> &'static [&'static str] {
        &["pt", "en"]
    }

    fn transcribe(
        &self,
        _audio: &AudioSamples,
        opts: &TranscribeOptions,
        progress: &dyn Fn(f32),
        cancel: &CancelToken,
    ) -> Result<Transcript, UvError> {
        cancel.check()?;
        progress(0.5);
        cancel.check()?;
        progress(1.0);
        Ok(Transcript {
            lang: opts.language.clone().unwrap_or_else(|| "pt".to_owned()),
            segments: vec![Segment {
                start_ms: 0,
                end_ms: 1500,
                text: "olá mundo".to_owned(),
                words: vec![Word {
                    start_ms: 0,
                    end_ms: 600,
                    text: "olá".to_owned(),
                    prob: 0.99,
                }],
            }],
        })
    }
}

struct MockOcr;

impl Ocr for MockOcr {
    fn model_id(&self) -> ModelId {
        model_ids::OCR_PPOCRV6_SMALL
    }

    fn recognize(&self, _image: &RgbaImage) -> Result<Vec<OcrLine>, UvError> {
        Ok(vec![OcrLine {
            bbox: Rect {
                x1: 0.1,
                y1: 0.1,
                x2: 0.5,
                y2: 0.2,
            },
            text: "Nota Fiscal".to_owned(),
            confidence: 0.97,
            lang: Some("pt".to_owned()),
        }])
    }
}

struct MockFaceDetector;

impl FaceDetector for MockFaceDetector {
    fn model_id(&self) -> ModelId {
        model_ids::FACE_SCRFD_2_5G
    }

    fn detect(&self, _image: &RgbaImage) -> Result<Vec<FaceBox>, UvError> {
        Ok(vec![FaceBox {
            bbox: Rect {
                x1: 0.2,
                y1: 0.2,
                x2: 0.4,
                y2: 0.4,
            },
            confidence: 0.99,
            landmarks: None,
            quality: Some(0.9),
            blur_score: Some(0.05),
            pose_yaw: Some(2.0),
            pose_pitch: Some(-1.0),
        }])
    }
}

struct MockFaceEncoder;

impl FaceEncoder for MockFaceEncoder {
    fn model_id(&self) -> ModelId {
        model_ids::FACE_ARCFACE_R100
    }

    fn embed(&self, crops: &[RgbaImage]) -> Result<Vec<Embedding>, UvError> {
        Ok(crops
            .iter()
            .map(|_| Embedding::from_f32(Space::Face, self.model_id(), &vec![0.1; 512]))
            .collect())
    }
}

struct MockReranker;

impl Reranker for MockReranker {
    fn model_id(&self) -> ModelId {
        model_ids::RERANK_BGE_V2_M3
    }

    fn rerank(
        &self,
        _query: &str,
        docs: &[&str],
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>, UvError> {
        Ok(docs
            .iter()
            .enumerate()
            .take(top_k)
            .map(|(i, _)| (i, 1.0 - (i as f32) * 0.1))
            .collect())
    }
}

struct MockQueryPlanner;

impl QueryPlanner for MockQueryPlanner {
    fn model_id(&self) -> ModelId {
        ModelId::new("planner.deterministic@1.0")
    }

    fn plan(&self, raw: &str, ctx: &PlannerContext) -> Result<QueryPlan, UvError> {
        let mut filters = AssetFilter::default();
        if ctx.known_people.iter().any(|p| raw.contains(p)) {
            filters.people.push(1);
        }
        Ok(QueryPlan {
            semantic_text: Some(raw.to_owned()),
            lexical_terms: raw.split_whitespace().map(str::to_owned).collect(),
            filters,
            mode: SearchMode::Fast,
        })
    }
}

#[derive(Default)]
struct MockVectorIndex {
    items: Mutex<Vec<(i64, VectorItem)>>,
}

impl VectorIndex for MockVectorIndex {
    fn upsert(&self, items: &[VectorItem]) -> Result<(), UvError> {
        let mut guard = self.items.lock().unwrap();
        let next_id = guard.len() as i64 + 1;
        for (offset, item) in items.iter().enumerate() {
            guard.push((next_id + offset as i64, item.clone()));
        }
        Ok(())
    }

    fn knn(&self, q: &KnnQuery<'_>) -> Result<Vec<Neighbor>, UvError> {
        let guard = self.items.lock().unwrap();
        Ok(guard
            .iter()
            .filter(|(_, item)| item.space == q.space && item.model == q.model && item.dim == q.dim)
            .take(q.k)
            .map(|(rowid, _)| Neighbor {
                vec_rowid: *rowid,
                distance: 0.05,
            })
            .collect())
    }

    fn delete_asset(&self, asset: AssetId) -> Result<(), UvError> {
        let mut guard = self.items.lock().unwrap();
        guard.retain(|(_, item)| item.asset != asset);
        Ok(())
    }

    fn delete_space(&self, space: Space, model: ModelId) -> Result<(), UvError> {
        let mut guard = self.items.lock().unwrap();
        guard.retain(|(_, item)| !(item.space == space && item.model == model));
        Ok(())
    }

    fn stats(&self) -> Result<IndexStats, UvError> {
        let guard = self.items.lock().unwrap();
        let mut stats = IndexStats::default();
        for (_, item) in guard.iter() {
            match item.space {
                Space::Visual => stats.visual_count += 1,
                Space::Audio => stats.audio_count += 1,
                Space::Text => stats.text_count += 1,
                Space::Face => stats.face_count += 1,
            }
            stats.total_bytes += item.data.len() as u64;
        }
        Ok(stats)
    }
}

struct MockModelManager {
    acquired: AtomicUsize,
}

impl ModelRelease for MockModelManager {
    fn release(&self, _role: ModelRole) {
        self.acquired.fetch_sub(1, Ordering::SeqCst);
    }
}

impl ModelManager for MockModelManager {
    fn acquire(&self, role: ModelRole) -> Result<ModelGuard<'_>, UvError> {
        self.acquired.fetch_add(1, Ordering::SeqCst);
        Ok(ModelGuard::new(role, self))
    }

    fn unload_all(&self) -> Result<(), UvError> {
        self.acquired.store(0, Ordering::SeqCst);
        Ok(())
    }

    fn stats(&self) -> ModelStats {
        ModelStats {
            resident_roles: vec![ModelRole::EmbedText, ModelRole::Rerank],
            resident_bytes: 1_200_000_000,
            vram_budget_bytes: 4_500_000_000,
            last_used_ms: Some(1_700_000_000_000),
        }
    }
}

struct MockMediaProbe;

impl MediaProbe for MockMediaProbe {
    fn probe(&self, _path: &Path) -> Result<MediaInfo, UvError> {
        Ok(MediaInfo {
            kind: Some(AssetKind::Photo),
            width: Some(4000),
            height: Some(3000),
            ..Default::default()
        })
    }
}

struct MockThumbnailer;

impl Thumbnailer for MockThumbnailer {
    fn thumbnail(&self, _path: &Path, req: ThumbRequest) -> Result<ThumbResult, UvError> {
        Ok(ThumbResult {
            path: req.out_path,
            width: req.max_edge_px,
            height: req.max_edge_px,
            bytes: 12_345,
            dominant_color: Some("#2A6F97".to_owned()),
        })
    }
}

struct MockSceneDetector;

impl SceneDetector for MockSceneDetector {
    fn detect(
        &self,
        _path: &Path,
        _opts: &SceneOptions,
        cancel: &CancelToken,
    ) -> Result<Vec<SceneSpan>, UvError> {
        cancel.check()?;
        Ok(vec![SceneSpan {
            seq: 0,
            start_ms: 0,
            end_ms: 5000,
            keyframe_ts_ms: 2500,
            avg_motion: Some(0.12),
            quality: Some(0.95),
        }])
    }
}

struct MockVideoSession {
    pos_ms: TsMs,
    frame_buf: Vec<u8>,
}

impl VideoSession for MockVideoSession {
    fn duration_ms(&self) -> TsMs {
        10_000
    }

    fn seek(&mut self, ts_ms: TsMs) -> Result<(), UvError> {
        self.pos_ms = ts_ms;
        Ok(())
    }

    fn next_frame(&mut self) -> Result<Option<FrameRef<'_>>, UvError> {
        if self.pos_ms >= 10_000 {
            return Ok(None);
        }
        let ts = self.pos_ms;
        self.pos_ms += 33;
        Ok(Some(FrameRef {
            ts_ms: ts,
            width: 4,
            height: 4,
            format: PixelFormat::Nv12,
            data: &self.frame_buf,
            stride: 4,
        }))
    }

    fn audio_samples(&mut self, _range: Range<TsMs>) -> Result<AudioSamples, UvError> {
        Ok(AudioSamples {
            sample_rate_hz: 16_000,
            samples: vec![0.0; 1600],
        })
    }
}

struct MockVideoDecoder;

impl VideoDecoder for MockVideoDecoder {
    fn open(&self, _path: &Path) -> Result<Box<dyn VideoSession>, UvError> {
        Ok(Box::new(MockVideoSession {
            pos_ms: 0,
            frame_buf: vec![0; 24],
        }))
    }
}

struct MockWatchSession {
    stopped: bool,
}

impl WatchSession for MockWatchSession {
    fn poll_events(&mut self) -> Result<Vec<WatchEvent>, UvError> {
        if self.stopped {
            return Ok(Vec::new());
        }
        Ok(vec![WatchEvent {
            kind: WatchEventKind::Created,
            path: PathBuf::from("photo.jpg"),
            old_path: None,
        }])
    }

    fn stop(&mut self) -> Result<(), UvError> {
        self.stopped = true;
        Ok(())
    }
}

struct MockFileWatcher;

impl FileWatcher for MockFileWatcher {
    fn watch(&self, _roots: &[PathBuf]) -> Result<Box<dyn WatchSession>, UvError> {
        Ok(Box::new(MockWatchSession { stopped: false }))
    }
}

struct MockVolumeProvider;

impl VolumeProvider for MockVolumeProvider {
    fn enumerate(&self) -> Result<Vec<VolumeInfo>, UvError> {
        Ok(vec![VolumeInfo {
            id: "vol-1".to_owned(),
            label: "Dados".to_owned(),
            kind: VolumeKind::Fixed,
            serial: Some("ABCD-1234".to_owned()),
            mount_path: Some(PathBuf::from("E:\\")),
            fs: Some("NTFS".to_owned()),
            total_bytes: Some(1_000_000),
            free_bytes: Some(500_000),
            state: VolumeState::Online,
        }])
    }

    fn identify(&self, _path: &Path) -> Result<VolumeInfo, UvError> {
        self.enumerate().map(|mut v| v.remove(0))
    }
}

struct MockShellIntegration {
    guard_released: Arc<AtomicBool>,
}

impl ShellIntegration for MockShellIntegration {
    fn show_in_explorer(&self, _path: &Path) -> Result<(), UvError> {
        Ok(())
    }

    fn open_with_default(&self, _path: &Path) -> Result<(), UvError> {
        Ok(())
    }

    fn set_tray(&self, _state: TrayState) -> Result<(), UvError> {
        Ok(())
    }

    fn single_instance(&self, _id: &str) -> Result<InstanceGuard, UvError> {
        let flag = Arc::clone(&self.guard_released);
        Ok(InstanceGuard::new(move || {
            flag.store(true, Ordering::SeqCst);
        }))
    }
}

#[test]
fn all_domain_traits_compile_and_work_through_mocks() {
    let dummy_img = RgbaImage {
        width: 2,
        height: 2,
        data: vec![255; 16],
    };
    let dummy_audio = AudioSamples {
        sample_rate_hz: 16_000,
        samples: vec![0.8; 1600],
    };

    // 1. Embedder
    let embedder = MockEmbedder;
    let text_embs = embedder
        .embed_text(&[TextInput {
            text: "praia".to_owned(),
            role: TextRole::Query,
        }])
        .unwrap();
    assert_eq!(text_embs[0].dim, EMBEDDING_SEARCH_DIM);
    assert_eq!(
        embedder
            .embed_images(&[ImageInput {
                pixels: dummy_img.clone()
            }])
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        embedder
            .embed_audio(&[AudioInput {
                samples: dummy_audio.clone()
            }])
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        embedder
            .embed_video(&[VideoInput {
                frames: vec![dummy_img.clone()],
                fps: 1.0
            }])
            .unwrap()
            .len(),
        1
    );

    // 2. VadDetector
    let vad = MockVad;
    let speech = vad.detect(&dummy_audio, &VadOptions::default()).unwrap();
    assert_eq!(speech.len(), 1);

    // 3. Transcriber
    let transcriber = MockTranscriber;
    let cancel = CancelToken::new();
    let transcript = transcriber
        .transcribe(
            &dummy_audio,
            &TranscribeOptions::default(),
            &|_| {},
            &cancel,
        )
        .unwrap();
    assert_eq!(transcript.lang, "pt");
    assert_eq!(transcriber.languages(), &["pt", "en"]);

    // 4. Ocr
    let ocr = MockOcr;
    assert_eq!(ocr.recognize(&dummy_img).unwrap()[0].text, "Nota Fiscal");

    // 5 & 6. FaceDetector + FaceEncoder
    let fdet = MockFaceDetector;
    let fenc = MockFaceEncoder;
    assert_eq!(fdet.detect(&dummy_img).unwrap().len(), 1);
    assert_eq!(
        fenc.embed(std::slice::from_ref(&dummy_img)).unwrap()[0].dim,
        512
    );

    // 7. Reranker
    let reranker = MockReranker;
    let ranked = reranker.rerank("praia", &["a", "b"], 1).unwrap();
    assert_eq!(ranked, vec![(0, 1.0)]);

    // 8. QueryPlanner
    let planner = MockQueryPlanner;
    let plan = planner
        .plan(
            "Ana na praia",
            &PlannerContext {
                known_people: vec!["Ana".to_owned()],
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(plan.filters.people, vec![1]);

    // 9. VectorIndex
    let index = MockVectorIndex::default();
    index
        .upsert(&[VectorItem {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            dim: EMBEDDING_SEARCH_DIM,
            data: vec![1; EMBEDDING_SEARCH_DIM],
            ref_kind: RefKind::Photo,
            ref_id: Some(1),
            asset: 10,
            scene: None,
            frame: None,
            ts_ms: None,
        }])
        .unwrap();
    let hits = index
        .knn(&KnnQuery {
            space: Space::Visual,
            model: model_ids::EMBED_GEMMA2_VISION,
            vector: &[1; EMBEDDING_SEARCH_DIM],
            dim: EMBEDDING_SEARCH_DIM,
            k: 5,
            filter: None,
        })
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(index.stats().unwrap().visual_count, 1);
    index.delete_asset(10).unwrap();
    assert_eq!(index.stats().unwrap().visual_count, 0);

    // 10. ModelManager
    let mm = MockModelManager {
        acquired: AtomicUsize::new(0),
    };
    {
        let guard = mm.acquire(ModelRole::EmbedVision).unwrap();
        assert_eq!(guard.role(), ModelRole::EmbedVision);
        assert_eq!(mm.acquired.load(Ordering::SeqCst), 1);
    }
    assert_eq!(mm.acquired.load(Ordering::SeqCst), 0);
    assert_eq!(mm.stats().resident_roles.len(), 2);
    mm.unload_all().unwrap();

    // 11-14. MediaProbe, Thumbnailer, SceneDetector, VideoDecoder
    let probe = MockMediaProbe;
    assert_eq!(probe.probe(Path::new("a.jpg")).unwrap().width, Some(4000));

    let thumb = MockThumbnailer;
    let tres = thumb
        .thumbnail(
            Path::new("a.jpg"),
            ThumbRequest {
                variant: ThumbVariant::Thumb256,
                max_edge_px: 256,
                ts_ms: None,
                out_path: PathBuf::from("thumb.webp"),
            },
        )
        .unwrap();
    assert_eq!(tres.dominant_color.as_deref(), Some("#2A6F97"));

    let sdet = MockSceneDetector;
    assert_eq!(
        sdet.detect(Path::new("v.mp4"), &SceneOptions::default(), &cancel)
            .unwrap()
            .len(),
        1
    );

    let vdec = MockVideoDecoder;
    let mut vsess = vdec.open(Path::new("v.mp4")).unwrap();
    assert_eq!(vsess.duration_ms(), 10_000);
    vsess.seek(500).unwrap();
    assert_eq!(vsess.next_frame().unwrap().unwrap().ts_ms, 500);
    assert_eq!(vsess.audio_samples(0..100).unwrap().sample_rate_hz, 16_000);

    // 15-17. FileWatcher, VolumeProvider, ShellIntegration
    let watcher = MockFileWatcher;
    let mut wsess = watcher.watch(&[PathBuf::from("E:\\Photos")]).unwrap();
    assert_eq!(wsess.poll_events().unwrap().len(), 1);
    wsess.stop().unwrap();
    assert!(wsess.poll_events().unwrap().is_empty());

    let vols = MockVolumeProvider;
    assert_eq!(vols.enumerate().unwrap()[0].kind, VolumeKind::Fixed);
    assert_eq!(vols.identify(Path::new("E:\\a.jpg")).unwrap().id, "vol-1");

    let released = Arc::new(AtomicBool::new(false));
    let shell = MockShellIntegration {
        guard_released: Arc::clone(&released),
    };
    shell.show_in_explorer(Path::new("E:\\a.jpg")).unwrap();
    shell.open_with_default(Path::new("E:\\a.jpg")).unwrap();
    shell
        .set_tray(TrayState::Indexing { done: 1, total: 10 })
        .unwrap();
    {
        let _guard = shell.single_instance("ultravision-test").unwrap();
        assert!(!released.load(Ordering::SeqCst));
    }
    assert!(released.load(Ordering::SeqCst));
}
