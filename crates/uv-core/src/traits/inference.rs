use crate::cancel::CancelToken;
use crate::embedding::Embedding;
use crate::error::UvError;
use crate::ids::{ModelId, TsMs};
use crate::media::{AudioSamples, Rect, RgbaImage};
use crate::service::{AssetFilter, SearchMode};
use serde::{Deserialize, Serialize};

/// Role of an input text string for asymmetric query/document prefixes (e.g. EmbeddingGemma 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextRole {
    Query,
    Document,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextInput {
    pub text: String,
    pub role: TextRole,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageInput {
    pub pixels: RgbaImage,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioInput {
    pub samples: AudioSamples,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoInput {
    pub frames: Vec<RgbaImage>,
    pub fps: f32,
}

/// Multimodal embedding backend (e.g. EmbeddingGemma 2 towers in `uv-ml`).
pub trait Embedder: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn dim(&self) -> usize;
    fn embed_text(&self, batch: &[TextInput]) -> Result<Vec<Embedding>, UvError>;
    fn embed_images(&self, batch: &[ImageInput]) -> Result<Vec<Embedding>, UvError>;
    fn embed_audio(&self, batch: &[AudioInput]) -> Result<Vec<Embedding>, UvError>;
    fn embed_video(&self, batch: &[VideoInput]) -> Result<Vec<Embedding>, UvError>;
}

/// Speech activity window produced by Voice Activity Detection (e.g. Silero VAD v5).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeechSegment {
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub confidence: f32,
}

/// Parameters controlling VAD segmentation before ASR / audio embedding routing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VadOptions {
    pub threshold: f32,
    pub min_speech_ms: u32,
    pub min_silence_ms: u32,
    pub speech_pad_ms: u32,
}

impl Default for VadOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_speech_ms: 250,
            min_silence_ms: 100,
            speech_pad_ms: 30,
        }
    }
}

/// Voice Activity Detector splitting audio streams into speech vs ambient windows.
pub trait VadDetector: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn detect(
        &self,
        audio: &AudioSamples,
        opts: &VadOptions,
    ) -> Result<Vec<SpeechSegment>, UvError>;
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeOptions {
    pub language: Option<String>,
    pub word_timestamps: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub text: String,
    pub prob: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub text: String,
    pub words: Vec<Word>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub lang: String,
    pub segments: Vec<Segment>,
}

/// Automatic Speech Recognition backend (e.g. Parakeet TDT 0.6B v3).
pub trait Transcriber: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn languages(&self) -> &'static [&'static str];
    fn transcribe(
        &self,
        audio: &AudioSamples,
        opts: &TranscribeOptions,
        progress: &dyn Fn(f32),
        cancel: &CancelToken,
    ) -> Result<Transcript, UvError>;
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcrLine {
    pub bbox: Rect,
    pub text: String,
    pub confidence: f32,
    pub lang: Option<String>,
}

/// Optical Character Recognition backend (e.g. PP-OCRv6).
pub trait Ocr: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn recognize(&self, image: &RgbaImage) -> Result<Vec<OcrLine>, UvError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceBox {
    pub bbox: Rect,
    pub confidence: f32,
    pub landmarks: Option<[(f32, f32); 5]>,
    pub quality: Option<f32>,
    pub blur_score: Option<f32>,
    pub pose_yaw: Option<f32>,
    pub pose_pitch: Option<f32>,
}

/// Face detection backend (e.g. SCRFD or YuNet).
pub trait FaceDetector: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn detect(&self, image: &RgbaImage) -> Result<Vec<FaceBox>, UvError>;
}

/// Face identity embedding backend (e.g. ArcFace R100 or SFace).
pub trait FaceEncoder: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn embed(&self, crops: &[RgbaImage]) -> Result<Vec<Embedding>, UvError>;
}

/// Cross-encoder reranker (e.g. bge-reranker-v2-m3).
pub trait Reranker: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn rerank(
        &self,
        query: &str,
        docs: &[&str],
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>, UvError>;
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannerContext {
    pub known_people: Vec<String>,
    pub known_places: Vec<String>,
    pub known_tags: Vec<String>,
    pub now_unix_ms: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryPlan {
    pub semantic_text: Option<String>,
    pub lexical_terms: Vec<String>,
    pub filters: AssetFilter,
    pub mode: SearchMode,
}

/// Query parser / planner decomposing natural language PT-BR queries into structured plans.
pub trait QueryPlanner: Send + Sync {
    fn model_id(&self) -> ModelId;
    fn plan(&self, raw: &str, ctx: &PlannerContext) -> Result<QueryPlan, UvError>;
}
