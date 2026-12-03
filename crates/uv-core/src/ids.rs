use serde::{Deserialize, Serialize};
use std::fmt;

/// Database primary key for an indexed media asset.
pub type AssetId = i64;
/// Database primary key for a detected video scene.
pub type SceneId = i64;
/// Database primary key for a recognized person cluster.
pub type PersonId = i64;
/// Database primary key for a tag.
pub type TagId = i64;
/// Database primary key for a place.
pub type PlaceId = i64;
/// Database primary key for a sampled video frame.
pub type FrameId = i64;
/// Database primary key for an ASR transcript segment.
pub type SegmentId = i64;
/// Database primary key for an OCR text block.
pub type OcrBlockId = i64;
/// Database primary key for a detected face.
pub type FaceId = i64;
/// Database primary key for a background job.
pub type JobId = i64;
/// Timestamp offset in milliseconds (e.g. inside a video or audio stream).
pub type TsMs = i64;

/// Stable identifier of a loaded or registered library.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LibraryId(pub String);

impl LibraryId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for LibraryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for LibraryId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for LibraryId {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

/// Correlation token for asynchronous, cancellable search requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SearchToken(pub u64);

impl fmt::Display for SearchToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "search:{}", self.0)
    }
}

/// Immutable identifier for a model version in `models/manifest.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct ModelId(pub &'static str);

impl ModelId {
    pub const fn new(id: &'static str) -> Self {
        Self(id)
    }

    pub const fn as_str(&self) -> &'static str {
        self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// Canonical model identifiers defined for M0.
pub mod model_ids {
    use super::ModelId;

    pub const EMBED_GEMMA2_TEXT: ModelId = ModelId::new("embed.embeddinggemma2.text@1.0@fp16");
    pub const EMBED_GEMMA2_VISION: ModelId = ModelId::new("embed.embeddinggemma2.vision@1.0@fp16");
    pub const EMBED_GEMMA2_AUDIO: ModelId = ModelId::new("embed.embeddinggemma2.audio@1.0@fp16");
    pub const VAD_SILERO_V5: ModelId = ModelId::new("vad.silero@5.0@fp32");
    pub const ASR_PARAKEET_PTBR: ModelId = ModelId::new("asr.parakeet-tdt-ptbr-30s@1.0@int8");
    pub const ASR_PARAKEET_V3: ModelId = ModelId::new("asr.parakeet-tdt-0.6b-v3@1.0@int8");
    pub const OCR_PPOCRV6_SMALL: ModelId = ModelId::new("ocr.ppocrv6.small@6.0@fp32");
    pub const FACE_SCRFD_2_5G: ModelId = ModelId::new("face.scrfd@1.0@fp16");
    pub const FACE_ARCFACE_R100: ModelId = ModelId::new("face.arcface-r100@1.0@fp16");
    pub const RERANK_BGE_V2_M3: ModelId = ModelId::new("rerank.bge-reranker-v2-m3@1.0@q8");
    pub const VLM_FLORENCE2_BASE: ModelId = ModelId::new("vlm.florence2-base@1.0@int8");
}
