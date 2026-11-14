use crate::embedding::Space;
use crate::error::UvError;
use crate::ids::{AssetId, FrameId, ModelId, SceneId, TsMs};
use crate::service::AssetFilter;
use serde::{Deserialize, Serialize};

/// Origin entity type tracked in `vec_map`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RefKind {
    Photo,
    Scene,
    AudioWindow,
    TranscriptSegment,
    OcrBlock,
    Face,
}

impl RefKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Scene => "scene",
            Self::AudioWindow => "audio_window",
            Self::TranscriptSegment => "transcript_segment",
            Self::OcrBlock => "ocr_block",
            Self::Face => "face",
        }
    }
}

/// Approximate nearest-neighbor match returned by `VectorIndex::knn`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Neighbor {
    pub vec_rowid: i64,
    pub distance: f32,
}

/// Parameters for a single-space, single-model kNN lookup.
#[derive(Clone, Copy, Debug)]
pub struct KnnQuery<'a> {
    pub space: Space,
    pub model: ModelId,
    pub vector: &'a [u8],
    pub dim: usize,
    pub k: usize,
    pub filter: Option<&'a AssetFilter>,
}

/// Vector record inserted or updated in `VectorIndex`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorItem {
    pub space: Space,
    pub model: ModelId,
    pub dim: usize,
    pub data: Vec<u8>,
    pub ref_kind: RefKind,
    pub ref_id: Option<i64>,
    pub asset: AssetId,
    pub scene: Option<SceneId>,
    pub frame: Option<FrameId>,
    pub ts_ms: Option<TsMs>,
}

/// Aggregate vector counts and footprint across index spaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStats {
    pub visual_count: u64,
    pub audio_count: u64,
    pub text_count: u64,
    pub face_count: u64,
    pub total_bytes: u64,
}

/// Abstract vector storage and kNN search engine (e.g. `SqliteVecIndex`).
pub trait VectorIndex: Send + Sync {
    fn upsert(&self, items: &[VectorItem]) -> Result<(), UvError>;
    fn knn(&self, q: &KnnQuery<'_>) -> Result<Vec<Neighbor>, UvError>;
    fn delete_asset(&self, asset: AssetId) -> Result<(), UvError>;
    fn delete_space(&self, space: Space, model: ModelId) -> Result<(), UvError>;
    fn stats(&self) -> Result<IndexStats, UvError>;
}
