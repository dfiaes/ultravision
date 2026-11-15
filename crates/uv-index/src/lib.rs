//! Vector index, RRF fusion, 768d Matryoshka re-ranking, and lightweight linear personalization.

pub mod duplicates;
pub mod f16;
pub mod matrix;
pub mod personalizer;
pub mod rrf;
pub mod vec_index;

pub use duplicates::{
    DuplicateAssetInfo, DuplicateGroup, DuplicateMatchKind, DuplicateOptions, decode_stored_vector,
    find_duplicates,
};

pub use f16::{decode_f16_bytes, encode_f16_slice, f16_to_f32, f32_to_f16};
pub use matrix::{DEFAULT_MATRIX_BUDGET_BYTES, MatrixCacheStats, MatrixEntryStats, VectorMatrix};
pub use personalizer::{CandidateFeatures, FeedbackKind, LinearPersonalizer, PersonalizerWeights};
pub use rrf::{
    AssetMetadataHint, ChannelBreakdown, ChannelHit, FusedCandidate, RrfChannel, RrfConfig,
    fuse_rrf,
};
pub use vec_index::SqliteVecIndex;
