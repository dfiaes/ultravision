//! Vector index, RRF fusion, 768d Matryoshka re-ranking, and lightweight linear personalization.

pub mod ann;
pub mod diversity;
pub mod duplicates;
pub mod f16;
pub mod generations;
pub mod matrix;
pub mod personalizer;
pub mod rrf;
pub mod vec_index;

pub use ann::{
    ANN_DIR_NAME, ANN_FORMAT, ANN_KEYS_FILE, ANN_SYNC_FILE, AnnBuildReport, AnnBuildStatus,
    AnnConfig, AnnFallbackReason, AnnHit, AnnIndex, AnnMetadata, AnnNamespace, AnnQueryStats,
    AnnSearchMode, AnnSearchResult, AnnStore, AnnSyncReport, AnnSyncStats, AnnSyncStatus,
    AnnSyncWatermark, AnnVector, DEFAULT_ANN_EF_CONSTRUCTION, DEFAULT_ANN_EF_SEARCH, DEFAULT_ANN_M,
    HnswAnnIndex,
};
pub use diversity::{
    DEFAULT_SEARCH_MMR_LAMBDA, DEFAULT_SEARCH_PHASH_MAX_DISTANCE, DiversityItem,
    SearchDiversityConfig, diversity_order, phash_hamming_distance,
};
pub use duplicates::{
    DuplicateAssetInfo, DuplicateGroup, DuplicateMatchKind, DuplicateOptions, decode_stored_vector,
    find_duplicates,
};

pub use f16::{decode_f16_bytes, encode_f16_slice, f16_to_f32, f32_to_f16};
pub use generations::GenerationBuild;
pub use matrix::{DEFAULT_MATRIX_BUDGET_BYTES, MatrixCacheStats, MatrixEntryStats, VectorMatrix};
pub use personalizer::{CandidateFeatures, FeedbackKind, LinearPersonalizer, PersonalizerWeights};
pub use rrf::{
    AssetMetadataHint, ChannelBreakdown, ChannelHit, FusedCandidate, RrfChannel, RrfConfig,
    fuse_rrf,
};
pub use vec_index::SqliteVecIndex;
