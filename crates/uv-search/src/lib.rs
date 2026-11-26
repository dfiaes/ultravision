//! PT-BR query normalizer/parser, composite multimodal search orchestrator, and Moment/Evidence builder.

pub mod normalizer;
pub mod orchestrator;
pub mod parser;
pub mod pipeline;
pub mod runtime;

pub use normalizer::{fold_diacritics_char, normalize_ptbr, tokenize_ptbr};
pub use orchestrator::{
    CustomTagHit, CustomTagScore, HydrationStats, QueryCacheOutcome, QueryCacheStats,
    SearchEmbedder, SearchOrchestrator, SearchOutput, SearchTimings, SearchTrace,
    parse_smart_folder_query,
};
pub use parser::{DetailedQueryPlan, DeterministicQueryPlanner, days_from_civil};
pub use pipeline::{SearchChannels, SearchPipelineConfig};
pub use runtime::{SearchRuntime, SearchRuntimeOptions, provenance_key_for_role};
pub use uv_db::{PersonSummary, SmartFolderRecord};
pub use uv_index::{DuplicateAssetInfo, DuplicateGroup, DuplicateMatchKind, DuplicateOptions};
