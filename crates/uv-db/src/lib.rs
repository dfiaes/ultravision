//! SQLite WAL persistence, migrations, FTS5, vector tables, and priority writer actor for UltraVision.

pub mod actor;
pub mod conn;
pub mod error;
pub mod read_pool;
pub mod repos;

pub use actor::{DbHandle, DbWriterActor, WriterConfig, WriterQueueStats};
pub use conn::{
    DbCheckReport, apply_ro_pragmas, apply_rw_pragmas, db_check, open_in_memory, open_ro, open_rw,
    run_migrations,
};
pub use error::{OptionalExt, SqliteResultExt, db_err, now_unix_ms, with_savepoint};
pub use read_pool::{ReadConn, ReadPool, ReadPoolConfig, ReadPoolStats};
pub use repos::{
    AlbumRecord, AssetDuplicateRepo, AssetFtsHit, AssetPage, AssetRecord, AssetRepo, AssetStatus,
    CapturedSrc, DerivativeKind, DerivativeRecord, DerivativeRepo, EvalFeedbackRecord,
    EvalFeedbackRepo, FaceRecord, FrameReason, FrameRecord, FrameRepo, GenerationState,
    IndexGeneration, IndexGenerationRepo, JobRecord, JobRepo, JobState, LEGACY_GENERATION_ID,
    MergeFaceState, ModelRecord, ModelRepo, NewAsset, NewDerivative, NewEvalFeedback, NewFace,
    NewFrame, NewJob, NewOcrBlock, NewPersonMerge, NewPlace, NewScene, NewSearchEvent,
    NewSearchImpression, NewTranscriptSegment, NewTranscriptWord, NewVectorEntry, OcrBlockRecord,
    OcrFtsHit, PersonFaceRepo, PersonMergeRecord, PersonMergeRepo, PersonRecord, PersonSummary,
    SceneRecord, SceneRepo, SearchRepo, SmartFolderRecord, SpaceJournalEntry,
    SpaceJournalOperation, SpaceJournalRepo, StageStatusRecord, StageStatusRepo, StoredVectorRow,
    TagAlbumRepo, TagRecord, TranscriptFtsHit, TranscriptSegmentRecord, VectorTombstone,
    VectorTombstoneFilter, VolumeRecord, VolumeRepo, append_asset_filter_clauses,
    sanitize_fts5_query,
};

/// Re-exported so crates that must hold a `Connection` (ADR-0003) do not need a
/// second `rusqlite` dependency of their own.
pub use rusqlite;
