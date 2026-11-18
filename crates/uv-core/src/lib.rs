//! Pure domain contracts, types, math invariants, and decoupled traits for UltraVision.
//!
//! `uv-core` has zero dependencies on databases (`rusqlite`), ML runtimes (`ort`),
//! UI frameworks (`gpui`), or OS-specific conditional compilation (`#[cfg(windows)]`).

pub mod cancel;
pub mod embedding;
pub mod error;
pub mod ids;
pub mod media;
pub mod service;
pub mod traits;

pub use cancel::{CancelToken, NoopProgressSink, PipelineEvent, ProgressSink};
pub use embedding::{
    DType, EMBEDDING_FULL_DIM, EMBEDDING_SEARCH_DIM, Embedding, Space, bytes_to_i8_vec,
    cosine_similarity_f32, dequantize_i8, i8_slice_to_bytes, l2_norm_f32,
    truncate_and_l2_normalize, truncate_l2_normalize_and_quantize_i8,
    try_truncate_l2_normalize_and_quantize_i8,
};
pub use error::UvError;
pub use ids::{
    AssetId, FaceId, FrameId, JobId, LibraryId, ModelId, OcrBlockId, PersonId, PlaceId, SceneId,
    SearchToken, SegmentId, TagId, TsMs, model_ids,
};
pub use media::{
    AssetKind, AudioSamples, FrameRef, MediaInfo, PixelFormat, Rect, RgbaImage, SceneOptions,
    SceneSpan, ThumbRequest, ThumbResult, ThumbVariant,
};
pub use service::{
    ADULT_SCORE_THRESHOLD, AppCommand, AppEvent, AspectRatioFilter, AspectRatioKind, AssetFilter,
    ChannelStats, CustomTag, DEFAULT_CUSTOM_TAG_THRESHOLD, DateRange, DuplicateGroupAction,
    EvalFeedbackUpdate, EvalFeedbackVerdict, EvalFeedbackView, Evidence,
    FACE_CLUSTER_GROUPING_THRESHOLD, FACE_CLUSTER_MIN_BBOX_SIDE, FACE_CLUSTER_MIN_QUALITY,
    FACE_CLUSTER_SUGGESTION_THRESHOLD, FaceReclusterOptions, FaceReclusterReport, LibraryCounts,
    ModelState, Moment, MovePlanSpec, ReindexReport, ReindexStageTally, SearchMode, SearchRequest,
};
pub use traits::{
    AudioInput, Embedder, FaceBox, FaceDetector, FaceEncoder, FileWatcher, ImageInput, IndexStats,
    InstanceGuard, KnnQuery, MediaProbe, ModelGuard, ModelManager, ModelRelease, ModelRole,
    ModelStats, Neighbor, Ocr, OcrLine, PlannerContext, QueryPlan, QueryPlanner, RefKind, Reranker,
    SceneDetector, Segment, ShellIntegration, SpeechSegment, TextInput, TextRole, Thumbnailer,
    TranscribeOptions, Transcriber, Transcript, TrayState, VadDetector, VadOptions, VectorIndex,
    VectorItem, VideoDecoder, VideoInput, VideoSession, VolumeInfo, VolumeKind, VolumeProvider,
    VolumeState, WatchEvent, WatchEventKind, WatchSession, Word,
};
