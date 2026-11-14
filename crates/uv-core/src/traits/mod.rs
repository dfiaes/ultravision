pub mod index;
pub mod inference;
pub mod media;
pub mod model;
pub mod platform;

pub use index::{IndexStats, KnnQuery, Neighbor, RefKind, VectorIndex, VectorItem};
pub use inference::{
    AudioInput, Embedder, FaceBox, FaceDetector, FaceEncoder, ImageInput, Ocr, OcrLine,
    PlannerContext, QueryPlan, QueryPlanner, Reranker, Segment, SpeechSegment, TextInput, TextRole,
    TranscribeOptions, Transcriber, Transcript, VadDetector, VadOptions, VideoInput, Word,
};
pub use media::{MediaProbe, SceneDetector, Thumbnailer, VideoDecoder, VideoSession};
pub use model::{ModelGuard, ModelManager, ModelRelease, ModelRole, ModelStats};
pub use platform::{
    FileWatcher, InstanceGuard, ShellIntegration, TrayState, VolumeInfo, VolumeKind,
    VolumeProvider, VolumeState, WatchEvent, WatchEventKind, WatchSession,
};
