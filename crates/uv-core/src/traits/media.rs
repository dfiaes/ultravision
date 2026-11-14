use crate::cancel::CancelToken;
use crate::error::UvError;
use crate::ids::TsMs;
use crate::media::{
    AudioSamples, FrameRef, MediaInfo, SceneOptions, SceneSpan, ThumbRequest, ThumbResult,
};
use std::ops::Range;
use std::path::Path;

/// Extracts dimensions, EXIF, codecs, and stream properties from media files.
pub trait MediaProbe: Send + Sync {
    fn probe(&self, path: &Path) -> Result<MediaInfo, UvError>;
}

/// Generates cached WebP thumbnails and extracts dominant color metadata.
pub trait Thumbnailer: Send + Sync {
    fn thumbnail(&self, path: &Path, req: ThumbRequest) -> Result<ThumbResult, UvError>;
}

/// Detects shot/scene boundaries in video files.
pub trait SceneDetector: Send + Sync {
    fn detect(
        &self,
        path: &Path,
        opts: &SceneOptions,
        cancel: &CancelToken,
    ) -> Result<Vec<SceneSpan>, UvError>;
}

/// Opens stateful hardware/software video decoding sessions.
pub trait VideoDecoder: Send + Sync {
    fn open(&self, path: &Path) -> Result<Box<dyn VideoSession>, UvError>;
}

/// Stateful seekable video/audio decoding session for playback and frame extraction.
pub trait VideoSession: Send {
    fn duration_ms(&self) -> TsMs;
    fn seek(&mut self, ts_ms: TsMs) -> Result<(), UvError>;
    fn next_frame(&mut self) -> Result<Option<FrameRef<'_>>, UvError>;
    fn audio_samples(&mut self, range: Range<TsMs>) -> Result<AudioSamples, UvError>;
}
