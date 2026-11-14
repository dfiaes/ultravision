use crate::ids::TsMs;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// High-level media category matching the SQLite `assets.kind` constraint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssetKind {
    #[default]
    Photo,
    Video,
    Audio,
    Other,
}

impl AssetKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Other => "other",
        }
    }
}

/// Raw RGBA8 pixel buffer (row-major, 4 bytes per pixel).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Mono PCM `f32` audio buffer (typically 16 kHz for VAD, ASR, and audio embeddings).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioSamples {
    pub sample_rate_hz: u32,
    pub samples: Vec<f32>,
}

/// Axis-aligned bounding box (normalized `0.0..=1.0` or pixel coordinates).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// Structural metadata extracted from a media file by a `MediaProbe` implementation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MediaInfo {
    pub kind: Option<AssetKind>,
    pub mime: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<TsMs>,
    pub orientation: Option<u16>,
    pub rotation: Option<i16>,
    pub has_audio: Option<bool>,
    pub captured_at_ms: Option<i64>,
    pub gps_lat: Option<f64>,
    pub gps_lon: Option<f64>,
    pub gps_alt: Option<f64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens: Option<String>,
    pub iso: Option<u32>,
    pub f_number: Option<f32>,
    pub exposure: Option<String>,
    pub focal_len: Option<f32>,
    pub codec_video: Option<String>,
    pub codec_audio: Option<String>,
    pub fps: Option<f32>,
    pub bitrate_bps: Option<u64>,
    pub color_primaries: Option<String>,
    pub hdr: Option<bool>,
}

/// Derivative image variant stored in the library cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThumbVariant {
    Thumb256,
    Thumb1024,
    Keyframe,
    Poster,
}

/// Request parameters for generating a cached thumbnail or video frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThumbRequest {
    pub variant: ThumbVariant,
    pub max_edge_px: u32,
    pub ts_ms: Option<TsMs>,
    pub out_path: PathBuf,
}

/// Result of thumbnail generation, including dominant color extracted during resize.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThumbResult {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
    pub dominant_color: Option<String>,
}

/// Configuration for video scene boundary detection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneOptions {
    pub threshold: f32,
    pub min_scene_ms: TsMs,
    pub max_scene_ms: Option<TsMs>,
}

impl Default for SceneOptions {
    fn default() -> Self {
        Self {
            threshold: 0.35,
            min_scene_ms: 1500,
            max_scene_ms: Some(30_000),
        }
    }
}

/// Detected contiguous scene interval in a video asset.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneSpan {
    pub seq: u32,
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub keyframe_ts_ms: TsMs,
    pub avg_motion: Option<f32>,
    pub quality: Option<f32>,
}

/// Pixel layout delivered by hardware or software video decoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PixelFormat {
    Rgba8,
    Nv12,
    Yuv420p,
}

/// Borrowed decoded video frame buffer for zero-copy GPU upload.
#[derive(Clone, Copy, Debug)]
pub struct FrameRef<'a> {
    pub ts_ms: TsMs,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub data: &'a [u8],
    pub stride: usize,
}
