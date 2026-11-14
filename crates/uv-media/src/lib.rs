//! Media probing, EXIF extraction, hashing (`xxh3`/`phash`), thumbnails, scene detection,
//! and FFmpeg/fallback video decode for UltraVision.

pub mod exif;
pub mod hash;
pub mod probe;
pub mod scene;
pub mod thumb;
pub mod video;

pub use exif::{
    ExifMetadata, apply_exif_to_media_info, extract_exif_from_bytes, extract_exif_from_file,
};
pub use hash::{
    QUICK_HASH_WINDOW_BYTES, cache_key_hex, content_hash, content_hash_bytes, content_hash_reader,
    hamming_distance, hamming_distance_i64, hash_to_hex, phash_file, phash_from_dynamic,
    phash_from_luma8, phash_from_rgba, phash_i64, quick_hash, quick_hash_bytes,
};
pub use probe::DefaultMediaProbe;
pub use scene::{FfmpegSceneDetector, build_scene_spans, parse_showinfo_pts_ms};
pub use thumb::{
    DefaultThumbnailer, ThumbDetails, aspect_ratio, compute_dominant_color,
    content_addressed_rel_path, fit_within_max_edge,
};
pub use video::{
    DEFAULT_AUDIO_SAMPLE_RATE_HZ, FfmpegVideoDecoder, FfmpegVideoSession, MemoryVideoDecoder,
    MemoryVideoSession, OwnedFrame, VideoDecoderConfig,
};

pub fn crate_name() -> &'static str {
    "uv-media"
}
