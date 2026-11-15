//! Pipeline configuration, statistics, and pure media/embedding helpers.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use image::{ImageBuffer, Rgba};
use uv_core::{
    AssetId, AudioSamples, FrameId, RefKind, RgbaImage, SceneId, TsMs, UvError, VectorItem,
};
use uv_ml::MatryoshkaEmbedding;

use crate::queue::{DEFAULT_LEASE_MS, DEFAULT_MAX_ATTEMPTS, JobPriority};

/// Execution profile controlling whether optional M2/M3 stages run or are skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestProfile {
    /// M0 baseline: runs hash, probe, thumbs/poster/waveform, scene/keyframes, VAD, and embeddings;
    /// marks photo `faces` and `ocr` jobs as `skipped` (`not_implemented_m0`).
    M0Default,
    /// Full pipeline: runs all available stages including photo `faces` and `ocr`.
    Full,
}

/// Configuration for [`crate::IngestOrchestrator`].
#[derive(Clone, Debug)]
pub struct IngestConfig {
    /// Root cache directory where content-addressed thumbnails, posters, and waveforms live.
    pub cache_dir: PathBuf,
    /// Stage selection profile.
    pub profile: IngestProfile,
    /// Run OCR on photo assets (defaults to `false` in `M0Default`, `true` in `Full`).
    pub enable_photo_ocr: bool,
    /// Run face detection + ArcFace on photo assets (defaults to `false` in `M0Default`, `true` in `Full`).
    pub enable_photo_faces: bool,
    /// Run OCR on deduplicated video keyframes.
    pub enable_video_ocr: bool,
    /// Run speech transcription on audio/video with detected speech.
    pub enable_transcribe: bool,
    /// Maximum Hamming distance between consecutive keyframe pHashes to skip redundant OCR.
    pub phash_ocr_threshold: u32,
    /// Maximum number of keyframes sampled per video asset.
    pub max_keyframes_per_video: usize,
    /// Worker lease duration in milliseconds (default `120_000` ms).
    pub lease_ms: i64,
    /// Maximum attempts before transitioning to `failed` (default `4`).
    pub max_attempts: i32,
    /// Default job priority for discovered files.
    pub default_priority: i32,
    /// Model/pipeline version tag included in `input_key` for idempotent deduplication.
    pub model_version_tag: String,
}

impl IngestConfig {
    /// Builds a configuration rooted at `cache_dir` with the requested [`IngestProfile`].
    pub fn with_profile(cache_dir: impl Into<PathBuf>, profile: IngestProfile) -> Self {
        let full = matches!(profile, IngestProfile::Full);
        Self {
            cache_dir: cache_dir.into(),
            profile,
            enable_photo_ocr: full,
            enable_photo_faces: full,
            enable_video_ocr: true,
            enable_transcribe: true,
            phash_ocr_threshold: 4,
            max_keyframes_per_video: 16,
            lease_ms: DEFAULT_LEASE_MS,
            max_attempts: DEFAULT_MAX_ATTEMPTS,
            default_priority: JobPriority::BACKGROUND,
            model_version_tag: if full {
                "full-ege2-v1".to_owned()
            } else {
                "m0-ege2-v1".to_owned()
            },
        }
    }
}

impl Default for IngestConfig {
    fn default() -> Self {
        Self::with_profile(PathBuf::from("cache"), IngestProfile::Full)
    }
}

/// Summary counters returned by an ingestion run.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IngestStats {
    pub scanned: usize,
    pub skipped_unchanged: usize,
    pub added: usize,
    pub moved_or_renamed: usize,
    pub modified: usize,
    pub missing_marked: usize,
    pub restored: usize,
    pub jobs_enqueued: usize,
    pub jobs_executed: usize,
    pub jobs_skipped: usize,
    pub jobs_failed: usize,
    pub leases_recovered: usize,
    pub thumbs_generated: usize,
    pub embeddings_computed: usize,
    pub ocr_frames_processed: usize,
    pub ocr_frames_skipped_phash: usize,
    pub transcript_segments_written: usize,
    pub faces_detected: usize,
    /// Real Florence-2 captions stored in `assets.ai_caption` (F3.5).
    pub captions_generated: usize,
    /// AI tag links inserted or refreshed by the hybrid tagger (F3.3).
    pub tags_written: usize,
    /// One `"{rel_path}: {error}"` entry per failed job attempt (F2.8).
    ///
    /// A failing asset never aborts the drain: the job is retried/failed by the queue and the run
    /// continues. Callers that own a UI surface (the app) turn these into `AppEvent::JobFailed`.
    pub failed_jobs: Vec<String>,
}

/// Converts a raw little-endian `f32` byte buffer into `Vec<f32>`.
pub fn f32_bytes_to_vec(bytes: &[u8]) -> Result<Vec<f32>, UvError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(UvError::InvalidInput(format!(
            "f32 byte buffer length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    Ok(chunks.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Converts a [`MatryoshkaEmbedding`] into an indexable [`VectorItem`] (`256d i8`) and its
/// corresponding `768d f32` slice for `vec_full_blobs`.
pub fn matryoshka_to_vector_parts(
    emb: &MatryoshkaEmbedding,
    ref_kind: RefKind,
    ref_id: i64,
    asset: AssetId,
    scene: Option<SceneId>,
    frame: Option<FrameId>,
    ts_ms: Option<TsMs>,
) -> Result<(VectorItem, Vec<f32>), UvError> {
    let full = f32_bytes_to_vec(&emb.full_f32.data)?;
    let item = VectorItem {
        space: emb.search_i8.space,
        model: emb.search_i8.model,
        dim: emb.search_i8.dim,
        data: emb.search_i8.data.clone(),
        ref_kind,
        ref_id: Some(ref_id),
        asset,
        scene,
        frame,
        ts_ms,
    };
    Ok((item, full))
}

/// Wraps an [`image::DynamicImage`] into [`uv_core::RgbaImage`].
pub fn dynamic_to_rgba(img: &image::DynamicImage) -> RgbaImage {
    let rgba = img.to_rgba8();
    RgbaImage {
        width: rgba.width(),
        height: rgba.height(),
        data: rgba.into_raw(),
    }
}

/// Decodes an uncompressed PCM/IEEE-float WAV file and resamples it linearly to 16 kHz mono.
///
/// Returns `Ok(None)` when the file is not a valid RIFF/WAVE header (e.g., MP4/MP3/FLAC) so
/// callers can fall back to an alternate decoder or synthetic audio stub.
pub fn load_wav_mono_16k(path: &Path) -> Result<Option<AudioSamples>, UvError> {
    let mut file = File::open(path)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    if buf.len() < 44 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        return Ok(None);
    }

    let mut offset = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while offset + 8 <= buf.len() {
        let chunk_id = &buf[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            buf[offset + 4],
            buf[offset + 5],
            buf[offset + 6],
            buf[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start.saturating_add(chunk_size).min(buf.len());
        let payload = &buf[payload_start..payload_end];

        if chunk_id == b"fmt " && payload.len() >= 16 {
            audio_format = Some(u16::from_le_bytes([payload[0], payload[1]]));
            channels = Some(u16::from_le_bytes([payload[2], payload[3]]));
            sample_rate = Some(u32::from_le_bytes([
                payload[4], payload[5], payload[6], payload[7],
            ]));
            bits_per_sample = Some(u16::from_le_bytes([payload[14], payload[15]]));
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
            break;
        }

        let padded_size = chunk_size + (chunk_size & 1);
        offset = payload_start.saturating_add(padded_size);
    }

    let (Some(fmt), Some(ch), Some(sr), Some(bps), Some(data)) = (
        audio_format,
        channels,
        sample_rate,
        bits_per_sample,
        data_slice,
    ) else {
        return Ok(None);
    };

    if ch == 0 || sr == 0 {
        return Ok(None);
    }

    let mono = decode_wav_samples_to_mono(fmt, ch as usize, bps, data)?;
    let resampled = resample_mono_linear(&mono, sr, 16_000);
    Ok(Some(AudioSamples {
        sample_rate_hz: 16_000,
        samples: resampled,
    }))
}

fn decode_wav_samples_to_mono(
    audio_format: u16,
    channels: usize,
    bits_per_sample: u16,
    data: &[u8],
) -> Result<Vec<f32>, UvError> {
    let bytes_per_sample = (bits_per_sample as usize) / 8;
    if bytes_per_sample == 0 {
        return Ok(Vec::new());
    }
    let frame_stride = bytes_per_sample * channels;
    if frame_stride == 0 {
        return Ok(Vec::new());
    }
    let frame_count = data.len() / frame_stride;
    let mut mono = Vec::with_capacity(frame_count);

    for frame_idx in 0..frame_count {
        let frame_start = frame_idx * frame_stride;
        let mut sum = 0.0_f32;
        for ch_idx in 0..channels {
            let off = frame_start + ch_idx * bytes_per_sample;
            let sample = match (audio_format, bits_per_sample) {
                (1, 8) => (data[off] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let sign_ext = if data[off + 2] & 0x80 != 0 {
                        0xFF
                    } else {
                        0x00
                    };
                    let raw =
                        i32::from_le_bytes([data[off], data[off + 1], data[off + 2], sign_ext]);
                    raw as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                        as f32
                        / 2_147_483_648.0
                }
                (3, 32) => {
                    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                }
                _ => {
                    return Err(UvError::Media(format!(
                        "unsupported WAV format {audio_format} / {bits_per_sample}-bit"
                    )));
                }
            };
            sum += sample.clamp(-1.0, 1.0);
        }
        mono.push(sum / (channels as f32));
    }

    Ok(mono)
}

fn resample_mono_linear(samples: &[f32], src_hz: u32, dst_hz: u32) -> Vec<f32> {
    if samples.is_empty() || src_hz == dst_hz {
        return samples.to_vec();
    }
    let ratio = (dst_hz as f64) / (src_hz as f64);
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let max_idx = samples.len() - 1;
    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let idx0 = (src_pos.floor() as usize).min(max_idx);
        let idx1 = (idx0 + 1).min(max_idx);
        let frac = (src_pos - (idx0 as f64)) as f32;
        out.push(samples[idx0] * (1.0 - frac) + samples[idx1] * frac);
    }
    out
}

/// Renders a deterministic `512x128` RGBA PNG waveform image for an audio asset.
pub fn write_waveform_png(
    samples: &AudioSamples,
    out_path: &Path,
) -> Result<(u32, u32, String), UvError> {
    const WIDTH: u32 = 512;
    const HEIGHT: u32 = 128;

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut img: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_pixel(WIDTH, HEIGHT, Rgba([16, 20, 28, 255]));
    let mid_y = (HEIGHT / 2) as i32;

    if samples.samples.is_empty() {
        for x in 0..WIDTH {
            img.put_pixel(x, HEIGHT / 2, Rgba([72, 168, 255, 255]));
        }
    } else {
        let step = (samples.samples.len() / (WIDTH as usize)).max(1);
        for x in 0..WIDTH {
            let start = ((x as usize) * samples.samples.len()) / (WIDTH as usize);
            let end = (start + step).min(samples.samples.len());
            let peak = samples.samples[start..end]
                .iter()
                .fold(0.0_f32, |acc, s| acc.max(s.abs()))
                .clamp(0.0, 1.0);
            let half_bar = ((peak * ((HEIGHT / 2 - 4) as f32)).round() as i32).max(1);
            let y0 = (mid_y - half_bar).max(0) as u32;
            let y1 = (mid_y + half_bar).min((HEIGHT - 1) as i32) as u32;
            for y in y0..=y1 {
                img.put_pixel(x, y, Rgba([72, 168, 255, 255]));
            }
        }
    }

    img.save(out_path)
        .map_err(|e| UvError::Media(format!("save waveform png: {e}")))?;

    Ok((WIDTH, HEIGHT, "#10141C".to_owned()))
}
