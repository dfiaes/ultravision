//! Pipeline configuration, statistics, and pure media/embedding helpers.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use image::{ImageBuffer, Rgba};
use uv_core::{
    AssetId, AudioSamples, FrameId, RefKind, RgbaImage, SceneId, TsMs, UvError, VectorItem,
};
use uv_ml::MatryoshkaEmbedding;

use crate::queue::{DEFAULT_LEASE_MS, DEFAULT_MAX_ATTEMPTS, JobPriority, StageClass};

/// Default bounded in-flight window of the drain (F4.1).
///
/// Four is enough to keep the CPU (hashing, thumbnails) and the disk busy while the ONNX manager
/// serializes the heavy GPU roles anyway, and small enough to keep memory flat on a library scan.
pub const DEFAULT_MAX_INFLIGHT_JOBS: usize = 4;

/// Maximum number of heavy (GPU) jobs leased at once.
///
/// The ONNX manager already serializes heavy roles; letting the scheduler lease several heavy
/// jobs only parks workers on the GPU gate and starves the fast pass (thumbnails/embeddings) that
/// makes the grid usable. One heavy slot leaves the rest of the window for fast work.
pub const DEFAULT_MAX_HEAVY_INFLIGHT: usize = 1;

/// Hard ceiling of [`IngestConfig::inflight_window`].
pub const MAX_INFLIGHT_JOBS: usize = 64;

/// Execution profile controlling whether optional M2/M3 stages run or are skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestProfile {
    /// M0 baseline: runs hash, probe, thumbs/poster/waveform, scene/keyframes, VAD, and embeddings;
    /// marks photo `faces` and `ocr` jobs as `skipped` (`not_implemented_m0`).
    M0Default,
    /// Full pipeline: runs all available stages including photo `faces` and `ocr`.
    Full,
}

/// Video keyframe sampling policy (F3.7).
///
/// The number of keyframes scales with the clip duration instead of being a fixed count:
/// one keyframe every [`Self::interval_ms`], never fewer than [`Self::min_keyframes`] (so short
/// clips still get OCR/face coverage) and never more than [`Self::max_keyframes`] (the absolute
/// ceiling, also bounded by [`IngestConfig::max_keyframes_per_video`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyframePolicy {
    /// One keyframe per this many milliseconds of video.
    pub interval_ms: TsMs,
    /// Floor, so a very short clip is still covered.
    pub min_keyframes: usize,
    /// Absolute ceiling; also the cap on OCR/face work per video.
    pub max_keyframes: usize,
}

impl Default for KeyframePolicy {
    fn default() -> Self {
        // 5 s instead of the 10 s sketched in the plan: with 10 s every clip up to 40 s saturates
        // the floor of 4, so scaling would only start at 40 s. At 5 s a 40 s clip gets 8 frames
        // and the ceiling of 32 is reached at ~160 s; pHash dedup removes the redundant frames
        // before the expensive stages, so the extra cost is bounded by the ceiling.
        Self {
            interval_ms: 5_000,
            min_keyframes: 4,
            max_keyframes: 32,
        }
    }
}

impl KeyframePolicy {
    /// Number of keyframes to sample for a clip of `duration_ms`.
    ///
    /// A zero/unknown duration still yields one keyframe (the first frame).
    pub fn target_count(&self, duration_ms: TsMs) -> usize {
        if duration_ms <= 0 {
            // Unknown duration: one frame is all we can place; seeking further is meaningless.
            return 1;
        }
        let max = self.max_keyframes.max(1);
        let min = self.min_keyframes.max(1).min(max);
        let interval = self.interval_ms.max(1);
        let by_duration = usize::try_from(duration_ms.saturating_add(interval - 1) / interval)
            .unwrap_or(usize::MAX)
            .max(1);
        by_duration.clamp(min, max)
    }
}

/// Plans keyframe timestamps for a clip, distributing them over the detected `scenes`.
///
/// Returns `(scene_id, ts_ms)` pairs ordered by time. Rules (F3.7):
/// - timestamps are the centers of `target` equal slots spanning the whole clip, so they scale
///   with duration and never concentrate at the beginning;
/// - when there are no scenes (detection skipped/failed), those slots are used as-is;
/// - when every scene can fit under the ceiling, each scene is guaranteed at least one frame: an
///   empty scene takes over the slot closest to its midpoint from a scene that has more than one;
/// - when there are more scenes than the ceiling allows, `target` scenes are picked evenly across
///   the list and sampled at their midpoints.
///
/// `scenes` is `(id, start_ms, end_ms)` as stored in the `scenes` table.
pub fn plan_keyframe_timestamps(
    duration_ms: TsMs,
    scenes: &[(SceneId, TsMs, TsMs)],
    policy: KeyframePolicy,
) -> Vec<(Option<SceneId>, TsMs)> {
    let duration_ms = duration_ms.max(1);
    let last_ms = duration_ms - 1;
    let target = policy.target_count(duration_ms);

    let mut spans: Vec<(SceneId, TsMs, TsMs)> = scenes
        .iter()
        .copied()
        .filter(|(_, start, end)| end > start)
        .map(|(id, start, end)| (id, start.clamp(0, last_ms), end.clamp(0, duration_ms)))
        .collect();
    spans.sort_by_key(|(_, start, end)| (*start, *end));

    let mut slots: Vec<TsMs> = (0..target)
        .map(|i| slot_center(duration_ms, target, i))
        .collect();

    let mut plan: Vec<(Option<SceneId>, TsMs)> = if spans.is_empty() {
        slots.into_iter().map(|ts| (None, ts)).collect()
    } else if spans.len() > target {
        spread_indices(spans.len(), target)
            .into_iter()
            .map(|idx| {
                let (id, start, end) = spans[idx];
                (Some(id), clamp_ts(start + (end - start) / 2, last_ms))
            })
            .collect()
    } else {
        // Assign each slot to the scene that contains it, then backfill scenes that got none.
        let mut assigned: Vec<Option<SceneId>> = slots
            .iter()
            .map(|ts| {
                spans
                    .iter()
                    .find(|(_, start, end)| start <= ts && ts < end)
                    .map(|(id, _, _)| *id)
            })
            .collect();
        let counts = |assigned: &[Option<SceneId>]| -> HashMap<SceneId, usize> {
            let mut counts: HashMap<SceneId, usize> = HashMap::new();
            for scene in assigned.iter().flatten() {
                *counts.entry(*scene).or_insert(0) += 1;
            }
            counts
        };
        for (id, start, end) in &spans {
            if assigned.contains(&Some(*id)) {
                continue;
            }
            let mid = start + (end - start) / 2;
            let current = counts(&assigned);
            let donor = (0..slots.len())
                .filter(|&i| {
                    assigned[i].is_some_and(|scene| {
                        scene != *id && current.get(&scene).copied().unwrap_or(0) > 1
                    })
                })
                .min_by_key(|&i| (slots[i] - mid).abs());
            if let Some(i) = donor {
                assigned[i] = Some(*id);
                slots[i] = clamp_ts(mid, last_ms);
            }
        }
        slots
            .into_iter()
            .zip(assigned)
            .map(|(ts, scene)| (scene, ts))
            .collect()
    };

    plan.sort_by_key(|(_, ts)| *ts);
    plan.dedup_by_key(|(_, ts)| *ts);
    plan
}

/// Center of the `i`-th of `count` equal slots spanning `duration_ms`.
fn slot_center(duration_ms: TsMs, count: usize, i: usize) -> TsMs {
    let count = count.max(1) as TsMs;
    let slot = duration_ms.max(1);
    clamp_ts(((2 * i as TsMs + 1) * slot) / (2 * count), slot - 1)
}

fn clamp_ts(ts: TsMs, last_ms: TsMs) -> TsMs {
    ts.clamp(0, last_ms.max(0))
}

/// Picks `take` indices out of `len`, evenly spread from the first to the last.
fn spread_indices(len: usize, take: usize) -> Vec<usize> {
    if take == 0 || len == 0 {
        return Vec::new();
    }
    if take >= len {
        return (0..len).collect();
    }
    if take == 1 {
        return vec![len / 2];
    }
    let mut out = Vec::with_capacity(take);
    for i in 0..take {
        let idx = (i * (len - 1) + (take - 1) / 2) / (take - 1);
        out.push(idx.min(len - 1));
    }
    out.dedup();
    out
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
    /// Maximum Hamming distance between keyframe pHashes that are considered the same frame.
    ///
    /// Applied when deduplicating keyframes before OCR/faces (F3.7) and, defensively, between
    /// consecutive frames inside the OCR stage.
    pub phash_ocr_threshold: u32,
    /// One video keyframe per this many milliseconds (default `5_000`).
    pub keyframe_interval_ms: TsMs,
    /// Floor on the number of keyframes per video (default `4`).
    pub min_keyframes_per_video: usize,
    /// Absolute ceiling on the number of keyframes per video (default `32`).
    pub max_keyframes_per_video: usize,
    /// Worker lease duration in milliseconds (default `120_000` ms).
    pub lease_ms: i64,
    /// Maximum attempts before transitioning to `failed` (default `4`).
    pub max_attempts: i32,
    /// Default job priority for discovered files.
    pub default_priority: i32,
    /// Maximum number of jobs the drain keeps in flight at once (F4.1).
    ///
    /// Default `4`. The window bounds memory/GPU pressure: the ONNX manager already serializes the
    /// heavy GPU roles, so a larger window mostly parks threads on that gate, while a smaller one
    /// leaves the CPU and disk idle. Values are clamped to `1..=64` by
    /// [`Self::inflight_window`]; `1` restores the strictly sequential drain (used by the
    /// pause/resume tests).
    pub max_inflight_jobs: usize,
    /// Maximum number of `Heavy` jobs leased at once (clamped to `1..=inflight_window`).
    ///
    /// Heavy jobs serialize on the GPU gate; keeping this at `1` reserves the rest of the window
    /// for `Fast` jobs so thumbnails and visual embeddings do not wait behind captions.
    pub max_heavy_inflight: usize,
    /// Model/pipeline version tag included in `input_key` for idempotent deduplication.
    pub model_version_tag: String,
}

impl IngestConfig {
    /// Builds a configuration rooted at `cache_dir` with the requested [`IngestProfile`].
    pub fn with_profile(cache_dir: impl Into<PathBuf>, profile: IngestProfile) -> Self {
        let full = matches!(profile, IngestProfile::Full);
        let keyframes = KeyframePolicy::default();
        Self {
            cache_dir: cache_dir.into(),
            profile,
            enable_photo_ocr: full,
            enable_photo_faces: full,
            enable_video_ocr: true,
            enable_transcribe: true,
            phash_ocr_threshold: 4,
            keyframe_interval_ms: keyframes.interval_ms,
            min_keyframes_per_video: keyframes.min_keyframes,
            max_keyframes_per_video: keyframes.max_keyframes,
            lease_ms: DEFAULT_LEASE_MS,
            max_attempts: DEFAULT_MAX_ATTEMPTS,
            default_priority: JobPriority::BACKGROUND,
            max_inflight_jobs: DEFAULT_MAX_INFLIGHT_JOBS,
            max_heavy_inflight: DEFAULT_MAX_HEAVY_INFLIGHT,
            model_version_tag: if full {
                "full-ege2-v1".to_owned()
            } else {
                "m0-ege2-v1".to_owned()
            },
        }
    }

    /// Keyframe sampling policy derived from the config fields.
    ///
    /// `max_keyframes_per_video` is the absolute ceiling: the policy can never sample more frames
    /// per video, even if `min_keyframes_per_video` is configured higher.
    pub fn keyframe_policy(&self) -> KeyframePolicy {
        KeyframePolicy {
            interval_ms: self.keyframe_interval_ms,
            min_keyframes: self.min_keyframes_per_video,
            max_keyframes: self.max_keyframes_per_video,
        }
    }

    /// Bounded in-flight window used by the drain (F4.1).
    ///
    /// Clamped to `1..=64` so a bad config can neither serialize everything by accident (`0`) nor
    /// spawn an unbounded number of workers.
    pub fn inflight_window(&self) -> usize {
        self.max_inflight_jobs.clamp(1, MAX_INFLIGHT_JOBS)
    }

    /// Clamped heavy-job window: at least 1 and never above the total window.
    pub fn heavy_inflight_window(&self) -> usize {
        self.max_heavy_inflight.clamp(1, self.inflight_window())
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
    /// Exact duplicates added by reusing a canonical asset's artifacts (F6.12).
    pub duplicates_reused: usize,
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
    /// Keyframes dropped as near-duplicates of an already kept frame (pHash, F3.7).
    pub keyframes_deduplicated: usize,
    pub ocr_frames_processed: usize,
    pub ocr_frames_skipped_phash: usize,
    /// Video keyframes whose OCR/face work failed without aborting the rest of the video (F3.7).
    pub video_frames_failed: usize,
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
    /// Executed/skipped/failed counts and wall time per [`StageClass`] (F4.1), ordered
    /// `Fast`, `Heavy`, `Maintenance`.
    pub class_stats: Vec<StageClassStats>,
    /// Per-`jobs.kind` breakdown of the same counters (F4.1), ordered by kind.
    pub stage_stats: Vec<StageStats>,
    /// Highest number of jobs the drain observed in flight at once (F4.1).
    ///
    /// Never above [`IngestConfig::inflight_window`]; `1` means the run was sequential.
    pub max_inflight_observed: usize,
    /// Highest number of heavy jobs in flight at once (F4.10); must stay at the configured cap.
    pub max_heavy_inflight_observed: usize,
}

/// Final state of one executed job, as counted by [`IngestStats`] (F4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageOutcome {
    Done,
    Skipped,
    Failed,
    /// The job observed the cancellation token and was released back to the queue (F4.7).
    Cancelled,
}

/// Executed/skipped/failed counts and wall time of one [`StageClass`] (F4.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageClassStats {
    pub class: StageClass,
    pub executed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cancelled: usize,
    /// Sum of the wall time the jobs of this class spent running.
    pub elapsed_ms: u64,
}

impl StageClassStats {
    fn new(class: StageClass) -> Self {
        Self {
            class,
            executed: 0,
            skipped: 0,
            failed: 0,
            cancelled: 0,
            elapsed_ms: 0,
        }
    }

    fn record(&mut self, outcome: StageOutcome, elapsed_ms: u64) {
        match outcome {
            StageOutcome::Done => self.executed += 1,
            StageOutcome::Skipped => self.skipped += 1,
            StageOutcome::Failed => self.failed += 1,
            StageOutcome::Cancelled => self.cancelled += 1,
        }
        self.elapsed_ms = self.elapsed_ms.saturating_add(elapsed_ms);
    }

    /// `executed/skipped/failed` for progress text.
    pub fn counts_label(&self) -> String {
        format!("{}/{}/{}", self.executed, self.skipped, self.failed)
    }
}

/// Executed/skipped/failed counts and wall time of one `jobs.kind` (F4.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageStats {
    pub kind: String,
    pub class: StageClass,
    pub executed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub elapsed_ms: u64,
}

impl StageStats {
    fn new(kind: &str, class: StageClass) -> Self {
        Self {
            kind: kind.to_owned(),
            class,
            executed: 0,
            skipped: 0,
            failed: 0,
            cancelled: 0,
            elapsed_ms: 0,
        }
    }

    fn record(&mut self, outcome: StageOutcome, elapsed_ms: u64) {
        match outcome {
            StageOutcome::Done => self.executed += 1,
            StageOutcome::Skipped => self.skipped += 1,
            StageOutcome::Failed => self.failed += 1,
            StageOutcome::Cancelled => self.cancelled += 1,
        }
        self.elapsed_ms = self.elapsed_ms.saturating_add(elapsed_ms);
    }
}

impl IngestStats {
    /// Adds the counters one job execution produced into the run totals (F4.1).
    ///
    /// Only stage counters are merged. Scan-level fields (`scanned`, `added`, ...), the job totals
    /// and the metrics are owned by the scan/drain itself and are never produced by a stage.
    pub fn merge_job_counters(&mut self, job: &IngestStats) {
        self.thumbs_generated += job.thumbs_generated;
        self.embeddings_computed += job.embeddings_computed;
        self.keyframes_deduplicated += job.keyframes_deduplicated;
        self.ocr_frames_processed += job.ocr_frames_processed;
        self.ocr_frames_skipped_phash += job.ocr_frames_skipped_phash;
        self.video_frames_failed += job.video_frames_failed;
        self.transcript_segments_written += job.transcript_segments_written;
        self.faces_detected += job.faces_detected;
        self.captions_generated += job.captions_generated;
        self.tags_written += job.tags_written;
    }

    /// Records one finished job in the per-class and per-stage metrics (F4.1).
    pub fn record_stage(
        &mut self,
        kind: &str,
        class: StageClass,
        outcome: StageOutcome,
        elapsed_ms: u64,
    ) {
        if let Some(entry) = self
            .class_stats
            .iter_mut()
            .find(|entry| entry.class == class)
        {
            entry.record(outcome, elapsed_ms);
        } else {
            let mut entry = StageClassStats::new(class);
            entry.record(outcome, elapsed_ms);
            self.class_stats.push(entry);
            self.class_stats.sort_by_key(|entry| entry.class);
        }

        if let Some(entry) = self.stage_stats.iter_mut().find(|entry| entry.kind == kind) {
            entry.record(outcome, elapsed_ms);
        } else {
            let mut entry = StageStats::new(kind, class);
            entry.record(outcome, elapsed_ms);
            self.stage_stats.push(entry);
            self.stage_stats.sort_by(|a, b| a.kind.cmp(&b.kind));
        }
    }

    /// One-line per-class summary used in the progress text (`fast 3/0/0 12ms · heavy ...`).
    pub fn class_metrics_label(&self) -> String {
        self.class_stats
            .iter()
            .filter(|entry| entry.executed + entry.skipped + entry.failed + entry.cancelled > 0)
            .map(|entry| {
                format!(
                    "{} {} {}ms",
                    entry.class.label(),
                    entry.counts_label(),
                    entry.elapsed_ms
                )
            })
            .collect::<Vec<_>>()
            .join(" · ")
    }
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
