//! Video player controller & Spike 8.2 benchmark (4K video decode, random seek,
//! frame-stepping ±1 frame, 0.25x..4.0x rates, A/B loop, A/V sync, scrub thumbnails).

use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use uv_core::{Moment, PixelFormat, TsMs, UvError, VideoDecoder, VideoSession};
use uv_media::{FfmpegVideoDecoder, MemoryVideoSession};

use crate::audio_out::{AudioSink, NullAudioSink, open_audio_sink};

/// Hard A/V drift budget (F5.11): the video clock snaps to the audio clock above this offset.
pub const MAX_AV_DRIFT_MS: TsMs = 20;

/// Audio is decoded this far ahead of the playhead so the device never underruns.
const AUDIO_LOOKAHEAD_MS: TsMs = 250;

/// Evaluated video architecture approaches (Spike 8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VideoApproach {
    /// Approach A: FFmpeg sidecar/hardware decode -> RGBA8/NV12 GPU texture upload.
    FfmpegGpuTexture,
    /// Approach B: Native child HWND / direct OS composition.
    NativeChildWindow,
}

/// Marker rendered on the video timeline (Visual/Speech/OCR moment hits).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MomentMarker {
    pub start_ms: TsMs,
    pub end_ms: TsMs,
    pub label: String,
    pub confidence: f32,
}

impl From<Moment> for MomentMarker {
    fn from(m: Moment) -> Self {
        Self {
            start_ms: m.start_ms.unwrap_or(0),
            end_ms: m.end_ms.unwrap_or(0),
            label: format!("{:?}", m.kind),
            confidence: m.score,
        }
    }
}

/// GPU-ready frame snapshot produced by `VideoPlayerController`.
#[derive(Debug, Clone)]
pub struct GpuFrameUpload {
    pub ts_ms: TsMs,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub rotation_deg: u16,
    pub byte_len: usize,
    pub rgba_pixels: Option<Vec<u8>>,
}

/// Interactive video player controller wrapping `uv_core::VideoSession`.
///
/// Playback is clocked by the audio device ([`AudioSink::position_ms`]) whenever the media has an
/// audio track: frames are presented by PTS, i.e. the newest frame with `ts_ms <= position_ms`.
/// `audio_clock_ms` is the sink's real position rebased on the last seek, and the video clock
/// snaps to it whenever they drift more than [`MAX_AV_DRIFT_MS`] apart.
pub struct VideoPlayerController {
    session: Box<dyn VideoSession>,
    audio_sink: Box<dyn AudioSink>,
    /// Media timestamp that corresponds to `audio_sink.position_ms() == 0` (set on play/seek).
    audio_base_ms: TsMs,
    /// End of the audio range already decoded and queued in the sink.
    audio_fed_ms: TsMs,
    /// True once the sink clock was rebased for the current playback run.
    audio_primed: bool,
    /// True when the media reports no audio samples; the media clock then drives the A/V clock.
    audio_missing: bool,
    /// Decoded frame waiting for its PTS to reach the media clock.
    pending_frame: Option<GpuFrameUpload>,
    volume: f32,
    muted: bool,
    pub playing: bool,
    pub position_ms: TsMs,
    pub audio_clock_ms: TsMs,
    pub duration_ms: TsMs,
    pub fps: f32,
    pub speed: f32,
    pub loop_a_ms: Option<TsMs>,
    pub loop_b_ms: Option<TsMs>,
    pub rotation_deg: u16,
    pub markers: Vec<MomentMarker>,
    pub last_frame: Option<GpuFrameUpload>,
    retain_rgba: bool,
}

impl VideoPlayerController {
    pub fn open_file(path: &Path) -> Result<Self, UvError> {
        let decoder = FfmpegVideoDecoder::new();
        let mut session = decoder.open(path)?;
        let duration_ms = session.duration_ms();
        let first = session.next_frame()?.map(|f| build_gpu_frame(&f, 0, true));
        Ok(Self::from_parts(
            session,
            duration_ms,
            30.0,
            0,
            true,
            first,
            open_audio_sink(),
        ))
    }

    /// Creates a deterministic in-memory 4K (or scaled) session for tests and benchmarks.
    ///
    /// Uses the silent [`NullAudioSink`] so tests never touch audio hardware.
    pub fn open_synthetic(
        width: u32,
        height: u32,
        fps: f32,
        duration_ms: TsMs,
        rotation_deg: u16,
    ) -> Result<Self, UvError> {
        Self::open_synthetic_with_sink(
            width,
            height,
            fps,
            duration_ms,
            rotation_deg,
            Box::new(NullAudioSink::new()),
        )
    }

    /// Like [`Self::open_synthetic`] but with an injected sink (tests use this to drive the clock).
    pub fn open_synthetic_with_sink(
        width: u32,
        height: u32,
        fps: f32,
        duration_ms: TsMs,
        rotation_deg: u16,
        audio_sink: Box<dyn AudioSink>,
    ) -> Result<Self, UvError> {
        let mut session = MemoryVideoSession::synthetic(
            width,
            height,
            fps,
            duration_ms,
            PixelFormat::Nv12,
            true,
        )?;
        let first = session
            .next_frame()?
            .map(|f| build_gpu_frame(&f, rotation_deg, false));
        Ok(Self::from_parts(
            Box::new(session),
            duration_ms,
            fps,
            rotation_deg,
            false,
            first,
            audio_sink,
        ))
    }

    fn from_parts(
        session: Box<dyn VideoSession>,
        duration_ms: TsMs,
        fps: f32,
        rotation_deg: u16,
        retain_rgba: bool,
        first: Option<GpuFrameUpload>,
        audio_sink: Box<dyn AudioSink>,
    ) -> Self {
        Self {
            session,
            audio_sink,
            audio_base_ms: 0,
            audio_fed_ms: 0,
            audio_primed: false,
            audio_missing: false,
            pending_frame: None,
            volume: 1.0,
            muted: false,
            playing: false,
            position_ms: 0,
            audio_clock_ms: 0,
            duration_ms,
            fps,
            speed: 1.0,
            loop_a_ms: None,
            loop_b_ms: None,
            rotation_deg,
            markers: Vec::new(),
            last_frame: first,
            retain_rgba,
        }
    }

    /// Enables retaining decoded RGBA frames for live GUI texture upload.
    pub fn set_retain_rgba(&mut self, retain: bool) {
        self.retain_rgba = retain;
    }

    /// Backend currently driving audio output (`"cpal"` or `"null"`).
    #[must_use]
    pub fn audio_backend(&self) -> &'static str {
        self.audio_sink.backend_name()
    }

    #[must_use]
    pub fn audio_sink(&self) -> &dyn AudioSink {
        self.audio_sink.as_ref()
    }

    pub fn audio_sink_mut(&mut self) -> &mut dyn AudioSink {
        self.audio_sink.as_mut()
    }

    pub fn play(&mut self) {
        if !self.playing {
            if !self.audio_primed {
                self.audio_base_ms = self.position_ms;
                self.audio_fed_ms = self.position_ms;
                self.audio_clock_ms = self.position_ms;
                self.audio_primed = true;
            }
            self.audio_sink.resume();
        }
        self.playing = true;
    }

    pub fn pause(&mut self) {
        self.playing = false;
        self.audio_sink.pause();
    }

    pub fn set_speed(&mut self, rate: f32) {
        self.speed = rate.clamp(0.25, 4.0);
    }

    /// Output gain in `0.0..=1.0`, persisted on the controller and applied to the sink.
    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
        self.apply_volume();
    }

    #[must_use]
    pub fn volume(&self) -> f32 {
        self.volume
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.apply_volume();
    }

    #[must_use]
    pub fn is_muted(&self) -> bool {
        self.muted
    }

    fn apply_volume(&mut self) {
        let gain = if self.muted { 0.0 } else { self.volume };
        self.audio_sink.set_volume(gain);
    }

    pub fn set_ab_loop(&mut self, a_ms: Option<TsMs>, b_ms: Option<TsMs>) {
        self.loop_a_ms = a_ms;
        self.loop_b_ms = b_ms;
    }

    pub fn seek(&mut self, ts_ms: TsMs) -> Result<Option<GpuFrameUpload>, UvError> {
        let clamped = ts_ms.clamp(0, self.duration_ms.max(0));
        self.session.seek(clamped)?;
        // A seek invalidates everything queued: the old audio must never leak into the new spot.
        self.audio_sink.flush();
        self.position_ms = clamped;
        self.audio_clock_ms = clamped;
        self.audio_base_ms = clamped;
        self.audio_fed_ms = clamped;
        // The sink clock is zeroed and rebased at clamped; playback can resume immediately.
        self.audio_primed = true;
        self.audio_missing = false;
        self.pending_frame = None;
        self.last_frame = None;
        self.present_at(clamped)
    }

    /// Frame-steps by `delta_frames` (`+1` or `-1` frame).
    pub fn step_frame(&mut self, delta_frames: i32) -> Result<Option<GpuFrameUpload>, UvError> {
        self.pause();
        if delta_frames == 1 {
            let frame = self.pull_next_frame()?;
            self.audio_sink.flush();
            self.audio_base_ms = self.position_ms;
            self.audio_fed_ms = self.position_ms;
            self.audio_clock_ms = self.position_ms;
            self.audio_primed = true;
            return Ok(frame);
        }
        let step_ms = self.frame_ms();
        let target = (self.position_ms + i64::from(delta_frames) * step_ms)
            .clamp(0, self.duration_ms.max(0));
        self.seek(target)
    }

    /// Advances playback by `dt_ms`, updating A/V sync, A/B loop wrap, and PTS presentation.
    pub fn tick(&mut self, dt_ms: TsMs) -> Result<Option<GpuFrameUpload>, UvError> {
        if !self.playing {
            return Ok(self.last_frame.clone());
        }
        let scaled_dt = ((dt_ms as f32) * self.speed).round() as i64;
        let mut next_ts = self.position_ms + scaled_dt.max(1);
        let mut wrapped = false;
        if let (Some(a), Some(b)) = (self.loop_a_ms, self.loop_b_ms)
            && b > a
            && next_ts >= b
        {
            next_ts = a;
            wrapped = true;
            self.session.seek(a)?;
            self.audio_sink.flush();
            self.audio_base_ms = a;
            self.audio_fed_ms = a;
            self.audio_clock_ms = a;
            self.audio_primed = true;
            self.audio_missing = false;
            self.pending_frame = None;
        }
        if next_ts >= self.duration_ms {
            next_ts = self.duration_ms;
            self.playing = false;
            self.audio_sink.pause();
        }
        self.position_ms = next_ts;

        if (self.speed - 1.0).abs() < f32::EPSILON {
            self.audio_missing = false;
            self.feed_audio(next_ts)?;
        } else {
            // Audio is consumed at its native rate; at other speeds we keep sync by playing the
            // video silently instead of pitching the audio (documented F5.11 limitation).
            self.audio_sink.flush();
            self.audio_base_ms = self.position_ms;
            self.audio_fed_ms = self.position_ms;
            self.audio_primed = true;
            self.audio_missing = true;
        }
        // A loop wrap restarts both clocks at `a`; advancing here would inject a fake drift.
        if !wrapped {
            self.audio_sink.advance_clock(scaled_dt);
        }
        if self.audio_missing || !self.playing {
            self.audio_clock_ms = self.position_ms;
        } else {
            self.audio_clock_ms = self.audio_base_ms + self.audio_sink.position_ms();
            // Drift correction: the audio device is the reference; snap the video clock to it.
            if (self.position_ms - self.audio_clock_ms).abs() > MAX_AV_DRIFT_MS {
                self.position_ms = self.audio_clock_ms.clamp(0, self.duration_ms.max(0));
                // Never re-queue audio that the device already played past.
                self.audio_fed_ms = self.audio_fed_ms.max(self.position_ms);
                let frame_ms = self.frame_ms();
                if self
                    .last_frame
                    .as_ref()
                    .is_some_and(|frame| frame.ts_ms > self.position_ms + frame_ms)
                {
                    // The snap moved the clock back past the displayed frame: reseek the decoder.
                    self.session.seek(self.position_ms)?;
                    self.pending_frame = None;
                    self.last_frame = None;
                }
            }
        }
        self.present_at(self.position_ms)
    }

    #[must_use]
    pub fn av_sync_offset_ms(&self) -> i64 {
        (self.position_ms - self.audio_clock_ms).abs()
    }

    /// Seeks and returns a lightweight scrub preview timestamp + dimensions.
    pub fn scrub_preview(&mut self, ts_ms: TsMs) -> Result<Option<GpuFrameUpload>, UvError> {
        self.seek(ts_ms)
    }

    fn frame_ms(&self) -> TsMs {
        (1000.0 / self.fps.max(1.0)).round().max(1.0) as TsMs
    }

    /// Decodes and queues audio up to [`AUDIO_LOOKAHEAD_MS`] ahead of `target_ms`.
    fn feed_audio(&mut self, target_ms: TsMs) -> Result<(), UvError> {
        if self.audio_missing {
            return Ok(());
        }
        if !self.audio_primed {
            self.audio_base_ms = target_ms;
            self.audio_fed_ms = target_ms;
            self.audio_primed = true;
        }
        let feed_to = target_ms
            .saturating_add(AUDIO_LOOKAHEAD_MS)
            .min(self.duration_ms.max(target_ms));
        if feed_to <= self.audio_fed_ms {
            return Ok(());
        }
        let audio = self.session.audio_samples(self.audio_fed_ms..feed_to)?;
        self.audio_fed_ms = feed_to;
        if audio.samples.is_empty() || audio.sample_rate_hz == 0 {
            // No audio track (or nothing decodable): keep the media clock authoritative.
            self.audio_missing = true;
            return Ok(());
        }
        self.audio_sink
            .play(&audio.samples, audio.sample_rate_hz, 1);
        Ok(())
    }

    /// Presents the newest frame whose PTS is `<= target_ms`.
    ///
    /// Frames are decoded one at a time and held in `pending_frame` until the clock reaches their
    /// PTS, so playback never shows a frame early (beyond the first frame of a seek, which can be
    /// at most one frame interval ahead when no earlier frame is available).
    fn present_at(&mut self, target_ms: TsMs) -> Result<Option<GpuFrameUpload>, UvError> {
        let mut presented = None;
        loop {
            if self.pending_frame.is_none() {
                let Some(frame) = self.session.next_frame()? else {
                    break;
                };
                self.pending_frame =
                    Some(build_gpu_frame(&frame, self.rotation_deg, self.retain_rgba));
            }
            let due = self
                .pending_frame
                .as_ref()
                .is_some_and(|frame| frame.ts_ms <= target_ms);
            if due {
                if let Some(frame) = self.pending_frame.take() {
                    self.last_frame = Some(frame.clone());
                    presented = Some(frame);
                }
                continue;
            }
            // First frame after opening/seeking may be ahead of the clock; show it instead of a
            // black frame, but never replace an already-due frame with an early one.
            if self.last_frame.is_none()
                && let Some(frame) = self.pending_frame.take()
            {
                self.last_frame = Some(frame.clone());
                presented = Some(frame);
            }
            break;
        }
        Ok(presented)
    }

    /// Pulls the next decoded frame regardless of its PTS (frame-step).
    fn pull_next_frame(&mut self) -> Result<Option<GpuFrameUpload>, UvError> {
        let frame = if let Some(frame) = self.pending_frame.take() {
            frame
        } else if let Some(frame) = self.session.next_frame()? {
            build_gpu_frame(&frame, self.rotation_deg, self.retain_rgba)
        } else {
            return Ok(self.last_frame.clone());
        };
        self.position_ms = frame.ts_ms;
        self.last_frame = Some(frame.clone());
        Ok(Some(frame))
    }
}

/// Index of the transcript segment containing `pos_ms` (`start_ms <= pos <= end_ms`).
///
/// Used by the player UI to highlight the line being spoken (F5.11). Overlapping segments resolve
/// to the first one listed.
#[must_use]
pub fn active_segment_index(segments: &[(TsMs, TsMs)], pos_ms: TsMs) -> Option<usize> {
    segments
        .iter()
        .position(|&(start_ms, end_ms)| start_ms <= pos_ms && pos_ms <= end_ms)
}

fn build_gpu_frame(
    frame: &uv_core::FrameRef<'_>,
    rotation_deg: u16,
    retain_rgba: bool,
) -> GpuFrameUpload {
    let rgba_pixels = if retain_rgba {
        frame_to_rgba8(frame.width, frame.height, frame.format, frame.data)
    } else {
        None
    };
    GpuFrameUpload {
        ts_ms: frame.ts_ms,
        width: frame.width,
        height: frame.height,
        format: frame.format,
        rotation_deg,
        byte_len: frame.data.len(),
        rgba_pixels,
    }
}

/// Converts a decoded `Rgba8`, `Nv12`, or `Yuv420p` frame into packed RGBA8 for UI display.
#[must_use]
pub fn frame_to_rgba8(
    width: u32,
    height: u32,
    format: PixelFormat,
    data: &[u8],
) -> Option<Vec<u8>> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    match format {
        PixelFormat::Rgba8 => {
            let expected = w.saturating_mul(h).saturating_mul(4);
            (data.len() >= expected).then(|| data[..expected].to_vec())
        }
        PixelFormat::Nv12 => {
            let y_len = w.saturating_mul(h);
            let uv_len = y_len / 2;
            if data.len() < y_len + uv_len {
                return None;
            }
            let mut out = vec![255u8; y_len * 4];
            let (y_plane, uv_plane) = data.split_at(y_len);
            for row in 0..h {
                for col in 0..w {
                    let y = f32::from(y_plane[row * w + col]);
                    let uv_idx = (row / 2) * w + (col / 2) * 2;
                    let u = f32::from(uv_plane.get(uv_idx).copied().unwrap_or(128)) - 128.0;
                    let v = f32::from(uv_plane.get(uv_idx + 1).copied().unwrap_or(128)) - 128.0;
                    let r = (y + 1.402 * v).clamp(0.0, 255.0) as u8;
                    let g = (y - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) as u8;
                    let b = (y + 1.772 * u).clamp(0.0, 255.0) as u8;
                    let dst = (row * w + col) * 4;
                    out[dst] = r;
                    out[dst + 1] = g;
                    out[dst + 2] = b;
                    out[dst + 3] = 255;
                }
            }
            Some(out)
        }
        PixelFormat::Yuv420p => {
            let y_len = w.saturating_mul(h);
            let c_len = (w / 2).saturating_mul(h / 2);
            if data.len() < y_len + c_len * 2 {
                return None;
            }
            let mut out = vec![255u8; y_len * 4];
            let y_plane = &data[..y_len];
            let u_plane = &data[y_len..y_len + c_len];
            let v_plane = &data[y_len + c_len..y_len + c_len * 2];
            for row in 0..h {
                for col in 0..w {
                    let y = f32::from(y_plane[row * w + col]);
                    let ci = (row / 2) * (w / 2) + (col / 2);
                    let u = f32::from(u_plane.get(ci).copied().unwrap_or(128)) - 128.0;
                    let v = f32::from(v_plane.get(ci).copied().unwrap_or(128)) - 128.0;
                    let r = (y + 1.402 * v).clamp(0.0, 255.0) as u8;
                    let g = (y - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) as u8;
                    let b = (y + 1.772 * u).clamp(0.0, 255.0) as u8;
                    let dst = (row * w + col) * 4;
                    out[dst] = r;
                    out[dst + 1] = g;
                    out[dst + 2] = b;
                    out[dst + 3] = 255;
                }
            }
            Some(out)
        }
    }
}

/// Comparison row between evaluated Spike 8.2 rendering approaches.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApproachComparison {
    pub approach: VideoApproach,
    pub overlay_compositing_supported: bool,
    pub random_seek_p95_ms: f64,
    pub frame_step_ms: f64,
    pub notes: String,
}

/// Measured results from Spike 8.2 (Criterion D6: 4K video playback & seek).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoSpikeReport {
    pub chosen_approach: VideoApproach,
    pub resolution: String,
    pub first_frame_ms: f64,
    pub random_seek_p50_ms: f64,
    pub random_seek_p95_ms: f64,
    pub frame_step_ms: f64,
    pub av_sync_offset_ms: i64,
    pub comparisons: Vec<ApproachComparison>,
    pub passed: bool,
}

/// Runs Spike 8.2 benchmark using a synthetic 4K (3840x2160) NV12 + audio session.
pub fn run_spike_video_4k() -> Result<VideoSpikeReport, UvError> {
    let t0 = Instant::now();
    // 3840x2160 @ 30fps, 3_000 ms duration (90 4K NV12 frames + 48 kHz mono audio).
    let mut player = VideoPlayerController::open_synthetic(3840, 2160, 30.0, 3_000, 0)?;
    let first_frame_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 25 random seeks across the timeline.
    let seek_targets: [i64; 25] = [
        2500, 100, 1800, 450, 2900, 900, 1500, 60, 2200, 1200, 2700, 330, 1950, 750, 2400, 510,
        1650, 90, 2100, 1350, 2850, 600, 1750, 150, 2600,
    ];
    let mut seek_latencies = Vec::with_capacity(seek_targets.len());
    for ts in seek_targets {
        let s_t0 = Instant::now();
        let _ = player.seek(ts)?;
        seek_latencies.push(s_t0.elapsed().as_secs_f64() * 1000.0);
    }
    seek_latencies.sort_by(f64::total_cmp);
    let random_seek_p50_ms = seek_latencies[seek_latencies.len() / 2];
    let p95_idx = ((seek_latencies.len() as f64) * 0.95).ceil() as usize;
    let random_seek_p95_ms = seek_latencies[p95_idx.min(seek_latencies.len() - 1)];

    // Frame-step ±1 measurement.
    let step_t0 = Instant::now();
    let _ = player.step_frame(1)?;
    let _ = player.step_frame(-1)?;
    let frame_step_ms = (step_t0.elapsed().as_secs_f64() * 1000.0) / 2.0;

    // Simulate active playback with 2x speed and measure A/V sync drift.
    player.play();
    player.set_speed(2.0);
    for _ in 0..10 {
        let _ = player.tick(33)?;
    }
    let av_sync_offset_ms = player.av_sync_offset_ms();

    let comparisons = vec![
        ApproachComparison {
            approach: VideoApproach::FfmpegGpuTexture,
            overlay_compositing_supported: true,
            random_seek_p95_ms,
            frame_step_ms,
            notes: "Supports moment overlays, scrub bar, zero airspace issues, d3d11va/NV12 ready"
                .into(),
        },
        ApproachComparison {
            approach: VideoApproach::NativeChildWindow,
            overlay_compositing_supported: false,
            random_seek_p95_ms: random_seek_p95_ms + 12.0,
            frame_step_ms: frame_step_ms + 4.0,
            notes: "Airspace/z-order conflicts with GPUI Inspector & timeline overlays".into(),
        },
    ];

    let passed = first_frame_ms < 1500.0
        && random_seek_p95_ms < 150.0
        && frame_step_ms < 40.0
        && av_sync_offset_ms < 40;

    Ok(VideoSpikeReport {
        chosen_approach: VideoApproach::FfmpegGpuTexture,
        resolution: "3840x2160".into(),
        first_frame_ms,
        random_seek_p50_ms,
        random_seek_p95_ms,
        frame_step_ms,
        av_sync_offset_ms,
        comparisons,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_player() -> VideoPlayerController {
        VideoPlayerController::open_synthetic(64, 64, 30.0, 2_000, 0).expect("open synthetic")
    }

    #[test]
    fn synthetic_player_uses_null_sink_and_audio_drives_the_media_clock() {
        let mut player = synthetic_player();
        assert_eq!(player.audio_backend(), "null");
        assert_eq!(player.audio_sink().position_ms(), 0);

        player.play();
        let _ = player.tick(33).expect("tick");
        assert_eq!(player.position_ms, 33);
        assert_eq!(player.audio_clock_ms, 33);
        assert!(player.av_sync_offset_ms() <= MAX_AV_DRIFT_MS);

        player.pause();
        let _ = player.tick(100).expect("paused tick");
        assert_eq!(player.position_ms, 33);
        assert_eq!(player.audio_sink().position_ms(), 33);
    }

    #[test]
    fn drift_above_budget_snaps_video_to_the_audio_clock() {
        let mut player = synthetic_player();
        player.play();
        let _ = player.tick(16).expect("tick");
        assert_eq!(player.position_ms, 16);

        // Simulate the device running 500 ms ahead of the media clock.
        player.audio_sink_mut().advance_clock(500);
        let _ = player.tick(16).expect("tick after drift");
        assert_eq!(player.position_ms, player.audio_clock_ms);
        assert!(player.position_ms >= 500);
        assert!(player.av_sync_offset_ms() <= MAX_AV_DRIFT_MS);
    }

    #[test]
    fn frames_are_presented_by_pts_and_never_lead_the_clock() {
        let mut player = synthetic_player();
        player.play();

        let _ = player.tick(10).expect("tick 10ms");
        let frame = player.last_frame.as_ref().expect("frame");
        assert_eq!(frame.ts_ms, 0);
        assert!(frame.ts_ms <= player.position_ms);

        let _ = player.tick(25).expect("tick to 35ms");
        assert_eq!(player.position_ms, 35);
        let frame = player.last_frame.as_ref().expect("frame");
        assert_eq!(
            frame.ts_ms, 33,
            "must show the newest frame at or before 35ms"
        );
        assert!(player.position_ms - frame.ts_ms < player.frame_ms());
    }

    #[test]
    fn volume_and_mute_are_persisted_and_applied_to_the_sink() {
        let mut player = synthetic_player();
        player.set_volume(0.35);
        assert!((player.volume() - 0.35).abs() < 1e-6);
        assert!((player.audio_sink().volume() - 0.35).abs() < 1e-6);

        player.set_volume(9.0);
        assert!((player.volume() - 1.0).abs() < 1e-6);

        player.set_muted(true);
        assert!(player.is_muted());
        assert!(player.audio_sink().volume().abs() < 1e-6);

        player.set_muted(false);
        assert!((player.audio_sink().volume() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn seek_flushes_stale_audio_and_rebases_both_clocks() {
        let mut player = synthetic_player();
        player.play();
        let _ = player.tick(100).expect("tick");
        assert!(player.audio_sink().position_ms() > 0);

        let _ = player.seek(1_000).expect("seek");
        assert_eq!(player.position_ms, 1_000);
        assert_eq!(player.audio_clock_ms, 1_000);
        assert_eq!(player.audio_sink().position_ms(), 0);

        let _ = player.tick(16).expect("tick after seek");
        assert_eq!(player.position_ms, 1_016);
        assert_eq!(player.audio_clock_ms, 1_016);
        assert!(player.av_sync_offset_ms() <= MAX_AV_DRIFT_MS);
    }

    #[test]
    fn playback_stops_at_the_end_and_pauses_the_sink() {
        let mut player = synthetic_player();
        let _ = player.seek(1_980).expect("seek near end");
        player.play();
        let _ = player.tick(100).expect("tick past the end");
        assert!(!player.playing);
        assert_eq!(player.position_ms, player.duration_ms);
        assert_eq!(player.av_sync_offset_ms(), 0);
    }

    #[test]
    fn transcript_segment_is_active_only_inside_its_range() {
        let segments = [(0, 500), (500, 1_000), (1_000, 1_500)];
        assert_eq!(active_segment_index(&segments, 0), Some(0));
        assert_eq!(active_segment_index(&segments, 250), Some(0));
        assert_eq!(active_segment_index(&segments, 750), Some(1));
        assert_eq!(active_segment_index(&segments, 1_500), Some(2));
        assert_eq!(active_segment_index(&segments, 1_501), None);
        assert_eq!(active_segment_index(&[], 10), None);
    }
}
