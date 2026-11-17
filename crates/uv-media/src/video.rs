use std::io::{BufReader, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uv_core::{
    AudioSamples, FrameRef, MediaInfo, MediaProbe, PixelFormat, RgbaImage, TsMs, UvError,
    VideoDecoder, VideoSession,
};

use crate::probe::{DefaultMediaProbe, find_binary_in_path};

/// Default mono sample rate expected by VAD, ASR, and audio embedding stages.
pub const DEFAULT_AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;

/// Configuration for [`FfmpegVideoDecoder`].
#[derive(Clone, Debug)]
pub struct VideoDecoderConfig {
    pub ffmpeg_path: Option<PathBuf>,
    pub ffprobe_path: Option<PathBuf>,
    pub prefer_hwaccel_d3d11va: bool,
    pub output_format: PixelFormat,
}

impl Default for VideoDecoderConfig {
    fn default() -> Self {
        Self {
            ffmpeg_path: find_binary_in_path("ffmpeg"),
            ffprobe_path: find_binary_in_path("ffprobe"),
            prefer_hwaccel_d3d11va: true,
            output_format: PixelFormat::Rgba8,
        }
    }
}

/// Owned decoded video frame stored in an in-memory session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedFrame {
    pub ts_ms: TsMs,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub data: Vec<u8>,
    pub stride: usize,
}

/// Video decoder backed by FFmpeg sidecar (with `d3d11va` hardware decode when available)
/// and deterministic in-memory fallback for environments without FFmpeg.
#[derive(Clone, Debug)]
pub struct FfmpegVideoDecoder {
    config: VideoDecoderConfig,
    /// Number of FFmpeg extraction processes spawned by [`Self::extract_frames_at`].
    extraction_spawns: Arc<AtomicU64>,
}

impl Default for FfmpegVideoDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FfmpegVideoDecoder {
    /// Creates a decoder that auto-discovers `ffmpeg`/`ffprobe` and prefers `d3d11va`.
    pub fn new() -> Self {
        Self {
            config: VideoDecoderConfig::default(),
            extraction_spawns: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Creates a decoder with custom configuration.
    pub fn with_config(config: VideoDecoderConfig) -> Self {
        Self {
            config,
            extraction_spawns: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns whether `d3d11va` hardware acceleration is preferred.
    pub fn is_hwaccel_preferred(&self) -> bool {
        self.config.prefer_hwaccel_d3d11va
    }

    /// Returns the configured `ffmpeg` binary path, if any.
    pub fn ffmpeg_path(&self) -> Option<&Path> {
        self.config.ffmpeg_path.as_deref()
    }

    /// Number of FFmpeg frame-extraction processes spawned so far.
    ///
    /// Exposed for diagnostics and tests: [`Self::extract_frames_at`] must decode every requested
    /// timestamp with a single process (plus at most one software retry when hardware decode is
    /// distrusted). Single-frame hardware cross-checks are not counted.
    pub fn extraction_spawn_count(&self) -> u64 {
        self.extraction_spawns.load(Ordering::Relaxed)
    }

    /// Builds the FFmpeg CLI arguments for decoding raw frames starting at `start_ms`.
    pub fn build_ffmpeg_decode_args(
        &self,
        path: &Path,
        start_ms: TsMs,
        use_hwaccel: bool,
    ) -> Vec<String> {
        build_decode_args(
            path,
            start_ms,
            use_hwaccel && self.config.prefer_hwaccel_d3d11va,
            self.config.output_format,
        )
    }

    /// Decodes every requested timestamp with a single FFmpeg process (F4.3).
    ///
    /// FFmpeg keeps the frame nearest to each timestamp with `select=between(t, ts-ε, ts+ε)`
    /// windows (ε is half a frame interval plus 1 ms) and `-fps_mode passthrough`, so the default
    /// sync mode neither duplicates nor drops frames. Frames are read one at a time from the
    /// rawvideo pipe and only the selected frames are kept in memory — never the whole clip.
    ///
    /// Each emitted frame is assigned to the requested timestamp it is closest to. The mapping
    /// error is bounded by half a frame interval, i.e. at most one 30 fps frame (33 ms) for clips
    /// at 30 fps or faster. A timestamp past the end of the clip yields `None`; negative
    /// timestamps are clamped to zero.
    ///
    /// Hardware decode (`d3d11va`) is cross-checked against a software decode of the first
    /// extracted frame (F3.13). When they disagree, the whole extraction is redone once in
    /// software and the software frames are returned.
    pub fn extract_frames_at(
        &self,
        path: &Path,
        timestamps: &[TsMs],
    ) -> Result<Vec<Option<RgbaImage>>, UvError> {
        if !path.is_file() {
            return Err(UvError::StaleAsset(format!(
                "video file not found: {}",
                path.display()
            )));
        }
        if timestamps.is_empty() {
            return Ok(Vec::new());
        }
        let Some(ffmpeg) = self.config.ffmpeg_path.clone() else {
            return Err(UvError::Media(
                "ffmpeg binary not available for frame extraction".to_owned(),
            ));
        };

        let probe = DefaultMediaProbe::with_ffprobe(self.config.ffprobe_path.clone());
        let info = probe.probe(path)?;
        let width = info.width.unwrap_or(0);
        let height = info.height.unwrap_or(0);
        if width == 0 || height == 0 {
            return Err(UvError::Media(format!(
                "video has zero dimensions: {}",
                path.display()
            )));
        }
        let fps = info
            .fps
            .filter(|&f| f.is_finite() && f > 0.0)
            .unwrap_or(30.0);
        let request = ExtractRequest {
            ffmpeg: &ffmpeg,
            path,
            width,
            height,
            fps,
            duration_ms: info.duration_ms.unwrap_or(0).max(0),
        };

        if self.config.prefer_hwaccel_d3d11va {
            match self.run_extract_pass(&request, timestamps, true) {
                Ok(pass) => {
                    if self.hardware_extraction_matches_software(&request, &pass)? {
                        return Ok(pass.frames);
                    }
                    tracing::debug!(
                        path = %path.display(),
                        "d3d11va keyframe extraction disagreed with software decode; retrying in software"
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        path = %path.display(),
                        error = %err,
                        "d3d11va keyframe extraction failed; retrying in software"
                    );
                }
            }
        }

        Ok(self.run_extract_pass(&request, timestamps, false)?.frames)
    }

    /// Runs one FFmpeg extraction pass and maps the emitted frames back to `timestamps`.
    fn run_extract_pass(
        &self,
        request: &ExtractRequest<'_>,
        timestamps: &[TsMs],
        use_hwaccel: bool,
    ) -> Result<ExtractPass, UvError> {
        let ExtractRequest {
            ffmpeg,
            path,
            width,
            height,
            fps,
            duration_ms,
        } = *request;
        let frame_bytes = width as usize * height as usize * 4;
        let epsilon_s = 0.5 / f64::from(fps) + 0.001;

        let mut windows: Vec<Option<(f64, f64)>> = Vec::with_capacity(timestamps.len());
        let mut terms: Vec<String> = Vec::new();
        for &ts in timestamps {
            if duration_ms > 0 && ts > duration_ms {
                windows.push(None);
                continue;
            }
            let center = ts.max(0) as f64 / 1000.0;
            let start = (center - epsilon_s).max(0.0);
            let end = center + epsilon_s;
            windows.push(Some((start, end)));
            terms.push(format!("between(t\\,{start:.6}\\,{end:.6})"));
        }

        if terms.is_empty() {
            return Ok(ExtractPass {
                frames: vec![None; timestamps.len()],
                first_pts_ms: None,
            });
        }

        let filter = format!("setpts=PTS-STARTPTS,select={},showinfo", terms.join("+"));
        let mut args: Vec<String> = vec!["-v".to_owned(), "info".to_owned()];
        if use_hwaccel {
            args.push("-hwaccel".to_owned());
            args.push("d3d11va".to_owned());
        }
        args.push("-i".to_owned());
        args.push(path.to_string_lossy().into_owned());
        args.extend([
            "-an".to_owned(),
            "-sn".to_owned(),
            "-vf".to_owned(),
            filter,
            "-fps_mode".to_owned(),
            "passthrough".to_owned(),
            "-f".to_owned(),
            "rawvideo".to_owned(),
            "-pix_fmt".to_owned(),
            "rgba".to_owned(),
            "pipe:1".to_owned(),
        ]);

        self.extraction_spawns.fetch_add(1, Ordering::Relaxed);
        let mut child = KillOnDrop(
            Command::new(ffmpeg)
                .args(&args)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?,
        );
        let stdout = child
            .0
            .stdout
            .take()
            .ok_or_else(|| UvError::Media("failed to capture ffmpeg stdout pipe".to_owned()))?;
        let stderr = child
            .0
            .stderr
            .take()
            .ok_or_else(|| UvError::Media("failed to capture ffmpeg stderr pipe".to_owned()))?;

        // `showinfo` logs one `pts_time:` line per selected frame. Drain stderr on a thread so a
        // long clip cannot deadlock on a full stderr pipe while we are reading stdout.
        let stderr_handle = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = BufReader::new(stderr).read_to_string(&mut text);
            crate::scene::parse_showinfo_pts_ms(&text)
        });

        let cap = timestamps.len().saturating_mul(2).saturating_add(4);
        let mut raw_frames: Vec<Vec<u8>> = Vec::new();
        let mut reader = BufReader::with_capacity(frame_bytes.max(64 * 1024), stdout);
        let mut buf = vec![0u8; frame_bytes];
        loop {
            if raw_frames.len() >= cap {
                // Defensive bound: never hold more than ~2 frames per request.
                let _ = child.0.kill();
                break;
            }
            if !read_exact_or_eof(&mut reader, &mut buf)? {
                break;
            }
            raw_frames.push(buf.clone());
        }
        drop(reader);
        let status = child.0.wait()?;
        let pts_ms = stderr_handle.join().unwrap_or_default();

        if raw_frames.is_empty() {
            if status.success() {
                return Ok(ExtractPass {
                    frames: vec![None; timestamps.len()],
                    first_pts_ms: None,
                });
            }
            return Err(UvError::Media(format!(
                "ffmpeg frame extraction failed for {} (status {:?})",
                path.display(),
                status.code()
            )));
        }
        if !status.success() {
            return Err(UvError::Media(format!(
                "ffmpeg frame extraction failed for {} after {} frame(s) (status {:?})",
                path.display(),
                raw_frames.len(),
                status.code()
            )));
        }
        if pts_ms.len() != raw_frames.len() {
            return Err(UvError::Media(format!(
                "ffmpeg emitted {} frame(s) but {} timestamp(s) for {}",
                raw_frames.len(),
                pts_ms.len(),
                path.display()
            )));
        }

        let tolerance_ms = ((1000.0 / f64::from(fps)).round() as TsMs).max(34);
        let mut frames: Vec<Option<RgbaImage>> = Vec::with_capacity(timestamps.len());
        let mut first_pts_ms: Option<TsMs> = None;
        for (idx, window) in windows.iter().enumerate() {
            if window.is_none() {
                frames.push(None);
                continue;
            }
            let ts = timestamps[idx].max(0);
            let mut best: Option<(TsMs, usize)> = None;
            for (frame_idx, &pts) in pts_ms.iter().enumerate() {
                let distance = (pts - ts).abs();
                if distance <= tolerance_ms
                    && best.is_none_or(|(best_distance, _)| distance < best_distance)
                {
                    best = Some((distance, frame_idx));
                }
            }
            match best {
                Some((_, frame_idx)) => {
                    if first_pts_ms.is_none() {
                        first_pts_ms = Some(pts_ms[frame_idx]);
                    }
                    frames.push(Some(rgba_image_from_raw(
                        width,
                        height,
                        &raw_frames[frame_idx],
                    )?));
                }
                None => frames.push(None),
            }
        }

        Ok(ExtractPass {
            frames,
            first_pts_ms,
        })
    }

    /// Cross-checks the first frame of a hardware extraction pass against a software decode of
    /// the same frame (F3.13). Returns `false` when the backends disagree enough to distrust
    /// hardware decode for this clip.
    fn hardware_extraction_matches_software(
        &self,
        request: &ExtractRequest<'_>,
        pass: &ExtractPass,
    ) -> Result<bool, UvError> {
        let Some(pts_ms) = pass.first_pts_ms else {
            return Ok(true);
        };
        let Some(hw) = pass.frames.iter().flatten().next() else {
            return Ok(true);
        };
        let Some(sw) = self.decode_single_frame_at(request, pts_ms)? else {
            // Cannot verify: keep hardware decode instead of paying software cost on a hunch.
            return Ok(true);
        };
        let Some(diff) = mean_abs_rgb_diff(&hw.data, &sw.data) else {
            return Ok(true);
        };
        Ok(diff <= HW_DECODE_PROBE_MAX_MEAN_DIFF)
    }

    /// Decodes the single frame at `pts_ms` in software, for hardware cross-checking.
    fn decode_single_frame_at(
        &self,
        request: &ExtractRequest<'_>,
        pts_ms: TsMs,
    ) -> Result<Option<RgbaImage>, UvError> {
        let ExtractRequest {
            ffmpeg,
            path,
            width,
            height,
            ..
        } = *request;
        let center = pts_ms.max(0) as f64 / 1000.0;
        let start = (center - 0.001).max(0.0);
        let filter = format!(
            "setpts=PTS-STARTPTS,select=between(t\\,{start:.6}\\,{:.6})",
            center + 0.001
        );
        let output = Command::new(ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(path)
            .args([
                "-an",
                "-sn",
                "-vf",
                filter.as_str(),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()?;
        if !output.status.success() || output.stdout.is_empty() {
            return Ok(None);
        }
        Ok(rgba_image_from_raw(width, height, &output.stdout).ok())
    }
}

/// Immutable per-clip parameters shared by the batched extraction helpers.
struct ExtractRequest<'a> {
    ffmpeg: &'a Path,
    path: &'a Path,
    width: u32,
    height: u32,
    fps: f32,
    duration_ms: TsMs,
}

/// Result of one batched FFmpeg extraction pass.
struct ExtractPass {
    /// One entry per requested timestamp; `None` when FFmpeg emitted no frame for it.
    frames: Vec<Option<RgbaImage>>,
    /// Timestamp of the first extracted frame, used to cross-check hardware decode.
    first_pts_ms: Option<TsMs>,
}

/// Kills and reaps an FFmpeg child if it is dropped before it was waited on.
struct KillOnDrop(Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl VideoDecoder for FfmpegVideoDecoder {
    fn open(&self, path: &Path) -> Result<Box<dyn VideoSession>, UvError> {
        if !path.is_file() {
            return Err(UvError::StaleAsset(format!(
                "video file not found: {}",
                path.display()
            )));
        }

        let probe = DefaultMediaProbe::with_ffprobe(self.config.ffprobe_path.clone());
        let info = probe.probe(path)?;

        if let Some(ref ffmpeg) = self.config.ffmpeg_path {
            let width = info.width.unwrap_or(0);
            let height = info.height.unwrap_or(0);
            if width > 0 && height > 0 {
                let session = FfmpegVideoSession::new(
                    ffmpeg.clone(),
                    path.to_path_buf(),
                    &info,
                    self.config.prefer_hwaccel_d3d11va,
                    self.config.output_format,
                )?;
                return Ok(Box::new(session));
            }
        }

        Ok(Box::new(MemoryVideoSession::synthetic_from_info(
            &info,
            self.config.output_format,
        )))
    }
}

/// Stateful FFmpeg subprocess-backed [`uv_core::VideoSession`].
pub struct FfmpegVideoSession {
    ffmpeg_path: PathBuf,
    media_path: PathBuf,
    width: u32,
    height: u32,
    duration_ms: TsMs,
    fps: f32,
    has_audio: bool,
    format: PixelFormat,
    prefer_hwaccel: bool,
    hwaccel_failed: bool,
    /// Whether the currently open pipe was spawned with `-hwaccel`.
    pipe_uses_hwaccel: bool,
    /// Whether hardware decode has been cross-checked against software decode in this session.
    hwaccel_verified: bool,
    stride: usize,
    frame_buf: Vec<u8>,
    seek_ms: TsMs,
    current_ts_ms: TsMs,
    frames_in_pipe: u64,
    pipe: Option<ActivePipe>,
    /// F5.22: decoded mono 16 kHz audio kept across `audio_samples` calls. Without this cache every
    /// 250 ms playback tick spawned a new FFmpeg process and blocked the UI thread.
    audio_cache: Vec<f32>,
    audio_cache_start_ms: TsMs,
    audio_cache_end_ms: TsMs,
}

struct ActivePipe {
    child: Child,
    stdout: BufReader<ChildStdout>,
}

impl Drop for ActivePipe {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl FfmpegVideoSession {
    fn new(
        ffmpeg_path: PathBuf,
        media_path: PathBuf,
        info: &MediaInfo,
        prefer_hwaccel: bool,
        format: PixelFormat,
    ) -> Result<Self, UvError> {
        let width = info.width.unwrap_or(0);
        let height = info.height.unwrap_or(0);
        if width == 0 || height == 0 {
            return Err(UvError::Media(format!(
                "video has zero dimensions: {}",
                media_path.display()
            )));
        }

        let (stride, frame_bytes) = frame_layout(width, height, format)?;
        let fps = info
            .fps
            .filter(|&f| f.is_finite() && f > 0.0)
            .unwrap_or(30.0);

        Ok(Self {
            ffmpeg_path,
            media_path,
            width,
            height,
            duration_ms: info.duration_ms.unwrap_or(0).max(0),
            fps,
            has_audio: info.has_audio.unwrap_or(false),
            format,
            prefer_hwaccel,
            hwaccel_failed: false,
            pipe_uses_hwaccel: false,
            hwaccel_verified: false,
            stride,
            frame_buf: vec![0u8; frame_bytes],
            seek_ms: 0,
            current_ts_ms: 0,
            frames_in_pipe: 0,
            pipe: None,
            audio_cache: Vec::new(),
            audio_cache_start_ms: 0,
            audio_cache_end_ms: 0,
        })
    }

    fn spawn_pipe(&mut self) -> Result<(), UvError> {
        self.pipe = None;
        let use_hwaccel = self.prefer_hwaccel && !self.hwaccel_failed;
        let args = build_decode_args(&self.media_path, self.seek_ms, use_hwaccel, self.format);

        let mut child = Command::new(&self.ffmpeg_path)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| UvError::Media("failed to capture ffmpeg stdout pipe".to_owned()))?;

        self.pipe = Some(ActivePipe {
            child,
            stdout: BufReader::with_capacity(self.frame_buf.len().max(64 * 1024), stdout),
        });
        self.pipe_uses_hwaccel = use_hwaccel;
        self.current_ts_ms = self.seek_ms;
        self.frames_in_pipe = 0;
        Ok(())
    }

    /// Reads exactly one frame from the open pipe into `frame_buf`.
    ///
    /// Returns `Ok(false)` at end of stream.
    fn read_frame_from_pipe(&mut self) -> Result<bool, UvError> {
        let Self {
            pipe, frame_buf, ..
        } = self;
        let pipe = pipe
            .as_mut()
            .ok_or_else(|| UvError::Media("video decode pipe missing".to_owned()))?;
        read_exact_or_eof(&mut pipe.stdout, frame_buf)
    }

    /// Decodes one frame at the current position with the requested backend, scaled down to a
    /// bounded size. Used only to validate that hardware decode is not silently returning garbage.
    fn decode_probe_frame(&self, use_hwaccel: bool) -> Result<Option<Vec<u8>>, UvError> {
        let mut args: Vec<String> = vec!["-v".to_owned(), "error".to_owned()];
        if use_hwaccel {
            args.push("-hwaccel".to_owned());
            args.push("d3d11va".to_owned());
        }
        if self.seek_ms > 0 {
            args.push("-ss".to_owned());
            args.push(format!("{:.3}", self.seek_ms as f64 / 1000.0));
        }
        args.push("-i".to_owned());
        args.push(self.media_path.to_string_lossy().into_owned());
        for arg in [
            "-an",
            "-sn",
            "-vf",
            "scale=160:-2",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ] {
            args.push(arg.to_owned());
        }

        let output = Command::new(&self.ffmpeg_path)
            .args(&args)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()?;
        if !output.status.success() || output.stdout.is_empty() {
            return Ok(None);
        }
        Ok(Some(output.stdout))
    }

    /// Cross-checks the hardware decoder against the software decoder at the current position.
    ///
    /// d3d11va can fail to decode a stream (observed for very small frame sizes) and hand back an
    /// uninitialized surface while FFmpeg still exits with status 0. Every seek then returned that
    /// same surface, so all keyframes of such a clip looked identical. Returns `false` when the two
    /// backends disagree enough to distrust hardware decode for this session.
    fn hardware_decode_matches_software(&self) -> Result<bool, UvError> {
        let (Some(hw), Some(sw)) = (
            self.decode_probe_frame(true)?,
            self.decode_probe_frame(false)?,
        ) else {
            // Cannot verify: keep hardware decode instead of paying software cost on a hunch.
            return Ok(true);
        };
        let Some(diff) = mean_abs_rgb_diff(&hw, &sw) else {
            return Ok(true);
        };
        if diff <= HW_DECODE_PROBE_MAX_MEAN_DIFF {
            return Ok(true);
        }
        tracing::debug!(
            path = %self.media_path.display(),
            mean_abs_diff = diff,
            "d3d11va disagrees with the software decoder; disabling hardware decode for this session"
        );
        Ok(false)
    }
}

impl VideoSession for FfmpegVideoSession {
    fn duration_ms(&self) -> TsMs {
        self.duration_ms
    }

    fn seek(&mut self, ts_ms: TsMs) -> Result<(), UvError> {
        let clamped = if self.duration_ms > 0 {
            ts_ms.clamp(0, self.duration_ms)
        } else {
            ts_ms.max(0)
        };
        self.seek_ms = clamped;
        self.current_ts_ms = clamped;
        self.pipe = None;
        Ok(())
    }

    fn next_frame(&mut self) -> Result<Option<FrameRef<'_>>, UvError> {
        if self.pipe.is_none() {
            self.spawn_pipe()?;
        }

        if !self.read_frame_from_pipe()? {
            // If hardware decode failed before emitting any frame, retry once in software mode.
            let should_retry_sw =
                if self.frames_in_pipe == 0 && self.prefer_hwaccel && !self.hwaccel_failed {
                    if let Some(mut old_pipe) = self.pipe.take() {
                        old_pipe.child.wait().map(|s| !s.success()).unwrap_or(true)
                    } else {
                        false
                    }
                } else {
                    self.pipe = None;
                    false
                };

            if should_retry_sw {
                tracing::debug!(
                    path = %self.media_path.display(),
                    "d3d11va hardware decode produced no frames, falling back to software decode"
                );
                self.hwaccel_failed = true;
                self.spawn_pipe()?;
                if !self.read_frame_from_pipe()? {
                    self.pipe = None;
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        } else if self.pipe_uses_hwaccel && !self.hwaccel_verified {
            // Validate hardware decode once per session: some stream sizes make d3d11va return an
            // uninitialized surface while FFmpeg exits 0, so every seek would yield the same
            // garbage frame. Cross-check against the software decoder and switch if they disagree.
            self.hwaccel_verified = true;
            if !self.hardware_decode_matches_software()? {
                self.hwaccel_failed = true;
                self.spawn_pipe()?;
                if !self.read_frame_from_pipe()? {
                    self.pipe = None;
                    return Ok(None);
                }
            }
        }

        let frame_ts = self.current_ts_ms;
        let step_ms = (1000.0 / f64::from(self.fps)).round().max(1.0) as TsMs;
        self.current_ts_ms = self.current_ts_ms.saturating_add(step_ms);
        self.frames_in_pipe += 1;

        Ok(Some(FrameRef {
            ts_ms: frame_ts,
            width: self.width,
            height: self.height,
            format: self.format,
            data: &self.frame_buf,
            stride: self.stride,
        }))
    }

    fn audio_samples(&mut self, range: Range<TsMs>) -> Result<AudioSamples, UvError> {
        if range.start > range.end {
            return Err(UvError::InvalidInput(format!(
                "invalid audio range {}..{}",
                range.start, range.end
            )));
        }

        if !self.has_audio || range.start == range.end {
            return Ok(AudioSamples {
                sample_rate_hz: DEFAULT_AUDIO_SAMPLE_RATE_HZ,
                samples: Vec::new(),
            });
        }

        let start_ms = range.start.max(0);
        let end_ms = if self.duration_ms > 0 {
            range.end.min(self.duration_ms)
        } else {
            range.end
        };
        if end_ms <= start_ms {
            return Ok(AudioSamples {
                sample_rate_hz: DEFAULT_AUDIO_SAMPLE_RATE_HZ,
                samples: Vec::new(),
            });
        }

        // Keep a multi-second chunk so playback does not spawn FFmpeg on every tick. The cache is
        // still bounded (mono 16 kHz f32: ~640 KiB for 10 s) and is reused across calls.
        let covered = !self.audio_cache.is_empty()
            && start_ms >= self.audio_cache_start_ms
            && end_ms <= self.audio_cache_end_ms;
        if !covered {
            let mut cache_end = start_ms.saturating_add(10_000).max(end_ms);
            if self.duration_ms > 0 {
                cache_end = cache_end.min(self.duration_ms);
            }
            self.audio_cache = self.decode_audio_chunk(start_ms, cache_end)?;
            self.audio_cache_start_ms = start_ms;
            self.audio_cache_end_ms = cache_end;
        }

        let rate = i64::from(DEFAULT_AUDIO_SAMPLE_RATE_HZ);
        let first = (((start_ms - self.audio_cache_start_ms) * rate) / 1_000)
            .clamp(0, self.audio_cache.len() as i64) as usize;
        let last = (((end_ms - self.audio_cache_start_ms) * rate) / 1_000)
            .clamp(0, self.audio_cache.len() as i64) as usize;
        Ok(AudioSamples {
            sample_rate_hz: DEFAULT_AUDIO_SAMPLE_RATE_HZ,
            samples: self.audio_cache[first..last.max(first)].to_vec(),
        })
    }
}

impl FfmpegVideoSession {
    /// Decodes `[start_ms, end_ms)` as mono 16 kHz f32 using one FFmpeg process.
    fn decode_audio_chunk(&self, start_ms: TsMs, end_ms: TsMs) -> Result<Vec<f32>, UvError> {
        let start_sec = (start_ms as f64) / 1000.0;
        let dur_sec = ((end_ms - start_ms).max(0) as f64) / 1000.0;
        if dur_sec <= 0.0 {
            return Ok(Vec::new());
        }
        let output = Command::new(&self.ffmpeg_path)
            .args([
                "-v",
                "error",
                "-ss",
                &format!("{start_sec:.3}"),
                "-t",
                &format!("{dur_sec:.3}"),
                "-i",
            ])
            .arg(&self.media_path)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
            .output()?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(UvError::Media(format!(
                "ffmpeg audio extraction failed for {}: {}",
                self.media_path.display(),
                stderr.trim()
            )));
        }

        Ok(output
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

/// Deterministic in-memory [`uv_core::VideoSession`] for tests and CI fallback without FFmpeg.
#[derive(Clone, Debug)]
pub struct MemoryVideoSession {
    duration_ms: TsMs,
    frames: Vec<OwnedFrame>,
    audio: AudioSamples,
    cursor: usize,
}

impl MemoryVideoSession {
    /// Creates an in-memory session from explicit frames and audio samples.
    pub fn from_frames(
        duration_ms: TsMs,
        mut frames: Vec<OwnedFrame>,
        audio: AudioSamples,
    ) -> Self {
        frames.sort_by_key(|f| f.ts_ms);
        Self {
            duration_ms: duration_ms.max(0),
            frames,
            audio,
            cursor: 0,
        }
    }

    /// Generates a deterministic synthetic video session for testing seek, frame-step, and audio.
    pub fn synthetic(
        width: u32,
        height: u32,
        fps: f32,
        duration_ms: TsMs,
        format: PixelFormat,
        with_audio: bool,
    ) -> Result<Self, UvError> {
        let (stride, byte_len) = frame_layout(width.max(2), height.max(2), format)?;
        let safe_fps = fps.max(1.0);
        let step_ms = (1000.0 / f64::from(safe_fps)).round().max(1.0) as TsMs;
        let frame_count = ((duration_ms.max(0) / step_ms) as usize).clamp(1, 300);

        let mut frames = Vec::with_capacity(frame_count);
        for i in 0..frame_count {
            let ts_ms = (i as TsMs) * step_ms;
            let fill = ((i * 37) % 255) as u8;
            let mut data = vec![fill; byte_len];
            // Embed frame index in the first 4 bytes so tests can distinguish frames after seek.
            if data.len() >= 4 {
                data[0] = fill;
                data[1] = (i & 0xFF) as u8;
                data[2] = 128;
                data[3] = 255;
            }
            frames.push(OwnedFrame {
                ts_ms,
                width: width.max(2),
                height: height.max(2),
                format,
                data,
                stride,
            });
        }

        let audio = if with_audio && duration_ms > 0 {
            let total_samples =
                ((duration_ms as u128 * u128::from(DEFAULT_AUDIO_SAMPLE_RATE_HZ)) / 1000) as usize;
            let samples = (0..total_samples)
                .map(|i| {
                    let t = i as f32 / DEFAULT_AUDIO_SAMPLE_RATE_HZ as f32;
                    (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25
                })
                .collect();
            AudioSamples {
                sample_rate_hz: DEFAULT_AUDIO_SAMPLE_RATE_HZ,
                samples,
            }
        } else {
            AudioSamples {
                sample_rate_hz: DEFAULT_AUDIO_SAMPLE_RATE_HZ,
                samples: Vec::new(),
            }
        };

        Ok(Self {
            duration_ms: duration_ms.max(0),
            frames,
            audio,
            cursor: 0,
        })
    }

    fn synthetic_from_info(info: &MediaInfo, format: PixelFormat) -> Self {
        let w = info.width.unwrap_or(64).min(256);
        let h = info.height.unwrap_or(64).min(256);
        let fps = info.fps.filter(|&f| f > 0.0).unwrap_or(10.0);
        let dur = info.duration_ms.unwrap_or(1000).max(100);
        let has_audio = info.has_audio.unwrap_or(false);
        Self::synthetic(w, h, fps, dur, format, has_audio).unwrap_or_else(|_| Self {
            duration_ms: dur,
            frames: Vec::new(),
            audio: AudioSamples {
                sample_rate_hz: DEFAULT_AUDIO_SAMPLE_RATE_HZ,
                samples: Vec::new(),
            },
            cursor: 0,
        })
    }
}

impl VideoSession for MemoryVideoSession {
    fn duration_ms(&self) -> TsMs {
        self.duration_ms
    }

    fn seek(&mut self, ts_ms: TsMs) -> Result<(), UvError> {
        let clamped = ts_ms.clamp(0, self.duration_ms);
        self.cursor = self.frames.partition_point(|f| f.ts_ms < clamped);
        Ok(())
    }

    fn next_frame(&mut self) -> Result<Option<FrameRef<'_>>, UvError> {
        if self.cursor >= self.frames.len() {
            return Ok(None);
        }
        let idx = self.cursor;
        self.cursor += 1;
        let f = &self.frames[idx];
        Ok(Some(FrameRef {
            ts_ms: f.ts_ms,
            width: f.width,
            height: f.height,
            format: f.format,
            data: &f.data,
            stride: f.stride,
        }))
    }

    fn audio_samples(&mut self, range: Range<TsMs>) -> Result<AudioSamples, UvError> {
        if range.start > range.end {
            return Err(UvError::InvalidInput(format!(
                "invalid audio range {}..{}",
                range.start, range.end
            )));
        }
        let sr = self.audio.sample_rate_hz;
        let start_ms = range.start.max(0);
        let end_ms = range.end.min(self.duration_ms).max(start_ms);

        let start_idx = ((start_ms as u128 * u128::from(sr)) / 1000) as usize;
        let end_idx = ((end_ms as u128 * u128::from(sr)) / 1000) as usize;
        let len = self.audio.samples.len();

        let slice = &self.audio.samples[start_idx.min(len)..end_idx.min(len)];
        Ok(AudioSamples {
            sample_rate_hz: sr,
            samples: slice.to_vec(),
        })
    }
}

/// In-memory [`uv_core::VideoDecoder`] for deterministic unit and integration tests.
#[derive(Clone, Debug)]
pub struct MemoryVideoDecoder {
    template: MemoryVideoSession,
}

impl MemoryVideoDecoder {
    pub fn new(template: MemoryVideoSession) -> Self {
        Self { template }
    }
}

impl VideoDecoder for MemoryVideoDecoder {
    fn open(&self, path: &Path) -> Result<Box<dyn VideoSession>, UvError> {
        if !path.is_file() {
            return Err(UvError::StaleAsset(format!(
                "video file not found: {}",
                path.display()
            )));
        }
        Ok(Box::new(self.template.clone()))
    }
}

fn build_decode_args(
    path: &Path,
    start_ms: TsMs,
    use_hwaccel: bool,
    format: PixelFormat,
) -> Vec<String> {
    let mut args = vec!["-v".to_owned(), "error".to_owned()];
    if use_hwaccel {
        args.push("-hwaccel".to_owned());
        args.push("d3d11va".to_owned());
    }
    if start_ms > 0 {
        let secs = (start_ms as f64) / 1000.0;
        args.push("-ss".to_owned());
        args.push(format!("{secs:.3}"));
    }
    args.push("-i".to_owned());
    args.push(path.to_string_lossy().into_owned());
    args.extend([
        "-an".to_owned(),
        "-sn".to_owned(),
        "-f".to_owned(),
        "rawvideo".to_owned(),
        "-pix_fmt".to_owned(),
        pixel_format_ffmpeg_name(format).to_owned(),
        "pipe:1".to_owned(),
    ]);
    args
}

const fn pixel_format_ffmpeg_name(format: PixelFormat) -> &'static str {
    match format {
        PixelFormat::Rgba8 => "rgba",
        PixelFormat::Nv12 => "nv12",
        PixelFormat::Yuv420p => "yuv420p",
    }
}

fn frame_layout(width: u32, height: u32, format: PixelFormat) -> Result<(usize, usize), UvError> {
    if width == 0 || height == 0 {
        return Err(UvError::InvalidInput(
            "frame width and height must be non-zero".to_owned(),
        ));
    }
    let w = width as usize;
    let h = height as usize;
    match format {
        PixelFormat::Rgba8 => {
            let stride = w
                .checked_mul(4)
                .ok_or_else(|| UvError::InvalidInput("frame stride overflow".to_owned()))?;
            let bytes = stride
                .checked_mul(h)
                .ok_or_else(|| UvError::InvalidInput("frame buffer size overflow".to_owned()))?;
            Ok((stride, bytes))
        }
        PixelFormat::Nv12 | PixelFormat::Yuv420p => {
            let y_bytes = w
                .checked_mul(h)
                .ok_or_else(|| UvError::InvalidInput("frame y-plane overflow".to_owned()))?;
            let uv_w = w.div_ceil(2) * 2;
            let uv_h = h.div_ceil(2);
            let uv_bytes = uv_w
                .checked_mul(uv_h)
                .ok_or_else(|| UvError::InvalidInput("frame uv-plane overflow".to_owned()))?;
            let bytes = y_bytes
                .checked_add(uv_bytes)
                .ok_or_else(|| UvError::InvalidInput("frame buffer size overflow".to_owned()))?;
            Ok((w, bytes))
        }
    }
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool, UvError> {
    let mut read_so_far = 0;
    while read_so_far < buf.len() {
        let n = reader.read(&mut buf[read_so_far..])?;
        if n == 0 {
            return Ok(false);
        }
        read_so_far += n;
    }
    Ok(true)
}

/// Builds a [`RgbaImage`] from a tightly packed RGBA8 buffer produced by FFmpeg.
fn rgba_image_from_raw(width: u32, height: u32, raw: &[u8]) -> Result<RgbaImage, UvError> {
    let expected = width as usize * height as usize * 4;
    if raw.len() != expected {
        return Err(UvError::Media(format!(
            "ffmpeg emitted {} bytes for a {width}x{height} RGBA frame (expected {expected})",
            raw.len()
        )));
    }
    Ok(RgbaImage {
        width,
        height,
        data: raw.to_vec(),
    })
}

/// Maximum mean absolute RGB difference (0..=255) tolerated between a hardware and a software
/// decode of the same frame before hardware decode is distrusted for the session.
///
/// A correct d3d11va decode matched the software decode exactly in measurements (0.0 after
/// scaling), while an uninitialized surface differed by tens of levels (71–94).
const HW_DECODE_PROBE_MAX_MEAN_DIFF: f64 = 12.0;

/// Mean absolute per-channel difference between two RGBA buffers, ignoring alpha.
///
/// Returns `None` when the buffers cannot be compared (different lengths or not RGBA).
fn mean_abs_rgb_diff(a: &[u8], b: &[u8]) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() || !a.len().is_multiple_of(4) {
        return None;
    }
    let sum: u64 = a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .map(|(x, y)| {
            u64::from(x[0].abs_diff(y[0]))
                + u64::from(x[1].abs_diff(y[1]))
                + u64::from(x[2].abs_diff(y[2]))
        })
        .sum();
    Some(sum as f64 / (a.len() / 4 * 3) as f64)
}

#[cfg(test)]
mod tests {
    use super::{HW_DECODE_PROBE_MAX_MEAN_DIFF, mean_abs_rgb_diff};

    #[test]
    fn mean_abs_rgb_diff_separates_garbage_from_real_frames() {
        let black = [0u8, 0, 0, 255].repeat(64);
        assert_eq!(mean_abs_rgb_diff(&black, &black), Some(0.0));

        // d3d11va hands back RGB(0, 133, 0) when it cannot decode the stream.
        let green = [0u8, 133, 0, 255].repeat(64);
        let diff = mean_abs_rgb_diff(&black, &green).expect("comparable");
        assert!(
            diff > HW_DECODE_PROBE_MAX_MEAN_DIFF,
            "uninitialized hardware surfaces must exceed the tolerance, got {diff}"
        );

        assert_eq!(mean_abs_rgb_diff(&black, &[0u8; 4]), None);
        assert_eq!(mean_abs_rgb_diff(&[], &[]), None);
    }
}
