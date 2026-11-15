use std::io::{BufReader, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

use uv_core::{
    AudioSamples, FrameRef, MediaInfo, MediaProbe, PixelFormat, TsMs, UvError, VideoDecoder,
    VideoSession,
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
        }
    }

    /// Creates a decoder with custom configuration.
    pub fn with_config(config: VideoDecoderConfig) -> Self {
        Self { config }
    }

    /// Returns whether `d3d11va` hardware acceleration is preferred.
    pub fn is_hwaccel_preferred(&self) -> bool {
        self.config.prefer_hwaccel_d3d11va
    }

    /// Returns the configured `ffmpeg` binary path, if any.
    pub fn ffmpeg_path(&self) -> Option<&Path> {
        self.config.ffmpeg_path.as_deref()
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

        let start_sec = (start_ms as f64) / 1000.0;
        let dur_sec = ((end_ms - start_ms) as f64) / 1000.0;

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

        let samples: Vec<f32> = output
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        Ok(AudioSamples {
            sample_rate_hz: DEFAULT_AUDIO_SAMPLE_RATE_HZ,
            samples,
        })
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
