use std::path::{Path, PathBuf};
use std::process::Command;

use uv_core::{CancelToken, MediaProbe, SceneDetector, SceneOptions, SceneSpan, TsMs, UvError};

use crate::probe::{DefaultMediaProbe, find_binary_in_path};

/// Video scene boundary detector using FFmpeg's `scene` filter with deterministic fallback.
#[derive(Clone, Debug)]
pub struct FfmpegSceneDetector {
    ffmpeg_path: Option<PathBuf>,
    probe: DefaultMediaProbe,
}

impl Default for FfmpegSceneDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl FfmpegSceneDetector {
    /// Creates a scene detector that auto-discovers `ffmpeg` and `ffprobe` on `PATH`.
    pub fn new() -> Self {
        Self {
            ffmpeg_path: find_binary_in_path("ffmpeg"),
            probe: DefaultMediaProbe::new(),
        }
    }

    /// Creates a scene detector with explicit binary paths (pass `None` to force fallback mode).
    pub fn with_binaries(ffmpeg_path: Option<PathBuf>, ffprobe_path: Option<PathBuf>) -> Self {
        Self {
            ffmpeg_path,
            probe: DefaultMediaProbe::with_ffprobe(ffprobe_path),
        }
    }
}

impl SceneDetector for FfmpegSceneDetector {
    fn detect(
        &self,
        path: &Path,
        opts: &SceneOptions,
        cancel: &CancelToken,
    ) -> Result<Vec<SceneSpan>, UvError> {
        cancel.check()?;
        if !path.is_file() {
            return Err(UvError::StaleAsset(format!(
                "video file not found: {}",
                path.display()
            )));
        }

        let info = self.probe.probe(path)?;
        cancel.check()?;

        let duration_ms = info.duration_ms.unwrap_or(0);
        if duration_ms <= 0 {
            return Ok(Vec::new());
        }

        let cuts_ms = if let Some(ref ffmpeg) = self.ffmpeg_path {
            match run_ffmpeg_scene_filter(ffmpeg, path, opts.threshold) {
                Ok(cuts) => cuts,
                Err(err) => {
                    tracing::debug!(
                        path = %path.display(),
                        error = %err,
                        "ffmpeg scene filter failed, falling back to fixed-interval scenes"
                    );
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        cancel.check()?;
        Ok(build_scene_spans(&cuts_ms, duration_ms, opts))
    }
}

fn run_ffmpeg_scene_filter(
    ffmpeg: &Path,
    path: &Path,
    threshold: f32,
) -> Result<Vec<TsMs>, UvError> {
    let clamped = threshold.clamp(0.01, 0.99);
    let filter = format!("select='gt(scene,{clamped:.3})',showinfo");

    // Fast path: hardware acceleration with keyframe skip
    let hw_res = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-v",
            "info",
            "-hwaccel",
            "auto",
            "-skip_frame",
            "nokey",
            "-i",
        ])
        .arg(path)
        .args(["-vf", &filter, "-an", "-f", "null", "-"])
        .output();

    let output = match hw_res {
        Ok(out) if out.status.success() => out,
        _ => {
            // Clean CPU fallback for unusual codecs or unsupported hardware setups
            Command::new(ffmpeg)
                .args(["-hide_banner", "-v", "info", "-i"])
                .arg(path)
                .args(["-vf", &filter, "-an", "-f", "null", "-"])
                .output()?
        }
    };

    if !output.status.success() {
        return Err(UvError::Media(format!(
            "ffmpeg scene detect exited with {:?}",
            output.status.code()
        )));
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    Ok(parse_showinfo_pts_ms(&stderr))
}

/// Parses `pts_time:<seconds>` timestamps emitted by FFmpeg's `showinfo` filter.
pub fn parse_showinfo_pts_ms(stderr: &str) -> Vec<TsMs> {
    let mut cuts = Vec::new();
    for line in stderr.lines() {
        if !line.contains("showinfo") {
            continue;
        }
        if let Some(pos) = line.find("pts_time:") {
            let rest = &line[pos + "pts_time:".len()..];
            let token = rest
                .trim_start()
                .split(|c: char| c.is_whitespace())
                .next()
                .unwrap_or("");
            if let Ok(secs) = token.parse::<f64>()
                && secs.is_finite()
                && secs >= 0.0
            {
                cuts.push((secs * 1000.0).round() as TsMs);
            }
        }
    }
    cuts
}

/// Converts raw cut timestamps into contiguous, bounded [`uv_core::SceneSpan`] intervals.
pub fn build_scene_spans(
    cuts_ms: &[TsMs],
    duration_ms: TsMs,
    opts: &SceneOptions,
) -> Vec<SceneSpan> {
    if duration_ms <= 0 {
        return Vec::new();
    }

    let min_ms = opts.min_scene_ms.max(1);
    let max_ms = opts.max_scene_ms.filter(|&m| m > 0);

    let mut clean_cuts: Vec<TsMs> = cuts_ms
        .iter()
        .copied()
        .filter(|&ts| ts > 0 && ts < duration_ms)
        .collect();
    clean_cuts.sort_unstable();
    clean_cuts.dedup();

    // Build initial boundaries honoring min_scene_ms.
    let mut boundaries = vec![0_i64];
    for cut in clean_cuts {
        let prev = *boundaries.last().unwrap_or(&0);
        if cut - prev >= min_ms && duration_ms - cut >= min_ms {
            boundaries.push(cut);
        }
    }
    boundaries.push(duration_ms);

    // Subdivide spans exceeding max_scene_ms.
    let mut spans = Vec::new();
    for pair in boundaries.windows(2) {
        let mut start = pair[0];
        let end = pair[1];
        if let Some(limit) = max_ms {
            while end - start > limit {
                let next_end = start + limit;
                spans.push(make_span(spans.len() as u32, start, next_end));
                start = next_end;
            }
        }
        if end > start {
            spans.push(make_span(spans.len() as u32, start, end));
        }
    }

    spans
}

fn make_span(seq: u32, start_ms: TsMs, end_ms: TsMs) -> SceneSpan {
    let keyframe_ts_ms = start_ms + (end_ms - start_ms) / 2;
    SceneSpan {
        seq,
        start_ms,
        end_ms,
        keyframe_ts_ms,
        avg_motion: None,
        quality: None,
    }
}
