use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;
use uv_core::{AssetKind, MediaInfo, MediaProbe, TsMs, UvError};

use crate::exif::{apply_exif_to_media_info, extract_exif_from_file, parse_exif_datetime_ms};

/// Default [`uv_core::MediaProbe`] implementation using `image`, `kamadak-exif`,
/// optional `ffprobe` sidecar, and native WAV/MP4 fallbacks.
#[derive(Clone, Debug)]
pub struct DefaultMediaProbe {
    ffprobe_path: Option<PathBuf>,
}

impl Default for DefaultMediaProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultMediaProbe {
    /// Creates a probe that auto-discovers `ffprobe` on `PATH` and falls back to native parsers.
    pub fn new() -> Self {
        Self {
            ffprobe_path: find_binary_in_path("ffprobe"),
        }
    }

    /// Creates a probe with an explicit `ffprobe` path (or `None` to force native parsers only).
    pub fn with_ffprobe(ffprobe_path: Option<PathBuf>) -> Self {
        Self { ffprobe_path }
    }

    /// Returns the configured `ffprobe` executable path, if any.
    pub fn ffprobe_path(&self) -> Option<&Path> {
        self.ffprobe_path.as_deref()
    }
}

impl MediaProbe for DefaultMediaProbe {
    fn probe(&self, path: &Path) -> Result<MediaInfo, UvError> {
        let meta = std::fs::metadata(path)?;
        if !meta.is_file() {
            return Err(UvError::InvalidInput(format!(
                "path is not a regular file: {}",
                path.display()
            )));
        }

        let header = read_header_bytes(path, 64)?;
        let (kind_guess, mime_guess) = classify_media(path, &header);

        match kind_guess {
            AssetKind::Photo => self.probe_photo(path, mime_guess),
            AssetKind::Video | AssetKind::Audio => {
                self.probe_av(path, kind_guess, mime_guess, &header)
            }
            AssetKind::Other => {
                if let Some(ref ffprobe) = self.ffprobe_path
                    && let Ok(info) = probe_with_ffprobe(ffprobe, path)
                {
                    return Ok(info);
                }
                Ok(MediaInfo {
                    kind: Some(AssetKind::Other),
                    mime: mime_guess,
                    ..MediaInfo::default()
                })
            }
        }
    }
}

impl DefaultMediaProbe {
    fn probe_photo(&self, path: &Path, mime_guess: Option<String>) -> Result<MediaInfo, UvError> {
        let mut info = MediaInfo {
            kind: Some(AssetKind::Photo),
            mime: mime_guess,
            has_audio: Some(false),
            ..MediaInfo::default()
        };

        let dim_res = image::ImageReader::open(path)
            .map_err(UvError::Io)
            .and_then(|r| {
                r.with_guessed_format()
                    .map_err(|e| UvError::Media(format!("format guess failed: {e}")))
            })
            .and_then(|r| {
                if info.mime.is_none()
                    && let Some(fmt) = r.format()
                {
                    info.mime = Some(image_format_to_mime(fmt).to_owned());
                }
                r.into_dimensions()
                    .map_err(|e| UvError::Media(format!("image dimension probe failed: {e}")))
            });

        match dim_res {
            Ok((w, h)) => {
                info.width = Some(w);
                info.height = Some(h);
            }
            Err(err) => {
                if let Some(ref ffprobe) = self.ffprobe_path {
                    if let Ok(mut probed) = probe_with_ffprobe(ffprobe, path) {
                        probed.kind = Some(AssetKind::Photo);
                        if probed.mime.is_none() {
                            probed.mime = info.mime.clone();
                        }
                        info = probed;
                    } else {
                        return Err(err);
                    }
                } else {
                    return Err(err);
                }
            }
        }

        if let Ok(Some(exif_meta)) = extract_exif_from_file(path) {
            apply_exif_to_media_info(&exif_meta, &mut info);
        }

        Ok(info)
    }

    fn probe_av(
        &self,
        path: &Path,
        kind_guess: AssetKind,
        mime_guess: Option<String>,
        header: &[u8],
    ) -> Result<MediaInfo, UvError> {
        if let Some(ref ffprobe) = self.ffprobe_path {
            match probe_with_ffprobe(ffprobe, path) {
                Ok(mut info) => {
                    if info.mime.is_none() {
                        info.mime = mime_guess;
                    }
                    if info.kind.is_none() {
                        info.kind = Some(kind_guess);
                    }
                    return Ok(info);
                }
                Err(err) => {
                    tracing::debug!(
                        path = %path.display(),
                        error = %err,
                        "ffprobe failed, falling back to native container parser"
                    );
                }
            }
        }

        if is_wav_header(header) || has_ext(path, &["wav", "wave"]) {
            return probe_wav_native(path);
        }
        if is_isobmff_header(header) || has_ext(path, &["mp4", "m4v", "mov", "m4a"]) {
            return probe_mp4_native(path, kind_guess, mime_guess);
        }

        Err(UvError::UnsupportedCodec(format!(
            "cannot probe {} without ffprobe sidecar",
            path.display()
        )))
    }
}

/// Discovers an executable binary in `PATH` without OS-specific conditional attributes.
pub(crate) fn find_binary_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    let exe_name = format!("{name}.exe");
    for dir in std::env::split_paths(&path_var) {
        let candidate_exe = dir.join(&exe_name);
        if candidate_exe.is_file() {
            return Some(candidate_exe);
        }
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn read_header_bytes(path: &Path, max_len: usize) -> Result<Vec<u8>, UvError> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; max_len];
    let n = file.read(&mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

fn has_ext(path: &Path, exts: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

fn classify_media(path: &Path, header: &[u8]) -> (AssetKind, Option<String>) {
    // Check magic signatures first.
    if header.starts_with(b"\xFF\xD8\xFF") {
        return (AssetKind::Photo, Some("image/jpeg".to_owned()));
    }
    if header.starts_with(b"\x89PNG\r\n\x1A\n") {
        return (AssetKind::Photo, Some("image/png".to_owned()));
    }
    if header.len() >= 12 && &header[0..4] == b"RIFF" && &header[8..12] == b"WEBP" {
        return (AssetKind::Photo, Some("image/webp".to_owned()));
    }
    if header.starts_with(b"GIF87a") || header.starts_with(b"GIF89a") {
        return (AssetKind::Photo, Some("image/gif".to_owned()));
    }
    if header.starts_with(b"BM") {
        return (AssetKind::Photo, Some("image/bmp".to_owned()));
    }
    if header.starts_with(b"II*\0") || header.starts_with(b"MM\0*") {
        return (AssetKind::Photo, Some("image/tiff".to_owned()));
    }
    if is_wav_header(header) {
        return (AssetKind::Audio, Some("audio/wav".to_owned()));
    }
    if header.starts_with(b"fLaC") {
        return (AssetKind::Audio, Some("audio/flac".to_owned()));
    }
    if header.starts_with(b"OggS") {
        return (AssetKind::Audio, Some("audio/ogg".to_owned()));
    }
    if (header.starts_with(b"ID3")
        || (header.len() >= 2 && header[0] == 0xFF && (header[1] & 0xE0) == 0xE0))
        && has_ext(path, &["mp3"])
    {
        return (AssetKind::Audio, Some("audio/mpeg".to_owned()));
    }
    if is_isobmff_header(header) {
        let brand = header.get(8..12).unwrap_or(b"    ");
        if matches!(
            brand,
            b"heic" | b"heix" | b"hevc" | b"mif1" | b"msf1" | b"avif"
        ) {
            let mime = if brand == b"avif" {
                "image/avif"
            } else {
                "image/heic"
            };
            return (AssetKind::Photo, Some(mime.to_owned()));
        }
        if has_ext(path, &["m4a"]) || brand == b"M4A " {
            return (AssetKind::Audio, Some("audio/mp4".to_owned()));
        }
        return (AssetKind::Video, Some("video/mp4".to_owned()));
    }
    if header.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        let mime = if has_ext(path, &["webm"]) {
            "video/webm"
        } else {
            "video/x-matroska"
        };
        return (AssetKind::Video, Some(mime.to_owned()));
    }

    // Fallback to extension.
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    match ext.as_str() {
        "jpg" | "jpeg" => (AssetKind::Photo, Some("image/jpeg".to_owned())),
        "png" => (AssetKind::Photo, Some("image/png".to_owned())),
        "webp" => (AssetKind::Photo, Some("image/webp".to_owned())),
        "gif" => (AssetKind::Photo, Some("image/gif".to_owned())),
        "bmp" => (AssetKind::Photo, Some("image/bmp".to_owned())),
        "tif" | "tiff" => (AssetKind::Photo, Some("image/tiff".to_owned())),
        "heic" | "heif" => (AssetKind::Photo, Some("image/heic".to_owned())),
        "avif" => (AssetKind::Photo, Some("image/avif".to_owned())),
        "mp4" | "m4v" => (AssetKind::Video, Some("video/mp4".to_owned())),
        "mov" => (AssetKind::Video, Some("video/quicktime".to_owned())),
        "mkv" => (AssetKind::Video, Some("video/x-matroska".to_owned())),
        "webm" => (AssetKind::Video, Some("video/webm".to_owned())),
        "avi" => (AssetKind::Video, Some("video/x-msvideo".to_owned())),
        "wav" | "wave" => (AssetKind::Audio, Some("audio/wav".to_owned())),
        "mp3" => (AssetKind::Audio, Some("audio/mpeg".to_owned())),
        "flac" => (AssetKind::Audio, Some("audio/flac".to_owned())),
        "m4a" | "aac" => (AssetKind::Audio, Some("audio/mp4".to_owned())),
        "ogg" | "opus" => (AssetKind::Audio, Some("audio/ogg".to_owned())),
        _ => (AssetKind::Other, None),
    }
}

fn image_format_to_mime(fmt: image::ImageFormat) -> &'static str {
    match fmt {
        image::ImageFormat::Jpeg => "image/jpeg",
        image::ImageFormat::Png => "image/png",
        image::ImageFormat::WebP => "image/webp",
        image::ImageFormat::Gif => "image/gif",
        image::ImageFormat::Bmp => "image/bmp",
        image::ImageFormat::Tiff => "image/tiff",
        image::ImageFormat::Avif => "image/avif",
        image::ImageFormat::Ico => "image/x-icon",
        image::ImageFormat::Qoi => "image/qoi",
        _ => "application/octet-stream",
    }
}

fn is_wav_header(header: &[u8]) -> bool {
    header.len() >= 12 && &header[0..4] == b"RIFF" && &header[8..12] == b"WAVE"
}

fn is_isobmff_header(header: &[u8]) -> bool {
    header.len() >= 8 && &header[4..8] == b"ftyp"
}

// ---------------------------------------------------------------------------
// ffprobe JSON integration
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
    bit_rate: Option<String>,
    #[serde(default)]
    tags: std::collections::HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    duration: Option<String>,
    bit_rate: Option<String>,
    color_primaries: Option<String>,
    color_transfer: Option<String>,
    disposition: Option<FfprobeDisposition>,
    #[serde(default)]
    tags: std::collections::HashMap<String, String>,
    #[serde(default)]
    side_data_list: Vec<FfprobeSideData>,
}

#[derive(Debug, Deserialize)]
struct FfprobeDisposition {
    attached_pic: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct FfprobeSideData {
    rotation: Option<i32>,
}

fn probe_with_ffprobe(ffprobe_bin: &Path, path: &Path) -> Result<MediaInfo, UvError> {
    let output = Command::new(ffprobe_bin)
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()?;

    if !output.status.success() {
        return Err(UvError::Media(format!(
            "ffprobe exited with status {:?} for {}",
            output.status.code(),
            path.display()
        )));
    }

    let parsed: FfprobeOutput = serde_json::from_slice(&output.stdout)
        .map_err(|e| UvError::Media(format!("invalid ffprobe json: {e}")))?;

    let video_stream = parsed.streams.iter().find(|s| {
        s.codec_type.as_deref() == Some("video")
            && s.disposition
                .as_ref()
                .and_then(|d| d.attached_pic)
                .unwrap_or(0)
                == 0
    });
    let audio_stream = parsed
        .streams
        .iter()
        .find(|s| s.codec_type.as_deref() == Some("audio"));

    let kind = if video_stream.is_some() {
        Some(AssetKind::Video)
    } else if audio_stream.is_some() {
        Some(AssetKind::Audio)
    } else {
        None
    };

    let mut info = MediaInfo {
        kind,
        has_audio: Some(audio_stream.is_some()),
        ..MediaInfo::default()
    };

    if let Some(vs) = video_stream {
        info.width = vs.width;
        info.height = vs.height;
        info.codec_video = vs.codec_name.clone();
        info.fps = vs
            .avg_frame_rate
            .as_deref()
            .and_then(parse_fraction_f32)
            .filter(|&f| f > 0.0)
            .or_else(|| {
                vs.r_frame_rate
                    .as_deref()
                    .and_then(parse_fraction_f32)
                    .filter(|&f| f > 0.0)
            });
        info.color_primaries = vs.color_primaries.clone();
        info.hdr = Some(is_hdr_stream(vs));
        info.rotation = extract_stream_rotation(vs);
        if info.duration_ms.is_none() {
            info.duration_ms = vs.duration.as_deref().and_then(parse_seconds_to_ms);
        }
        if info.bitrate_bps.is_none() {
            info.bitrate_bps = vs.bit_rate.as_deref().and_then(|s| s.parse::<u64>().ok());
        }
    }

    if let Some(aus) = audio_stream {
        info.codec_audio = aus.codec_name.clone();
        if info.duration_ms.is_none() {
            info.duration_ms = aus.duration.as_deref().and_then(parse_seconds_to_ms);
        }
        if info.bitrate_bps.is_none() {
            info.bitrate_bps = aus.bit_rate.as_deref().and_then(|s| s.parse::<u64>().ok());
        }
    }

    if let Some(fmt) = parsed.format {
        if let Some(dur) = fmt.duration.as_deref().and_then(parse_seconds_to_ms) {
            info.duration_ms = Some(dur);
        }
        if let Some(br) = fmt.bit_rate.as_deref().and_then(|s| s.parse::<u64>().ok()) {
            info.bitrate_bps = Some(br);
        }
        if let Some(ct) = fmt
            .tags
            .get("creation_time")
            .or_else(|| fmt.tags.get("CREATION_TIME"))
        {
            info.captured_at_ms = parse_exif_datetime_ms(ct, 0);
        }
    }

    Ok(info)
}

fn parse_fraction_f32(raw: &str) -> Option<f32> {
    if let Some((num_s, den_s)) = raw.split_once('/') {
        let num: f64 = num_s.trim().parse().ok()?;
        let den: f64 = den_s.trim().parse().ok()?;
        if den == 0.0 {
            None
        } else {
            Some((num / den) as f32)
        }
    } else {
        raw.trim().parse::<f32>().ok()
    }
}

fn parse_seconds_to_ms(raw: &str) -> Option<TsMs> {
    let secs: f64 = raw.trim().parse().ok()?;
    if secs.is_finite() && secs >= 0.0 {
        Some((secs * 1000.0).round() as TsMs)
    } else {
        None
    }
}

fn is_hdr_stream(s: &FfprobeStream) -> bool {
    let transfer_hdr = matches!(
        s.color_transfer.as_deref(),
        Some("smpte2084" | "arib-std-b67" | "smpte428")
    );
    let primaries_bt2020 = s.color_primaries.as_deref() == Some("bt2020");
    transfer_hdr || primaries_bt2020
}

fn extract_stream_rotation(s: &FfprobeStream) -> Option<i16> {
    for sd in &s.side_data_list {
        if let Some(rot) = sd.rotation {
            return Some(normalize_rotation(rot));
        }
    }
    if let Some(rot_str) = s.tags.get("rotate")
        && let Ok(rot) = rot_str.trim().parse::<i32>()
    {
        return Some(normalize_rotation(rot));
    }
    None
}

fn normalize_rotation(deg: i32) -> i16 {
    let m = deg.rem_euclid(360);
    m as i16
}

// ---------------------------------------------------------------------------
// Native deterministic WAV fallback parser
// ---------------------------------------------------------------------------

pub(crate) fn probe_wav_native(path: &Path) -> Result<MediaInfo, UvError> {
    let mut file = BufReader::new(File::open(path)?);
    let mut riff = [0u8; 12];
    file.read_exact(&mut riff)
        .map_err(|e| UvError::Media(format!("invalid WAV header in {}: {e}", path.display())))?;

    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return Err(UvError::Media(format!(
            "not a RIFF/WAVE file: {}",
            path.display()
        )));
    }

    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut byte_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_size: Option<u32> = None;

    let mut chunk_hdr = [0u8; 8];
    while file.read_exact(&mut chunk_hdr).is_ok() {
        let id = &chunk_hdr[0..4];
        let size = u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]);

        if id == b"fmt " && size >= 16 {
            let mut fmt_buf = vec![0u8; size as usize];
            file.read_exact(&mut fmt_buf)?;
            audio_format = u16::from_le_bytes([fmt_buf[0], fmt_buf[1]]);
            channels = u16::from_le_bytes([fmt_buf[2], fmt_buf[3]]);
            sample_rate = u32::from_le_bytes([fmt_buf[4], fmt_buf[5], fmt_buf[6], fmt_buf[7]]);
            byte_rate = u32::from_le_bytes([fmt_buf[8], fmt_buf[9], fmt_buf[10], fmt_buf[11]]);
            bits_per_sample = u16::from_le_bytes([fmt_buf[14], fmt_buf[15]]);
        } else if id == b"data" {
            data_size = Some(size);
            let skip = i64::from(size) + i64::from(size & 1);
            let _ = file.seek(SeekFrom::Current(skip));
        } else {
            let skip = i64::from(size) + i64::from(size & 1);
            if file.seek(SeekFrom::Current(skip)).is_err() {
                break;
            }
        }
    }

    if sample_rate == 0 || channels == 0 {
        return Err(UvError::Media(format!(
            "missing valid WAV fmt chunk in {}",
            path.display()
        )));
    }

    let effective_byte_rate = if byte_rate > 0 {
        byte_rate
    } else {
        sample_rate * u32::from(channels) * (u32::from(bits_per_sample) / 8).max(1)
    };

    let duration_ms = data_size
        .map(|ds| ((u64::from(ds) * 1000) / u64::from(effective_byte_rate.max(1))) as TsMs);

    let codec_audio = match (audio_format, bits_per_sample) {
        (1, 16) => "pcm_s16le",
        (1, 24) => "pcm_s24le",
        (1, 32) => "pcm_s32le",
        (1, 8) => "pcm_u8",
        (3, 32) => "pcm_f32le",
        (3, 64) => "pcm_f64le",
        _ => "pcm",
    };

    Ok(MediaInfo {
        kind: Some(AssetKind::Audio),
        mime: Some("audio/wav".to_owned()),
        duration_ms,
        has_audio: Some(true),
        codec_audio: Some(codec_audio.to_owned()),
        bitrate_bps: Some(u64::from(effective_byte_rate) * 8),
        ..MediaInfo::default()
    })
}

// ---------------------------------------------------------------------------
// Native deterministic MP4/ISOBMFF fallback parser
// ---------------------------------------------------------------------------

const MP4_EPOCH_OFFSET_SECS: u64 = 2_082_844_800;

pub(crate) fn probe_mp4_native(
    path: &Path,
    kind_guess: AssetKind,
    mime_guess: Option<String>,
) -> Result<MediaInfo, UvError> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 8 {
        return Err(UvError::Media(format!(
            "truncated MP4 file: {}",
            path.display()
        )));
    }

    let mut has_ftyp = false;
    let mut moov_bytes: Option<Vec<u8>> = None;

    let mut pos = 0_u64;
    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 8];
        if file.read_exact(&mut hdr).is_err() {
            break;
        }
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let box_type = &hdr[4..8];

        let (box_size, hdr_len) = if size32 == 1 {
            let mut ext = [0u8; 8];
            file.read_exact(&mut ext)?;
            (u64::from_be_bytes(ext), 16_u64)
        } else if size32 == 0 {
            (file_len - pos, 8_u64)
        } else {
            (u64::from(size32), 8_u64)
        };

        if box_size < hdr_len || pos + box_size > file_len {
            break;
        }

        if box_type == b"ftyp" {
            has_ftyp = true;
        } else if box_type == b"moov" {
            let payload_len = (box_size - hdr_len) as usize;
            // Cap in-memory moov read at 32 MiB to prevent pathological allocations.
            if payload_len <= 32 * 1024 * 1024 {
                let mut buf = vec![0u8; payload_len];
                file.read_exact(&mut buf)?;
                moov_bytes = Some(buf);
                break;
            }
        }

        pos += box_size;
    }

    let moov = moov_bytes.ok_or_else(|| {
        UvError::Media(format!(
            "MP4 missing moov atom (has_ftyp={has_ftyp}): {}",
            path.display()
        ))
    })?;

    let mut info = MediaInfo {
        kind: Some(kind_guess),
        mime: mime_guess,
        has_audio: Some(false),
        ..MediaInfo::default()
    };

    let mut has_video = false;
    let mut has_audio = false;

    for (box_type, payload) in iter_isobmff_boxes(&moov) {
        if &box_type == b"mvhd" {
            parse_mvhd(payload, &mut info);
        } else if &box_type == b"trak" {
            parse_trak(payload, &mut info, &mut has_video, &mut has_audio);
        }
    }

    info.has_audio = Some(has_audio);
    if has_video {
        info.kind = Some(AssetKind::Video);
    } else if has_audio {
        info.kind = Some(AssetKind::Audio);
    }

    if info.bitrate_bps.is_none()
        && let Some(dur_ms) = info.duration_ms.filter(|&d| d > 0)
    {
        info.bitrate_bps = Some((u128::from(file_len) * 8_000 / dur_ms as u128) as u64);
    }

    Ok(info)
}

fn iter_isobmff_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let box_type = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (box_size, hdr_len) = if size32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let sz = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]) as usize;
            (sz, 16)
        } else if size32 == 0 {
            (data.len() - pos, 8)
        } else {
            (size32 as usize, 8)
        };

        if box_size < hdr_len || pos + box_size > data.len() {
            break;
        }
        out.push((box_type, &data[pos + hdr_len..pos + box_size]));
        pos += box_size;
    }
    out
}

fn parse_mvhd(payload: &[u8], info: &mut MediaInfo) {
    if payload.len() < 4 {
        return;
    }
    let version = payload[0];
    if version == 0 && payload.len() >= 20 {
        let creation = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
        let timescale = u32::from_be_bytes([payload[12], payload[13], payload[14], payload[15]]);
        let duration = u32::from_be_bytes([payload[16], payload[17], payload[18], payload[19]]);
        if timescale > 0 {
            info.duration_ms =
                Some(((u128::from(duration) * 1000) / u128::from(timescale)) as TsMs);
        }
        if u64::from(creation) > MP4_EPOCH_OFFSET_SECS {
            info.captured_at_ms =
                Some(((u64::from(creation) - MP4_EPOCH_OFFSET_SECS) * 1000) as i64);
        }
    } else if version == 1 && payload.len() >= 32 {
        let creation = u64::from_be_bytes([
            payload[4],
            payload[5],
            payload[6],
            payload[7],
            payload[8],
            payload[9],
            payload[10],
            payload[11],
        ]);
        let timescale = u32::from_be_bytes([payload[20], payload[21], payload[22], payload[23]]);
        let duration = u64::from_be_bytes([
            payload[24],
            payload[25],
            payload[26],
            payload[27],
            payload[28],
            payload[29],
            payload[30],
            payload[31],
        ]);
        if timescale > 0 {
            info.duration_ms =
                Some(((u128::from(duration) * 1000) / u128::from(timescale)) as TsMs);
        }
        if creation > MP4_EPOCH_OFFSET_SECS {
            info.captured_at_ms = Some(((creation - MP4_EPOCH_OFFSET_SECS) * 1000) as i64);
        }
    }
}

fn parse_trak(payload: &[u8], info: &mut MediaInfo, has_video: &mut bool, has_audio: &mut bool) {
    let mut track_width: Option<u32> = None;
    let mut track_height: Option<u32> = None;
    let mut track_rotation: Option<i16> = None;
    let mut handler_type: Option<[u8; 4]> = None;
    let mut mdhd_timescale: Option<u32> = None;
    let mut stsd_codec: Option<String> = None;
    let mut stts_sample_delta: Option<(u32, u32)> = None;

    for (box_type, box_payload) in iter_isobmff_boxes(payload) {
        if &box_type == b"tkhd" {
            if let Some((w, h, rot)) = parse_tkhd(box_payload) {
                if w > 0 && h > 0 {
                    track_width = Some(w);
                    track_height = Some(h);
                }
                track_rotation = Some(rot);
            }
        } else if &box_type == b"mdia" {
            for (m_type, m_payload) in iter_isobmff_boxes(box_payload) {
                if &m_type == b"hdlr" && m_payload.len() >= 12 {
                    handler_type = Some([m_payload[8], m_payload[9], m_payload[10], m_payload[11]]);
                } else if &m_type == b"mdhd" {
                    mdhd_timescale = parse_mdhd_timescale(m_payload);
                } else if &m_type == b"minf" {
                    for (minf_type, minf_payload) in iter_isobmff_boxes(m_payload) {
                        if &minf_type == b"stbl" {
                            for (st_type, st_payload) in iter_isobmff_boxes(minf_payload) {
                                if &st_type == b"stsd" {
                                    stsd_codec = parse_stsd_codec(st_payload);
                                } else if &st_type == b"stts" {
                                    stts_sample_delta = parse_stts_first(st_payload);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    match handler_type.as_ref() {
        Some(b"vide") => {
            *has_video = true;
            if info.width.is_none() {
                info.width = track_width;
            }
            if info.height.is_none() {
                info.height = track_height;
            }
            if info.rotation.is_none() {
                info.rotation = track_rotation.filter(|&r| r != 0);
            }
            if info.codec_video.is_none() {
                info.codec_video = stsd_codec.map(|c| map_mp4_codec_name(&c));
            }
            if info.fps.is_none()
                && let (Some(ts), Some((_count, delta))) = (mdhd_timescale, stts_sample_delta)
                && delta > 0
                && ts > 0
            {
                info.fps = Some(ts as f32 / delta as f32);
            }
        }
        Some(b"soun") => {
            *has_audio = true;
            if info.codec_audio.is_none() {
                info.codec_audio = stsd_codec.map(|c| map_mp4_codec_name(&c));
            }
        }
        _ => {}
    }
}

fn parse_tkhd(payload: &[u8]) -> Option<(u32, u32, i16)> {
    if payload.len() < 4 {
        return None;
    }
    let version = payload[0];
    let matrix_offset = match version {
        0 => 40,
        1 => 52,
        _ => return None,
    };
    if payload.len() < matrix_offset + 44 {
        return None;
    }

    let a = read_i32_be(&payload[matrix_offset..matrix_offset + 4]);
    let b = read_i32_be(&payload[matrix_offset + 4..matrix_offset + 8]);
    let angle = (f64::from(b)).atan2(f64::from(a)).to_degrees().round() as i32;
    let rotation = normalize_rotation(angle);

    let dim_offset = matrix_offset + 36;
    let w_fixed = read_u32_be(&payload[dim_offset..dim_offset + 4]);
    let h_fixed = read_u32_be(&payload[dim_offset + 4..dim_offset + 8]);
    Some((w_fixed >> 16, h_fixed >> 16, rotation))
}

fn parse_mdhd_timescale(payload: &[u8]) -> Option<u32> {
    if payload.len() < 4 {
        return None;
    }
    match payload[0] {
        0 if payload.len() >= 16 => Some(read_u32_be(&payload[12..16])),
        1 if payload.len() >= 24 => Some(read_u32_be(&payload[20..24])),
        _ => None,
    }
}

fn parse_stsd_codec(payload: &[u8]) -> Option<String> {
    // 4 bytes version/flags + 4 bytes entry_count + first entry (4 bytes size + 4 bytes fourcc)
    if payload.len() < 16 {
        return None;
    }
    let count = read_u32_be(&payload[4..8]);
    if count == 0 {
        return None;
    }
    let fourcc = String::from_utf8_lossy(&payload[12..16]).to_string();
    Some(fourcc)
}

fn parse_stts_first(payload: &[u8]) -> Option<(u32, u32)> {
    if payload.len() < 16 {
        return None;
    }
    let count = read_u32_be(&payload[4..8]);
    if count == 0 {
        return None;
    }
    let sample_count = read_u32_be(&payload[8..12]);
    let sample_delta = read_u32_be(&payload[12..16]);
    Some((sample_count, sample_delta))
}

fn map_mp4_codec_name(fourcc: &str) -> String {
    match fourcc {
        "avc1" | "avc3" => "h264".to_owned(),
        "hvc1" | "hev1" => "hevc".to_owned(),
        "vp09" => "vp9".to_owned(),
        "av01" => "av1".to_owned(),
        "mp4a" => "aac".to_owned(),
        "Opus" => "opus".to_owned(),
        other => other.to_owned(),
    }
}

fn read_u32_be(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn read_i32_be(b: &[u8]) -> i32 {
    i32::from_be_bytes([b[0], b[1], b[2], b[3]])
}
