use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::{DynamicImage, ImageFormat, RgbaImage as ImageRgba};
use uv_core::{RgbaImage, ThumbRequest, ThumbResult, ThumbVariant, Thumbnailer, TsMs, UvError};

use crate::exif::extract_exif_from_file;
use crate::hash::{hash_to_hex, phash_from_dynamic};
use crate::probe::find_binary_in_path;

fn is_ffmpeg_only_image_extension(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("heic" | "heif" | "avif")
    )
}

/// Extended thumbnail output including computed `aspect_ratio` and perceptual hash.
#[derive(Clone, Debug, PartialEq)]
pub struct ThumbDetails {
    pub result: ThumbResult,
    pub aspect_ratio: f32,
    pub phash: u64,
}

/// Default [`uv_core::Thumbnailer`] backed by `image`, `fast_image_resize`, and optional `ffmpeg`.
#[derive(Clone, Debug)]
pub struct DefaultThumbnailer {
    ffmpeg_path: Option<PathBuf>,
}

impl Default for DefaultThumbnailer {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultThumbnailer {
    /// Creates a thumbnailer that auto-discovers `ffmpeg` on `PATH` for video keyframe extraction.
    pub fn new() -> Self {
        Self {
            ffmpeg_path: find_binary_in_path("ffmpeg"),
        }
    }

    /// Creates a thumbnailer with an explicit `ffmpeg` path (or `None` to disable sidecar calls).
    pub fn with_ffmpeg(ffmpeg_path: Option<PathBuf>) -> Self {
        Self { ffmpeg_path }
    }

    /// Generates a thumbnail and returns extended metadata (`aspect_ratio`, `phash`, `dominant_color`).
    pub fn generate_with_details(
        &self,
        path: &Path,
        req: ThumbRequest,
    ) -> Result<ThumbDetails, UvError> {
        if req.max_edge_px == 0 {
            return Err(UvError::InvalidInput(
                "max_edge_px must be greater than 0".to_owned(),
            ));
        }

        let dyn_img = self.load_source_image(path, req.ts_ms)?;
        self.encode_thumbnail_from_dynamic(dyn_img, req)
    }

    /// Generates a thumbnail directly from an in-memory [`uv_core::RgbaImage`].
    pub fn thumbnail_from_rgba(
        &self,
        rgba: &RgbaImage,
        req: ThumbRequest,
    ) -> Result<ThumbDetails, UvError> {
        if req.max_edge_px == 0 {
            return Err(UvError::InvalidInput(
                "max_edge_px must be greater than 0".to_owned(),
            ));
        }
        let buf =
            ImageRgba::from_raw(rgba.width, rgba.height, rgba.data.clone()).ok_or_else(|| {
                UvError::InvalidInput(format!(
                    "invalid RGBA buffer length {} for {}x{}",
                    rgba.data.len(),
                    rgba.width,
                    rgba.height
                ))
            })?;
        self.encode_thumbnail_from_dynamic(DynamicImage::ImageRgba8(buf), req)
    }

    fn load_source_image(&self, path: &Path, ts_ms: Option<TsMs>) -> Result<DynamicImage, UvError> {
        if !path.is_file() {
            return Err(UvError::StaleAsset(format!(
                "media file not found: {}",
                path.display()
            )));
        }

        if is_video_extension(path) {
            return self.extract_video_frame_image(path, ts_ms.unwrap_or(0));
        }

        let decoded = image::ImageReader::open(path)
            .map_err(|e| UvError::Media(format!("failed to open image {}: {e}", path.display())))
            .and_then(|reader| {
                reader
                    .with_guessed_format()
                    .map_err(|e| UvError::Media(format!("failed to detect image format: {e}")))
            })
            .and_then(|reader| {
                reader.decode().map_err(|e| {
                    UvError::Media(format!("failed to decode image {}: {e}", path.display()))
                })
            });
        let mut img = match decoded {
            Ok(img) => img,
            Err(primary_error) if is_ffmpeg_only_image_extension(path) => self
                .decode_image_with_ffmpeg(path)
                .map_err(|ffmpeg_error| {
                    UvError::Media(format!(
                        "{primary_error}; ffmpeg fallback failed: {ffmpeg_error}"
                    ))
                })?,
            Err(err) => return Err(err),
        };

        if let Ok(Some(exif)) = extract_exif_from_file(path)
            && let Some(orient) = exif.orientation
        {
            img = apply_exif_orientation(img, orient);
        }
        Ok(img)
    }

    fn decode_image_with_ffmpeg(&self, path: &Path) -> Result<DynamicImage, UvError> {
        let ffmpeg = self.ffmpeg_path.as_deref().ok_or_else(|| {
            UvError::UnsupportedCodec(format!("cannot decode {} without ffmpeg", path.display()))
        })?;

        let output = Command::new(ffmpeg)
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"])
            .output()
            .map_err(|e| {
                UvError::Media(format!("failed to run ffmpeg for {}: {e}", path.display()))
            })?;

        if !output.status.success() {
            return Err(UvError::Media(format!(
                "ffmpeg could not decode {}: {}",
                path.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        if output.stdout.is_empty() {
            return Err(UvError::Media(format!(
                "ffmpeg produced no image data for {}",
                path.display()
            )));
        }

        image::load_from_memory_with_format(&output.stdout, ImageFormat::Png).map_err(|e| {
            UvError::Media(format!(
                "failed to decode ffmpeg PNG for {}: {e}",
                path.display()
            ))
        })
    }

    fn extract_video_frame_image(&self, path: &Path, ts_ms: TsMs) -> Result<DynamicImage, UvError> {
        let ffmpeg = self.ffmpeg_path.as_deref().ok_or_else(|| {
            UvError::UnsupportedCodec(format!(
                "cannot extract video frame from {} without ffmpeg",
                path.display()
            ))
        })?;

        let ts_sec = (ts_ms.max(0) as f64) / 1000.0;
        let hw_res = Command::new(ffmpeg)
            .args([
                "-v",
                "error",
                "-hwaccel",
                "auto",
                "-skip_frame",
                "nokey",
                "-ss",
                &format!("{ts_sec:.3}"),
                "-i",
            ])
            .arg(path)
            .args([
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ])
            .output();

        let output = match hw_res {
            Ok(out) if out.status.success() && !out.stdout.is_empty() => out,
            _ => Command::new(ffmpeg)
                .args(["-v", "error", "-ss", &format!("{ts_sec:.3}"), "-i"])
                .arg(path)
                .args([
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ])
                .output()?,
        };

        if !output.status.success() || output.stdout.is_empty() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(UvError::Media(format!(
                "ffmpeg frame extraction failed for {}: {}",
                path.display(),
                stderr.trim()
            )));
        }

        image::load_from_memory_with_format(&output.stdout, ImageFormat::Png).map_err(|e| {
            UvError::Media(format!(
                "failed to decode extracted video frame from {}: {e}",
                path.display()
            ))
        })
    }

    fn encode_thumbnail_from_dynamic(
        &self,
        dyn_img: DynamicImage,
        req: ThumbRequest,
    ) -> Result<ThumbDetails, UvError> {
        let src_rgba = dyn_img.to_rgba8();
        let src_w = src_rgba.width();
        let src_h = src_rgba.height();
        if src_w == 0 || src_h == 0 {
            return Err(UvError::InvalidInput(
                "cannot generate thumbnail for zero-sized image".to_owned(),
            ));
        }

        let (dst_w, dst_h) = fit_within_max_edge(src_w, src_h, req.max_edge_px);

        let resized_rgba = if dst_w == src_w && dst_h == src_h {
            src_rgba.into_raw()
        } else {
            let src_fir = FirImage::from_vec_u8(src_w, src_h, src_rgba.into_raw(), PixelType::U8x4)
                .map_err(|e| UvError::Media(format!("fast_image_resize source error: {e}")))?;
            let mut dst_fir = FirImage::new(dst_w, dst_h, PixelType::U8x4);
            let mut resizer = Resizer::new();
            resizer
                .resize(
                    &src_fir,
                    &mut dst_fir,
                    &ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3)),
                )
                .map_err(|e| UvError::Media(format!("fast_image_resize failed: {e}")))?;
            dst_fir.into_vec()
        };

        let dominant_color = compute_dominant_color(&resized_rgba);
        let ratio = aspect_ratio(dst_w, dst_h).unwrap_or(1.0);

        let resized_buf = ImageRgba::from_raw(dst_w, dst_h, resized_rgba).ok_or_else(|| {
            UvError::Media("internal error constructing resized RGBA buffer".to_owned())
        })?;
        let resized_dyn = DynamicImage::ImageRgba8(resized_buf);
        let phash = phash_from_dynamic(&resized_dyn);

        if let Some(parent) = req.out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let format = target_format_for_path(&req.out_path);
        let mut encoded = Vec::new();
        let mut cursor = Cursor::new(&mut encoded);
        match format {
            ImageFormat::Jpeg => {
                resized_dyn
                    .to_rgb8()
                    .write_to(&mut cursor, ImageFormat::Jpeg)
                    .map_err(|e| UvError::Media(format!("failed to encode JPEG thumb: {e}")))?;
            }
            other => {
                resized_dyn.write_to(&mut cursor, other).map_err(|e| {
                    UvError::Media(format!("failed to encode {other:?} thumb: {e}"))
                })?;
            }
        }

        fs::write(&req.out_path, &encoded)?;
        let bytes = encoded.len() as u64;

        Ok(ThumbDetails {
            result: ThumbResult {
                path: req.out_path,
                width: dst_w,
                height: dst_h,
                bytes,
                dominant_color,
            },
            aspect_ratio: ratio,
            phash,
        })
    }
}

impl Thumbnailer for DefaultThumbnailer {
    fn thumbnail(&self, path: &Path, req: ThumbRequest) -> Result<ThumbResult, UvError> {
        Ok(self.generate_with_details(path, req)?.result)
    }
}

/// Builds a content-addressed relative thumbnail path `<aa>/<bb>/<hash>_<variant>.<ext>`.
pub fn content_addressed_rel_path(
    content_hash: &[u8; 16],
    variant: ThumbVariant,
    ts_ms: Option<TsMs>,
    ext: &str,
) -> PathBuf {
    let hex_hash = hash_to_hex(content_hash);
    let aa = &hex_hash[0..2];
    let bb = &hex_hash[2..4];
    let suffix = match variant {
        ThumbVariant::Thumb256 => "256".to_owned(),
        ThumbVariant::Thumb1024 => "1024".to_owned(),
        ThumbVariant::Poster => "poster".to_owned(),
        ThumbVariant::Keyframe => format!("keyframe_{}", ts_ms.unwrap_or(0).max(0)),
    };
    let clean_ext = ext.trim_start_matches('.');
    PathBuf::from(aa)
        .join(bb)
        .join(format!("{hex_hash}_{suffix}.{clean_ext}"))
}

/// Computes `width / height` aspect ratio, returning `None` if either dimension is zero.
pub fn aspect_ratio(width: u32, height: u32) -> Option<f32> {
    if width == 0 || height == 0 {
        None
    } else {
        Some(width as f32 / height as f32)
    }
}

/// Computes target thumbnail dimensions keeping aspect ratio and bounding `max(w, h) <= max_edge_px`.
pub fn fit_within_max_edge(src_w: u32, src_h: u32, max_edge_px: u32) -> (u32, u32) {
    let longest = src_w.max(src_h);
    if longest <= max_edge_px {
        return (src_w.max(1), src_h.max(1));
    }
    let scale = f64::from(max_edge_px) / f64::from(longest);
    let dst_w = ((f64::from(src_w) * scale).round() as u32).max(1);
    let dst_h = ((f64::from(src_h) * scale).round() as u32).max(1);
    (dst_w, dst_h)
}

/// Extracts the dominant `#RRGGBB` hex color from a row-major RGBA8 buffer using 64-bin RGB quantization.
pub fn compute_dominant_color(rgba: &[u8]) -> Option<String> {
    if rgba.len() < 4 {
        return None;
    }

    #[derive(Clone, Copy, Default)]
    struct Bucket {
        count: u64,
        sum_r: u64,
        sum_g: u64,
        sum_b: u64,
    }

    let mut buckets = [Bucket::default(); 64];
    let mut opaque_count = 0_u64;
    let mut fallback_r = 0_u64;
    let mut fallback_g = 0_u64;
    let mut fallback_b = 0_u64;
    let mut total_pixels = 0_u64;

    for px in rgba.as_chunks::<4>().0 {
        let (r, g, b, a) = (u64::from(px[0]), u64::from(px[1]), u64::from(px[2]), px[3]);
        total_pixels += 1;
        fallback_r += r;
        fallback_g += g;
        fallback_b += b;

        if a < 128 {
            continue;
        }
        opaque_count += 1;
        let idx = (((px[0] >> 6) as usize) << 4)
            | (((px[1] >> 6) as usize) << 2)
            | ((px[2] >> 6) as usize);
        buckets[idx].count += 1;
        buckets[idx].sum_r += r;
        buckets[idx].sum_g += g;
        buckets[idx].sum_b += b;
    }

    if total_pixels == 0 {
        return None;
    }

    if opaque_count == 0 {
        let r = (fallback_r / total_pixels) as u8;
        let g = (fallback_g / total_pixels) as u8;
        let b = (fallback_b / total_pixels) as u8;
        return Some(format!("#{r:02X}{g:02X}{b:02X}"));
    }

    let best = buckets
        .iter()
        .max_by_key(|b| b.count)
        .filter(|b| b.count > 0)?;

    let r = (best.sum_r / best.count) as u8;
    let g = (best.sum_g / best.count) as u8;
    let b = (best.sum_b / best.count) as u8;
    Some(format!("#{r:02X}{g:02X}{b:02X}"))
}

fn target_format_for_path(path: &Path) -> ImageFormat {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match ext.as_str() {
        "png" => ImageFormat::Png,
        "jpg" | "jpeg" => ImageFormat::Jpeg,
        _ => ImageFormat::WebP,
    }
}

fn is_video_extension(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "mp4" | "m4v" | "mov" | "mkv" | "webm" | "avi" | "wmv" | "ts" | "mts"
        )
    })
}

fn apply_exif_orientation(img: DynamicImage, orientation: u16) -> DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("uv-thumb-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn heic_without_ffmpeg_reports_a_decode_error() {
        let dir = temp_dir("heic-no-ffmpeg");
        let path = dir.join("broken.heic");
        fs::write(&path, b"not a real heic").expect("write fixture");

        let thumb = DefaultThumbnailer::with_ffmpeg(None);
        let error = thumb
            .generate_with_details(
                &path,
                ThumbRequest {
                    variant: ThumbVariant::Thumb256,
                    max_edge_px: 64,
                    ts_ms: None,
                    out_path: dir.join("out.webp"),
                },
            )
            .expect_err("must fail without ffmpeg");

        assert!(matches!(
            error,
            UvError::Media(_) | UvError::UnsupportedCodec(_)
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn avif_decodes_through_ffmpeg_fallback_when_available() {
        let Some(ffmpeg) = find_binary_in_path("ffmpeg") else {
            return;
        };
        let dir = temp_dir("avif");
        let source = dir.join("sample.avif");
        let generated = Command::new(&ffmpeg)
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=64x64:d=1",
                "-frames:v",
                "1",
                "-y",
            ])
            .arg(&source)
            .status()
            .map(|status| status.success())
            .unwrap_or(false);
        if !generated || !source.is_file() {
            let _ = fs::remove_dir_all(&dir);
            return;
        }

        let thumb = DefaultThumbnailer::with_ffmpeg(Some(ffmpeg));
        let out_path = dir.join("out.webp");
        let details = thumb
            .generate_with_details(
                &source,
                ThumbRequest {
                    variant: ThumbVariant::Thumb256,
                    max_edge_px: 64,
                    ts_ms: None,
                    out_path: out_path.clone(),
                },
            )
            .expect("avif thumbnail through ffmpeg fallback");

        assert!((details.aspect_ratio - 1.0).abs() < 0.01);
        assert!(out_path.is_file());
        assert!(details.result.bytes > 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
