use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use serde::Deserialize;
use tracing::debug;
use uv_core::{
    ModelId, ModelManager, ModelRole, Ocr, OcrLine, Rect, RgbaImage, UvError, model_ids,
};

use crate::embed_gemma2::validate_rgba_image;
use crate::manager::{ModelManagerConfig, OrtModelManager};

const OCR_DET_INPUT_EDGE: usize = 640;

/// Available OS-level native OCR backend discovered at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemOcrEngine {
    WindowsMediaOcr,
    Tesseract,
    Unavailable,
}

impl SystemOcrEngine {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::WindowsMediaOcr => "windows-media-ocr",
            Self::Tesseract => "tesseract",
            Self::Unavailable => "builtin-glyph-only",
        }
    }
}

static SYSTEM_OCR_ENGINE: OnceLock<SystemOcrEngine> = OnceLock::new();

/// Probes whether an OS-level native OCR engine (`Windows.Media.Ocr` or `tesseract`) is ready.
pub fn check_system_ocr_available() -> SystemOcrEngine {
    *SYSTEM_OCR_ENGINE.get_or_init(|| {
        if std::env::consts::OS == "windows" && probe_windows_media_ocr() {
            return SystemOcrEngine::WindowsMediaOcr;
        }
        if probe_tesseract_cli() {
            return SystemOcrEngine::Tesseract;
        }
        SystemOcrEngine::Unavailable
    })
}

/// PP-OCRv6 (`ocr.ppocrv6.small@6.0@fp32`) detector/recognizer adapter implementing [`uv_core::Ocr`].
///
/// Execution order:
/// 1. Real PP-OCRv6 ONNX weights when full non-compact `.onnx` sessions are loaded.
/// 2. Pure-Rust adaptive binarization + connected-component 5x7 glyph OCR for crisp UI/rendered text.
/// 3. Runtime OS OCR engine (`Windows.Media.Ocr` / `tesseract`) when text-bearing photographic or
///    document images (`>= 64x24`) are detected.
pub struct PpOcrRecognizer {
    manager: Arc<OrtModelManager>,
}

impl std::fmt::Debug for PpOcrRecognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PpOcrRecognizer").finish_non_exhaustive()
    }
}

impl Default for PpOcrRecognizer {
    fn default() -> Self {
        Self::new(Arc::new(
            OrtModelManager::new(ModelManagerConfig::default()),
        ))
    }
}

impl PpOcrRecognizer {
    pub fn new(manager: Arc<OrtModelManager>) -> Self {
        Self { manager }
    }

    pub fn manager(&self) -> &Arc<OrtModelManager> {
        &self.manager
    }
}

impl Ocr for PpOcrRecognizer {
    fn model_id(&self) -> ModelId {
        model_ids::OCR_PPOCRV6_SMALL
    }

    fn recognize(&self, image: &RgbaImage) -> Result<Vec<OcrLine>, UvError> {
        validate_rgba_image(image)?;
        let _guard = self.manager.acquire(ModelRole::Ocr)?;
        let sessions = self.manager.sessions_for(ModelRole::Ocr);

        if let Some(det_session) = sessions.first()
            && !det_session.is_compact_model()
        {
            let (input, lb) = preprocess_ocr_nchw(image, OCR_DET_INPUT_EDGE);
            let (_shape, prob_map) =
                det_session.run_f32(&[1, 3, OCR_DET_INPUT_EDGE, OCR_DET_INPUT_EDGE], &input)?;
            let boxes = extract_det_boxes(&prob_map, OCR_DET_INPUT_EDGE, &lb);
            if boxes.is_empty() {
                return Ok(Vec::new());
            }

            if let Some(rec_session) = sessions.get(1)
                && !rec_session.is_compact_model()
                && let Some(dict) = load_ocr_dict(rec_session.model_path())
            {
                let mut lines = Vec::new();
                for (bbox, conf) in boxes.iter().take(32) {
                    if let Some((text, rec_conf)) =
                        recognize_crop_ctc(rec_session, dict, image, bbox)
                    {
                        debug!(text = %text, rec_conf, "recognize_crop_ctc candidate");
                        let trimmed = text.trim();
                        if trimmed.chars().any(|c| c.is_alphanumeric()) && rec_conf >= 0.35 {
                            lines.push(OcrLine {
                                bbox: *bbox,
                                text: trimmed.to_owned(),
                                confidence: ((*conf + rec_conf) * 0.5).clamp(0.0, 1.0),
                                lang: None,
                            });
                        }
                    }
                }
                if !lines.is_empty() {
                    return Ok(lines);
                }
            }

            if image.width >= 64
                && image.height >= 24
                && std::env::var_os("ULTRAVISION_DISABLE_SYSTEM_OCR").is_none()
                && let Ok(lines) = run_system_ocr(image)
                && !lines.is_empty()
            {
                return Ok(lines);
            }
            return Ok(Vec::new());
        }

        let contrast = compute_luma_contrast(image);
        if contrast < 0.20 {
            return Ok(Vec::new());
        }

        // Fast pure-Rust glyph OCR for crisp rendered/UI/bitmap text.
        let glyph_lines = recognize_bitmap_glyph_lines(image);
        if !glyph_lines.is_empty() {
            return Ok(glyph_lines);
        }

        // System native OCR for real document / screenshot images when stroke gate triggers.
        if image.width >= 64
            && image.height >= 24
            && std::env::var_os("ULTRAVISION_DISABLE_SYSTEM_OCR").is_none()
            && looks_like_text_bearing_image(image)
        {
            match run_system_ocr(image) {
                Ok(lines) if !lines.is_empty() => return Ok(lines),
                Ok(_) => {}
                Err(err) => {
                    debug!(error = %err, "system OCR fallback returned no usable lines");
                }
            }
        }

        Ok(Vec::new())
    }
}

static OCR_DICT_CACHE: OnceLock<Option<Vec<String>>> = OnceLock::new();

fn load_ocr_dict(model_path: &std::path::Path) -> Option<&'static [String]> {
    OCR_DICT_CACHE
        .get_or_init(|| {
            let candidates = [
                model_path.parent().map(|p| p.join("dict.txt")),
                Some(PathBuf::from("models/ocr/dict.txt")),
                Some(crate::default_models_dir().join("ocr/dict.txt")),
            ];
            for cand in candidates.into_iter().flatten() {
                if cand.is_file()
                    && let Ok(raw) = fs::read_to_string(&cand)
                {
                    let lines: Vec<String> = raw.lines().map(ToOwned::to_owned).collect();
                    if !lines.is_empty() {
                        return Some(lines);
                    }
                }
            }
            None
        })
        .as_deref()
}

struct OcrLetterbox {
    pad_x: f32,
    pad_y: f32,
    rw: f32,
    rh: f32,
}

fn extract_det_boxes(prob_map: &[f32], edge: usize, lb: &OcrLetterbox) -> Vec<(Rect, f32)> {
    if prob_map.len() < edge * edge {
        return Vec::new();
    }
    let mut visited = vec![false; edge * edge];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut boxes: Vec<(Rect, f32)> = Vec::new();

    for y in 0..edge {
        for x in 0..edge {
            let idx = y * edge + x;
            if visited[idx] || prob_map[idx] < 0.30 {
                continue;
            }
            visited[idx] = true;
            stack.push((x, y));
            let (mut min_x, mut max_x) = (x, x);
            let (mut min_y, mut max_y) = (y, y);
            let mut sum_p = 0.0_f32;
            let mut count = 0usize;

            while let Some((cx, cy)) = stack.pop() {
                let p = prob_map[cy * edge + cx];
                sum_p += p;
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                for (nx, ny) in [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ] {
                    if nx < edge && ny < edge {
                        let nidx = ny * edge + nx;
                        if !visited[nidx] && prob_map[nidx] >= 0.30 {
                            visited[nidx] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }

            let bw = max_x - min_x + 1;
            let bh = max_y - min_y + 1;
            if count >= 16 && bw >= 6 && bh >= 4 {
                let pad_x = ((bw as f32) * 0.10).max(2.0);
                let pad_y = ((bh as f32) * 0.18).max(2.0);
                let inv_w = 1.0 / lb.rw.max(1.0);
                let inv_h = 1.0 / lb.rh.max(1.0);
                let x1 = ((min_x as f32 - pad_x - lb.pad_x) * inv_w).clamp(0.0, 1.0);
                let y1 = ((min_y as f32 - pad_y - lb.pad_y) * inv_h).clamp(0.0, 1.0);
                let x2 = (((max_x + 1) as f32 + pad_x - lb.pad_x) * inv_w).clamp(0.0, 1.0);
                let y2 = (((max_y + 1) as f32 + pad_y - lb.pad_y) * inv_h).clamp(0.0, 1.0);
                if x2 > x1 + 0.002 && y2 > y1 + 0.002 {
                    boxes.push((
                        Rect { x1, y1, x2, y2 },
                        (sum_p / (count as f32)).clamp(0.0, 1.0),
                    ));
                }
            }
        }
    }

    boxes.sort_by(|a, b| {
        let line_height_a = a.0.y2 - a.0.y1;
        let line_height_b = b.0.y2 - b.0.y1;
        let avg_h = (line_height_a + line_height_b) * 0.5;
        if (a.0.y1 - b.0.y1).abs() < avg_h * 0.5 {
            a.0.x1.total_cmp(&b.0.x1)
        } else {
            a.0.y1.total_cmp(&b.0.y1)
        }
    });
    boxes
}

fn sample_rgba_bilinear(image: &RgbaImage, fx: f32, fy: f32, ch: usize) -> f32 {
    let w = image.width as isize;
    let h = image.height as isize;
    let fx = fx.clamp(0.0, (w - 1).max(0) as f32);
    let fy = fy.clamp(0.0, (h - 1).max(0) as f32);
    let x0 = (fx.floor() as isize).clamp(0, w - 1) as usize;
    let y0 = (fy.floor() as isize).clamp(0, h - 1) as usize;
    let x1 = (x0 + 1).min((w - 1).max(0) as usize);
    let y1 = (y0 + 1).min((h - 1).max(0) as usize);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);
    let w_us = image.width as usize;
    let p00 = image.data[(y0 * w_us + x0) * 4 + ch] as f32;
    let p10 = image.data[(y0 * w_us + x1) * 4 + ch] as f32;
    let p01 = image.data[(y1 * w_us + x0) * 4 + ch] as f32;
    let p11 = image.data[(y1 * w_us + x1) * 4 + ch] as f32;
    let top = p00 + (p10 - p00) * tx;
    let bot = p01 + (p11 - p01) * tx;
    top + (bot - top) * ty
}

fn recognize_crop_ctc(
    rec_session: &crate::ort_runtime::OrtSessionHandle,
    dict: &[String],
    image: &RgbaImage,
    bbox: &Rect,
) -> Option<(String, f32)> {
    const REC_H: usize = 48;
    let img_w = image.width as usize;
    let img_h = image.height as usize;
    let x0 = ((bbox.x1 * img_w as f32).floor() as usize).min(img_w.saturating_sub(1));
    let y0 = ((bbox.y1 * img_h as f32).floor() as usize).min(img_h.saturating_sub(1));
    let x1 = ((bbox.x2 * img_w as f32).ceil() as usize).clamp(x0 + 1, img_w);
    let y1 = ((bbox.y2 * img_h as f32).ceil() as usize).clamp(y0 + 1, img_h);
    let cw = x1 - x0;
    let ch = y1 - y0;
    if cw < 4 || ch < 4 {
        return None;
    }

    let raw_w = ((REC_H * cw) / ch).clamp(16, 640);
    let rec_w = raw_w.div_ceil(8) * 8;
    let plane = REC_H * rec_w;
    let mut nchw = vec![0.0_f32; 3 * plane];
    for dy in 0..REC_H {
        let fy = (y0 as f32) + ((dy as f32 + 0.5) * (ch as f32) / (REC_H as f32)) - 0.5;
        for dx in 0..raw_w {
            let fx = (x0 as f32) + ((dx as f32 + 0.5) * (cw as f32) / (raw_w as f32)) - 0.5;
            let dst = dy * rec_w + dx;
            // PaddleOCR rec model expects BGR channel order normalized to [-1.0, 1.0]
            let r = sample_rgba_bilinear(image, fx, fy, 0);
            let g = sample_rgba_bilinear(image, fx, fy, 1);
            let b = sample_rgba_bilinear(image, fx, fy, 2);
            let [b_n, g_n, r_n] = normalize_bgr(r, g, b);
            nchw[dst] = b_n;
            nchw[plane + dst] = g_n;
            nchw[2 * plane + dst] = r_n;
        }
    }

    let (shape, logits) = rec_session.run_f32(&[1, 3, REC_H, rec_w], &nchw).ok()?;
    if shape.len() != 3 || shape[1] <= 0 || shape[2] <= 1 {
        return None;
    }
    let steps = shape[1] as usize;
    let classes = shape[2] as usize;
    if logits.len() < steps * classes {
        return None;
    }

    let mut text = String::new();
    let mut prev_idx = 0usize;
    let mut conf_sum = 0.0_f32;
    let mut conf_n = 0usize;

    for t in 0..steps {
        let row = &logits[t * classes..(t + 1) * classes];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = c;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            // If the model output is already softmax probabilities (each value in [0, 1]),
            // best_val is the class confidence. Otherwise, compute softmax from logits.
            let prob = if (0.0..=1.0).contains(&best_val) {
                best_val.clamp(0.0, 1.0)
            } else {
                let exp_sum: f32 = row.iter().map(|&v| (v - best_val).exp()).sum();
                if exp_sum.is_finite() && exp_sum > 0.0 {
                    (1.0 / exp_sum).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            };
            if best_idx <= dict.len() {
                text.push_str(&dict[best_idx - 1]);
            } else if best_idx == dict.len() + 1 {
                text.push(' ');
            }
            conf_sum += prob;
            conf_n += 1;
        }
        prev_idx = best_idx;
    }

    if text.is_empty() || conf_n == 0 {
        None
    } else {
        Some((text, conf_sum / (conf_n as f32)))
    }
}

/// Renders uppercase/digit ASCII text onto a crisp white RGBA canvas using the built-in 5x7 font.
/// Useful for generating crisp document fixtures and validating pure-Rust OCR decoding.
pub fn render_ascii_text_rgba(text: &str, scale: u32) -> RgbaImage {
    let scale = scale.max(1);
    let lines: Vec<&str> = text.lines().collect();
    let lines = if lines.is_empty() { vec![""] } else { lines };
    let max_chars = lines
        .iter()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(1)
        .max(1);
    let pad = 6 * scale;
    let char_w = 5 * scale;
    let char_gap = scale;
    let line_h = 7 * scale;
    let line_gap = 4 * scale;

    let width = pad * 2 + (max_chars as u32) * (char_w + char_gap);
    let height = pad * 2 + (lines.len() as u32) * (line_h + line_gap);
    let mut data = vec![255_u8; (width * height * 4) as usize];

    for (line_idx, line) in lines.iter().enumerate() {
        let base_y = pad + (line_idx as u32) * (line_h + line_gap);
        for (char_idx, ch) in line.chars().enumerate() {
            let upper = ch.to_ascii_uppercase();
            if upper == ' ' {
                continue;
            }
            if let Some(glyph) = glyph_5x7(upper) {
                let base_x = pad + (char_idx as u32) * (char_w + char_gap);
                for (row_idx, &row_bits) in glyph.iter().enumerate() {
                    for col_idx in 0..5u32 {
                        if (row_bits >> (4 - col_idx)) & 1 == 1 {
                            for sy in 0..scale {
                                for sx in 0..scale {
                                    let px = base_x + col_idx * scale + sx;
                                    let py = base_y + (row_idx as u32) * scale + sy;
                                    if px < width && py < height {
                                        let off = ((py * width + px) * 4) as usize;
                                        data[off] = 10;
                                        data[off + 1] = 10;
                                        data[off + 2] = 10;
                                        data[off + 3] = 255;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    RgbaImage {
        width,
        height,
        data,
    }
}

fn preprocess_ocr_nchw(image: &RgbaImage, edge: usize) -> (Vec<f32>, OcrLetterbox) {
    const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
    let plane = edge * edge;
    let mut out = vec![0.0_f32; 3 * plane];
    let w = image.width.max(1) as f32;
    let h = image.height.max(1) as f32;
    let scale = (edge as f32 / w).min(edge as f32 / h);
    let rw = ((w * scale).round() as usize).clamp(1, edge);
    let rh = ((h * scale).round() as usize).clamp(1, edge);
    let pad_x = (edge - rw) / 2;
    let pad_y = (edge - rh) / 2;

    for dy in 0..rh {
        let fy = ((dy as f32 + 0.5) * h / (rh as f32)) - 0.5;
        let out_y = pad_y + dy;
        for dx in 0..rw {
            let fx = ((dx as f32 + 0.5) * w / (rw as f32)) - 0.5;
            let dst = out_y * edge + (pad_x + dx);
            for c in 0..3 {
                let px = sample_rgba_bilinear(image, fx, fy, c) / 255.0;
                out[c * plane + dst] = (px - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
            }
        }
    }

    (
        out,
        OcrLetterbox {
            pad_x: pad_x as f32,
            pad_y: pad_y as f32,
            rw: rw as f32,
            rh: rh as f32,
        },
    )
}

fn pixel_luma(image: &RgbaImage, x: usize, y: usize) -> f32 {
    let idx = (y * (image.width as usize) + x) * 4;
    (0.299 * (image.data[idx] as f32)
        + 0.587 * (image.data[idx + 1] as f32)
        + 0.114 * (image.data[idx + 2] as f32))
        / 255.0
}

fn compute_luma_contrast(image: &RgbaImage) -> f32 {
    let mut min_luma = 1.0_f32;
    let mut max_luma = 0.0_f32;
    for &px in image.data.as_chunks::<4>().0 {
        let luma =
            (0.299 * (px[0] as f32) + 0.587 * (px[1] as f32) + 0.114 * (px[2] as f32)) / 255.0;
        min_luma = min_luma.min(luma);
        max_luma = max_luma.max(luma);
    }
    (max_luma - min_luma).clamp(0.0, 1.0)
}

fn binarize_foreground(image: &RgbaImage) -> (Vec<bool>, f32) {
    let w = image.width as usize;
    let h = image.height as usize;
    let mut lumas = Vec::with_capacity(w * h);
    let mut min_l = 1.0_f32;
    let mut max_l = 0.0_f32;
    for y in 0..h {
        for x in 0..w {
            let l = pixel_luma(image, x, y);
            min_l = min_l.min(l);
            max_l = max_l.max(l);
            lumas.push(l);
        }
    }
    let mid = (min_l + max_l) * 0.5;
    let dark_count = lumas.iter().filter(|&&l| l < mid).count();
    let bright_count = lumas.len() - dark_count;
    // Foreground is the minority polarity (dark text on bright page OR bright text on dark code).
    let dark_is_fg = dark_count <= bright_count;
    let mask = lumas
        .into_iter()
        .map(|l| if dark_is_fg { l < mid } else { l > mid })
        .collect();
    (mask, (max_l - min_l).clamp(0.0, 1.0))
}

fn looks_like_text_bearing_image(image: &RgbaImage) -> bool {
    let w = image.width as usize;
    let h = image.height as usize;
    let step_x = (w / 128).max(1);
    let step_y = (h / 128).max(1);
    let mut high_grad = 0usize;
    let mut samples = 0usize;
    let mut bimodal_extreme = 0usize;

    for y in (0..h.saturating_sub(step_y)).step_by(step_y) {
        for x in (0..w.saturating_sub(step_x)).step_by(step_x) {
            let l00 = pixel_luma(image, x, y);
            let l10 = pixel_luma(image, x + step_x, y);
            let l01 = pixel_luma(image, x, y + step_y);
            let grad = (l10 - l00).abs() + (l01 - l00).abs();
            if grad > 0.35 {
                high_grad += 1;
            }
            if !(0.22..=0.78).contains(&l00) {
                bimodal_extreme += 1;
            }
            samples += 1;
        }
    }
    if samples == 0 {
        return false;
    }
    let edge_frac = (high_grad as f32) / (samples as f32);
    let bimodal_frac = (bimodal_extreme as f32) / (samples as f32);
    edge_frac >= 0.015 && bimodal_frac >= 0.40
}

fn recognize_bitmap_glyph_lines(image: &RgbaImage) -> Vec<OcrLine> {
    let w = image.width as usize;
    let h = image.height as usize;
    if w < 12 || h < 7 {
        return Vec::new();
    }
    let (mask, contrast) = binarize_foreground(image);

    // Horizontal projection to find candidate text lines.
    let mut row_bands: Vec<(usize, usize)> = Vec::new();
    let mut band_start: Option<usize> = None;
    for y in 0..h {
        let row_fg = (0..w).filter(|&x| mask[y * w + x]).count();
        if row_fg > 0 {
            if band_start.is_none() {
                band_start = Some(y);
            }
        } else if let Some(s) = band_start.take()
            && y - s >= 5
        {
            row_bands.push((s, y));
        }
    }
    if let Some(s) = band_start
        && h - s >= 5
    {
        row_bands.push((s, h));
    }

    let mut out = Vec::new();
    for (y0, y1) in row_bands {
        let band_h = y1 - y0;
        if band_h > h / 2 && w <= 48 && h <= 48 {
            continue;
        }

        // Vertical projection inside band to isolate glyph columns.
        let mut col_spans: Vec<(usize, usize)> = Vec::new();
        let mut c_start: Option<usize> = None;
        for x in 0..w {
            let col_fg = (y0..y1).any(|y| mask[y * w + x]);
            if col_fg {
                if c_start.is_none() {
                    c_start = Some(x);
                }
            } else if let Some(s) = c_start.take() {
                col_spans.push((s, x));
            }
        }
        if let Some(s) = c_start {
            col_spans.push((s, w));
        }
        if col_spans.len() < 2 {
            continue;
        }

        // Estimate inter-word gap threshold from median glyph width.
        let mut widths: Vec<usize> = col_spans.iter().map(|(a, b)| b - a).collect();
        widths.sort_unstable();
        let med_w = widths[widths.len() / 2].max(2);
        let space_gap = (med_w * 4 / 5).max(2);

        let mut text = String::new();
        let mut score_sum = 0.0_f32;
        let mut matched_chars = 0usize;
        let mut total_spans = 0usize;
        let mut prev_x1: Option<usize> = None;

        for &(cx0, cx1) in &col_spans {
            let cw = cx1 - cx0;
            // Tighten vertical bounds of the glyph itself.
            let mut gy0 = y1;
            let mut gy1 = y0;
            for y in y0..y1 {
                if (cx0..cx1).any(|x| mask[y * w + x]) {
                    gy0 = gy0.min(y);
                    gy1 = gy1.max(y + 1);
                }
            }
            if gy1 <= gy0 || (gy1 - gy0) < 4 || cw == 0 {
                continue;
            }
            // Skip oversized solid bars (not individual characters).
            if cw > (gy1 - gy0) * 3 {
                continue;
            }
            total_spans += 1;

            if let Some(px1) = prev_x1
                && cx0.saturating_sub(px1) >= space_gap
            {
                text.push(' ');
            }
            prev_x1 = Some(cx1);

            if let Some((ch, sim)) = match_glyph_5x7(&mask, w, cx0, gy0, cx1, gy1) {
                text.push(ch);
                score_sum += sim;
                matched_chars += 1;
            }
        }

        let clean = text.trim();
        if matched_chars >= 2 && total_spans > 0 {
            let avg_sim = score_sum / (matched_chars as f32);
            let match_ratio = (matched_chars as f32) / (total_spans as f32);
            if avg_sim >= 0.78 && match_ratio >= 0.75 && !clean.is_empty() {
                let x_first = col_spans.first().map(|c| c.0).unwrap_or(0);
                let x_last = col_spans.last().map(|c| c.1).unwrap_or(w);
                out.push(OcrLine {
                    bbox: Rect {
                        x1: (x_first as f32) / (w as f32),
                        y1: (y0 as f32) / (h as f32),
                        x2: (x_last as f32) / (w as f32),
                        y2: (y1 as f32) / (h as f32),
                    },
                    text: clean.to_owned(),
                    confidence: (avg_sim * contrast.max(0.75)).clamp(0.5, 0.99),
                    lang: Some("pt".to_owned()),
                });
            }
        }
    }

    out
}

fn match_glyph_5x7(
    mask: &[bool],
    stride_w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Option<(char, f32)> {
    let gw = x1 - x0;
    let gh = y1 - y0;
    let mut sample = [0u8; 7];
    for (row, slot) in sample.iter_mut().enumerate() {
        let sy_start = y0 + (row * gh) / 7;
        let sy_end = (y0 + ((row + 1) * gh) / 7).max(sy_start + 1).min(y1);
        let mut bits = 0u8;
        for col in 0..5usize {
            let sx_start = x0 + (col * gw) / 5;
            let sx_end = (x0 + ((col + 1) * gw) / 5).max(sx_start + 1).min(x1);
            let mut fg = 0usize;
            let mut tot = 0usize;
            for sy in sy_start..sy_end {
                for sx in sx_start..sx_end {
                    tot += 1;
                    if mask[sy * stride_w + sx] {
                        fg += 1;
                    }
                }
            }
            if fg * 2 >= tot.max(1) {
                bits |= 1 << (4 - col);
            }
        }
        *slot = bits;
    }

    let mut best_char = None;
    let mut best_sim = 0.0_f32;
    for &(ch, template) in GLYPH_FONT_5X7 {
        let mut matches = 0u32;
        for row in 0..7 {
            let xnor = !(sample[row] ^ template[row]) & 0b1_1111;
            matches += xnor.count_ones();
        }
        let sim = (matches as f32) / 35.0;
        if sim > best_sim {
            best_sim = sim;
            best_char = Some(ch);
        }
    }

    best_char.map(|c| (c, best_sim))
}

fn run_system_ocr(image: &RgbaImage) -> Result<Vec<OcrLine>, UvError> {
    match check_system_ocr_available() {
        SystemOcrEngine::WindowsMediaOcr => run_windows_media_ocr(image),
        SystemOcrEngine::Tesseract => run_tesseract_ocr(image),
        SystemOcrEngine::Unavailable => Ok(Vec::new()),
    }
}

struct TempPngGuard {
    path: PathBuf,
}

impl TempPngGuard {
    fn from_rgba(image: &RgbaImage) -> Result<Self, UvError> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("uv-ocr-{}-{id}.png", std::process::id()));
        let buf = image::RgbaImage::from_raw(image.width, image.height, image.data.clone())
            .ok_or_else(|| UvError::InvalidInput("invalid RGBA buffer for OCR".to_owned()))?;
        buf.save(&path)
            .map_err(|e| UvError::Inference(format!("failed to save temp PNG for OCR: {e}")))?;
        Ok(Self { path })
    }
}

impl Drop for TempPngGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn probe_windows_media_ocr() -> bool {
    let script = concat!(
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; ",
        "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; ",
        "if ([Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() -ne $null) { 'OK' }"
    );
    #[allow(unused_mut)]
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", script]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd.output().is_ok_and(|out| {
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("OK")
    })
}

fn probe_tesseract_cli() -> bool {
    Command::new("tesseract")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}

#[derive(Deserialize)]
struct WinOcrLineDto {
    text: String,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

fn run_windows_media_ocr(image: &RgbaImage) -> Result<Vec<OcrLine>, UvError> {
    let tmp = TempPngGuard::from_rgba(image)?;
    let path_escaped = tmp.path.display().to_string().replace('\'', "''");
    let script = format!(
        r#"
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
function Await($WinRtTask, $ResultType) {{
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}}
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{path_escaped}')) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {{ exit 2 }}
$ocr = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$stream.Dispose()
$w = [double]$bitmap.PixelWidth
$h = [double]$bitmap.PixelHeight
$items = @()
foreach ($line in $ocr.Lines) {{
    $x1 = 1.0; $y1 = 1.0; $x2 = 0.0; $y2 = 0.0
    foreach ($word in $line.Words) {{
        $r = $word.BoundingRect
        $x1 = [Math]::Min($x1, $r.X / $w)
        $y1 = [Math]::Min($y1, $r.Y / $h)
        $x2 = [Math]::Max($x2, ($r.X + $r.Width) / $w)
        $y2 = [Math]::Max($y2, ($r.Y + $r.Height) / $h)
    }}
    if ($line.Text -and $line.Text.Trim().Length -gt 0) {{
        $items += [PSCustomObject]@{{
            text = $line.Text.Trim()
            x1 = [Math]::Max(0.0, [Math]::Min(1.0, $x1))
            y1 = [Math]::Max(0.0, [Math]::Min(1.0, $y1))
            x2 = [Math]::Max(0.0, [Math]::Min(1.0, $x2))
            y2 = [Math]::Max(0.0, [Math]::Min(1.0, $y2))
        }}
    }}
}}
if ($items.Count -eq 0) {{ '[]' }} else {{ ConvertTo-Json -InputObject @($items) -Compress }}
"#
    );

    #[allow(unused_mut)]
    let mut cmd = Command::new("powershell");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let out = cmd
        .output()
        .map_err(|e| UvError::Inference(format!("failed to spawn Windows.Media.Ocr: {e}")))?;

    if !out.status.success() {
        return Err(UvError::Inference(format!(
            "Windows.Media.Ocr failed (status {}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let trimmed = stdout.trim();
    if trimmed.is_empty() || trimmed == "[]" {
        return Ok(Vec::new());
    }

    let dtos: Vec<WinOcrLineDto> = serde_json::from_str(trimmed)
        .map_err(|e| UvError::Inference(format!("invalid Windows.Media.Ocr JSON output: {e}")))?;

    Ok(dtos
        .into_iter()
        .map(|d| OcrLine {
            bbox: Rect {
                x1: d.x1,
                y1: d.y1,
                x2: d.x2.max(d.x1),
                y2: d.y2.max(d.y1),
            },
            text: d.text,
            confidence: 0.92,
            lang: Some("pt".to_owned()),
        })
        .collect())
}

fn run_tesseract_ocr(image: &RgbaImage) -> Result<Vec<OcrLine>, UvError> {
    let tmp = TempPngGuard::from_rgba(image)?;
    let out = Command::new("tesseract")
        .arg(&tmp.path)
        .arg("stdout")
        .args(["--psm", "6", "-l", "por+eng"])
        .output()
        .map_err(|e| UvError::Inference(format!("failed to invoke tesseract: {e}")))?;
    if !out.status.success() {
        return Ok(Vec::new());
    }

    let raw = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<OcrLine> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .enumerate()
        .map(|(idx, text)| OcrLine {
            bbox: Rect {
                x1: 0.05,
                y1: (0.08 * (idx as f32 + 1.0)).min(0.85),
                x2: 0.95,
                y2: (0.08 * (idx as f32 + 2.0)).min(0.98),
            },
            text: text.to_owned(),
            confidence: 0.88,
            lang: Some("pt".to_owned()),
        })
        .collect();
    Ok(lines)
}

fn glyph_5x7(ch: char) -> Option<&'static [u8; 7]> {
    GLYPH_FONT_5X7
        .iter()
        .find(|(c, _)| *c == ch)
        .map(|(_, g)| g)
}

const GLYPH_FONT_5X7: &[(char, [u8; 7])] = &[
    (
        'A',
        [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'B',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
    ),
    (
        'C',
        [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
    ),
    (
        'D',
        [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
    ),
    (
        'E',
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        'F',
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        'G',
        [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'H',
        [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'I',
        [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        'J',
        [
            0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100,
        ],
    ),
    (
        'K',
        [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        'L',
        [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        'M',
        [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'N',
        [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        'O',
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'P',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        'Q',
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
    ),
    (
        'R',
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        'S',
        [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
    ),
    (
        'T',
        [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        'U',
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        'V',
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
    ),
    (
        'W',
        [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001,
        ],
    ),
    (
        'X',
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
    ),
    (
        'Y',
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        'Z',
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
    ),
    (
        '0',
        [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
    ),
    (
        '1',
        [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        '2',
        [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
    ),
    (
        '3',
        [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
    ),
    (
        '4',
        [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
    ),
    (
        '5',
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110,
        ],
    ),
    (
        '6',
        [
            0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '7',
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
    ),
    (
        '8',
        [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        '9',
        [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
        ],
    ),
    (
        '-',
        [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        ':',
        [
            0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000,
        ],
    ),
    (
        '.',
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
    ),
    (
        '/',
        [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
    ),
];

/// Normalizes an RGB pixel into the BGR order expected by PaddleOCR, in `[-1.0, 1.0]`.
fn normalize_bgr(r: f32, g: f32, b: f32) -> [f32; 3] {
    [
        ((b / 255.0) - 0.5) / 0.5,
        ((g / 255.0) - 0.5) / 0.5,
        ((r / 255.0) - 0.5) / 0.5,
    ]
}

#[cfg(test)]
mod tests {
    use super::normalize_bgr;

    #[test]
    fn normalize_bgr_matches_paddleocr_channel_order() {
        // Channel 0 is B, channel 1 is G, channel 2 is R.
        assert_eq!(normalize_bgr(255.0, 0.0, 0.0), [-1.0, -1.0, 1.0]);
        assert_eq!(normalize_bgr(0.0, 255.0, 0.0), [-1.0, 1.0, -1.0]);
        assert_eq!(normalize_bgr(0.0, 0.0, 255.0), [1.0, -1.0, -1.0]);
    }
}
