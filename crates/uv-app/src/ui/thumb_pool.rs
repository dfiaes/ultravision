//! Byte-budgeted LRU thumbnail decode pool with parallel workers.

use super::*;

struct ThumbRequestMsg {
    key: String,
    path: PathBuf,
    crop_bbox: Option<[f32; 4]>,
    /// F3.8 discrete mode: decode a deliberately tiny preview so the GPU's linear upscale
    /// produces a presentation-only blur.
    blur: bool,
    generation: u64,
}

struct DecodedThumbMsg {
    key: String,
    image: Option<ColorImage>,
    generation: u64,
}

pub(super) struct ThumbDecodePool {
    req_tx: Sender<ThumbRequestMsg>,
    resp_rx: Receiver<DecodedThumbMsg>,
    in_flight: HashSet<String>,
    textures: HashMap<String, (TextureHandle, usize)>,
    lru_order: VecDeque<String>,
    max_bytes: usize,
    used_bytes: usize,
    failed: HashMap<String, Instant>,
    generation: u64,
}

/// Presentation-only blur for the F3.8 discrete mode.
///
/// The image is downsampled to a tiny thumbnail (`<= 24px` on the long edge) with a triangle
/// filter; egui then upscales it with linear sampling, which reads as a blur. No pixel data is
/// destroyed on disk and the original is never modified.
fn blur_color_image(rgba: &image::RgbaImage) -> ColorImage {
    const BLUR_MAX_EDGE: f32 = 24.0;
    let w = rgba.width().max(1);
    let h = rgba.height().max(1);
    let scale = (w.max(h) as f32 / BLUR_MAX_EDGE).max(1.0);
    let tw = ((w as f32 / scale).round() as u32).max(1);
    let th = ((h as f32 / scale).round() as u32).max(1);
    let small = image::imageops::resize(rgba, tw, th, image::imageops::FilterType::Triangle);
    ColorImage::from_rgba_unmultiplied(
        [small.width() as usize, small.height() as usize],
        small.as_raw(),
    )
}

fn crop_face_color_image(rgba: &image::RgbaImage, bbox: [f32; 4]) -> ColorImage {
    let w = rgba.width().max(1) as f32;
    let h = rgba.height().max(1) as f32;
    let cx = (bbox[0] + bbox[2] * 0.5) * w;
    let cy = (bbox[1] + bbox[3] * 0.5) * h;
    let side = ((bbox[2] * w).max(bbox[3] * h) * 1.45)
        .max(24.0)
        .min(w.min(h));
    let x0 = (cx - side * 0.5).clamp(0.0, (w - side).max(0.0)).floor() as u32;
    let y0 = (cy - side * 0.5).clamp(0.0, (h - side).max(0.0)).floor() as u32;
    let cw = (side.round() as u32).clamp(1, rgba.width().saturating_sub(x0).max(1));
    let ch = (side.round() as u32).clamp(1, rgba.height().saturating_sub(y0).max(1));
    let cropped = image::imageops::crop_imm(rgba, x0, y0, cw, ch).to_image();
    let resized =
        image::imageops::resize(&cropped, 192, 192, image::imageops::FilterType::Triangle);
    let size = [resized.width() as usize, resized.height() as usize];
    ColorImage::from_rgba_unmultiplied(size, resized.as_raw())
}

impl ThumbDecodePool {
    pub(super) fn clear(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.in_flight.clear();
        self.textures.clear();
        self.lru_order.clear();
        self.used_bytes = 0;
        self.failed.clear();
    }

    pub(super) fn new(ctx: egui::Context, max_bytes: usize) -> Self {
        let (req_tx, req_rx) = flume::unbounded::<ThumbRequestMsg>();
        let (resp_tx, resp_rx) = flume::unbounded::<DecodedThumbMsg>();
        let req_rx = Arc::new(req_rx);

        for worker in 0..3 {
            let req_rx = Arc::clone(&req_rx);
            let resp_tx = resp_tx.clone();
            let ctx = ctx.clone();
            std::thread::Builder::new()
                .name(format!("uv-thumb-loader-{worker}"))
                .spawn(move || {
                    while let Ok(req) = req_rx.recv() {
                        let decoded = image::open(&req.path).ok().map(|img| {
                            let rgba = img.to_rgba8();
                            if req.blur {
                                blur_color_image(&rgba)
                            } else if let Some(bbox) = req.crop_bbox {
                                crop_face_color_image(&rgba, bbox)
                            } else {
                                let size = [rgba.width() as usize, rgba.height() as usize];
                                ColorImage::from_rgba_unmultiplied(size, rgba.as_raw())
                            }
                        });
                        let _ = resp_tx.send(DecodedThumbMsg {
                            key: req.key,
                            image: decoded,
                            generation: req.generation,
                        });
                        ctx.request_repaint();
                    }
                })
                .ok();
        }

        Self {
            req_tx,
            resp_rx,
            in_flight: HashSet::new(),
            textures: HashMap::new(),
            lru_order: VecDeque::new(),
            max_bytes: max_bytes.max(32 * 1024 * 1024),
            used_bytes: 0,
            failed: HashMap::new(),
            generation: 0,
        }
    }

    pub(super) fn drain(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.resp_rx.try_recv() {
            self.in_flight.remove(&msg.key);
            if msg.generation != self.generation {
                continue;
            }
            match msg.image {
                Some(image) => {
                    let bytes = image.size[0] * image.size[1] * 4;
                    let handle = ctx.load_texture(&msg.key, image, egui::TextureOptions::LINEAR);
                    self.insert(msg.key, handle, bytes);
                }
                None => {
                    self.failed.insert(msg.key, Instant::now());
                }
            }
        }
    }

    fn insert(&mut self, key: String, handle: TextureHandle, bytes: usize) {
        if let Some((_, old_bytes)) = self.textures.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            self.lru_order.retain(|existing| existing != &key);
        }
        while self.used_bytes + bytes > self.max_bytes {
            let Some(oldest) = self.lru_order.pop_front() else {
                break;
            };
            if let Some((_, old_bytes)) = self.textures.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
            }
        }
        self.used_bytes += bytes;
        self.lru_order.push_back(key.clone());
        self.textures.insert(key, (handle, bytes));
    }

    pub(super) fn get_or_request(&mut self, key: &str, path: &Path) -> Option<egui::TextureId> {
        self.get_or_request_with_crop(key, path, None, false)
    }

    /// Requests a presentation-only blurred texture (F3.8 discrete mode).
    pub(super) fn get_or_request_blurred(
        &mut self,
        key: &str,
        path: &Path,
    ) -> Option<egui::TextureId> {
        self.get_or_request_with_crop(key, path, None, true)
    }

    pub(super) fn get_or_request_face(
        &mut self,
        key: &str,
        path: &Path,
        bbox: [f32; 4],
    ) -> Option<egui::TextureId> {
        self.get_or_request_with_crop(key, path, Some(bbox), false)
    }

    fn get_or_request_with_crop(
        &mut self,
        key: &str,
        path: &Path,
        crop_bbox: Option<[f32; 4]>,
        blur: bool,
    ) -> Option<egui::TextureId> {
        if let Some((handle, _)) = self.textures.get(key) {
            let id = handle.id();
            if let Some(position) = self.lru_order.iter().position(|existing| existing == key)
                && let Some(existing) = self.lru_order.remove(position)
            {
                self.lru_order.push_back(existing);
            }
            return Some(id);
        }
        if let Some(failed_at) = self.failed.get(key)
            && failed_at.elapsed() < Duration::from_secs(60)
        {
            return None;
        }
        if !self.in_flight.contains(key) && path.is_file() {
            self.in_flight.insert(key.to_string());
            let _ = self.req_tx.send(ThumbRequestMsg {
                key: key.to_string(),
                path: path.to_path_buf(),
                crop_bbox,
                blur,
                generation: self.generation,
            });
        }
        None
    }
}

pub(super) fn request_face_texture(
    thumb_pool: &mut ThumbDecodePool,
    cache_dir: Option<&PathBuf>,
    thumb_rel: Option<&str>,
    bbox: Option<[f32; 4]>,
) -> Option<egui::TextureId> {
    let dir = cache_dir?;
    let rel = thumb_rel?;
    let full = dir.join(rel);
    if let Some(b) = bbox {
        let key = format!("face:{rel}:{:.3}:{:.3}:{:.3}:{:.3}", b[0], b[1], b[2], b[3]);
        thumb_pool.get_or_request_face(&key, &full, b)
    } else {
        thumb_pool.get_or_request(rel, &full)
    }
}
