//! Native interactive Windows desktop GUI (`UltraVision Max`) built with `eframe` / `egui`.
//!
//! Communicates exclusively with [`AppService`] via [`AppCommand`] / [`AppEvent`] and [`UiSnapshot`],
//! with zero direct SQL imports and zero platform `#[cfg]` blocks.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, RichText, Stroke, TextureHandle, Vec2,
};
use flume::{Receiver, Sender};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetId, AssetKind, Evidence, Moment, PersonId, SearchMode,
    SearchRequest, SearchToken, TsMs,
};

use uv_ml::ExecutionProviderPreference;

use crate::grid::{CommandPalette, ZoomScale};
use crate::player::{MomentMarker, VideoPlayerController};
use crate::service::{
    AppService, AppServiceConfig, CatalogAsset, RuntimeSettings, SmartFolder, UiSnapshot,
    default_app_data_dir, resolve_startup_library_dir,
};

fn display_clean_path(path: &Path) -> String {
    let s = path.display().to_string();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_owned()
}

/// Active left-sidebar view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarSection {
    Library,
    Photos,
    Videos,
    Audios,
    Favorites,
    People,
    Duplicates,
    SmartFolders,
    Volumes,
    Settings,
}

/// Dominant-color quick filter swatches (Eagle / macOS style).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorFilter {
    All,
    Red,
    OrangeYellow,
    Green,
    CyanBlue,
    PurplePink,
    Neutral,
}

impl ColorFilter {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::All => "Todas",
            Self::Red => "Vermelho",
            Self::OrangeYellow => "Amarelo/Laranja",
            Self::Green => "Verde",
            Self::CyanBlue => "Azul/Ciano",
            Self::PurplePink => "Roxo/Rosa",
            Self::Neutral => "Neutro",
        }
    }

    #[must_use]
    pub fn swatch(self) -> Color32 {
        match self {
            Self::All => Color32::from_rgb(100, 116, 139),
            Self::Red => Color32::from_rgb(239, 68, 68),
            Self::OrangeYellow => Color32::from_rgb(245, 158, 11),
            Self::Green => Color32::from_rgb(34, 197, 94),
            Self::CyanBlue => Color32::from_rgb(59, 130, 246),
            Self::PurplePink => Color32::from_rgb(168, 85, 247),
            Self::Neutral => Color32::from_rgb(148, 163, 184),
        }
    }
}

/// Parses `#RRGGBB` into RGB bytes.
#[must_use]
pub fn parse_hex_rgb(hex: &str) -> Option<(u8, u8, u8)> {
    let clean = hex.trim().trim_start_matches('#');
    if clean.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&clean[0..2], 16).ok()?;
    let g = u8::from_str_radix(&clean[2..4], 16).ok()?;
    let b = u8::from_str_radix(&clean[4..6], 16).ok()?;
    Some((r, g, b))
}

/// Checks whether a `#RRGGBB` dominant color matches the chosen [`ColorFilter`].
#[must_use]
pub fn color_matches_filter(dominant_hex: Option<&str>, filter: ColorFilter) -> bool {
    if filter == ColorFilter::All {
        return true;
    }
    let Some((r, g, b)) = dominant_hex.and_then(parse_hex_rgb) else {
        return false;
    };
    let rf = f32::from(r) / 255.0;
    let gf = f32::from(g) / 255.0;
    let bf = f32::from(b) / 255.0;
    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    if delta < 0.14 {
        return filter == ColorFilter::Neutral;
    }
    let mut hue = if (max - rf).abs() < f32::EPSILON {
        60.0 * (((gf - bf) / delta).rem_euclid(6.0))
    } else if (max - gf).abs() < f32::EPSILON {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };
    if hue < 0.0 {
        hue += 360.0;
    }

    match filter {
        ColorFilter::All => true,
        ColorFilter::Red => !(25.0..335.0).contains(&hue),
        ColorFilter::OrangeYellow => (25.0..75.0).contains(&hue),
        ColorFilter::Green => (75.0..165.0).contains(&hue),
        ColorFilter::CyanBlue => (165.0..255.0).contains(&hue),
        ColorFilter::PurplePink => (255.0..335.0).contains(&hue),
        ColorFilter::Neutral => false,
    }
}

/// Formats milliseconds into `MM:SS` or `HH:MM:SS`.
#[must_use]
pub fn format_ts_ms(ms: TsMs) -> String {
    let total_secs = (ms.max(0)) / 1000;
    let hrs = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hrs > 0 {
        format!("{hrs:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

/// Formats an [`Evidence`] chip into concise Portuguese UI text.
#[must_use]
pub fn format_evidence_chip(ev: &Evidence) -> String {
    match ev {
        Evidence::Visual { score, ts_ms, .. } => {
            if let Some(ts) = ts_ms {
                format!("Visual @ {} ({:.2})", format_ts_ms(*ts), score)
            } else {
                format!("Visual ({:.2})", score)
            }
        }
        Evidence::Speech { text, start_ms, .. } => {
            format!("Fala @ {} — {}", format_ts_ms(*start_ms), text)
        }
        Evidence::Ocr { text, ts_ms, .. } => format!("OCR @ {} — {}", format_ts_ms(*ts_ms), text),
        Evidence::Person { name, score, .. } => format!("Pessoa: {name} ({score:.2})"),
        Evidence::Place { name, distance_m } => {
            if let Some(d) = distance_m {
                format!("Local: {name} ({d}m)")
            } else {
                format!("Local: {name}")
            }
        }
        Evidence::Meta { label, value } => format!("{label}: {value}"),
    }
}

/// Launches the native UltraVision Max desktop window.
pub fn run_desktop_app() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([1024.0, 680.0])
            .with_title("UltraVision Max — Biblioteca Multimodal Local"),
        ..Default::default()
    };
    eframe::run_native(
        "UltraVision Max",
        options,
        Box::new(|cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            cc.egui_ctx.set_visuals(ultravision_dark_visuals());
            Ok(Box::new(UltraVisionGui::new(cc.egui_ctx.clone())))
        }),
    )
}

fn ultravision_dark_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgb(18, 22, 29);
    visuals.panel_fill = Color32::from_rgb(15, 18, 24);
    visuals.extreme_bg_color = Color32::from_rgb(10, 12, 17);
    visuals.faint_bg_color = Color32::from_rgb(24, 29, 39);
    visuals.selection.bg_fill = Color32::from_rgb(37, 99, 235);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(24, 29, 39);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(30, 37, 49);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(43, 52, 68);
    visuals.widgets.active.bg_fill = Color32::from_rgb(37, 99, 235);
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);
    visuals
}

struct ThumbRequestMsg {
    key: String,
    path: PathBuf,
    crop_bbox: Option<[f32; 4]>,
}

struct DecodedThumbMsg {
    key: String,
    image: ColorImage,
}

struct ThumbDecodePool {
    req_tx: Sender<ThumbRequestMsg>,
    resp_rx: Receiver<DecodedThumbMsg>,
    in_flight: HashSet<String>,
    textures: HashMap<String, TextureHandle>,
    lru_order: VecDeque<String>,
    max_textures: usize,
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
    let resized = image::imageops::resize(&cropped, 192, 192, image::imageops::FilterType::Triangle);
    let size = [resized.width() as usize, resized.height() as usize];
    ColorImage::from_rgba_unmultiplied(size, resized.as_raw())
}

impl ThumbDecodePool {
    fn clear(&mut self) {
        self.in_flight.clear();
        self.textures.clear();
        self.lru_order.clear();
    }

    fn new(ctx: egui::Context, max_textures: usize) -> Self {
        let (req_tx, req_rx) = flume::unbounded::<ThumbRequestMsg>();
        let (resp_tx, resp_rx) = flume::unbounded::<DecodedThumbMsg>();

        std::thread::Builder::new()
            .name("uv-thumb-loader".into())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    if let Ok(img) = image::open(&req.path) {
                        let rgba = img.to_rgba8();
                        let color_img = if let Some(bbox) = req.crop_bbox {
                            crop_face_color_image(&rgba, bbox)
                        } else {
                            let size = [rgba.width() as usize, rgba.height() as usize];
                            ColorImage::from_rgba_unmultiplied(size, rgba.as_raw())
                        };
                        let _ = resp_tx.send(DecodedThumbMsg {
                            key: req.key,
                            image: color_img,
                        });
                        ctx.request_repaint();
                    }
                }
            })
            .ok();

        Self {
            req_tx,
            resp_rx,
            in_flight: HashSet::new(),
            textures: HashMap::new(),
            lru_order: VecDeque::new(),
            max_textures: max_textures.max(64),
        }
    }

    fn drain(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.resp_rx.try_recv() {
            self.in_flight.remove(&msg.key);
            let handle = ctx.load_texture(&msg.key, msg.image, egui::TextureOptions::LINEAR);
            self.insert(msg.key, handle);
        }
    }

    fn insert(&mut self, key: String, handle: TextureHandle) {
        if self.textures.contains_key(&key) {
            self.lru_order.retain(|k| k != &key);
        } else {
            while self.textures.len() >= self.max_textures {
                if let Some(oldest) = self.lru_order.pop_front() {
                    self.textures.remove(&oldest);
                } else {
                    break;
                }
            }
        }
        self.lru_order.push_back(key.clone());
        self.textures.insert(key, handle);
    }

    fn get_or_request(&mut self, key: &str, path: &Path) -> Option<egui::TextureId> {
        self.get_or_request_with_crop(key, path, None)
    }

    fn get_or_request_face(
        &mut self,
        key: &str,
        path: &Path,
        bbox: [f32; 4],
    ) -> Option<egui::TextureId> {
        self.get_or_request_with_crop(key, path, Some(bbox))
    }

    fn get_or_request_with_crop(
        &mut self,
        key: &str,
        path: &Path,
        crop_bbox: Option<[f32; 4]>,
    ) -> Option<egui::TextureId> {
        if let Some(handle) = self.textures.get(key) {
            return Some(handle.id());
        }
        if !self.in_flight.contains(key) && path.is_file() {
            self.in_flight.insert(key.to_string());
            let _ = self.req_tx.send(ThumbRequestMsg {
                key: key.to_string(),
                path: path.to_path_buf(),
                crop_bbox,
            });
        }
        None
    }
}

fn request_face_texture(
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

struct PlayerModalState {
    asset_id: AssetId,
    controller: Option<VideoPlayerController>,
    frame_texture: Option<TextureHandle>,
    photo_texture: Option<TextureHandle>,
    last_frame_ts: i64,
    last_tick: Instant,
    zoom_1_to_1: bool,
    status_note: Option<String>,
}

struct SearchResultsState {
    active_token: Option<SearchToken>,
    next_token: u64,
    in_flight: bool,
    took_ms: Option<u64>,
    hits_by_asset: HashMap<AssetId, Moment>,
    ordered_ids: Vec<AssetId>,
    last_channels: Option<uv_core::ChannelStats>,
}

impl Default for SearchResultsState {
    fn default() -> Self {
        Self {
            active_token: None,
            next_token: 1,
            in_flight: false,
            took_ms: None,
            hits_by_asset: HashMap::new(),
            ordered_ids: Vec::new(),
            last_channels: None,
        }
    }
}

/// Interactive desktop GUI controller implementing `eframe::App`.
pub struct UltraVisionGui {
    service: AppService,
    snapshot: UiSnapshot,
    thumb_pool: ThumbDecodePool,

    section: SidebarSection,
    search_query: String,
    last_dispatched_query: String,
    search_mode: SearchMode,
    color_filter: ColorFilter,
    min_rating_filter: i32,
    favorite_only: bool,
    has_speech_only: bool,
    has_text_only: bool,
    active_person_filter: Option<PersonId>,
    active_smart_folder: Option<String>,

    zoom_scale: ZoomScale,
    thumb_size_px: f32,

    selected_assets: HashSet<AssetId>,
    primary_selected: Option<AssetId>,
    selection_anchor: Option<usize>,

    scan_done: u64,
    scan_total: u64,
    scan_current: Option<String>,
    toast_message: Option<(String, Instant)>,

    tag_draft: String,
    person_rename_drafts: HashMap<PersonId, String>,
    people_search_filter: String,
    smart_folder_name_draft: String,

    palette: CommandPalette,
    focus_search_requested: bool,
    player_modal: Option<PlayerModalState>,
    search_state: SearchResultsState,
    recent_errors: Vec<String>,
    remove_root_delete_assets: bool,
    settings_draft: Option<RuntimeSettings>,
    show_search_help: bool,
}

impl UltraVisionGui {
    pub fn new(ctx: egui::Context) -> Self {
        let service = AppService::spawn_with_config(AppServiceConfig {
            headless: false,
            compute_embeddings: true,
        });
        let startup_lib = resolve_startup_library_dir();
        if startup_lib.join("library.json").is_file() {
            let _ = service.send(AppCommand::OpenLibrary { path: startup_lib });
        } else {
            let _ = service.send(AppCommand::CreateLibrary {
                path: startup_lib,
                name: "Biblioteca Principal".into(),
            });
        }
        service.refresh_environment();
        let snapshot = service.snapshot();

        Self {
            service,
            snapshot,
            thumb_pool: ThumbDecodePool::new(ctx, 800),
            section: SidebarSection::Library,
            search_query: String::new(),
            last_dispatched_query: String::new(),
            search_mode: SearchMode::Fast,
            color_filter: ColorFilter::All,
            min_rating_filter: 0,
            favorite_only: false,
            has_speech_only: false,
            has_text_only: false,
            active_person_filter: None,
            active_smart_folder: None,
            zoom_scale: ZoomScale::Day,
            thumb_size_px: 192.0,
            selected_assets: HashSet::new(),
            primary_selected: None,
            selection_anchor: None,
            scan_done: 0,
            scan_total: 0,
            scan_current: None,
            toast_message: None,
            tag_draft: String::new(),
            person_rename_drafts: HashMap::new(),
            people_search_filter: String::new(),
            smart_folder_name_draft: String::new(),
            palette: CommandPalette::default(),
            focus_search_requested: false,
            player_modal: None,
            search_state: SearchResultsState::default(),
            recent_errors: Vec::new(),
            remove_root_delete_assets: true,
            settings_draft: None,
            show_search_help: false,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast_message = Some((msg.into(), Instant::now()));
    }

    fn drain_service_events(&mut self) {
        let events = self.service.drain_events();
        let mut need_snapshot = false;
        for ev in events {
            match ev {
                AppEvent::LibraryOpened { counts, .. } => {
                    need_snapshot = true;
                    self.set_toast(format!(
                        "Biblioteca carregada ({} mídias).",
                        counts.total_assets
                    ));
                }
                AppEvent::ScanProgress {
                    done,
                    total,
                    current,
                } => {
                    self.scan_done = done;
                    self.scan_total = total;
                    self.scan_current = current;
                    if done == total {
                        need_snapshot = true;
                        self.set_toast(format!("Indexação concluída: {done}/{total} arquivos."));
                    }
                }
                AppEvent::JobFailed { kind, error, .. } => {
                    self.recent_errors.push(format!("[{kind}] {error}"));
                    if self.recent_errors.len() > 25 {
                        self.recent_errors.remove(0);
                    }
                }
                AppEvent::SearchStarted { token } => {
                    if self.search_state.active_token == Some(token) {
                        self.search_state.in_flight = true;
                    }
                }
                AppEvent::SearchPartial { token, items } => {
                    if self.search_state.active_token == Some(token) {
                        self.apply_search_moments(items);
                    }
                }
                AppEvent::SearchFinished {
                    token,
                    items,
                    took_ms,
                    channels,
                } => {
                    if self.search_state.active_token == Some(token) {
                        self.search_state.in_flight = false;
                        self.search_state.took_ms = Some(took_ms);
                        self.search_state.last_channels = Some(channels);
                        self.apply_search_moments(items);
                    }
                }
                AppEvent::AssetUpdated { .. } => {
                    need_snapshot = true;
                }
                AppEvent::VolumeStateChanged { .. } | AppEvent::ModelStateChanged { .. } => {
                    need_snapshot = true;
                }
                AppEvent::Error { message } => {
                    self.recent_errors.push(message.clone());
                    self.set_toast(format!("Aviso: {message}"));
                }
            }
        }
        if need_snapshot || self.scan_done < self.scan_total {
            self.snapshot = self.service.snapshot();
        }
    }

    fn apply_search_moments(&mut self, items: Vec<Moment>) {
        self.search_state.hits_by_asset.clear();
        self.search_state.ordered_ids.clear();
        for m in items {
            if !self.search_state.hits_by_asset.contains_key(&m.asset) {
                self.search_state.ordered_ids.push(m.asset);
                self.search_state.hits_by_asset.insert(m.asset, m);
            }
        }
    }

    fn trigger_search(&mut self) {
        self.last_dispatched_query = self.search_query.clone();
        let trimmed = self.search_query.trim();
        if trimmed.is_empty() && self.active_smart_folder.is_none() {
            self.search_state.active_token = None;
            self.search_state.hits_by_asset.clear();
            self.search_state.ordered_ids.clear();
            self.search_state.took_ms = None;
            self.search_state.in_flight = false;
            return;
        }
        if let Some(prev) = self.search_state.active_token {
            let _ = self.service.send(AppCommand::CancelSearch { token: prev });
        }
        let tok = SearchToken(self.search_state.next_token);
        self.search_state.next_token += 1;
        self.search_state.active_token = Some(tok);
        self.search_state.in_flight = true;

        let mut filters = AssetFilter::default();
        if self.min_rating_filter > 0 {
            filters.min_rating = Some(self.min_rating_filter);
        }
        if self.favorite_only {
            filters.favorite_only = true;
        }
        if self.has_speech_only {
            filters.has_speech = Some(true);
        }
        if self.has_text_only {
            filters.has_text = Some(true);
        }
        if let Some(pid) = self.active_person_filter {
            filters.people.push(pid);
        }

        let _ = self.service.send(AppCommand::Search {
            token: tok,
            request: SearchRequest {
                query: trimmed.to_owned(),
                mode: self.search_mode,
                filters,
                limit: 1000,
                group_into_moments: true,
            },
        });
    }

    fn filtered_assets(&self) -> Vec<&CatalogAsset> {
        let active_search = !self.search_query.trim().is_empty();
        let mut by_id: HashMap<AssetId, &CatalogAsset> = HashMap::new();
        for a in &self.snapshot.assets {
            by_id.insert(a.id, a);
        }

        let base: Vec<&CatalogAsset> = if active_search && !self.search_state.ordered_ids.is_empty()
        {
            self.search_state
                .ordered_ids
                .iter()
                .filter_map(|id| by_id.get(id).copied())
                .collect()
        } else if active_search && !self.search_state.in_flight {
            Vec::new()
        } else {
            self.snapshot.assets.iter().collect()
        };

        let mut filtered: Vec<&CatalogAsset> = base.into_iter()
            .filter(|a| match self.section {
                SidebarSection::Photos => a.kind == AssetKind::Photo,
                SidebarSection::Videos => a.kind == AssetKind::Video,
                SidebarSection::Audios => a.kind == AssetKind::Audio,
                SidebarSection::Favorites => a.favorite,
                _ => true,
            })
            .filter(|a| !self.favorite_only || a.favorite)
            .filter(|a| a.rating >= self.min_rating_filter)
            .filter(|a| !self.has_speech_only || !a.transcript_segments.is_empty())
            .filter(|a| !self.has_text_only || !a.ocr_blocks.is_empty())
            .filter(|a| {
                self.active_person_filter
                    .is_none_or(|pid| a.people.contains(&pid))
            })
            .filter(|a| color_matches_filter(a.dominant_color.as_deref(), self.color_filter))
            .collect();
        if active_search && self.search_state.in_flight && self.search_state.ordered_ids.is_empty() {
            // While first search is running, don't flash unrelated assets if user expects filtered view
            let _ = &mut filtered;
        }
        filtered
    }

    fn has_active_filters(&self) -> bool {
        self.color_filter != ColorFilter::All
            || self.min_rating_filter > 0
            || self.favorite_only
            || self.has_speech_only
            || self.has_text_only
            || self.active_person_filter.is_some()
            || self.active_smart_folder.is_some()
    }

    fn clear_all_filters(&mut self) {
        self.color_filter = ColorFilter::All;
        self.min_rating_filter = 0;
        self.favorite_only = false;
        self.has_speech_only = false;
        self.has_text_only = false;
        self.active_person_filter = None;
        self.active_smart_folder = None;
        self.trigger_search();
    }

    fn open_player_modal(&mut self, asset: &CatalogAsset, jump_ms: Option<TsMs>) {
        let mut markers = Vec::new();
        for sc in &asset.scenes {
            markers.push(MomentMarker {
                start_ms: sc.start_ms,
                end_ms: sc.end_ms,
                label: "Cena".into(),
                confidence: 0.9,
            });
        }
        for seg in &asset.transcript_segments {
            markers.push(MomentMarker {
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
                label: format!("Fala: {}", seg.text),
                confidence: 0.95,
            });
        }
        for blk in &asset.ocr_blocks {
            markers.push(MomentMarker {
                start_ms: blk.ts_ms,
                end_ms: blk.ts_ms + 1000,
                label: format!("OCR: {}", blk.text),
                confidence: 0.9,
            });
        }

        let mut controller = None;
        let mut status_note = None;
        if matches!(asset.kind, AssetKind::Video | AssetKind::Audio) {
            match VideoPlayerController::open_file(&asset.path) {
                Ok(mut ctrl) => {
                    ctrl.set_retain_rgba(true);
                    ctrl.markers = markers;
                    if let Some(ts) = jump_ms {
                        let _ = ctrl.seek(ts);
                    }
                    controller = Some(ctrl);
                }
                Err(err) => {
                    // Fallback to deterministic session preview if codec/FFmpeg is unavailable.
                    if let Ok(mut ctrl) = VideoPlayerController::open_synthetic(
                        asset.width.unwrap_or(640).min(1280),
                        asset.height.unwrap_or(360).min(720),
                        24.0,
                        asset.duration_ms.unwrap_or(5_000).max(1_000),
                        0,
                    ) {
                        ctrl.set_retain_rgba(true);
                        ctrl.markers = markers;
                        if let Some(ts) = jump_ms {
                            let _ = ctrl.seek(ts);
                        }
                        controller = Some(ctrl);
                        status_note = Some(format!("Preview em memória ({err})"));
                    }
                }
            }
        }

        self.player_modal = Some(PlayerModalState {
            asset_id: asset.id,
            controller,
            frame_texture: None,
            photo_texture: None,
            last_frame_ts: -1,
            last_tick: Instant::now(),
            zoom_1_to_1: false,
            status_note,
        });
    }

    fn resolve_thumb_path(&self, rel: Option<&str>) -> Option<PathBuf> {
        let rel_str = rel?;
        let cache = self.snapshot.cache_dir.as_ref()?;
        Some(cache.join(rel_str))
    }

    fn pick_and_add_folder(&mut self) {
        if let Some(folder) = rfd::FileDialog::new()
            .set_title("Selecionar Pasta de Fotos, Vídeos ou Áudios")
            .pick_folder()
            && let Some(lib_id) = self.snapshot.library_id.clone()
        {
            self.set_toast(format!("Escaneando pasta {}...", folder.display()));
            let _ = self.service.send(AppCommand::AddRoot {
                library: lib_id,
                path: folder,
            });
        }
    }

    fn pick_and_open_library(&mut self) {
        if let Some(folder) = rfd::FileDialog::new()
            .set_title("Selecionar ou Criar Pasta da Biblioteca")
            .pick_folder()
        {
            let _ = self.service.send(AppCommand::OpenLibrary { path: folder });
        }
    }

    fn handle_shortcuts_and_drops(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            if let Some(path) = file.path {
                if path.is_dir() {
                    if let Some(lib_id) = self.snapshot.library_id.clone() {
                        let _ = self.service.send(AppCommand::AddRoot {
                            library: lib_id,
                            path,
                        });
                    }
                } else if let Some(parent) = path.parent()
                    && let Some(lib_id) = self.snapshot.library_id.clone()
                {
                    let _ = self.service.send(AppCommand::AddRoot {
                        library: lib_id,
                        path: parent.to_path_buf(),
                    });
                }
            }
        }

        let (ctrl_k, ctrl_f, esc) = ctx.input(|i| {
            (
                i.modifiers.ctrl && i.key_pressed(egui::Key::K),
                i.modifiers.ctrl && i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::Escape),
            )
        });
        if ctrl_k {
            self.palette.open = !self.palette.open;
        }
        if ctrl_f {
            self.focus_search_requested = true;
        }
        if esc {
            if self.palette.open {
                self.palette.open = false;
            } else if self.player_modal.is_some() {
                self.player_modal = None;
            }
        }
    }

    fn render_top_header(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("uv_header")
            .exact_height(92.0)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.heading(
                        RichText::new("UltraVision Max")
                            .strong()
                            .color(Color32::from_rgb(241, 245, 249)),
                    );
                    ui.add_space(12.0);

                    let search_edit = egui::TextEdit::singleline(&mut self.search_query)
                        .hint_text(
                            "Buscar momentos, objetos, fala, OCR, pessoas (ex: coração, praia)...",
                        )
                        .desired_width(380.0);
                    let resp = ui.add(search_edit);
                    if self.focus_search_requested {
                        resp.request_focus();
                        self.focus_search_requested = false;
                    }
                    if resp.changed()
                        || (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                    {
                        self.trigger_search();
                    }

                    if !self.search_query.is_empty()
                        && ui.button("✖").on_hover_text("Limpar busca").clicked()
                    {
                        self.search_query.clear();
                        self.trigger_search();
                    }

                    ui.separator();
                    let fast_sel = self.search_mode == SearchMode::Fast;
                    if ui
                        .selectable_label(fast_sel, "⚡ Fast (<150ms)")
                        .on_hover_text(
                            "Modo Rápido: busca instantânea por palavras-chave (nome, pasta, fala, OCR) + vetor semântico leve.\nExclusivo com Deep (Rerank).",
                        )
                        .clicked()
                    {
                        self.search_mode = SearchMode::Fast;
                        self.trigger_search();
                    }
                    if ui
                        .selectable_label(!fast_sel, "🧠 Deep (Rerank)")
                        .on_hover_text(
                            "Modo Profundo: executa reordenamento semântico (Cross-Encoder Rerank) sobre os melhores candidatos.\nMais preciso para descrições complexas; exclusivo com Fast.",
                        )
                        .clicked()
                    {
                        self.search_mode = SearchMode::Deep;
                        self.trigger_search();
                    }

                    if ui
                        .small_button("❓")
                        .on_hover_text("Explicar como funcionam a busca e os filtros")
                        .clicked()
                    {
                        self.show_search_help = !self.show_search_help;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .button("⌨ Paleta (Ctrl+K)")
                            .on_hover_text("Abrir paleta de comandos rápidos (atalho Ctrl+K)")
                            .clicked()
                        {
                            self.palette.open = !self.palette.open;
                        }
                        if self.search_state.in_flight {
                            ui.label(
                                RichText::new("⏳ Buscando...")
                                    .color(Color32::from_rgb(250, 204, 21))
                                    .small(),
                            );
                        } else if let Some(ms) = self.search_state.took_ms {
                            let count = self.search_state.ordered_ids.len();
                            ui.label(
                                RichText::new(format!("{count} resultados ({ms} ms)"))
                                    .color(Color32::from_rgb(74, 222, 128))
                                    .small(),
                            );
                        }
                    });
                });

                if self.show_search_help {
                    egui::Frame::group(ui.style())
                        .fill(Color32::from_rgb(22, 28, 40))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Como funciona a busca e os filtros:").strong());
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("Fechar").clicked() {
                                        self.show_search_help = false;
                                    }
                                });
                            });
                            ui.label(RichText::new("• Barra de busca: pesquisa por termos visuais (ex: praia, por do sol), nome do arquivo/pasta, fala transcrita, texto OCR e pessoas — funciona mesmo com a indexação em andamento.").small());
                            ui.label(RichText::new("• Fast (<150ms) vs Deep (Rerank): são modos alternativos. Fast responde enquanto você digita; Deep aplica reordenamento semântico nos melhores candidatos.").small());
                            ui.label(RichText::new("• Filtros (Cor, Estrelas, Favoritos, Com Fala, Com Texto): são independentes da barra de texto e combinam entre si com lógica E (AND) — servem tanto para filtrar a biblioteca inteira quanto para refinar uma busca.").small());
                        });
                }

                ui.add_space(4.0);
                // Quick Eagle/macOS filters bar
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Cor:").small().color(Color32::GRAY));
                    for cf in [
                        ColorFilter::All,
                        ColorFilter::Red,
                        ColorFilter::OrangeYellow,
                        ColorFilter::Green,
                        ColorFilter::CyanBlue,
                        ColorFilter::PurplePink,
                        ColorFilter::Neutral,
                    ] {
                        let active = self.color_filter == cf;
                        let btn = egui::Button::new(
                            RichText::new(if cf == ColorFilter::All {
                                "Todas"
                            } else {
                                "●"
                            })
                            .color(cf.swatch())
                            .size(if cf == ColorFilter::All { 12.0 } else { 15.0 }),
                        )
                        .stroke(if active {
                            Stroke::new(1.5_f32, Color32::WHITE)
                        } else {
                            Stroke::NONE
                        });
                        if ui.add(btn).on_hover_text(cf.label()).clicked() {
                            self.color_filter = cf;
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("Estrelas:").small().color(Color32::GRAY));
                    for stars in 0..=5 {
                        let label = if stars == 0 {
                            "Todas".to_owned()
                        } else {
                            format!("{stars}★+")
                        };
                        if ui
                            .selectable_label(self.min_rating_filter == stars, label)
                            .clicked()
                        {
                            self.min_rating_filter = stars;
                        }
                    }

                    ui.separator();
                    ui.toggle_value(&mut self.favorite_only, "⭐ Favoritos")
                        .on_hover_text("Mostrar apenas mídias marcadas como favoritas (combinável com outros filtros e busca).");
                    ui.toggle_value(&mut self.has_speech_only, "🎤 Com Fala")
                        .on_hover_text("Filtrar apenas vídeos/áudios que possuem fala transcrita detectada (ASR). Independe da barra de busca.");
                    ui.toggle_value(&mut self.has_text_only, "🔤 Com Texto (OCR)")
                        .on_hover_text("Filtrar apenas fotos/vídeos com texto reconhecido na imagem (OCR). Independe da barra de busca.");

                    if self.has_active_filters() {
                        ui.separator();
                        if ui
                            .small_button("✖ Limpar filtros")
                            .on_hover_text("Remover todos os filtros de cor, estrelas, fala, OCR e pessoa")
                            .clicked()
                        {
                            self.clear_all_filters();
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("Zoom:").small().color(Color32::GRAY));
                    if ui
                        .selectable_label(self.zoom_scale == ZoomScale::Day, "Dia")
                        .on_hover_text("Miniaturas grandes (192px)")
                        .clicked()
                    {
                        self.zoom_scale = ZoomScale::Day;
                        self.thumb_size_px = 192.0;
                    }
                    if ui
                        .selectable_label(self.zoom_scale == ZoomScale::Month, "Mês")
                        .on_hover_text("Miniaturas médias (136px)")
                        .clicked()
                    {
                        self.zoom_scale = ZoomScale::Month;
                        self.thumb_size_px = 136.0;
                    }
                    if ui
                        .selectable_label(self.zoom_scale == ZoomScale::Year, "Ano")
                        .on_hover_text("Miniaturas compactas (96px)")
                        .clicked()
                    {
                        self.zoom_scale = ZoomScale::Year;
                        self.thumb_size_px = 96.0;
                    }
                    ui.add(
                        egui::Slider::new(&mut self.thumb_size_px, 84.0..=260.0).show_value(false),
                    )
                    .on_hover_text("Ajustar tamanho das miniaturas na grade");
                });
            });
    }

    fn render_left_sidebar(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("uv_sidebar")
            .default_width(248.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                if ui
                    .add_sized(
                        [ui.available_width(), 32.0],
                        egui::Button::new(RichText::new("➕ Adicionar Pasta...").strong())
                            .fill(Color32::from_rgb(37, 99, 235)),
                    )
                    .clicked()
                {
                    self.pick_and_add_folder();
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui
                        .button("📂 Biblioteca")
                        .on_hover_text("Abrir ou trocar a pasta do catálogo da biblioteca")
                        .clicked()
                    {
                        self.pick_and_open_library();
                    }
                    if ui
                        .button("🔄 Reindexar")
                        .on_hover_text("Reescanear todas as pastas raiz em busca de novos arquivos")
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        let _ = self.service.send(AppCommand::ScanNow { library: lib });
                    }
                    let paused = self.snapshot.paused;
                    if ui
                        .button(if paused { "▶ Retomar" } else { "⏸ Pausar" })
                        .on_hover_text(if paused {
                            "Retomar a indexação em segundo plano a partir de onde parou"
                        } else {
                            "Pausar imediatamente a indexação em segundo plano mantendo o progresso salvo"
                        })
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        let _ = self.service.send(AppCommand::PauseIndexing {
                            library: lib,
                            paused: !paused,
                        });
                    }
                });
                ui.add_space(4.0);
                if ui
                    .add_sized(
                        [ui.available_width(), 24.0],
                        egui::Button::new("♻ Reprocessar IA (OCR / Fala / Rostos)"),
                    )
                    .on_hover_text(
                        "Reanalisa todas as mídias já indexadas com os modelos reais (OCR, Fala, Embeddings e Rostos), mantendo suas estrelas, favoritos e tags",
                    )
                    .clicked()
                {
                    self.service.reprocess_all_ai();
                    self.set_toast("Reprocessando IA em todas as mídias...");
                }

                if self.scan_total > 0 && self.scan_done < self.scan_total {
                    ui.add_space(6.0);
                    let frac = (self.scan_done as f32) / (self.scan_total.max(1) as f32);
                    let status_txt = if self.snapshot.paused {
                        format!("⏸ Pausado {}/{}", self.scan_done, self.scan_total)
                    } else {
                        format!("Indexando {}/{}", self.scan_done, self.scan_total)
                    };
                    ui.add(egui::ProgressBar::new(frac).text(status_txt));
                    if let Some(curr) = &self.scan_current {
                        ui.label(RichText::new(curr).small().color(Color32::GRAY));
                    }
                } else if self.snapshot.paused && !self.snapshot.roots.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("⏸ Indexação pausada — clique em ▶ Retomar")
                            .small()
                            .color(Color32::from_rgb(250, 204, 21)),
                    );
                }

                ui.separator();
                ui.label(
                    RichText::new("COLEÇÃO")
                        .small()
                        .strong()
                        .color(Color32::GRAY),
                );
                let counts = self.snapshot.counts;
                let items = [
                    (
                        SidebarSection::Library,
                        format!("🖼 Biblioteca ({})", counts.total_assets),
                    ),
                    (
                        SidebarSection::Photos,
                        format!("📷 Fotos ({})", counts.photos),
                    ),
                    (
                        SidebarSection::Videos,
                        format!("🎬 Vídeos ({})", counts.videos),
                    ),
                    (
                        SidebarSection::Audios,
                        format!("🎵 Áudios ({})", counts.audios),
                    ),
                    (SidebarSection::Favorites, "⭐ Favoritos".into()),
                ];
                for (sec, label) in items {
                    if ui.selectable_label(self.section == sec, label).clicked() {
                        self.section = sec;
                        self.active_person_filter = None;
                    }
                }

                ui.separator();
                ui.label(
                    RichText::new("ORGANIZAÇÃO INTELIGENTE")
                        .small()
                        .strong()
                        .color(Color32::GRAY),
                );
                if ui
                    .selectable_label(
                        self.section == SidebarSection::People,
                        format!("👤 Pessoas ({})", self.snapshot.people.len()),
                    )
                    .clicked()
                {
                    self.section = SidebarSection::People;
                }
                if ui
                    .selectable_label(
                        self.section == SidebarSection::Duplicates,
                        format!(
                            "🧹 Duplicatas & Limpeza ({})",
                            self.snapshot.duplicate_groups.len()
                        ),
                    )
                    .clicked()
                {
                    self.section = SidebarSection::Duplicates;
                }
                if ui
                    .selectable_label(
                        self.section == SidebarSection::SmartFolders,
                        format!("✨ Smart Folders ({})", self.snapshot.smart_folders.len()),
                    )
                    .clicked()
                {
                    self.section = SidebarSection::SmartFolders;
                }

                ui.separator();
                ui.label(
                    RichText::new("SISTEMA")
                        .small()
                        .strong()
                        .color(Color32::GRAY),
                );
                if ui
                    .selectable_label(
                        self.section == SidebarSection::Volumes,
                        format!("💾 Volumes / HDs ({})", self.snapshot.volumes.len()),
                    )
                    .clicked()
                {
                    self.section = SidebarSection::Volumes;
                    self.service.refresh_environment();
                }
                if ui
                    .selectable_label(
                        self.section == SidebarSection::Settings,
                        "⚙ Configurações & Modelos",
                    )
                    .clicked()
                {
                    self.section = SidebarSection::Settings;
                    self.service.refresh_environment();
                }

                if let Some(pid) = self.active_person_filter {
                    ui.separator();
                    let pname = self
                        .snapshot
                        .people_names
                        .get(&pid)
                        .cloned()
                        .unwrap_or_else(|| format!("Pessoa {pid}"));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Filtro: {pname}"))
                                .small()
                                .color(Color32::LIGHT_BLUE),
                        );
                        if ui.small_button("✖").clicked() {
                            self.active_person_filter = None;
                        }
                    });
                }
            });
    }

    fn render_right_inspector(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("uv_inspector")
            .default_width(310.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.heading("Inspetor");
                ui.separator();

                let Some(sel_id) = self.primary_selected else {
                    ui.label(
                        RichText::new("Selecione uma foto, vídeo ou áudio na grade para inspecionar metadados, evidências de busca, tags e rostos.")
                            .color(Color32::GRAY),
                    );
                    return;
                };

                let Some(asset) = self.snapshot.assets.iter().find(|a| a.id == sel_id).cloned()
                else {
                    return;
                };

                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(RichText::new(&asset.file_name).strong().size(15.0));
                    ui.label(
                        RichText::new(display_clean_path(&asset.path))
                            .small()
                            .color(Color32::GRAY),
                    );
                    ui.add_space(6.0);

                    // Primary actions
                    ui.horizontal(|ui| {
                        if ui.button("🔍 Abrir / Player").clicked() {
                            let jump = self
                                .search_state
                                .hits_by_asset
                                .get(&asset.id)
                                .and_then(|m| m.start_ms);
                            self.open_player_modal(&asset, jump);
                        }
                        if ui.button("📁 Explorer").clicked() {
                            let _ = self.service.show_in_explorer(&asset.path);
                        }
                    });

                    ui.add_space(8.0);
                    // Why did it appear? (Evidence chips)
                    let moment_opt = self.search_state.hits_by_asset.get(&asset.id).cloned();
                    if let Some(moment) = moment_opt {
                        egui::Frame::group(ui.style())
                            .fill(Color32::from_rgb(24, 34, 52))
                            .show(ui, |ui| {
                                ui.label(RichText::new("💡 Por que apareceu?").strong());
                                for ev in &moment.evidence {
                                    let chip_txt = format_evidence_chip(ev);
                                    let jump_ts = match ev {
                                        Evidence::Speech { start_ms, .. } => Some(*start_ms),
                                        Evidence::Ocr { ts_ms, .. } => Some(*ts_ms),
                                        Evidence::Visual { ts_ms, .. } => *ts_ms,
                                        _ => None,
                                    };
                                    if let Some(ts) = jump_ts {
                                        if ui.selectable_label(false, format!("⏩ {chip_txt}")).clicked() {
                                            self.open_player_modal(&asset, Some(ts));
                                        }
                                    } else {
                                        ui.label(RichText::new(chip_txt).small());
                                    }
                                }
                            });
                        ui.add_space(6.0);
                    }

                    // Rating & Favorite
                    ui.horizontal(|ui| {
                        ui.label("Avaliação:");
                        for star in 1..=5 {
                            let filled = asset.rating >= star;
                            if ui
                                .button(if filled { "★" } else { "☆" })
                                .clicked()
                            {
                                let next = if asset.rating == star { 0 } else { star };
                                let _ = self.service.send(AppCommand::SetRating {
                                    asset: asset.id,
                                    rating: next,
                                });
                            }
                        }
                        let fav_txt = if asset.favorite { "⭐ Favorito" } else { "☆ Favoritar" };
                        if ui.button(fav_txt).clicked() {
                            let _ = self
                                .service
                                .send(AppCommand::ToggleFavorite { asset: asset.id });
                        }
                    });

                    ui.separator();
                    ui.label(RichText::new("Metadados & EXIF").strong());
                    if let (Some(w), Some(h)) = (asset.width, asset.height) {
                        ui.label(format!("Dimensões: {w} × {h} px"));
                    }
                    if let Some(dur) = asset.duration_ms {
                        ui.label(format!("Duração: {}", format_ts_ms(dur)));
                    }
                    if let Some(ar) = asset.aspect_ratio {
                        ui.label(format!("Proporção: {ar:.2}"));
                    }
                    if let Some(hex) = &asset.dominant_color {
                        ui.horizontal(|ui| {
                            ui.label("Cor dominante:");
                            if let Some((r, g, b)) = parse_hex_rgb(hex) {
                                let (rect, _) =
                                    ui.allocate_exact_size(Vec2::new(16.0, 16.0), egui::Sense::hover());
                                ui.painter()
                                    .rect_filled(rect, 3.0, Color32::from_rgb(r, g, b));
                            }
                            ui.label(hex);
                        });
                    }
                    if asset.camera_make.is_some() || asset.camera_model.is_some() {
                        ui.label(format!(
                            "Câmera: {} {}",
                            asset.camera_make.as_deref().unwrap_or(""),
                            asset.camera_model.as_deref().unwrap_or("")
                        ));
                    }
                    if let (Some(lat), Some(lon)) = (asset.gps_lat, asset.gps_lon) {
                        ui.label(format!("GPS: {lat:.5}, {lon:.5}"));
                    }
                    if !asset.content_hash.is_empty() {
                        let short = &asset.content_hash[..asset.content_hash.len().min(16)];
                        ui.label(RichText::new(format!("Hash xxh3: {short}…")).small().color(Color32::GRAY));
                    }

                    ui.separator();
                    ui.label(RichText::new("Tags").strong());
                    ui.horizontal_wrapped(|ui| {
                        for tid in &asset.tags {
                            if let Some(tname) = self.snapshot.tags.get(tid) {
                                ui.label(
                                    RichText::new(format!("#{tname}"))
                                        .small()
                                        .background_color(Color32::from_rgb(30, 58, 138)),
                                );
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.tag_draft)
                                .hint_text("Nova tag...")
                                .desired_width(170.0),
                        );
                        if ui.button("➕ Tag").clicked() && !self.tag_draft.trim().is_empty() {
                            let tag_name = self.tag_draft.trim().to_owned();
                            let _ = self.service.send(AppCommand::CreateTag {
                                name: tag_name.clone(),
                            });
                            // Also bind immediately if tag id already exists, or next sync.
                            if let Some((&tid, _)) = self
                                .snapshot
                                .tags
                                .iter()
                                .find(|(_, v)| v.eq_ignore_ascii_case(&tag_name))
                            {
                                let _ = self.service.send(AppCommand::TagAssets {
                                    assets: vec![asset.id],
                                    tag: tid,
                                });
                            } else {
                                let next_tid = self.snapshot.tags.keys().max().copied().unwrap_or(0) + 1;
                                let _ = self.service.send(AppCommand::TagAssets {
                                    assets: vec![asset.id],
                                    tag: next_tid,
                                });
                            }
                            self.tag_draft.clear();
                        }
                    });

                    ui.separator();
                    ui.label(RichText::new("Rostos Detectados").strong());
                    if asset.face_entries.is_empty() {
                        ui.label(RichText::new("Nenhum rosto detectado neste item.").small().color(Color32::GRAY));
                    } else {
                        let asset_thumb = asset
                            .thumb_1024_path
                            .as_deref()
                            .or(asset.thumb_256_path.as_deref());
                        for face in &asset.face_entries {
                            let pid = face.person_id.unwrap_or(0);
                            let current_name = self
                                .snapshot
                                .people_names
                                .get(&pid)
                                .cloned()
                                .unwrap_or_else(|| format!("Pessoa {pid}"));
                            let draft = self
                                .person_rename_drafts
                                .entry(pid)
                                .or_insert(current_name);
                            let thumb_tex = request_face_texture(
                                &mut self.thumb_pool,
                                self.snapshot.cache_dir.as_ref(),
                                asset_thumb,
                                Some(face.bbox),
                            );
                            ui.horizontal(|ui| {
                                let (thumb_rect, _) = ui.allocate_exact_size(
                                    Vec2::new(36.0, 36.0),
                                    egui::Sense::hover(),
                                );
                                if let Some(tex) = thumb_tex {
                                    ui.painter().image(
                                        tex,
                                        thumb_rect,
                                        egui::Rect::from_min_max(
                                            egui::pos2(0.0, 0.0),
                                            egui::pos2(1.0, 1.0),
                                        ),
                                        Color32::WHITE,
                                    );
                                } else {
                                    ui.painter().rect_filled(
                                        thumb_rect,
                                        4.0,
                                        Color32::from_rgb(30, 37, 49),
                                    );
                                }
                                let resp = ui.add(
                                    egui::TextEdit::singleline(draft).desired_width(105.0),
                                );
                                let enter = resp.lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                if (enter || ui.button("✓").clicked()) && !draft.trim().is_empty() {
                                    let _ = self.service.send(AppCommand::RenamePerson {
                                        person: pid,
                                        name: draft.trim().to_owned(),
                                    });
                                }
                                if ui
                                    .button("✖")
                                    .on_hover_text("Rejeitar falso positivo de rosto")
                                    .clicked()
                                {
                                    let _ = self.service.send(AppCommand::RejectFace {
                                        face: face.face_id,
                                        person: pid,
                                    });
                                }
                            });
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("🎤 Fala Transcrita (ASR)").strong());
                    if asset.transcript_segments.is_empty() {
                        ui.label(
                            RichText::new("Nenhuma fala detectada neste item.")
                                .small()
                                .color(Color32::GRAY),
                        );
                    } else {
                        for seg in &asset.transcript_segments {
                            let label = format!("[{}] {}", format_ts_ms(seg.start_ms), seg.text);
                            if ui.selectable_label(false, label).clicked() {
                                self.open_player_modal(&asset, Some(seg.start_ms));
                            }
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("📝 Texto Extraído (OCR)").strong());
                    if asset.ocr_blocks.is_empty() {
                        ui.label(
                            RichText::new("Nenhum texto legível detectado.")
                                .small()
                                .color(Color32::GRAY),
                        );
                    } else {
                        egui::Frame::group(ui.style())
                            .fill(Color32::from_rgb(20, 24, 33))
                            .inner_margin(6.0)
                            .show(ui, |ui| {
                                for blk in &asset.ocr_blocks {
                                    ui.label(RichText::new(&blk.text).small());
                                }
                            });
                    }

                    ui.separator();
                    if ui
                        .add_sized(
                            [ui.available_width(), 28.0],
                            egui::Button::new("📄 Exportar Sidecar XMP"),
                        )
                        .clicked()
                    {
                        let targets: Vec<AssetId> = if self.selected_assets.is_empty() {
                            vec![asset.id]
                        } else {
                            self.selected_assets.iter().copied().collect()
                        };
                        let _ = self.service.send(AppCommand::ExportXmp { assets: targets });
                        self.set_toast("Sidecar .xmp exportado sem alterar o original.");
                    }
                    if asset.xmp_exported {
                        ui.label(
                            RichText::new("✓ XMP sidecar exportado ao lado do arquivo")
                                .small()
                                .color(Color32::from_rgb(74, 222, 128)),
                        );
                    }
                });
            });
    }

    fn render_bottom_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("uv_statusbar")
            .exact_height(28.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Biblioteca: {} | {} itens | Selecionados: {}",
                            self.snapshot.library_name,
                            self.snapshot.counts.total_assets,
                            self.selected_assets.len()
                        ))
                        .small()
                        .color(Color32::GRAY),
                    );
                    if let Some((msg, at)) = &self.toast_message
                        && at.elapsed() < Duration::from_secs(6)
                    {
                        ui.separator();
                        ui.label(
                            RichText::new(msg)
                                .small()
                                .color(Color32::from_rgb(96, 165, 250)),
                        );
                    }
                });
            });
    }

    fn render_central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| match self.section {
            SidebarSection::Library
            | SidebarSection::Photos
            | SidebarSection::Videos
            | SidebarSection::Audios
            | SidebarSection::Favorites => self.render_virtual_grid(ctx, ui),
            SidebarSection::People => self.render_people_view(ui),
            SidebarSection::Duplicates => self.render_duplicates_view(ui),
            SidebarSection::SmartFolders => self.render_smart_folders_view(ui),
            SidebarSection::Volumes => self.render_volumes_view(ui),
            SidebarSection::Settings => self.render_settings_view(ui),
        });
    }

    fn render_virtual_grid(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let items: Vec<CatalogAsset> = self.filtered_assets().into_iter().cloned().collect();
        if items.is_empty() {
            let active_search = !self.search_query.trim().is_empty();
            ui.vertical_centered(|ui| {
                ui.add_space(90.0);
                if active_search && self.search_state.in_flight {
                    ui.heading(RichText::new("⏳ Buscando na biblioteca...").color(Color32::YELLOW));
                } else if active_search || self.has_active_filters() {
                    ui.heading(
                        RichText::new("Nenhum resultado encontrado para a busca/filtros atuais")
                            .color(Color32::GRAY),
                    );
                    ui.add_space(8.0);
                    ui.label("Tente outro termo, altere entre Fast/Deep ou limpe os filtros ativos.");
                    let has_real_onnx = self
                        .snapshot
                        .model_inventory
                        .iter()
                        .any(|m| m.mode_label.starts_with("ONNX"));
                    if !has_real_onnx {
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new("ℹ Sem pesos ONNX reais em models/: a busca visual opera em modo Fallback (cores/cenas básicas). Para objetos específicos (ex: carro, vôlei), use nome do arquivo/pasta, tags, OCR ou fala.")
                                .small()
                                .color(Color32::from_rgb(250, 204, 21)),
                        );
                    }
                    ui.add_space(10.0);
                    if ui.button("✖ Limpar busca e filtros").clicked() {
                        self.search_query.clear();
                        self.clear_all_filters();
                    }
                } else {
                    ui.heading(
                        RichText::new("Nenhuma mídia encontrada nesta visão").color(Color32::GRAY),
                    );
                    ui.add_space(10.0);
                    ui.label("Clique em \"➕ Adicionar Pasta...\" na barra lateral ou arraste uma pasta aqui.");
                    ui.add_space(10.0);
                    if ui.button("➕ Adicionar Pasta Agora").clicked() {
                        self.pick_and_add_folder();
                    }
                }
            });
            return;
        }

        let cell_w = self.thumb_size_px;
        let gap = 10.0f32;
        let avail_w = ui.available_width().max(cell_w + gap);
        let cols = ((avail_w / (cell_w + gap)).floor() as usize).max(1);
        let row_height = cell_w + 54.0;
        let total_rows = items.len().div_ceil(cols);

        let mut open_modal_for: Option<(CatalogAsset, Option<TsMs>)> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show_rows(ui, row_height, total_rows, |ui, row_range| {
                for row in row_range {
                    ui.horizontal(|ui| {
                        let start = row * cols;
                        let end = (start + cols).min(items.len());
                        for (offset, asset) in items[start..end].iter().enumerate() {
                            let flat_idx = start + offset;
                            let is_selected = self.selected_assets.contains(&asset.id);
                            let card_bg = if is_selected {
                                Color32::from_rgb(30, 58, 138)
                            } else {
                                Color32::from_rgb(24, 29, 39)
                            };
                            let border = if is_selected {
                                Stroke::new(2.0_f32, Color32::from_rgb(96, 165, 250))
                            } else {
                                Stroke::new(1.0_f32, Color32::from_rgb(38, 46, 61))
                            };

                            let frame_resp = egui::Frame::group(ui.style())
                                .fill(card_bg)
                                .stroke(border)
                                .corner_radius(8)
                                .inner_margin(6.0)
                                .show(ui, |ui| {
                                    ui.set_width(cell_w - 14.0);
                                    ui.set_height(row_height - 16.0);

                                    let thumb_box_h = cell_w - 22.0;
                                    let thumb_path =
                                        self.resolve_thumb_path(asset.thumb_256_path.as_deref());
                                    let tex_id = thumb_path.as_ref().and_then(|p| {
                                        let key = asset
                                            .thumb_256_path
                                            .as_deref()
                                            .unwrap_or(&asset.rel_path);
                                        self.thumb_pool.get_or_request(key, p)
                                    });

                                    let (img_rect, img_resp) = ui.allocate_exact_size(
                                        Vec2::new(cell_w - 18.0, thumb_box_h),
                                        egui::Sense::click(),
                                    );
                                    if let Some(tid) = tex_id {
                                        ui.painter().image(
                                            tid,
                                            img_rect,
                                            egui::Rect::from_min_max(
                                                egui::pos2(0.0, 0.0),
                                                egui::pos2(1.0, 1.0),
                                            ),
                                            Color32::WHITE,
                                        );
                                    } else {
                                        let bg = asset
                                            .dominant_color
                                            .as_deref()
                                            .and_then(parse_hex_rgb)
                                            .map_or(Color32::from_rgb(34, 42, 58), |(r, g, b)| {
                                                Color32::from_rgb(r, g, b)
                                            });
                                        ui.painter().rect_filled(img_rect, 6.0, bg);
                                        let icon = match asset.kind {
                                            AssetKind::Photo => "📷",
                                            AssetKind::Video => "🎬",
                                            AssetKind::Audio => "🎵",
                                            AssetKind::Other => "📄",
                                        };
                                        ui.painter().text(
                                            img_rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            icon,
                                            egui::FontId::proportional(28.0),
                                            Color32::WHITE,
                                        );
                                    }

                                    // Badges
                                    if asset.favorite {
                                        ui.painter().text(
                                            img_rect.right_top() + egui::vec2(-6.0, 6.0),
                                            egui::Align2::RIGHT_TOP,
                                            "⭐",
                                            egui::FontId::proportional(14.0),
                                            Color32::GOLD,
                                        );
                                    }
                                    if let Some(dur) = asset.duration_ms {
                                        ui.painter().text(
                                            img_rect.right_bottom() + egui::vec2(-6.0, -4.0),
                                            egui::Align2::RIGHT_BOTTOM,
                                            format_ts_ms(dur),
                                            egui::FontId::proportional(11.0),
                                            Color32::WHITE,
                                        );
                                    }
                                    if asset.is_best_shot {
                                        ui.painter().text(
                                            img_rect.left_top() + egui::vec2(6.0, 6.0),
                                            egui::Align2::LEFT_TOP,
                                            "✨ Melhor",
                                            egui::FontId::proportional(11.0),
                                            Color32::from_rgb(134, 239, 172),
                                        );
                                    }

                                    ui.add_space(2.0);
                                    ui.add(
                                        egui::Label::new(RichText::new(&asset.file_name).small())
                                            .truncate(),
                                    );
                                    if let Some(moment) =
                                        self.search_state.hits_by_asset.get(&asset.id)
                                        && let Some(first_ev) = moment.evidence.first()
                                    {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(format_evidence_chip(first_ev))
                                                    .small()
                                                    .color(Color32::from_rgb(147, 197, 253)),
                                            )
                                            .truncate(),
                                        );
                                    }
                                    img_resp
                                });

                            let click_resp = frame_resp.inner;
                            if click_resp.clicked() {
                                let (ctrl, shift) =
                                    ctx.input(|i| (i.modifiers.ctrl, i.modifiers.shift));
                                if shift && let Some(anchor) = self.selection_anchor {
                                    let (lo, hi) = if anchor <= flat_idx {
                                        (anchor, flat_idx)
                                    } else {
                                        (flat_idx, anchor)
                                    };
                                    self.selected_assets.clear();
                                    for item in &items[lo..=hi] {
                                        self.selected_assets.insert(item.id);
                                    }
                                } else if ctrl {
                                    if !self.selected_assets.remove(&asset.id) {
                                        self.selected_assets.insert(asset.id);
                                    }
                                    self.selection_anchor = Some(flat_idx);
                                } else {
                                    self.selected_assets.clear();
                                    self.selected_assets.insert(asset.id);
                                    self.selection_anchor = Some(flat_idx);
                                }
                                self.primary_selected = Some(asset.id);
                            }
                            if click_resp.double_clicked() {
                                let jump = self
                                    .search_state
                                    .hits_by_asset
                                    .get(&asset.id)
                                    .and_then(|m| m.start_ms);
                                open_modal_for = Some((asset.clone(), jump));
                            }
                        }
                    });
                    ui.add_space(6.0);
                }
            });

        if let Some((asset, jump)) = open_modal_for {
            self.open_player_modal(&asset, jump);
        }
    }

    fn render_people_view(&mut self, ui: &mut egui::Ui) {
        let total = self.snapshot.people.len();
        ui.horizontal(|ui| {
            ui.heading(format!("👤 Pessoas ({total})"));
            ui.add_space(12.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.people_search_filter)
                    .hint_text("Filtrar pessoa por nome...")
                    .desired_width(220.0),
            );
            if !self.people_search_filter.is_empty() && ui.button("✖").clicked() {
                self.people_search_filter.clear();
            }
        });
        ui.separator();

        if self.snapshot.people.is_empty() {
            ui.label(
                "Nenhum cluster de rosto detectado ainda. Adicione mídias ou clique em '♻ Reprocessar IA'.",
            );
            return;
        }

        let needle = self.people_search_filter.trim().to_lowercase();
        let filtered: Vec<_> = self
            .snapshot
            .people
            .iter()
            .filter(|p| needle.is_empty() || p.name.to_lowercase().contains(&needle))
            .cloned()
            .collect();

        if filtered.is_empty() {
            ui.label("Nenhuma pessoa corresponde ao filtro digitado.");
            return;
        }

        let card_w = 188.0_f32;
        let card_h = 266.0_f32;
        let spacing = 12.0_f32;
        let avail_w = ui.available_width().max(card_w + 16.0);
        let cols = ((avail_w + spacing) / (card_w + spacing))
            .floor()
            .max(1.0) as usize;
        let total_rows = filtered.len().div_ceil(cols);
        let row_h = card_h + spacing;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show_rows(ui, row_h, total_rows, |ui, row_range| {
                for row_idx in row_range {
                    let start = row_idx * cols;
                    let end = (start + cols).min(filtered.len());
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = spacing;
                        for person in &filtered[start..end] {
                            egui::Frame::group(ui.style())
                                .fill(Color32::from_rgb(24, 29, 39))
                                .inner_margin(10.0)
                                .show(ui, |ui| {
                                    ui.set_min_size(Vec2::new(card_w - 20.0, card_h - 20.0));
                                    ui.set_max_size(Vec2::new(card_w - 20.0, card_h - 20.0));

                                    let thumb_size = Vec2::new(card_w - 24.0, 152.0);
                                    let (img_rect, img_resp) =
                                        ui.allocate_exact_size(thumb_size, egui::Sense::click());
                                    ui.painter().rect_filled(
                                        img_rect,
                                        8.0,
                                        Color32::from_rgb(15, 18, 25),
                                    );

                                    let tex = request_face_texture(
                                        &mut self.thumb_pool,
                                        self.snapshot.cache_dir.as_ref(),
                                        person.cover_thumb_path.as_deref(),
                                        person.cover_face_bbox,
                                    );
                                    if let Some(tex) = tex {
                                        ui.painter().image(
                                            tex,
                                            img_rect,
                                            egui::Rect::from_min_max(
                                                egui::pos2(0.0, 0.0),
                                                egui::pos2(1.0, 1.0),
                                            ),
                                            Color32::WHITE,
                                        );
                                    } else {
                                        ui.painter().text(
                                            img_rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            "👤",
                                            egui::FontId::proportional(42.0),
                                            Color32::GRAY,
                                        );
                                    }
                                    if img_resp.clicked() {
                                        self.active_person_filter = Some(person.person_id);
                                        self.section = SidebarSection::Library;
                                    }

                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(format!(
                                            "{} rostos • {} mídias",
                                            person.face_count,
                                            person.asset_ids.len()
                                        ))
                                        .small()
                                        .color(Color32::GRAY),
                                    );

                                    let draft = self
                                        .person_rename_drafts
                                        .entry(person.person_id)
                                        .or_insert_with(|| person.name.clone());
                                    ui.horizontal(|ui| {
                                        let resp = ui.add(
                                            egui::TextEdit::singleline(draft).desired_width(126.0),
                                        );
                                        let enter = resp.lost_focus()
                                            && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                        if (enter || ui.button("✓").clicked())
                                            && !draft.trim().is_empty()
                                        {
                                            let _ = self.service.send(AppCommand::RenamePerson {
                                                person: person.person_id,
                                                name: draft.trim().to_owned(),
                                            });
                                        }
                                    });

                                    if ui
                                        .add_sized(
                                            [card_w - 24.0, 26.0],
                                            egui::Button::new("🖼 Ver Mídias"),
                                        )
                                        .clicked()
                                    {
                                        self.active_person_filter = Some(person.person_id);
                                        self.section = SidebarSection::Library;
                                    }
                                });
                        }
                    });
                    ui.add_space(spacing);
                }
            });
    }

    fn render_duplicates_view(&mut self, ui: &mut egui::Ui) {
        ui.heading("🧹 Duplicatas & Limpeza Inteligente");
        ui.separator();
        if self.snapshot.duplicate_groups.is_empty() {
            ui.label("Nenhuma duplicata exata ou quase-duplicata (pHash Hamming ≤ 6) detectada.");
            return;
        }
        egui::ScrollArea::vertical().show(ui, |ui| {
            for grp in self.snapshot.duplicate_groups.clone() {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "Grupo {} ({})",
                            grp.group_id,
                            if grp.is_exact {
                                "Cópia Exata"
                            } else {
                                "Quase-Duplicata pHash"
                            }
                        ))
                        .strong(),
                    );
                    ui.horizontal_wrapped(|ui| {
                        for aid in grp.asset_ids {
                            if let Some(asset) = self.snapshot.assets.iter().find(|a| a.id == aid) {
                                let is_best = grp.best_asset_id == Some(aid);
                                ui.vertical(|ui| {
                                    ui.label(if is_best {
                                        RichText::new(format!("✨ {} (Melhor)", asset.file_name))
                                            .color(Color32::from_rgb(74, 222, 128))
                                    } else {
                                        RichText::new(&asset.file_name).color(Color32::LIGHT_GRAY)
                                    });
                                    ui.horizontal(|ui| {
                                        if ui.small_button("Inspecionar").clicked() {
                                            self.primary_selected = Some(aid);
                                            self.selected_assets.clear();
                                            self.selected_assets.insert(aid);
                                        }
                                        if ui.small_button("Explorer").clicked() {
                                            let _ = self.service.show_in_explorer(&asset.path);
                                        }
                                    });
                                });
                            }
                        }
                    });
                });
                ui.add_space(6.0);
            }
        });
    }

    fn render_smart_folders_view(&mut self, ui: &mut egui::Ui) {
        ui.heading("✨ Smart Folders");
        ui.separator();
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.smart_folder_name_draft)
                    .hint_text("Nome da nova Smart Folder (salva filtros atuais)...")
                    .desired_width(300.0),
            );
            if ui.button("➕ Salvar Filtro Atual").clicked()
                && !self.smart_folder_name_draft.trim().is_empty()
            {
                let name = self.smart_folder_name_draft.trim().to_owned();
                let id = format!("smart.custom.{}", name.to_lowercase().replace(' ', "_"));
                self.service.add_smart_folder(SmartFolder {
                    id,
                    name,
                    query: self.search_query.clone(),
                    min_rating: (self.min_rating_filter > 0).then_some(self.min_rating_filter),
                    favorite_only: self.favorite_only,
                    has_speech: self.has_speech_only.then_some(true),
                    has_text: self.has_text_only.then_some(true),
                });
                self.smart_folder_name_draft.clear();
            }
        });
        ui.add_space(8.0);
        egui::ScrollArea::vertical().show(ui, |ui| {
            for sf in self.snapshot.smart_folders.clone() {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&sf.name).strong());
                        if ui.button("Aplicar").clicked() {
                            self.search_query = sf.query.clone();
                            self.min_rating_filter = sf.min_rating.unwrap_or(0);
                            self.favorite_only = sf.favorite_only;
                            self.has_speech_only = sf.has_speech == Some(true);
                            self.has_text_only = sf.has_text == Some(true);
                            self.active_smart_folder = Some(sf.id.clone());
                            self.section = SidebarSection::Library;
                            self.trigger_search();
                        }
                    });
                });
            }
        });
    }

    fn render_volumes_view(&mut self, ui: &mut egui::Ui) {
        ui.heading("💾 Volumes / HDs e Pastas Indexadas");
        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .button("🔄 Atualizar Volumes")
                .on_hover_text("Re-detectar HDs, pendrives e volumes montados no sistema")
                .clicked()
            {
                self.service.refresh_environment();
            }
            ui.checkbox(
                &mut self.remove_root_delete_assets,
                "Ao remover pasta, apagar também seus itens indexados da biblioteca",
            )
            .on_hover_text("Se marcado, remover uma pasta raiz também remove suas miniaturas/entradas do catálogo (nunca apaga arquivos originais do disco).");
        });
        ui.add_space(8.0);
        ui.label(RichText::new("Pastas Raiz da Biblioteca:").strong());
        if self.snapshot.roots.is_empty() {
            ui.label(
                RichText::new("Nenhuma pasta adicionada ainda. Use \"➕ Adicionar Pasta...\" na barra lateral.")
                    .color(Color32::GRAY),
            );
        } else {
            let roots = self.snapshot.roots.clone();
            for root in roots {
                ui.horizontal(|ui| {
                    ui.label(format!("📁 {}", display_clean_path(&root)));
                    if ui
                        .small_button("📂 Abrir")
                        .on_hover_text("Abrir esta pasta no Windows Explorer")
                        .clicked()
                    {
                        let _ = self.service.show_in_explorer(&root);
                    }
                    if ui
                        .small_button("⏏ Remover / Ejetar Pasta")
                        .on_hover_text("Desvincular esta pasta da biblioteca (não apaga arquivos do disco)")
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        let _ = self.service.send(AppCommand::RemoveRoot {
                            library: lib,
                            path: root.clone(),
                            remove_assets: self.remove_root_delete_assets,
                        });
                        self.set_toast(format!("Pasta removida: {}", display_clean_path(&root)));
                    }
                });
            }
        }
        ui.separator();
        ui.label(RichText::new("Unidades Detectadas:").strong());
        let volumes = self.snapshot.volumes.clone();
        egui::ScrollArea::vertical().show(ui, |ui| {
            for vol in volumes {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{} ({})", vol.label, vol.id)).strong());
                    let state_color = match vol.state {
                        uv_core::VolumeState::Online => Color32::from_rgb(74, 222, 128),
                        uv_core::VolumeState::Offline => Color32::GRAY,
                        _ => Color32::YELLOW,
                    };
                    ui.label(RichText::new(format!("{:?}", vol.state)).color(state_color));
                    if let Some(m) = &vol.mount_path {
                        ui.label(display_clean_path(m));
                        let m_str = m.to_string_lossy();
                        let is_system_c = m_str.eq_ignore_ascii_case("C:\\")
                            || m_str.eq_ignore_ascii_case("C:");
                        if !is_system_c
                            && vol.state == uv_core::VolumeState::Online
                            && ui
                                .small_button("⏏ Ejetar")
                                .on_hover_text("Solicitar ejeção segura deste volume no Windows")
                                .clicked()
                        {
                            let _ = self.service.send(AppCommand::EjectVolume {
                                mount_path: m.clone(),
                            });
                            self.set_toast(format!("Ejeção solicitada para {}", display_clean_path(m)));
                        }
                    }
                });
            }
        });
    }

    fn render_settings_view(&mut self, ui: &mut egui::Ui) {
        ui.heading("⚙ Configurações, Modelos de IA & Manutenção");
        ui.separator();

        let draft = self
            .settings_draft
            .get_or_insert_with(|| self.snapshot.runtime_settings.clone())
            .clone();
        let mut edited = draft;
        let mut apply_settings = false;

        egui::ScrollArea::vertical().show(ui, |ui| {
            let dep = self.snapshot.dependencies.clone();
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new("1. Status do Ambiente & Dependências").strong());
                ui.label(format!(
                    "FFmpeg: {} ({})",
                    if dep.ffmpeg_ok { "✅ Disponível" } else { "⚠ Ausente" },
                    dep.ffmpeg_detail
                ));
                ui.label(format!(
                    "FFprobe: {} ({})",
                    if dep.ffprobe_ok { "✅ Disponível" } else { "⚠ Ausente" },
                    dep.ffprobe_detail
                ));
                ui.label(format!(
                    "Modelos ONNX: {} ({})",
                    if dep.models_manifest_ok { "✅ Manifesto OK" } else { "⚠ Manifesto ausente" },
                    dep.models_detail
                ));
                ui.label(format!(
                    "OCR do Sistema: {} ({})",
                    if dep.system_ocr_ok { "✅ Disponível" } else { "ℹ Fallback embutido" },
                    dep.system_ocr_detail
                ));
                ui.label(format!(
                    "GPU NVIDIA CUDA: {} ({})",
                    if dep.nvidia_gpu_ok { "✅ Detectada" } else { "ℹ Não detectada" },
                    dep.nvidia_gpu_detail
                ));
                ui.label(format!(
                    "Runtime CUDA 13 + cuDNN 9: {} ({})",
                    if dep.cuda_runtime_ok { "✅ Pronto" } else { "ℹ Não provisionado" },
                    dep.cuda_runtime_detail
                ));
                ui.label(format!("Backend ONNX na Sessão: {}", dep.active_ort_backend));
                let lib_path_str = self.snapshot.library_dir.as_ref().map_or_else(
                    || display_clean_path(&default_app_data_dir()),
                    |d| display_clean_path(d),
                );
                ui.label(format!(
                    "Biblioteca: {} ({})",
                    if dep.library_writable { "✅ Gravável" } else { "⚠ Não inicializada" },
                    lib_path_str
                ));
                ui.add_space(6.0);
                if ui
                    .button("🔧 Verificar / Provisionar Modelos e Dependências")
                    .on_hover_text("Verifica modelos no manifesto, baixa/gera fallbacks compactos e atualiza o status do FFmpeg/OCR")
                    .clicked()
                {
                    self.service.provision_dependencies();
                    self.set_toast("Provisionamento de modelos, OCR e FFmpeg executado.");
                }
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new("2. Aceleração de Hardware & Performance").strong());
                ui.horizontal(|ui| {
                    ui.label("Provedor ONNX:");
                    for (label, ep) in [
                        ("Auto (CUDA→DirectML→CPU)", ExecutionProviderPreference::Auto),
                        ("CUDA (NVIDIA→DirectML)", ExecutionProviderPreference::Cuda),
                        ("DirectML (GPU Windows)", ExecutionProviderPreference::DirectML),
                        ("CPU", ExecutionProviderPreference::Cpu),
                    ] {
                        if ui
                            .selectable_label(edited.execution_provider == ep, label)
                            .clicked()
                        {
                            edited.execution_provider = ep;
                            apply_settings = true;
                        }
                    }
                });
                ui.label(
                    RichText::new("Auto prioriza CUDA em GPUs NVIDIA (com runtime CUDA 13 + cuDNN 9); caso contrário usa DirectML GPU e, por último, CPU. Ao trocar para CUDA, os arquivos exclusivos são baixados automaticamente se o hardware suportar.")
                        .small()
                        .color(Color32::GRAY),
                );
                if dep.cuda_provisioning {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(
                            RichText::new(
                                dep.cuda_notice
                                    .as_deref()
                                    .unwrap_or("Baixando runtime exclusivo CUDA 13 + cuDNN 9..."),
                            )
                            .color(Color32::from_rgb(96, 165, 250)),
                        );
                    });
                } else if let Some(notice) = &dep.cuda_notice {
                    ui.add_space(4.0);
                    let notice_color = if notice.starts_with("⚠") {
                        Color32::from_rgb(251, 191, 36)
                    } else if notice.starts_with("✅") {
                        Color32::from_rgb(74, 222, 128)
                    } else {
                        Color32::from_rgb(147, 197, 253)
                    };
                    ui.label(RichText::new(notice).color(notice_color));
                }
                if dep.cuda_restart_required {
                    ui.add_space(4.0);
                    if ui
                        .button("🔄 Reiniciar UltraVision em CUDA agora")
                        .on_hover_text("Salva o catálogo e reinicia o aplicativo para carregar a DLL CUDA na memória")
                        .clicked()
                    {
                        if let Ok(exe) = std::env::current_exe() {
                            let _ = std::process::Command::new(exe).spawn();
                            let _ = self.service.send(AppCommand::Shutdown);
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    }
                }
                ui.horizontal(|ui| {
                    ui.label("Threads CPU (intra-op):");
                    let mut threads_u32 = edited.intra_threads as u32;
                    if ui
                        .add(egui::Slider::new(&mut threads_u32, 1..=16))
                        .changed()
                    {
                        edited.intra_threads = threads_u32 as usize;
                        apply_settings = true;
                    }
                    ui.label("Orçamento VRAM (GB):");
                    if ui
                        .add(egui::Slider::new(&mut edited.vram_budget_gb, 1.0..=24.0).step_by(0.5))
                        .changed()
                    {
                        apply_settings = true;
                    }
                });
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new("3. Pipeline de Indexação (O que extrair ao adicionar mídias)").strong());
                ui.label(
                    RichText::new("Desativar etapas não utilizadas acelera significativamente a indexação de pastas grandes.")
                        .small()
                        .color(Color32::GRAY),
                );
                if ui
                    .checkbox(
                        &mut edited.enable_visual_embeddings,
                        "Embeddings Visuais (busca semântica por cena/objeto, ex: 'praia')",
                    )
                    .changed()
                {
                    apply_settings = true;
                }
                if ui
                    .checkbox(
                        &mut edited.enable_ocr,
                        "OCR (reconhecimento de texto em fotos e frames de vídeo)",
                    )
                    .changed()
                {
                    apply_settings = true;
                }
                if ui
                    .checkbox(
                        &mut edited.enable_asr,
                        "Transcrição de Fala / ASR (extração de áudio falado em vídeos e áudios)",
                    )
                    .changed()
                {
                    apply_settings = true;
                }
                if ui
                    .checkbox(
                        &mut edited.enable_face_detection,
                        "Detecção Facial (agrupamento automático na aba Pessoas)",
                    )
                    .changed()
                {
                    apply_settings = true;
                }
                if ui
                    .checkbox(
                        &mut edited.enable_scene_detection,
                        "Detecção de Cenas em Vídeos",
                    )
                    .changed()
                {
                    apply_settings = true;
                }
                ui.horizontal(|ui| {
                    ui.label("Máx. segundos de áudio transcrito por vídeo:");
                    let mut secs = edited.max_audio_transcribe_secs as u32;
                    if ui.add(egui::Slider::new(&mut secs, 5..=120)).changed() {
                        edited.max_audio_transcribe_secs = u64::from(secs);
                        apply_settings = true;
                    }
                });
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new("4. Inventário de Modelos de IA (models/manifest.json)").strong());
                if self.snapshot.model_inventory.is_empty() {
                    ui.label(RichText::new("Nenhum manifesto carregado.").color(Color32::GRAY));
                } else {
                    for m in &self.snapshot.model_inventory {
                        ui.horizontal(|ui| {
                            let badge_color = if m.mode_label.starts_with("ONNX") {
                                Color32::from_rgb(74, 222, 128)
                            } else {
                                Color32::from_rgb(250, 204, 21)
                            };
                            ui.label(RichText::new(&m.name).strong());
                            ui.label(RichText::new(format!("[{}]", m.role)).small().color(Color32::GRAY));
                            ui.label(RichText::new(&m.mode_label).small().color(badge_color));
                            if m.total_bytes > 0 {
                                ui.label(
                                    RichText::new(format!("({:.1} KB)", m.total_bytes as f64 / 1024.0))
                                        .small()
                                        .color(Color32::GRAY),
                                );
                            }
                        });
                    }
                }
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new("5. Integrações & Manutenção").strong());
                ui.horizontal_wrapped(|ui| {
                    if let Some(lib_dir) = &self.snapshot.library_dir
                        && ui.button("📂 Abrir Pasta da Biblioteca").clicked()
                    {
                        let _ = self.service.show_in_explorer(lib_dir);
                    }
                    if ui.button("📂 Abrir Pasta de Modelos").clicked() {
                        let mdir = uv_ml::default_models_dir();
                        let _ = std::fs::create_dir_all(&mdir);
                        let _ = self.service.show_in_explorer(&mdir);
                    }
                    if ui
                        .button("🧹 Limpar Cache de Miniaturas")
                        .on_hover_text("Remove miniaturas em disco; serão regeneradas na próxima reindexação")
                        .clicked()
                    {
                        self.service.clear_thumb_cache();
                        self.thumb_pool.clear();
                        self.set_toast("Cache de miniaturas limpo.");
                    }
                    if ui
                        .button("🔁 Reconstruir Índices de Busca")
                        .on_hover_text("Recalcula texto normalizado, clusters de pessoas e grupos de duplicatas")
                        .clicked()
                    {
                        self.service.rebuild_search_index();
                        self.set_toast("Índices de busca reconstruídos.");
                    }
                    if ui
                        .button("♻ Reprocessar IA (Todas as Mídias)")
                        .on_hover_text("Reextrai OCR, fala, embeddings e rostos de toda a biblioteca usando os modelos ONNX ativos")
                        .clicked()
                    {
                        self.service.reprocess_all_ai();
                        self.set_toast("Reprocessando IA em todas as mídias...");
                    }
                });
            });

            if !self.recent_errors.is_empty() {
                ui.add_space(8.0);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Logs / Tarefas com Erro:").strong());
                        if ui.small_button("📋 Copiar Logs").clicked() {
                            ui.ctx().copy_text(self.recent_errors.join("\n"));
                            self.set_toast("Logs copiados para a área de transferência.");
                        }
                        if ui.small_button("Limpar").clicked() {
                            self.recent_errors.clear();
                        }
                    });
                    for err in self.recent_errors.iter().rev().take(15) {
                        ui.label(RichText::new(err).small().color(Color32::LIGHT_RED));
                    }
                });
            }
        });

        self.settings_draft = Some(edited.clone());
        if apply_settings {
            self.service.update_settings(edited);
            self.set_toast("Configurações salvas e aplicadas.");
        }
    }

    fn render_player_modal(&mut self, ctx: &egui::Context) {
        let Some(mut modal) = self.player_modal.take() else {
            return;
        };
        let Some(asset) = self
            .snapshot
            .assets
            .iter()
            .find(|a| a.id == modal.asset_id)
            .cloned()
        else {
            return;
        };

        let mut keep_open = true;
        let title = format!("Visualizador & Player — {}", asset.file_name);
        egui::Window::new(title)
            .open(&mut keep_open)
            .default_size([960.0, 680.0])
            .resizable(true)
            .collapsible(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("▶ Abrir no Player do Sistema").clicked() {
                        let _ = self.service.open_with_system(&asset.path);
                    }
                    if ui.button("📁 Mostrar no Explorer").clicked() {
                        let _ = self.service.show_in_explorer(&asset.path);
                    }
                    if let Some(note) = &modal.status_note {
                        ui.label(RichText::new(note).small().color(Color32::YELLOW));
                    }
                });
                ui.separator();

                if let Some(ctrl) = modal.controller.as_mut() {
                    let dt_ms = modal.last_tick.elapsed().as_millis() as i64;
                    modal.last_tick = Instant::now();
                    if ctrl.playing && dt_ms > 0 {
                        let _ = ctrl.tick(dt_ms.clamp(16, 100));
                        ctx.request_repaint();
                    }

                    if let Some(frame) = &ctrl.last_frame
                        && (modal.frame_texture.is_none() || frame.ts_ms != modal.last_frame_ts)
                        && let Some(rgba) = &frame.rgba_pixels
                    {
                        let img = ColorImage::from_rgba_unmultiplied(
                            [frame.width as usize, frame.height as usize],
                            rgba,
                        );
                        modal.frame_texture = Some(ctx.load_texture(
                            format!("player_frame_{}", asset.id),
                            img,
                            egui::TextureOptions::LINEAR,
                        ));
                        modal.last_frame_ts = frame.ts_ms;
                    }

                    ui.columns(2, |cols| {
                        cols[0].vertical(|ui| {
                            let avail = Vec2::new(ui.available_width().max(320.0), 340.0);
                            if let Some(tex) = &modal.frame_texture {
                                ui.add(egui::Image::new(tex).fit_to_exact_size(avail));
                            } else {
                                let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                                ui.painter().rect_filled(rect, 8.0, Color32::BLACK);
                                ui.painter().text(
                                    rect.center(),
                                    egui::Align2::CENTER_CENTER,
                                    format!(
                                        "🎬 {} @ {}",
                                        asset.file_name,
                                        format_ts_ms(ctrl.position_ms)
                                    ),
                                    egui::FontId::proportional(16.0),
                                    Color32::WHITE,
                                );
                            }

                            ui.add_space(6.0);
                            // Timeline Heatmap with clickable Moment markers
                            let dur = ctrl.duration_ms.max(1);
                            let mut pos_f = ctrl.position_ms as f64;
                            if ui
                                .add(egui::Slider::new(&mut pos_f, 0.0..=(dur as f64)).text(
                                    format!(
                                        "{} / {}",
                                        format_ts_ms(ctrl.position_ms),
                                        format_ts_ms(dur)
                                    ),
                                ))
                                .changed()
                            {
                                let _ = ctrl.seek(pos_f.round() as i64);
                            }

                            // Interactive marker timeline strip
                            let strip_w = ui.available_width().max(240.0);
                            let (strip_rect, strip_resp) = ui.allocate_exact_size(
                                Vec2::new(strip_w, 22.0),
                                egui::Sense::click(),
                            );
                            ui.painter().rect_filled(
                                strip_rect,
                                4.0,
                                Color32::from_rgb(20, 25, 34),
                            );
                            for mk in &ctrl.markers {
                                let x0 = strip_rect.left()
                                    + ((mk.start_ms as f32 / dur as f32).clamp(0.0, 1.0))
                                        * strip_rect.width();
                                let color = if mk.label.starts_with("Fala") {
                                    Color32::from_rgb(34, 197, 94)
                                } else if mk.label.starts_with("OCR") {
                                    Color32::from_rgb(245, 158, 11)
                                } else {
                                    Color32::from_rgb(59, 130, 246)
                                };
                                ui.painter().rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(x0, strip_rect.top() + 2.0),
                                        Vec2::new(4.0, strip_rect.height() - 4.0),
                                    ),
                                    2.0,
                                    color,
                                );
                            }
                            if strip_resp.clicked()
                                && let Some(click_pos) = strip_resp.interact_pointer_pos()
                            {
                                let frac = ((click_pos.x - strip_rect.left()) / strip_rect.width())
                                    .clamp(0.0, 1.0);
                                let target_ms = (frac * dur as f32).round() as i64;
                                let _ = ctrl.seek(target_ms);
                            }

                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .button(if ctrl.playing {
                                        "⏸ Pausar"
                                    } else {
                                        "▶ Reproduzir"
                                    })
                                    .clicked()
                                {
                                    if ctrl.playing {
                                        ctrl.pause();
                                    } else {
                                        ctrl.play();
                                    }
                                }
                                if ui.button("◀ -1f").clicked() {
                                    let _ = ctrl.step_frame(-1);
                                }
                                if ui.button("+1f ▶").clicked() {
                                    let _ = ctrl.step_frame(1);
                                }
                                for spd in [0.5f32, 1.0, 1.5, 2.0] {
                                    if ui
                                        .selectable_label(
                                            (ctrl.speed - spd).abs() < 0.01,
                                            format!("{spd}x"),
                                        )
                                        .clicked()
                                    {
                                        ctrl.set_speed(spd);
                                    }
                                }
                                if ui.button("Loop A").clicked() {
                                    ctrl.set_ab_loop(Some(ctrl.position_ms), ctrl.loop_b_ms);
                                }
                                if ui.button("Loop B").clicked() {
                                    ctrl.set_ab_loop(ctrl.loop_a_ms, Some(ctrl.position_ms));
                                }
                                if ui.button("Limpar A/B").clicked() {
                                    ctrl.set_ab_loop(None, None);
                                }
                            });
                        });

                        cols[1].vertical(|ui| {
                            ui.label(RichText::new("Momentos & Transcrição Clicável").strong());
                            ui.separator();
                            egui::ScrollArea::vertical()
                                .max_height(400.0)
                                .show(ui, |ui| {
                                    if ctrl.markers.is_empty() {
                                        ui.label(
                                            RichText::new(
                                                "Nenhum marcador temporal disponível neste vídeo.",
                                            )
                                            .small()
                                            .color(Color32::GRAY),
                                        );
                                    }
                                    let markers = ctrl.markers.clone();
                                    for mk in markers {
                                        if ui
                                            .selectable_label(
                                                false,
                                                format!(
                                                    "[{}] {}",
                                                    format_ts_ms(mk.start_ms),
                                                    mk.label
                                                ),
                                            )
                                            .clicked()
                                        {
                                            let _ = ctrl.seek(mk.start_ms);
                                        }
                                    }
                                });
                        });
                    });
                } else {
                    // High-resolution photo viewer
                    if modal.photo_texture.is_none() {
                        let candidate = self
                            .resolve_thumb_path(asset.thumb_1024_path.as_deref())
                            .filter(|p| p.is_file())
                            .unwrap_or_else(|| asset.path.clone());
                        if let Ok(img) = image::open(&candidate) {
                            let rgba = img.to_rgba8();
                            let cimg = ColorImage::from_rgba_unmultiplied(
                                [rgba.width() as usize, rgba.height() as usize],
                                rgba.as_raw(),
                            );
                            modal.photo_texture = Some(ctx.load_texture(
                                format!("photo_full_{}", asset.id),
                                cimg,
                                egui::TextureOptions::LINEAR,
                            ));
                        }
                    }

                    ui.horizontal(|ui| {
                        ui.toggle_value(&mut modal.zoom_1_to_1, "🔍 Zoom 1:1");
                        if let (Some(w), Some(h)) = (asset.width, asset.height) {
                            ui.label(format!("{w} × {h} px"));
                        }
                    });
                    if let Some(tex) = &modal.photo_texture {
                        egui::ScrollArea::both().max_height(520.0).show(ui, |ui| {
                            if modal.zoom_1_to_1 {
                                ui.image(tex);
                            } else {
                                let avail = ui.available_size().min(Vec2::new(880.0, 500.0));
                                ui.add(egui::Image::new(tex).fit_to_exact_size(avail));
                            }
                        });
                    } else {
                        ui.label("Não foi possível decodificar a imagem para preview.");
                    }
                }
            });

        if keep_open {
            self.player_modal = Some(modal);
        }
    }

    fn render_command_palette(&mut self, ctx: &egui::Context) {
        if !self.palette.open {
            return;
        }
        let mut open = self.palette.open;
        let mut action_to_run: Option<String> = None;

        egui::Window::new("⌨ Paleta de Comandos (Ctrl+K)")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(460.0)
            .anchor(egui::Align2::CENTER_TOP, [0.0, 70.0])
            .show(ctx, |ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.palette.query)
                        .hint_text("Digite um comando...")
                        .desired_width(ui.available_width()),
                );
                ui.separator();
                for act in self.palette.filtered() {
                    if ui
                        .selectable_label(false, format!("{}   [{}]", act.title, act.shortcut))
                        .clicked()
                    {
                        action_to_run = Some(act.id.clone());
                    }
                }
            });

        self.palette.open = open;
        if let Some(act_id) = action_to_run {
            self.palette.open = false;
            match act_id.as_str() {
                "search.focus" => self.focus_search_requested = true,
                "scan.now" => {
                    if let Some(lib) = self.snapshot.library_id.clone() {
                        let _ = self.service.send(AppCommand::ScanNow { library: lib });
                    }
                }
                "zoom.day" => {
                    self.zoom_scale = ZoomScale::Day;
                    self.thumb_size_px = 192.0;
                }
                "zoom.month" => {
                    self.zoom_scale = ZoomScale::Month;
                    self.thumb_size_px = 136.0;
                }
                "zoom.year" => {
                    self.zoom_scale = ZoomScale::Year;
                    self.thumb_size_px = 96.0;
                }
                "xmp.export" => {
                    let targets: Vec<AssetId> = self.selected_assets.iter().copied().collect();
                    if !targets.is_empty() {
                        let _ = self.service.send(AppCommand::ExportXmp { assets: targets });
                    }
                }
                _ => {}
            }
        }
    }
}

impl eframe::App for UltraVisionGui {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_service_events();
        self.thumb_pool.drain(ctx);
        self.handle_shortcuts_and_drops(ctx);

        self.render_top_header(ctx);
        self.render_left_sidebar(ctx);
        self.render_right_inspector(ctx);
        self.render_bottom_bar(ctx);
        self.render_central(ctx);
        self.render_player_modal(ctx);
        self.render_command_palette(ctx);

        if self.scan_done < self.scan_total || self.search_state.in_flight {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }
}
