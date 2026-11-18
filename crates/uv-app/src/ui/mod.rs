//! Native interactive Windows desktop GUI (`UltraVision`) built with `eframe` / `egui`.
//!
//! Communicates exclusively with [`AppService`] via [`AppCommand`] / [`AppEvent`] and [`UiSnapshot`],
//! with zero direct SQL imports and zero platform `#[cfg]` blocks.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, Color32, ColorImage, CornerRadius, RichText, Stroke, TextureHandle, Vec2,
};
use flume::{Receiver, Sender};
use uv_core::{
    AppCommand, AppEvent, AssetFilter, AssetId, AssetKind, CustomTag, DEFAULT_CUSTOM_TAG_THRESHOLD,
    DuplicateGroupAction, EvalFeedbackUpdate, EvalFeedbackVerdict, EvalFeedbackView, Evidence,
    LibraryId, Moment, MovePlanSpec, PersonId, SearchMode, SearchRequest, SearchToken, TagId, TsMs,
};
use uv_search::normalize_ptbr;

use uv_ml::ExecutionProviderPreference;

use crate::grid::{
    CardHit, CardHitRegions, CommandPalette, GridKey, GridKeyOutcome, GridLayout, GridMetrics,
    MAX_ZOOM_PX, MIN_ZOOM_PX, NavKey, SelectionState, SortBy, SortOrder, TypeAheadState, UvRect,
    ViewMode, ZoomScale, apply_grid_key, calculate_photo_display_size, clamp_photo_zoom,
    clamp_zoom_px, cover_uv, digit_rating, hit_test_card, should_use_high_res_thumb,
    type_ahead_jump,
};
use crate::player::{MomentMarker, VideoPlayerController, active_segment_index};
use crate::review::{EvalReviewSet, MAX_GRADE, grade_label};
use crate::service::{
    ASSET_PAGE_SIZE, AppService, AppServiceConfig, CatalogAsset, HeavyProgressView, MOVE_CRITERIA,
    ModelInventoryItem, OnboardingChoice, OnboardingDecision, ProgressView, RuntimeSettings,
    SmartFolder, UiSnapshot, default_app_data_dir, degraded_mode_status, load_app_state,
    move_criterion_label, onboarding_decision, persist_onboarding_completed, plan_onboarding,
    quarantine_move_spec, resolve_startup_library_dir,
};
use uv_platform::normalize_local_path;

mod theme;

use crate::theme::{IconKind, ThemeTokens, paint_icon};
use theme::ultravision_dark_visuals;

mod thumb_pool;

use thumb_pool::{ThumbDecodePool, request_face_texture};

fn display_clean_path(path: &Path) -> String {
    normalize_local_path(path).display().to_string()
}

/// “provider real · dtype · tempo de carga” for one model (F4.4).
///
/// A model that is not loaded reports `unknown`: the requested preference is never shown as if it
/// were the real backend.
fn model_runtime_label(item: &ModelInventoryItem) -> String {
    if item.active_provider == "unknown" {
        return "provider desconhecido (modelo não carregado)".to_owned();
    }
    let mut label = format!("{} · {}", item.active_provider, item.dtype);
    if let Some(load_ms) = item.load_ms {
        label.push_str(&format!(" · {load_ms} ms"));
    }
    label
}

fn model_runtime_color(provider: &str) -> Color32 {
    match provider {
        "cuda" => Color32::from_rgb(74, 222, 128),
        "directml" => Color32::from_rgb(147, 197, 253),
        "cpu" => Color32::from_rgb(250, 204, 21),
        "deterministic-offline" => Color32::from_rgb(251, 146, 60),
        _ => Color32::GRAY,
    }
}

/// Warning shown when a preferred GPU provider really fell back to CPU/deterministic execution.
fn model_runtime_warning(
    preference: ExecutionProviderPreference,
    inventory: &[ModelInventoryItem],
) -> Option<String> {
    if preference == ExecutionProviderPreference::Cpu || inventory.is_empty() {
        return None;
    }
    let providers: Vec<&str> = inventory
        .iter()
        .map(|item| item.active_provider.as_str())
        .collect();
    if providers.contains(&"deterministic-offline") {
        return Some(
            "⚠ Pesos ONNX ausentes ou inválidos: alguns modelos usam o fallback determinístico (sem GPU)."
                .to_owned(),
        );
    }
    if !providers.contains(&"cpu") {
        return None;
    }
    Some(match preference {
        ExecutionProviderPreference::Cuda => "⚠ CUDA indisponível: usando CPU".to_owned(),
        ExecutionProviderPreference::DirectML => "⚠ DirectML indisponível: usando CPU".to_owned(),
        _ => "⚠ GPU indisponível: usando CPU".to_owned(),
    })
}

fn caption_preview(caption: &str) -> String {
    if caption.chars().count() > 40 {
        let truncated: String = caption.chars().take(38).collect();
        format!("\"{truncated}…\"")
    } else {
        format!("\"{caption}\"")
    }
}

/// `true` when the query explicitly carries an `adulto:`/`adult:` filter token (F3.8).
fn query_has_adult_filter(query: &str) -> bool {
    query
        .to_lowercase()
        .split_whitespace()
        .any(|token| token.starts_with("adulto:") || token.starts_with("adult:"))
}

fn confirm_reindex_message(total: usize, root: Option<&Path>) -> String {
    match root {
        Some(root) => format!(
            "Reindexar do zero {total} mídia(s) em {}? Estrelas, favoritos e tags manuais são preservados.",
            display_clean_path(root)
        ),
        None => format!(
            "Reindexar do zero {total} mídia(s) da biblioteca? Estrelas, favoritos e tags manuais são preservados."
        ),
    }
}

fn confirm_remove_root_message(path: &Path, indexed: usize, remove_assets: bool) -> String {
    if remove_assets {
        format!(
            "Remover {} da biblioteca e apagar {indexed} item(ns) indexado(s) (miniaturas e entradas do catálogo)? Os arquivos originais no disco NÃO são apagados.",
            display_clean_path(path)
        )
    } else {
        format!(
            "Ejetar {} da biblioteca? {indexed} item(ns) indexado(s) e o cache são mantidos. Os arquivos originais no disco NÃO são apagados.",
            display_clean_path(path)
        )
    }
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
    CustomTags,
    /// F3.12: human review queue for the frozen evaluation set.
    Review,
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

/// Formats file size in bytes to a human-readable string (e.g. "14.2 MB").
#[must_use]
pub fn format_file_size(bytes: u64) -> String {
    if bytes == 0 {
        return "0 B".to_string();
    }
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut size = bytes as f64;
    let mut unit_idx = 0;
    while size >= 1024.0 && unit_idx + 1 < UNITS.len() {
        size /= 1024.0;
        unit_idx += 1;
    }
    if unit_idx == 0 {
        format!("{bytes} B")
    } else {
        format!("{size:.1} {}", UNITS[unit_idx])
    }
}

/// Formats a Unix timestamp in milliseconds to human-readable "DD/MM/YYYY HH:MM:SS".
#[must_use]
pub fn format_unix_timestamp_ms(ts_ms: i64) -> String {
    if ts_ms <= 0 {
        return "Desconhecido".to_string();
    }
    let total_secs = ts_ms / 1000;
    let days = total_secs / 86400;
    let time_of_day = (total_secs % 86400).rem_euclid(86400);
    let hours = time_of_day / 3600;
    let mins = (time_of_day % 3600) / 60;
    let secs = time_of_day % 60;

    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1024 + doe / 1461 - doe / 14245) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!("{d:02}/{m:02}/{year} {hours:02}:{mins:02}:{secs:02}")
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

/// Short channel label shown by an evidence chip (F5.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EvidenceChipKind {
    Visual,
    Caption,
    Ocr,
    Speech,
    Person,
    Tag,
    Manual,
    Place,
    Audio,
    Text,
    Other,
}

impl EvidenceChipKind {
    /// Short Portuguese label rendered inside the chip.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Visual => "Visual",
            Self::Caption => "Legenda",
            Self::Ocr => "OCR",
            Self::Speech => "Fala",
            Self::Person => "Rosto",
            Self::Tag => "Tag",
            Self::Manual => "Manual",
            Self::Place => "Local",
            Self::Audio => "Áudio",
            Self::Text => "Texto",
            Self::Other => "Meta",
        }
    }
}

/// One explainability chip derived from a real [`Evidence`] (F5.6).
///
/// The chip never invents a channel: every instance comes from one `Evidence` entry of the
/// [`Moment`] returned by the service. `detail` is only used as hover text; the card shows the
/// short [`EvidenceChipKind::label`].
#[derive(Clone, Debug, PartialEq)]
pub struct EvidenceChip {
    pub kind: EvidenceChipKind,
    pub detail: String,
    pub ts_ms: Option<TsMs>,
    pub score: Option<f32>,
}

impl EvidenceChip {
    /// Builds the chip for one evidence entry, mapping metadata labels to their real channel.
    #[must_use]
    pub fn from_evidence(ev: &Evidence) -> Self {
        match ev {
            Evidence::Visual { score, ts_ms, .. } => Self {
                kind: EvidenceChipKind::Visual,
                detail: format_evidence_chip(ev),
                ts_ms: *ts_ms,
                score: Some(*score),
            },
            Evidence::Speech { text, start_ms, .. } => Self {
                kind: EvidenceChipKind::Speech,
                detail: text.clone(),
                ts_ms: Some(*start_ms),
                score: None,
            },
            Evidence::Ocr { text, ts_ms, .. } => Self {
                kind: EvidenceChipKind::Ocr,
                detail: text.clone(),
                ts_ms: Some(*ts_ms),
                score: None,
            },
            Evidence::Person { name, score, .. } => Self {
                kind: EvidenceChipKind::Person,
                detail: name.clone(),
                ts_ms: None,
                score: Some(*score),
            },
            Evidence::Place { name, distance_m } => Self {
                kind: EvidenceChipKind::Place,
                detail: match distance_m {
                    Some(distance) => format!("{name} ({distance}m)"),
                    None => name.clone(),
                },
                ts_ms: None,
                score: None,
            },
            Evidence::Meta { label, value } => {
                let kind = match label.as_str() {
                    "caption" | "legenda_ia" | "cena_legenda" => EvidenceChipKind::Caption,
                    "tag_ia" => EvidenceChipKind::Tag,
                    "arquivo" | "match" | "manual" => EvidenceChipKind::Manual,
                    "audio" => EvidenceChipKind::Audio,
                    "semantic_text" => EvidenceChipKind::Text,
                    _ => EvidenceChipKind::Other,
                };
                Self {
                    kind,
                    detail: value.clone(),
                    ts_ms: None,
                    score: None,
                }
            }
        }
    }

    /// Short label of this chip.
    #[must_use]
    pub fn label(&self) -> &'static str {
        self.kind.label()
    }

    /// Theme color token used to paint this chip.
    #[must_use]
    pub fn color(&self, theme: &ThemeTokens) -> Color32 {
        match self.kind {
            EvidenceChipKind::Visual => theme.colors.accent,
            EvidenceChipKind::Caption | EvidenceChipKind::Speech => theme.colors.success,
            EvidenceChipKind::Ocr => theme.colors.warning,
            EvidenceChipKind::Person => theme.colors.selection,
            EvidenceChipKind::Place => theme.colors.text_muted,
            EvidenceChipKind::Tag | EvidenceChipKind::Manual => theme.colors.text_muted,
            EvidenceChipKind::Audio => theme.colors.accent,
            EvidenceChipKind::Text => theme.colors.warning,
            EvidenceChipKind::Other => theme.colors.text_muted,
        }
    }
}

/// What a chip click must do (F5.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChipJump {
    /// Video/audio: open the player and seek to the evidence timestamp.
    Seek(TsMs),
    /// Photo (or a moment without a timestamp): open the viewer at the start.
    Open,
}

/// Resolves the click target of a chip for an asset kind.
///
/// A photo never seeks; a video/audio with a real evidence timestamp always seeks to it. A video
/// moment without a timestamp opens the player at the beginning, which is still a real action
/// derived from the evidence (no fabricated timestamp).
#[must_use]
pub fn chip_jump(asset_kind: AssetKind, chip: &EvidenceChip) -> ChipJump {
    if asset_kind == AssetKind::Photo {
        return ChipJump::Open;
    }
    chip.ts_ms.map_or(ChipJump::Open, ChipJump::Seek)
}

/// Deduplicated chips of a search result, in evidence order, capped for the card.
///
/// The same channel at the same timestamp is one chip (RRF can carry several rows of the same
/// scene); different timestamps remain distinct so the user can jump to each moment.
#[must_use]
pub fn evidence_chips(moment: &Moment) -> Vec<EvidenceChip> {
    let mut seen: HashSet<(EvidenceChipKind, Option<TsMs>)> = HashSet::new();
    let mut chips = Vec::new();
    for evidence in &moment.evidence {
        let chip = EvidenceChip::from_evidence(evidence);
        if seen.insert((chip.kind, chip.ts_ms)) {
            chips.push(chip);
        }
        if chips.len() >= 6 {
            break;
        }
    }
    chips
}

/// Best timestamp a "go to moment" action can use for this result.
#[must_use]
pub fn moment_jump_ts(moment: &Moment) -> Option<TsMs> {
    moment.start_ms.or_else(|| {
        moment.evidence.iter().find_map(|evidence| match evidence {
            Evidence::Speech { start_ms, .. } => Some(*start_ms),
            Evidence::Ocr { ts_ms, .. } => Some(*ts_ms),
            Evidence::Visual { ts_ms, .. } => *ts_ms,
            _ => None,
        })
    })
}

/// Exact-duplicate group of `asset`: the root canonical and every member, when there are copies.
///
/// The map is `duplicate -> canonical` (F6.12). A canonical with copies is found by looking for
/// values equal to it; an unrelated asset returns `None`. Used by the "ver cópias" actions without
/// duplicating the same content in the search results (F6.22.2).
#[must_use]
pub fn duplicate_group_members(
    duplicates: &HashMap<AssetId, AssetId>,
    asset: AssetId,
) -> Option<(AssetId, Vec<AssetId>)> {
    let canonical = duplicates.get(&asset).copied().unwrap_or(asset);
    let mut members = vec![canonical];
    for (duplicate, parent) in duplicates {
        if *parent == canonical && *duplicate != canonical {
            members.push(*duplicate);
        }
    }
    members.sort_unstable();
    members.dedup();
    (members.len() > 1).then_some((canonical, members))
}

/// Splits the optional feedback term field into unique, non-empty terms.
#[must_use]
pub fn parse_feedback_terms(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    text.split([',', ';', '\n'])
        .map(str::trim)
        .filter(|term| !term.is_empty())
        .filter(|term| seen.insert(term.to_lowercase()))
        .map(str::to_owned)
        .collect()
}

/// Best-effort image aspect ratio for cover cropping.
///
/// Prefers the indexed `aspect_ratio`, falls back to width/height, and finally to 1.0 (square) so a
/// missing or corrupt value never distorts or panics.
fn asset_image_aspect(asset: &CatalogAsset) -> f32 {
    asset
        .aspect_ratio
        .filter(|ratio| ratio.is_finite() && *ratio > 0.0)
        .or_else(|| match (asset.width, asset.height) {
            (Some(width), Some(height)) if width > 0 && height > 0 => {
                Some(width as f32 / height as f32)
            }
            _ => None,
        })
        .unwrap_or(1.0)
}

/// Cover-crop UV for `asset` inside a `cell_w × cell_h` box.
fn asset_cover_uv(asset: &CatalogAsset, cell_w: f32, cell_h: f32) -> UvRect {
    if cell_w <= 0.0 || cell_h <= 0.0 {
        return UvRect::FULL;
    }
    cover_uv(cell_w / cell_h, asset_image_aspect(asset))
}

/// `true` only when the focused widget is a text edit (not a button/combo).
fn text_field_has_focus(ctx: &egui::Context) -> bool {
    ctx.memory(|memory| memory.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some())
}

/// Converts an `egui` rectangle into the pure `GridRect` used by hit-testing.
fn grid_rect_from_egui(rect: egui::Rect) -> crate::grid::GridRect {
    crate::grid::GridRect {
        x: rect.min.x,
        y: rect.min.y,
        width: rect.width(),
        height: rect.height(),
    }
}

/// Paints a texture with cover UV and rounded corners (F5.2).
fn paint_cover_texture(
    ui: &egui::Ui,
    texture: egui::TextureId,
    rect: egui::Rect,
    uv: UvRect,
    radius: CornerRadius,
) {
    let image = egui::Image::new(egui::load::SizedTexture::new(texture, rect.size()))
        .uv(egui::Rect::from_min_max(
            egui::pos2(uv.min_u, uv.min_v),
            egui::pos2(uv.max_u, uv.max_v),
        ))
        .corner_radius(radius);
    image.paint_at(ui, rect);
}

/// Launches the native UltraVision desktop window.
/// Window/taskbar icon embedded in the executable (also used by the installer shortcuts).
fn app_icon() -> egui::IconData {
    let bytes = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/ultravision-icon.png"
    ));
    let image = image::load_from_memory(bytes)
        .expect("embedded app icon must be a valid PNG")
        .to_rgba8();
    egui::IconData {
        rgba: image.as_raw().clone(),
        width: image.width(),
        height: image.height(),
    }
}

pub fn run_desktop_app() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([1024.0, 680.0])
            .with_title("UltraVision - Biblioteca Multimodal Local")
            .with_icon(app_icon()),
        ..Default::default()
    };
    eframe::run_native(
        "UltraVision",
        options,
        Box::new(|cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            // F5.1: the legacy visuals stay as the widget base; semantic tokens then override the
            // main surfaces, spacing and typography.
            cc.egui_ctx.set_visuals(ultravision_dark_visuals());
            crate::theme::apply_theme(&cc.egui_ctx, &ThemeTokens::default_theme());
            Ok(Box::new(UltraVisionGui::new(cc.egui_ctx.clone())))
        }),
    )
}

/// Previous/next media around `current` in the filtered order (F5.10).
#[must_use]
pub fn viewer_neighbours(ids: &[AssetId], current: AssetId) -> (Option<AssetId>, Option<AssetId>) {
    let Some(index) = ids.iter().position(|id| *id == current) else {
        return (None, None);
    };
    (
        index
            .checked_sub(1)
            .and_then(|previous| ids.get(previous))
            .copied(),
        ids.get(index + 1).copied(),
    )
}

/// Rendered image size for a viewer zoom factor (`<= 0.0` means fit-to-viewport).
#[must_use]
pub fn viewer_display_size(zoom: f32, orig: Vec2, viewport: Vec2) -> Vec2 {
    let (width, height) = calculate_photo_display_size(
        viewport.x,
        viewport.y,
        orig.x.max(1.0) as u32,
        orig.y.max(1.0) as u32,
        zoom,
    );
    Vec2::new(width, height)
}

/// Keeps the image from being dragged completely out of the viewport (F5.10).
///
/// When the image is smaller than the viewport it is centered (pan zero); otherwise the pan is
/// clamped so at least half of the viewport always overlaps real image pixels.
#[must_use]
pub fn clamp_viewer_pan(pan: Vec2, display: Vec2, viewport: Vec2) -> Vec2 {
    let max_x = ((display.x - viewport.x) * 0.5).max(0.0);
    let max_y = ((display.y - viewport.y) * 0.5).max(0.0);
    Vec2::new(pan.x.clamp(-max_x, max_x), pan.y.clamp(-max_y, max_y))
}

/// Cursor-anchored zoom math (F5.10).
///
/// The image point under `cursor` stays under the cursor after the zoom: the returned pan is the
/// offset that preserves `(cursor - center - pan) / display` before and after the scale change.
/// `scroll_delta > 0` zooms in; the result is clamped to the photo zoom limits and the pan is
/// clamped to the viewport.
#[must_use]
pub fn zoom_at_cursor(
    zoom: f32,
    pan: Vec2,
    cursor: egui::Pos2,
    center: egui::Pos2,
    scroll_delta: f32,
    orig: Vec2,
    viewport: Vec2,
) -> (f32, Vec2) {
    let current = viewer_display_size(zoom, orig, viewport);
    let factor = (scroll_delta * 0.0015).exp();
    let next_zoom = if zoom <= 0.0 {
        // Fit mode has no meaningful "factor": derive it from the fit scale.
        clamp_photo_zoom((current.x * factor / orig.x.max(1.0)).max(f32::MIN_POSITIVE))
    } else {
        clamp_photo_zoom(zoom * factor)
    };
    let next_display = viewer_display_size(next_zoom, orig, viewport);
    let anchor = Vec2::new(
        (cursor.x - center.x - pan.x) / current.x.max(1.0),
        (cursor.y - center.y - pan.y) / current.y.max(1.0),
    );
    let next_pan = Vec2::new(
        cursor.x - center.x - anchor.x * next_display.x,
        cursor.y - center.y - anchor.y * next_display.y,
    );
    (
        next_zoom,
        clamp_viewer_pan(next_pan, next_display, viewport),
    )
}

/// Small LRU order used by the viewer prefetch cache (F5.10).
#[derive(Clone, Debug)]
pub struct LruOrder {
    order: VecDeque<AssetId>,
    capacity: usize,
}

impl LruOrder {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            order: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    /// Marks `id` as most recently used when present.
    pub fn touch(&mut self, id: AssetId) {
        if let Some(index) = self.order.iter().position(|existing| *existing == id)
            && let Some(existing) = self.order.remove(index)
        {
            self.order.push_back(existing);
        }
    }

    /// Inserts `id` as most recently used and returns the evicted id, if any.
    pub fn insert(&mut self, id: AssetId) -> Option<AssetId> {
        if self.order.contains(&id) {
            self.touch(id);
            return None;
        }
        self.order.push_back(id);
        if self.order.len() > self.capacity {
            self.order.pop_front()
        } else {
            None
        }
    }

    #[must_use]
    pub fn contains(&self, id: AssetId) -> bool {
        self.order.contains(&id)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.order.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

struct ViewerPrefetchRequest {
    asset: AssetId,
    path: PathBuf,
}

struct ViewerPrefetchResponse {
    asset: AssetId,
    image: Option<ColorImage>,
}

/// Background LRU cache of neighbour previews for the viewer (F5.10).
///
/// Decoding happens on a worker thread; the UI only uploads finished textures when it polls, so
/// switching media never blocks on `image::open`.
struct ViewerCache {
    req_tx: Sender<ViewerPrefetchRequest>,
    resp_rx: Receiver<ViewerPrefetchResponse>,
    entries: HashMap<AssetId, (TextureHandle, Vec2)>,
    lru: LruOrder,
    in_flight: HashSet<AssetId>,
}

impl ViewerCache {
    fn new(ctx: egui::Context, capacity: usize) -> Self {
        let (req_tx, req_rx) = flume::unbounded::<ViewerPrefetchRequest>();
        let (resp_tx, resp_rx) = flume::unbounded::<ViewerPrefetchResponse>();
        for worker in 0..2 {
            let req_rx = req_rx.clone();
            let resp_tx = resp_tx.clone();
            let ctx = ctx.clone();
            let _ = std::thread::Builder::new()
                .name(format!("uv-viewer-prefetch-{worker}"))
                .spawn(move || {
                    while let Ok(req) = req_rx.recv() {
                        let image = image::open(&req.path).ok().map(|image| {
                            let rgba = image.to_rgba8();
                            let (width, height) = rgba.dimensions();
                            let max_edge = width.max(height);
                            let rgba = if max_edge > 2048 {
                                image::imageops::resize(
                                    &rgba,
                                    (width as u64 * 2048 / max_edge as u64) as u32,
                                    (height as u64 * 2048 / max_edge as u64) as u32,
                                    image::imageops::FilterType::Triangle,
                                )
                            } else {
                                rgba
                            };
                            ColorImage::from_rgba_unmultiplied(
                                [rgba.width() as usize, rgba.height() as usize],
                                rgba.as_raw(),
                            )
                        });
                        let _ = resp_tx.send(ViewerPrefetchResponse {
                            asset: req.asset,
                            image,
                        });
                        ctx.request_repaint();
                    }
                });
        }
        Self {
            req_tx,
            resp_rx,
            entries: HashMap::new(),
            lru: LruOrder::new(capacity),
            in_flight: HashSet::new(),
        }
    }

    fn request(&mut self, asset: AssetId, path: PathBuf) {
        if self.entries.contains_key(&asset) || self.in_flight.contains(&asset) || !path.is_file() {
            return;
        }
        self.in_flight.insert(asset);
        let _ = self.req_tx.send(ViewerPrefetchRequest { asset, path });
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(response) = self.resp_rx.try_recv() {
            self.in_flight.remove(&response.asset);
            let Some(image) = response.image else {
                continue;
            };
            let size = Vec2::new(image.size[0] as f32, image.size[1] as f32);
            let texture = ctx.load_texture(
                format!("viewer_prefetch_{}", response.asset),
                image,
                egui::TextureOptions::LINEAR,
            );
            self.entries.insert(response.asset, (texture, size));
            if let Some(evicted) = self.lru.insert(response.asset) {
                self.entries.remove(&evicted);
            }
        }
    }

    fn get(&mut self, asset: AssetId) -> Option<(TextureHandle, Vec2)> {
        let (texture, size) = self.entries.get(&asset)?;
        let value = (texture.clone(), *size);
        self.lru.touch(asset);
        Some(value)
    }
}

struct PlayerModalState {
    asset_id: AssetId,
    /// Snapshot of the asset taken when the modal opened. The grid pages and the full catalog can
    /// be refreshed independently; the player must not depend on the full list being current.
    asset: CatalogAsset,
    controller: Option<VideoPlayerController>,
    frame_texture: Option<TextureHandle>,
    photo_texture: Option<TextureHandle>,
    last_frame_ts: i64,
    last_tick: Instant,
    zoom_factor: f32,
    /// F5.10: image offset in viewport pixels (zero centers the image).
    pan: Vec2,
    /// F5.10: native OS fullscreen, restored when the viewer closes.
    is_fullscreen: bool,
    /// F5.10: background neighbour previews (previous/next) with an LRU bound.
    prefetch: Option<ViewerCache>,
    status_note: Option<String>,
    /// F5.11: transcript segment highlighted last frame, so the list only auto-scrolls on change.
    last_active_segment: Option<usize>,
}

/// F5.11: explains the silent fallback when no audio output device could be opened.
fn audio_output_note(ctrl: &VideoPlayerController) -> Option<&'static str> {
    (ctrl.audio_backend() == "null")
        .then_some("Áudio indisponível (nenhum dispositivo de saída): reproduzindo em silêncio.")
}

struct SearchResultsState {
    active_token: Option<SearchToken>,
    next_token: u64,
    in_flight: bool,
    took_ms: Option<u64>,
    /// Query that produced the current results; empty for similar/custom-tag views.
    query: String,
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
            query: String::new(),
            hits_by_asset: HashMap::new(),
            ordered_ids: Vec::new(),
            last_channels: None,
        }
    }
}

/// F6.20: one reversible feedback action.
#[derive(Clone, Debug)]
struct FeedbackUndo {
    query: String,
    query_norm: String,
    asset: AssetId,
    previous: Option<EvalFeedbackView>,
}

/// F6.20: values collected by the optional-detail form.
#[derive(Clone, Debug)]
struct FeedbackSave {
    grade: Option<u8>,
    verdict: EvalFeedbackVerdict,
    terms: Vec<String>,
    context: Option<String>,
}

/// F6.20 phase 3: previous states for a batch undo.
#[derive(Clone, Debug)]
struct FeedbackBatchUndo {
    query: String,
    query_norm: String,
    previous: Vec<(AssetId, Option<EvalFeedbackView>)>,
}

/// F6.13: which assets the "Organizar..." panel plans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OrganizeScope {
    #[default]
    Selected,
    All,
    ComparedGroup,
}

/// F6.13: dry-run counts shown by the organize panel.
#[derive(Clone, Debug, Default)]
struct MovePlanPreviewView {
    moves: usize,
    skipped: usize,
    total_bytes: u64,
    free_bytes: Option<u64>,
    cross_volume: usize,
    warnings: Vec<String>,
    sample: Vec<String>,
}

/// Destructive action waiting for explicit user confirmation.
#[derive(Clone, Debug)]
struct PendingConfirmation {
    title: String,
    message: String,
    confirm_label: String,
    action: ConfirmAction,
}

#[derive(Clone, Debug)]
enum ConfirmAction {
    Reindex {
        library: uv_core::LibraryId,
        root: Option<PathBuf>,
    },
    RemoveRoot {
        library: uv_core::LibraryId,
        path: PathBuf,
        remove_assets: bool,
    },
    ReprocessAi,
    PurgeUnusedCache {
        library: uv_core::LibraryId,
    },
    ClearThumbCache,
    EjectVolume {
        mount_path: PathBuf,
    },
    /// F5.4: removes assets from the catalog (files stay on disk, entries become detached).
    RemoveAssets {
        ids: Vec<AssetId>,
    },
    /// F6.13: permanently deletes the files and their catalog rows.
    DeleteFiles {
        library: uv_core::LibraryId,
        ids: Vec<AssetId>,
    },
    /// F5.12: merges people after an explicit confirmation (suggestions never merge silently).
    MergePeople {
        target: PersonId,
        sources: Vec<PersonId>,
    },
    /// F5.12: removes one smart folder (saved query only; assets are untouched).
    RemoveSmartFolder {
        id: String,
        name: String,
    },
}

// ---------------------------------------------------------------------------
// F5.4 — card context menu and batch action bar
// ---------------------------------------------------------------------------

/// One item of the card context menu (F5.4).
///
/// The enum is intentionally free of UI state so the mapping to commands can be unit tested
/// without an `egui` context. Destructive actions never expose a direct command: the UI must route
/// them through [`PendingConfirmation`] first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardMenuAction {
    Open,
    ToggleFavorite,
    SetRating(i32),
    AddTag(TagId),
    RemoveTag(TagId),
    SearchSimilar,
    ShowDuplicateGroup,
    RevealInExplorer,
    CopyPath,
    RemoveFromCatalog,
}

impl CardMenuAction {
    /// `true` when the action changes data irreversibly and therefore needs confirmation.
    pub fn is_destructive(self) -> bool {
        matches!(self, Self::RemoveFromCatalog)
    }

    /// Command dispatched by a non-destructive, command-only menu item.
    ///
    /// `Open`, `SearchSimilar`, `RevealInExplorer`, `CopyPath` and `RemoveFromCatalog` are handled
    /// by the UI (player modal, similarity search, shell, clipboard and confirmation), so they
    /// return `None` here. Destructive actions must never return a command.
    pub fn direct_command(self, asset: AssetId) -> Option<AppCommand> {
        if self.is_destructive() {
            return None;
        }
        match self {
            Self::ToggleFavorite => Some(AppCommand::ToggleFavorite { asset }),
            Self::SetRating(rating) => Some(AppCommand::SetRating { asset, rating }),
            Self::AddTag(tag) => Some(AppCommand::TagAssets {
                assets: vec![asset],
                tag,
            }),
            Self::RemoveTag(tag) => Some(AppCommand::UntagAssets {
                assets: vec![asset],
                tag,
            }),
            Self::Open
            | Self::SearchSimilar
            | Self::ShowDuplicateGroup
            | Self::RevealInExplorer
            | Self::CopyPath
            | Self::RemoveFromCatalog => None,
        }
    }
}

/// One item of the batch action bar shown while several assets are selected (F5.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchAction {
    Favorite,
    Unfavorite,
    SetRating(i32),
    AddTag(TagId),
    RemoveTag(TagId),
    RemoveFromCatalog,
}

impl BatchAction {
    /// `true` when the action changes data irreversibly and therefore needs confirmation.
    pub fn is_destructive(self) -> bool {
        matches!(self, Self::RemoveFromCatalog)
    }

    /// Command that applies this action to every id in `assets`.
    ///
    /// The same `assets` slice is used by every variant, which is what makes "lote aplica a todos
    /// os ids" true by construction. Destructive actions return `None` (confirmation path).
    pub fn command(self, assets: &[AssetId]) -> Option<AppCommand> {
        if assets.is_empty() || self.is_destructive() {
            return None;
        }
        let assets = assets.to_vec();
        match self {
            Self::Favorite => Some(AppCommand::SetFavoriteMany {
                assets,
                favorite: true,
            }),
            Self::Unfavorite => Some(AppCommand::SetFavoriteMany {
                assets,
                favorite: false,
            }),
            Self::SetRating(rating) => Some(AppCommand::SetRatingMany { assets, rating }),
            Self::AddTag(tag) => Some(AppCommand::TagAssets { assets, tag }),
            Self::RemoveTag(tag) => Some(AppCommand::UntagAssets { assets, tag }),
            Self::RemoveFromCatalog => None,
        }
    }
}

/// The batch bar is only shown for a real multi-selection (F5.4).
pub fn batch_bar_visible(selected: usize) -> bool {
    selected >= 2
}

#[derive(Clone, Debug, PartialEq)]
struct CardContextMenu {
    asset: AssetId,
    pos: egui::Pos2,
}

// ---------------------------------------------------------------------------
// F5.5 — notifications with severity, history and undo
// ---------------------------------------------------------------------------

/// How loud a notification is (F5.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotificationSeverity {
    Info,
    Success,
    Warning,
    Error,
}

impl NotificationSeverity {
    pub const ALL: [Self; 4] = [Self::Info, Self::Success, Self::Warning, Self::Error];

    pub fn label(self) -> &'static str {
        match self {
            Self::Info => "Info",
            Self::Success => "Sucesso",
            Self::Warning => "Aviso",
            Self::Error => "Erro",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Self::Info => "ℹ",
            Self::Success => "✓",
            Self::Warning => "⚠",
            Self::Error => "✖",
        }
    }

    fn color(self, theme: &ThemeTokens) -> Color32 {
        match self {
            Self::Info => theme.colors.accent,
            Self::Success => theme.colors.success,
            Self::Warning => theme.colors.warning,
            Self::Error => theme.colors.danger,
        }
    }
}

/// Inverse action kept by the notification center so a user action can be undone (F5.5).
#[derive(Clone, Debug, PartialEq)]
pub enum UndoAction {
    /// Restores the previous rating of every asset the action changed.
    Rating { previous: Vec<(AssetId, i32)> },
    /// Restores the previous favorite state of every asset the action changed.
    Favorite { previous: Vec<(AssetId, bool)> },
    /// Inverts a tag add (`added: true`) or a tag removal (`added: false`).
    Tags {
        changes: Vec<(AssetId, TagId)>,
        added: bool,
    },
    /// Undoes one or more recorded people merges.
    Merge {
        library: LibraryId,
        merge_ids: Vec<i64>,
    },
}

impl UndoAction {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Rating { .. } => "nota",
            Self::Favorite { .. } => "favorito",
            Self::Tags { .. } => "tags",
            Self::Merge { .. } => "fusão de pessoas",
        }
    }

    /// Commands that restore the previous state, newest merge first.
    pub fn commands(&self) -> Vec<AppCommand> {
        match self {
            Self::Rating { previous } => previous
                .iter()
                .map(|(asset, rating)| AppCommand::SetRating {
                    asset: *asset,
                    rating: *rating,
                })
                .collect(),
            Self::Favorite { previous } => {
                let mut favorites = Vec::new();
                let mut unfavorites = Vec::new();
                for (asset, favorite) in previous {
                    if *favorite {
                        favorites.push(*asset);
                    } else {
                        unfavorites.push(*asset);
                    }
                }
                let mut commands = Vec::new();
                if !favorites.is_empty() {
                    commands.push(AppCommand::SetFavoriteMany {
                        assets: favorites,
                        favorite: true,
                    });
                }
                if !unfavorites.is_empty() {
                    commands.push(AppCommand::SetFavoriteMany {
                        assets: unfavorites,
                        favorite: false,
                    });
                }
                commands
            }
            Self::Tags { changes, added } => {
                let mut by_tag: HashMap<TagId, Vec<AssetId>> = HashMap::new();
                for (asset, tag) in changes {
                    by_tag.entry(*tag).or_default().push(*asset);
                }
                by_tag
                    .into_iter()
                    .map(|(tag, assets)| {
                        if *added {
                            AppCommand::UntagAssets { assets, tag }
                        } else {
                            AppCommand::TagAssets { assets, tag }
                        }
                    })
                    .collect()
            }
            Self::Merge { library, merge_ids } => merge_ids
                .iter()
                .rev()
                .map(|merge_id| AppCommand::UndoMerge {
                    library: library.clone(),
                    merge_id: *merge_id,
                })
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Notification {
    pub id: u64,
    pub severity: NotificationSeverity,
    pub message: String,
    /// UTC milliseconds, for the "HH:MM:SS" timestamp in the history.
    pub at_ms: i64,
    /// Monotonic clock used for the toast lifetime.
    pub at: Instant,
    /// Undo entry referenced by this notification, when one exists.
    pub undo: Option<u64>,
    pub dismissed: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct UndoEntry {
    id: u64,
    action: UndoAction,
}

/// Bounded in-memory notification history plus the LIFO undo stack (F5.5).
///
/// Persistence is intentionally out of scope: closing the app drops the history and the undo
/// stack. Actions that change data keep their inverse snapshot until the entry is undone or the
/// stack is trimmed (50 entries).
#[derive(Debug)]
pub struct NotificationCenter {
    entries: VecDeque<Notification>,
    undo: VecDeque<UndoEntry>,
    next_notification_id: u64,
    next_undo_id: u64,
}

/// Maximum number of notifications kept in the history (F5.5).
pub const NOTIFICATION_HISTORY_LIMIT: usize = 50;
/// Maximum number of undo entries kept in the LIFO stack (F5.5).
pub const UNDO_STACK_LIMIT: usize = 50;
/// How long a toast stays on screen; the history keeps the entry regardless.
const TOAST_LIFETIME: Duration = Duration::from_secs(12);

impl Default for NotificationCenter {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            undo: VecDeque::new(),
            next_notification_id: 1,
            next_undo_id: 1,
        }
    }
}

impl NotificationCenter {
    pub fn push(&mut self, severity: NotificationSeverity, message: impl Into<String>) -> u64 {
        self.push_internal(severity, message.into(), None)
    }

    /// Pushes a notification that carries an inverse action ("Desfazer").
    pub fn push_with_undo(
        &mut self,
        severity: NotificationSeverity,
        message: impl Into<String>,
        action: UndoAction,
    ) -> u64 {
        let undo_id = self.next_undo_id;
        self.next_undo_id += 1;
        self.undo.push_back(UndoEntry {
            id: undo_id,
            action,
        });
        while self.undo.len() > UNDO_STACK_LIMIT {
            self.undo.pop_front();
        }
        self.push_internal(severity, message.into(), Some(undo_id))
    }

    fn push_internal(
        &mut self,
        severity: NotificationSeverity,
        message: String,
        undo: Option<u64>,
    ) -> u64 {
        let id = self.next_notification_id;
        self.next_notification_id += 1;
        self.entries.push_back(Notification {
            id,
            severity,
            message,
            at_ms: unix_now_ms(),
            at: Instant::now(),
            undo,
            dismissed: false,
        });
        while self.entries.len() > NOTIFICATION_HISTORY_LIMIT {
            self.entries.pop_front();
        }
        id
    }

    /// Hides one notification from the toast area. The history keeps it.
    pub fn dismiss(&mut self, id: u64) {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == id) {
            entry.dismissed = true;
        }
    }

    /// Undoes the action attached to `notification_id`, if it is still in the stack.
    pub fn undo_for(&mut self, notification_id: u64) -> Option<UndoAction> {
        let undo_id = self
            .entries
            .iter()
            .find(|entry| entry.id == notification_id)?
            .undo?;
        let position = self.undo.iter().position(|entry| entry.id == undo_id)?;
        let entry = self.undo.remove(position)?;
        if let Some(notification) = self
            .entries
            .iter_mut()
            .find(|entry| entry.id == notification_id)
        {
            notification.undo = None;
            notification.dismissed = true;
        }
        Some(entry.action)
    }

    /// Pops the most recent undo entry (LIFO). Used by Ctrl+Z and the global undo button.
    pub fn pop_undo(&mut self) -> Option<UndoAction> {
        let entry = self.undo.pop_back()?;
        for notification in &mut self.entries {
            if notification.undo == Some(entry.id) {
                notification.undo = None;
                notification.dismissed = true;
            }
        }
        Some(entry.action)
    }

    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Newest first, including dismissed entries (history view).
    pub fn history(&self) -> impl DoubleEndedIterator<Item = &Notification> {
        self.entries.iter().rev()
    }

    /// Newest first, excluding dismissed and expired entries (toast view).
    pub fn active_toasts(&self, max: usize) -> Vec<&Notification> {
        let mut toasts: Vec<&Notification> = self
            .entries
            .iter()
            .rev()
            .filter(|entry| !entry.dismissed && entry.at.elapsed() < TOAST_LIFETIME)
            .take(max)
            .collect();
        toasts.truncate(max);
        toasts
    }
}

fn unix_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
        .unwrap_or(0)
}

/// "HH:MM:SS" for a notification timestamp (UTC), without inventing a local timezone.
pub fn format_notification_time(at_ms: i64) -> String {
    let seconds = at_ms.div_euclid(1000);
    let seconds_of_day = seconds.rem_euclid(86_400);
    format!(
        "{:02}:{:02}:{:02}",
        seconds_of_day / 3_600,
        (seconds_of_day % 3_600) / 60,
        seconds_of_day % 60
    )
}

// ---------------------------------------------------------------------------
// F5.7 — facets and tag/person autocomplete
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FacetKind {
    Tag,
    Person,
    Year,
}

impl FacetKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Tag => "Tags",
            Self::Person => "Pessoas",
            Self::Year => "Anos",
        }
    }
}

/// One facet value with the count of assets that carry it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FacetValue {
    pub kind: FacetKind,
    /// `TagId`, `PersonId` or the year, depending on `kind`.
    pub key: i64,
    pub label: String,
    pub count: usize,
}

impl FacetValue {
    /// Query token that applies this facet without typing (F5.7).
    pub fn filter_token(&self) -> String {
        match self.kind {
            FacetKind::Tag => format!("tag:{}", self.label),
            FacetKind::Person => format!("pessoa:{}", self.label),
            FacetKind::Year => format!("ano:{}", self.label),
        }
    }
}

/// Facet counts of the whole library, ordered by count desc then name (F5.7).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Facets {
    pub tags: Vec<FacetValue>,
    pub people: Vec<FacetValue>,
    pub years: Vec<FacetValue>,
}

impl Facets {
    pub fn is_empty(&self) -> bool {
        self.tags.is_empty() && self.people.is_empty() && self.years.is_empty()
    }
}

/// Counts tags, people and years from the **whole catalog** (`UiSnapshot::assets`), not only the
/// loaded keyset page. Each asset contributes at most once per value, and a tag/person that no
/// longer exists in the catalog maps is not shown.
pub fn compute_facets(
    assets: &[CatalogAsset],
    tags: &HashMap<TagId, String>,
    people: &HashMap<PersonId, String>,
) -> Facets {
    let mut tag_counts: HashMap<TagId, usize> = HashMap::new();
    let mut person_counts: HashMap<PersonId, usize> = HashMap::new();
    let mut year_counts: HashMap<i32, usize> = HashMap::new();

    for asset in assets {
        let mut seen_tags = HashSet::new();
        for tag in &asset.tags {
            if seen_tags.insert(*tag) {
                *tag_counts.entry(*tag).or_default() += 1;
            }
        }
        let mut seen_people = HashSet::new();
        for person in &asset.people {
            if seen_people.insert(*person) {
                *person_counts.entry(*person).or_default() += 1;
            }
        }
        let timestamp = asset.captured_at_ms.unwrap_or(asset.modified_at_ms);
        if timestamp > 0 {
            *year_counts.entry(year_from_unix_ms(timestamp)).or_default() += 1;
        }
    }

    let mut facets = Facets {
        tags: tag_counts
            .into_iter()
            .filter_map(|(id, count)| {
                tags.get(&id).map(|name| FacetValue {
                    kind: FacetKind::Tag,
                    key: id,
                    label: name.clone(),
                    count,
                })
            })
            .collect(),
        people: person_counts
            .into_iter()
            .filter_map(|(id, count)| {
                people.get(&id).map(|name| FacetValue {
                    kind: FacetKind::Person,
                    key: id,
                    label: name.clone(),
                    count,
                })
            })
            .collect(),
        years: year_counts
            .into_iter()
            .map(|(year, count)| FacetValue {
                kind: FacetKind::Year,
                key: i64::from(year),
                label: year.to_string(),
                count,
            })
            .collect(),
    };
    sort_facets(&mut facets.tags);
    sort_facets(&mut facets.people);
    sort_facets(&mut facets.years);
    facets
}

fn sort_facets(values: &mut [FacetValue]) {
    values.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
            .then_with(|| a.key.cmp(&b.key))
    });
}

/// Civil year (UTC) of a Unix millisecond timestamp.
pub fn year_from_unix_ms(unix_ms: i64) -> i32 {
    let z = unix_ms.div_euclid(86_400_000) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let offset = if month <= 2 { 1 } else { 0 };
    i32::try_from(year + offset).unwrap_or(1970)
}

/// `true` when the query already carries this facet token (used to render it as active).
pub fn query_has_facet(query: &str, facet: &FacetValue) -> bool {
    let normalized = query.split_whitespace().collect::<Vec<_>>().join(" ");
    format!(" {normalized} ").contains(&format!(" {} ", facet.filter_token()))
}

/// Applies a facet click to the search query: appends the filter token, or removes it when it is
/// already present (toggle). No typing required (F5.7).
pub fn facet_query_after_click(query: &str, facet: &FacetValue) -> String {
    let token = facet.filter_token();
    let normalized = query.split_whitespace().collect::<Vec<_>>().join(" ");
    let padded = format!(" {normalized} ");
    let needle = format!(" {token} ");
    if padded.contains(&needle) {
        padded
            .replace(&needle, " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    } else if normalized.is_empty() {
        token
    } else {
        format!("{normalized} {token}")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutocompleteKind {
    Tag,
    Person,
}

/// The `tag:`/`pessoa:` (or `#`/`@`) prefix being typed at the end of the search box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutocompleteContext {
    pub kind: AutocompleteKind,
    pub prefix: String,
    /// Byte offset where the token starts, so applying a suggestion can replace only the token.
    pub token_start: usize,
}

/// Detects an autocomplete context only at the end of the text.
///
/// A trailing space closes the context: `tag:pra ` means the user already finished the token.
pub fn autocomplete_context(text: &str) -> Option<AutocompleteContext> {
    if text.is_empty() || text.chars().last().is_some_and(char::is_whitespace) {
        return None;
    }
    let token_start = match text.rfind(char::is_whitespace) {
        Some(index) => index + text[index..].chars().next().map_or(1, char::len_utf8),
        None => 0,
    };
    let token = &text[token_start..];
    let (kind, prefix) = if let Some(rest) = token.strip_prefix("tag:") {
        (AutocompleteKind::Tag, rest)
    } else if let Some(rest) = token.strip_prefix("pessoa:") {
        (AutocompleteKind::Person, rest)
    } else if let Some(rest) = token.strip_prefix("person:") {
        (AutocompleteKind::Person, rest)
    } else if let Some(rest) = token.strip_prefix('#') {
        (AutocompleteKind::Tag, rest)
    } else {
        let rest = token.strip_prefix('@')?;
        (AutocompleteKind::Person, rest)
    };
    Some(AutocompleteContext {
        kind,
        prefix: prefix.to_owned(),
        token_start,
    })
}

/// Existing values that start with `prefix`, already ordered by count desc then name.
///
/// Only values present in the catalog are suggested (F5.7): an unknown prefix yields an empty list.
pub fn facet_suggestions(
    facets: &Facets,
    kind: AutocompleteKind,
    prefix: &str,
    limit: usize,
) -> Vec<FacetValue> {
    let needle = normalize_ptbr(prefix);
    let values = match kind {
        AutocompleteKind::Tag => &facets.tags,
        AutocompleteKind::Person => &facets.people,
    };
    values
        .iter()
        .filter(|value| needle.is_empty() || normalize_ptbr(&value.label).starts_with(&needle))
        .take(limit)
        .cloned()
        .collect()
}

/// Replaces the typed token with the canonical `tag:`/`pessoa:` form of the suggestion.
pub fn apply_autocomplete(text: &str, context: &AutocompleteContext, label: &str) -> String {
    let replacement = match context.kind {
        AutocompleteKind::Tag => format!("tag:{label}"),
        AutocompleteKind::Person => format!("pessoa:{label}"),
    };
    let mut out = String::from(&text[..context.token_start.min(text.len())]);
    out.push_str(&replacement);
    out.push(' ');
    out
}

/// Outcome of one inline edit keystroke (F5.8/F5.12).
///
/// Shared by the AI tag correction, the inline person rename and the smart folder editor so all
/// three obey the same rules: Enter confirms a non-empty value, Esc cancels, anything else keeps
/// the editor open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InlineEditOutcome {
    Commit(String),
    Cancel,
    KeepEditing,
}

#[must_use]
pub fn inline_edit_outcome(enter: bool, escape: bool, text: &str) -> InlineEditOutcome {
    if escape {
        return InlineEditOutcome::Cancel;
    }
    if enter {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return InlineEditOutcome::Cancel;
        }
        return InlineEditOutcome::Commit(trimmed.to_owned());
    }
    InlineEditOutcome::KeepEditing
}

/// Inline correction of one AI tag in the inspector (F5.8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AiTagEdit {
    pub asset: AssetId,
    pub original: String,
    pub draft: String,
}

/// Inline editor of one smart folder (F5.12).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmartFolderEdit {
    pub id: String,
    pub name: String,
    pub query: String,
}

/// Welcome screen state while onboarding is not completed (F5.14).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnboardingState {
    pub library_dir: PathBuf,
    /// Root folder the user explicitly chose; `None` means "no scan".
    pub root: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// F5.13 — responsive header and date grouping (pure layout rules)
// ---------------------------------------------------------------------------

/// One control of the top header (F5.13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderItem {
    Search,
    SearchMode,
    SearchHelp,
    ViewMode,
    Sort,
    Color,
    Rating,
    Favorite,
    Speech,
    Text,
    ClearFilters,
    Zoom,
    Sidebar,
    Inspector,
    Notifications,
    Palette,
}

impl HeaderItem {
    pub const ALL: [HeaderItem; 16] = [
        HeaderItem::Search,
        HeaderItem::SearchMode,
        HeaderItem::SearchHelp,
        HeaderItem::ViewMode,
        HeaderItem::Sort,
        HeaderItem::Color,
        HeaderItem::Rating,
        HeaderItem::Favorite,
        HeaderItem::Speech,
        HeaderItem::Text,
        HeaderItem::ClearFilters,
        HeaderItem::Zoom,
        HeaderItem::Sidebar,
        HeaderItem::Inspector,
        HeaderItem::Notifications,
        HeaderItem::Palette,
    ];

    /// Items of the second toolbar row; the rest live in the first row.
    #[must_use]
    pub fn is_toolbar(self) -> bool {
        matches!(
            self,
            Self::ViewMode
                | Self::Sort
                | Self::Color
                | Self::Rating
                | Self::Favorite
                | Self::Speech
                | Self::Text
                | Self::ClearFilters
                | Self::Zoom
        )
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Search => "Busca",
            Self::SearchMode => "Modo de busca",
            Self::SearchHelp => "Ajuda da busca",
            Self::ViewMode => "Visualização",
            Self::Sort => "Ordem",
            Self::Color => "Cor",
            Self::Rating => "Estrelas",
            Self::Favorite => "⭐ Favoritos",
            Self::Speech => "🎤 Fala",
            Self::Text => "🔤 OCR",
            Self::ClearFilters => "✖ Limpar filtros",
            Self::Zoom => "Zoom",
            Self::Sidebar => "☰ Painel",
            Self::Inspector => "ℹ Inspetor",
            Self::Notifications => "🔔 Notificações",
            Self::Palette => "⌨ Paleta",
        }
    }
}

/// Items that stay inline and the ones that move to the `⋯` menu (F5.13).
#[derive(Clone, Debug, PartialEq)]
pub struct HeaderLayout {
    pub primary: Vec<HeaderItem>,
    pub overflow: Vec<HeaderItem>,
    /// Width offered to the search field; never below [`MIN_SEARCH_WIDTH`].
    pub search_width: f32,
}

/// Search field width floor, so it stays usable on a narrow window (F5.13).
pub const MIN_SEARCH_WIDTH: f32 = 160.0;

impl HeaderLayout {
    #[must_use]
    pub fn has(&self, item: HeaderItem) -> bool {
        self.primary.contains(&item)
    }

    /// Toolbar items that stay inline (empty when every control moved to the menu).
    #[must_use]
    pub fn primary_toolbar(&self) -> Vec<HeaderItem> {
        self.primary
            .iter()
            .copied()
            .filter(|item| item.is_toolbar())
            .collect()
    }
}

/// Chooses which header controls stay inline for `available_width` (F5.13).
///
/// Search, the sidebar toggle, the inspector toggle and the notification bell are always inline:
/// the search field must remain reachable at any width, and the panels must always be closable.
#[must_use]
pub fn header_layout(available_width: f32) -> HeaderLayout {
    let always = [
        HeaderItem::Search,
        HeaderItem::Sidebar,
        HeaderItem::Inspector,
        HeaderItem::Notifications,
    ];
    let primary: Vec<HeaderItem> = if available_width >= 1500.0 {
        HeaderItem::ALL.to_vec()
    } else if available_width >= 1180.0 {
        HeaderItem::ALL
            .iter()
            .copied()
            .filter(|item| {
                !matches!(
                    item,
                    HeaderItem::Color
                        | HeaderItem::Speech
                        | HeaderItem::Text
                        | HeaderItem::ClearFilters
                )
            })
            .collect()
    } else if available_width >= 900.0 {
        vec![
            HeaderItem::Search,
            HeaderItem::Sidebar,
            HeaderItem::SearchMode,
            HeaderItem::ViewMode,
            HeaderItem::Sort,
            HeaderItem::Zoom,
            HeaderItem::Favorite,
            HeaderItem::Inspector,
            HeaderItem::Notifications,
            HeaderItem::Palette,
        ]
    } else {
        always.to_vec()
    };
    let overflow: Vec<HeaderItem> = HeaderItem::ALL
        .iter()
        .copied()
        .filter(|item| !primary.contains(item))
        .collect();
    let reserved = if available_width >= 900.0 {
        640.0
    } else {
        360.0
    };
    let search_width = (available_width - reserved).clamp(MIN_SEARCH_WIDTH, 420.0);
    HeaderLayout {
        primary,
        overflow,
        search_width,
    }
}

/// Granularity of the date groups, derived from the grid zoom (F5.13).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DateGrouping {
    #[default]
    Off,
    Day,
    Month,
    Year,
}

impl DateGrouping {
    /// Day zoom groups by day, medium zoom by month and small zoom by year.
    #[must_use]
    pub fn for_thumb_size(thumb_size_px: f32) -> Self {
        if thumb_size_px >= 180.0 {
            Self::Day
        } else if thumb_size_px >= 120.0 {
            Self::Month
        } else {
            Self::Year
        }
    }
}

/// Identity of one date group (F5.13).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DateGroupKey {
    Day { year: i32, month: u8, day: u8 },
    Month { year: i32, month: u8 },
    Year { year: i32 },
    NoDate,
}

impl DateGroupKey {
    fn sort_key(self) -> (i32, u8, u8) {
        match self {
            Self::Day { year, month, day } => (year, month, day),
            Self::Month { year, month } => (year, month, 0),
            Self::Year { year } => (year, 0, 0),
            Self::NoDate => (i32::MIN, 0, 0),
        }
    }
}

const MONTH_NAMES_PT: [&str; 12] = [
    "Janeiro",
    "Fevereiro",
    "Março",
    "Abril",
    "Maio",
    "Junho",
    "Julho",
    "Agosto",
    "Setembro",
    "Outubro",
    "Novembro",
    "Dezembro",
];

/// Civil `(year, month, day)` of a UTC timestamp, without a date-time dependency.
fn civil_from_unix_ms(unix_ms: i64) -> (i32, u8, u8) {
    let days = unix_ms.div_euclid(86_400_000);
    // Howard Hinnant's `civil_from_days`, valid for the whole i64 range we care about.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    (
        i32::try_from(year).unwrap_or(i32::MAX),
        u8::try_from(month).unwrap_or(1),
        u8::try_from(day).unwrap_or(1),
    )
}

/// Group key of one asset for the current zoom (F5.13).
#[must_use]
pub fn date_group_key(captured_at_ms: Option<i64>, grouping: DateGrouping) -> DateGroupKey {
    let Some(ms) = captured_at_ms else {
        return DateGroupKey::NoDate;
    };
    let (year, month, day) = civil_from_unix_ms(ms);
    match grouping {
        DateGrouping::Off => DateGroupKey::NoDate,
        DateGrouping::Day => DateGroupKey::Day { year, month, day },
        DateGrouping::Month => DateGroupKey::Month { year, month },
        DateGrouping::Year => DateGroupKey::Year { year },
    }
}

/// Portuguese label of one date group (F5.13).
#[must_use]
pub fn date_group_label(key: DateGroupKey) -> String {
    match key {
        DateGroupKey::Day { year, month, day } => format!(
            "{day} de {} de {year}",
            MONTH_NAMES_PT
                .get(usize::from(month).saturating_sub(1))
                .copied()
                .unwrap_or("?")
                .to_lowercase()
        ),
        DateGroupKey::Month { year, month } => format!(
            "{} de {year}",
            MONTH_NAMES_PT
                .get(usize::from(month).saturating_sub(1))
                .copied()
                .unwrap_or("?")
        ),
        DateGroupKey::Year { year } => format!("{year}"),
        DateGroupKey::NoDate => "Sem data".to_owned(),
    }
}

/// One date group: its key, label and the indices of its assets in the input order (F5.13).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DateGroup {
    pub key: DateGroupKey,
    pub label: String,
    pub indices: Vec<usize>,
}

/// Orders `assets` into date groups (F5.13).
///
/// Groups follow `descending`; undated assets always form the last group, regardless of the sort
/// direction, so "Sem data" never interrupts the dated timeline. Within a group the input order is
/// preserved (the user's chosen sort).
#[must_use]
pub fn group_assets_by_date(
    assets: &[&CatalogAsset],
    grouping: DateGrouping,
    descending: bool,
) -> Vec<DateGroup> {
    if grouping == DateGrouping::Off {
        return Vec::new();
    }
    let mut buckets: HashMap<DateGroupKey, Vec<usize>> = HashMap::new();
    for (index, asset) in assets.iter().enumerate() {
        let key = date_group_key(asset.captured_at_ms, grouping);
        buckets.entry(key).or_default().push(index);
    }
    let undated = buckets.remove(&DateGroupKey::NoDate);
    let mut dated: Vec<(DateGroupKey, Vec<usize>)> = buckets
        .into_iter()
        .filter(|(key, _)| *key != DateGroupKey::NoDate)
        .collect();
    dated.sort_by(|(a, _), (b, _)| {
        let ord = a.sort_key().cmp(&b.sort_key());
        if descending { ord.reverse() } else { ord }
    });
    let mut groups: Vec<DateGroup> = dated
        .into_iter()
        .map(|(key, indices)| DateGroup {
            key,
            label: date_group_label(key),
            indices,
        })
        .collect();
    if let Some(undated) = undated {
        groups.push(DateGroup {
            key: DateGroupKey::NoDate,
            label: date_group_label(DateGroupKey::NoDate),
            indices: undated,
        });
    }
    groups
}

/// Sticky top of the date header while scrolling (F5.13).
///
/// The header pins to `viewport_top` once its group passes the top edge, and is pushed up by the
/// next group's header so two headers never overlap.
#[must_use]
pub fn sticky_header_y(
    viewport_top: f32,
    group_top: f32,
    next_group_top: Option<f32>,
    header_height: f32,
) -> f32 {
    let mut y = group_top.max(viewport_top);
    if let Some(next) = next_group_top {
        let pushed = next - header_height;
        if pushed < y {
            y = pushed;
        }
    }
    y
}

/// One visual row of the grouped grid: a date header or one row of items (F5.13).
#[derive(Clone, Debug, PartialEq)]
pub struct GridDisplayRow {
    /// `Some(label)` marks a date-header row; item rows leave it `None`.
    pub header: Option<String>,
    /// First item index of this row (inclusive).
    pub start: usize,
    /// One past the last item index of this row.
    pub end: usize,
    /// Top offset in content coordinates.
    pub top: f32,
    pub height: f32,
}

/// Builds the interleaved header/item rows of a date-grouped grid (F5.13).
///
/// `group_starts` is `(first_item_index, label)` per group, in display order. Item rows never span
/// two groups. An empty `group_starts` produces the plain (ungrouped) grid.
#[must_use]
pub fn build_grid_rows(
    items_len: usize,
    group_starts: &[(usize, String)],
    cols: usize,
    header_height: f32,
    row_height: f32,
) -> Vec<GridDisplayRow> {
    let cols = cols.max(1);
    let mut rows = Vec::new();
    let mut top = 0.0_f32;
    let groups: Vec<(usize, String)> = if group_starts.is_empty() {
        vec![(0, String::new())]
    } else {
        group_starts.to_vec()
    };
    for (index, (group_start, label)) in groups.iter().enumerate() {
        let group_end = groups
            .get(index + 1)
            .map_or(items_len, |(start, _)| *start)
            .min(items_len);
        if !label.is_empty() {
            rows.push(GridDisplayRow {
                header: Some(label.clone()),
                start: *group_start,
                end: *group_start,
                top,
                height: header_height,
            });
            top += header_height;
        }
        let mut start = (*group_start).min(items_len);
        while start < group_end {
            let end = (start + cols).min(group_end);
            rows.push(GridDisplayRow {
                header: None,
                start,
                end,
                top,
                height: row_height,
            });
            top += row_height;
            start = end;
        }
    }
    rows
}

/// Total content height of the built rows (F5.13).
#[must_use]
pub fn grouped_rows_height(rows: &[GridDisplayRow]) -> f32 {
    rows.last().map_or(0.0, |row| row.top + row.height)
}

/// Active sticky header at `viewport_top`: `(label, header_top, next_header_top)` (F5.13).
#[must_use]
pub fn sticky_header_row(
    rows: &[GridDisplayRow],
    viewport_top: f32,
) -> Option<(String, f32, Option<f32>)> {
    let headers: Vec<&GridDisplayRow> = rows.iter().filter(|row| row.header.is_some()).collect();
    let active_index = headers
        .iter()
        .rposition(|row| row.top <= viewport_top + 0.5)
        .unwrap_or(0);
    let active = headers.get(active_index)?;
    let next = headers.get(active_index + 1).map(|row| row.top);
    Some((active.header.clone().unwrap_or_default(), active.top, next))
}

fn paint_date_header(ui: &egui::Ui, rect: egui::Rect, label: &str, theme: &ThemeTokens) {
    ui.painter().rect_filled(rect, 0.0, theme.colors.surface);
    ui.painter().text(
        rect.left_center() + egui::vec2(8.0, 0.0),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(13.0),
        theme.colors.text,
    );
    ui.painter().line_segment(
        [rect.left_bottom(), rect.right_bottom()],
        Stroke::new(1.0_f32, theme.colors.border),
    );
}

/// Virtualized renderer with date headers and a sticky header (F5.13).
///
/// Only rows intersecting the viewport are laid out, so a 50k grid stays cheap. `render_row` is
/// called with the row rectangle already positioned; the caller keeps its own item painting.
fn render_grouped_rows(
    ui: &mut egui::Ui,
    area: egui::ScrollArea,
    rows: &[GridDisplayRow],
    total_height: f32,
    header_height: f32,
    theme: &ThemeTokens,
    mut render_row: impl FnMut(&mut egui::Ui, &GridDisplayRow),
) {
    area.show_viewport(ui, |ui, viewport| {
        ui.set_height(total_height);
        let origin = ui.max_rect().left_top();
        let width = ui.available_width();
        // `viewport` is in content coordinates while `rect` below is in screen coordinates.
        // Comparing them directly culled the wrong rows when the scroll offset was non-zero
        // (visible rows disappeared and left blank space).
        let viewport_screen = egui::Rect::from_min_max(
            origin + viewport.min.to_vec2(),
            origin + viewport.max.to_vec2(),
        );
        let active = sticky_header_row(rows, viewport.min.y);
        for (index, row) in rows.iter().enumerate() {
            let rect = egui::Rect::from_min_size(
                origin + egui::vec2(0.0, row.top),
                egui::vec2(width, row.height),
            );
            if let Some(label) = &row.header {
                let pinned = active
                    .as_ref()
                    .is_some_and(|(active_label, active_top, _)| {
                        active_label == label && (active_top - row.top).abs() < 0.5
                    });
                if !pinned
                    && rect.bottom() >= viewport_screen.min.y
                    && rect.top() <= viewport_screen.max.y
                {
                    paint_date_header(ui, rect, label, theme);
                }
                continue;
            }
            if rect.bottom() < viewport_screen.min.y || rect.top() > viewport_screen.max.y {
                continue;
            }
            ui.allocate_new_ui(
                egui::UiBuilder::new()
                    .max_rect(rect)
                    .id_salt(("uv_group_row", index)),
                |ui| render_row(ui, row),
            );
        }
        if let Some((label, top, next)) = active {
            let y = sticky_header_y(viewport.min.y, top, next, header_height);
            let rect = egui::Rect::from_min_size(
                origin + egui::vec2(0.0, y),
                egui::vec2(width, header_height),
            );
            paint_date_header(ui, rect, &label, theme);
        }
    });
}

pub struct UltraVisionGui {
    service: AppService,
    snapshot: UiSnapshot,
    thumb_pool: ThumbDecodePool,
    /// F5.1: semantic colors, spacing, radii and typography used by the whole UI.
    theme: ThemeTokens,

    section: SidebarSection,
    search_query: String,
    last_dispatched_query: String,
    search_pending_since: Option<Instant>,
    search_mode: SearchMode,
    color_filter: ColorFilter,
    min_rating_filter: i32,
    favorite_only: bool,
    has_speech_only: bool,
    has_text_only: bool,
    active_person_filter: Option<PersonId>,
    active_smart_folder: Option<String>,
    /// Name of the custom tag currently shown in the grid (F3.4); it is a saved query, not a tag.
    active_custom_tag: Option<String>,
    /// Number of assets with a usable visual vector in the last custom-tag score.
    custom_tag_vector_count: usize,
    /// Number of assets above the last custom-tag threshold before truncation.
    custom_tag_total: usize,

    pub zoom_scale: ZoomScale,
    pub thumb_size_px: f32,
    pub view_mode: ViewMode,
    pub sort_by: SortBy,
    pub sort_order: SortOrder,
    sort_before_search: Option<(SortBy, SortOrder)>,
    pub sidebar_collapsed: bool,
    pub inspector_collapsed: bool,
    pub selected_people: HashSet<PersonId>,
    pub people_merge_target: Option<PersonId>,

    selected_assets: HashSet<AssetId>,
    primary_selected: Option<AssetId>,
    selection_anchor: Option<usize>,
    /// F5.3: type-ahead prefix with an injectable clock.
    type_ahead: TypeAheadState,
    /// F5.3: absolute scroll offset applied for exactly one frame after keyboard navigation.
    pending_scroll_offset: Option<f32>,

    /// F4.6: live stage/rate/ETA of the running scan, mirrored from `UiSnapshot::progress`.
    scan_progress: ProgressView,
    toast_message: Option<(String, Instant)>,
    /// F5.5: severity, bounded history and the LIFO undo stack.
    notifications: NotificationCenter,
    show_notifications: bool,
    /// F5.4: card whose context menu is open and where it was invoked.
    context_menu: Option<CardContextMenu>,
    /// F5.7: selected autocomplete row and whether Esc closed the popup for this query.
    autocomplete_index: usize,
    autocomplete_suppressed: bool,
    /// F5.7: whole-library facet counts, recomputed whenever the catalog snapshot changes.
    facets: Facets,
    facets_dirty: bool,
    /// F5.4: "buscar similares" result set currently shown in the grid.
    similar_to: Option<AssetId>,
    /// F5.9: maximum number of similar results requested (configurable in the inspector).
    similar_limit: usize,

    tag_draft: String,
    /// F5.8: AI tag currently being corrected inline in the inspector.
    ai_tag_edit: Option<AiTagEdit>,
    /// F5.4: text used by the batch bar to create/apply a new tag.
    batch_tag_draft: String,
    person_rename_drafts: HashMap<PersonId, String>,
    people_search_filter: String,
    smart_folder_name_draft: String,
    /// F5.12: smart folder being edited inline (name/query).
    smart_folder_edit: Option<SmartFolderEdit>,
    /// F5.12: duplicate group shown in side-by-side comparison mode (signature).
    duplicate_compare: Option<String>,
    /// F5.12: whether groups the user ignored are listed.
    show_ignored_duplicates: bool,
    /// F6.13: show exact duplicates in the grid (they keep their "Duplicata" badge).
    show_duplicates: bool,
    /// F6.20: show only results without human feedback for the current query.
    show_unreviewed_only: bool,
    /// F6.13: "Organizar..." dry-run/execution panel.
    organize_open: bool,
    organize_destination: String,
    organize_template: Vec<String>,
    organize_copy: bool,
    organize_scope: OrganizeScope,
    organize_preview: Option<MovePlanPreviewView>,
    organize_cross_volume_ok: bool,
    organize_status: String,
    custom_tag_name_draft: String,
    custom_tag_threshold_draft: f32,

    palette: CommandPalette,
    focus_search_requested: bool,
    player_modal: Option<PlayerModalState>,
    search_state: SearchResultsState,
    recent_errors: Vec<String>,
    remove_root_delete_assets: bool,
    settings_draft: Option<RuntimeSettings>,
    show_search_help: bool,
    confirmation: Option<PendingConfirmation>,
    /// Signature of the filters the current keyset pages were loaded with (F2.5).
    paged_signature: Option<String>,
    /// F3.12: path typed in the review view (kept across frames).
    review_path_draft: String,
    /// F3.12: opened evaluation set and its review state.
    review_set: Option<EvalReviewSet>,
    /// F3.12: media preview textures, cleared whenever a set is opened.
    review_textures: HashMap<String, Option<TextureHandle>>,
    /// F3.12: last review message (open errors, saved labels, frozen notice).
    review_message: Option<String>,
    /// F6.20: human judgments for the current search query, keyed by catalog asset.
    feedback_by_asset: HashMap<AssetId, EvalFeedbackView>,
    /// Asset whose optional-detail draft is currently loaded.
    feedback_draft_asset: Option<AssetId>,
    feedback_grade: Option<u8>,
    feedback_terms: String,
    feedback_context: String,
    /// F6.20: last feedback action, reversible from the inspector.
    last_feedback_undo: Option<FeedbackUndo>,
    /// F6.20 phase 3: last batch feedback action, reversible from the batch bar.
    last_feedback_batch_undo: Option<FeedbackBatchUndo>,
    /// F5.14: welcome screen state while onboarding is not completed.
    onboarding: Option<OnboardingState>,
    /// F5.14: root chosen in onboarding, attached as soon as the library finishes opening.
    pending_onboarding_root: Option<PathBuf>,
}

impl UltraVisionGui {
    pub fn new(ctx: egui::Context) -> Self {
        let service = AppService::spawn_with_config(AppServiceConfig {
            headless: false,
            compute_embeddings: true,
        });
        let startup_lib = resolve_startup_library_dir();
        // F5.14: never create a library or start a scan on first run. The welcome screen asks for
        // the library and the root; only "Começar" attaches a root and triggers a scan.
        let state = load_app_state();
        let library_exists =
            startup_lib.join("library.json").is_file() || startup_lib.join("library.db").is_file();
        let decision = onboarding_decision(state.onboarding_completed, library_exists);
        let onboarding = match decision {
            OnboardingDecision::ExistingLibrary => {
                let _ = service.send(AppCommand::OpenLibrary { path: startup_lib });
                None
            }
            OnboardingDecision::FirstRun | OnboardingDecision::NeedsLibrary => {
                Some(OnboardingState {
                    library_dir: startup_lib,
                    root: None,
                })
            }
        };
        service.refresh_environment();
        let snapshot = service.snapshot();

        Self {
            service,
            snapshot,
            thumb_pool: ThumbDecodePool::new(ctx, 256 * 1024 * 1024),
            theme: ThemeTokens::default_theme(),
            section: SidebarSection::Library,
            search_query: String::new(),
            last_dispatched_query: String::new(),
            search_pending_since: None,
            search_mode: SearchMode::Fast,
            color_filter: ColorFilter::All,
            min_rating_filter: 0,
            favorite_only: false,
            has_speech_only: false,
            has_text_only: false,
            active_person_filter: None,
            active_smart_folder: None,
            active_custom_tag: None,
            custom_tag_vector_count: 0,
            custom_tag_total: 0,
            zoom_scale: ZoomScale::Day,
            thumb_size_px: 192.0,
            view_mode: ViewMode::SquareGrid,
            sort_by: SortBy::CaptureDate,
            sort_order: SortOrder::Desc,
            sort_before_search: None,
            sidebar_collapsed: false,
            inspector_collapsed: false,
            selected_people: HashSet::new(),
            people_merge_target: None,
            selected_assets: HashSet::new(),
            primary_selected: None,
            selection_anchor: None,
            type_ahead: TypeAheadState::default(),
            pending_scroll_offset: None,
            scan_progress: ProgressView::default(),
            toast_message: None,
            notifications: NotificationCenter::default(),
            show_notifications: false,
            context_menu: None,
            autocomplete_index: 0,
            autocomplete_suppressed: false,
            facets: Facets::default(),
            facets_dirty: true,
            similar_to: None,
            similar_limit: 200,
            tag_draft: String::new(),
            ai_tag_edit: None,
            batch_tag_draft: String::new(),
            person_rename_drafts: HashMap::new(),
            people_search_filter: String::new(),
            smart_folder_name_draft: String::new(),
            smart_folder_edit: None,
            duplicate_compare: None,
            show_ignored_duplicates: false,
            show_duplicates: true,
            show_unreviewed_only: false,
            organize_open: false,
            organize_destination: String::new(),
            organize_template: uv_core::MovePlanSpec::default_template(),
            organize_copy: false,
            organize_scope: OrganizeScope::Selected,
            organize_preview: None,
            organize_cross_volume_ok: false,
            organize_status: String::new(),
            custom_tag_name_draft: String::new(),
            custom_tag_threshold_draft: DEFAULT_CUSTOM_TAG_THRESHOLD,
            palette: CommandPalette::default(),
            focus_search_requested: false,
            player_modal: None,
            search_state: SearchResultsState::default(),
            recent_errors: Vec::new(),
            remove_root_delete_assets: true,
            settings_draft: None,
            show_search_help: false,
            confirmation: None,
            paged_signature: None,
            review_path_draft: String::new(),
            review_set: None,
            review_textures: HashMap::new(),
            review_message: None,
            feedback_by_asset: HashMap::new(),
            feedback_draft_asset: None,
            feedback_grade: None,
            feedback_terms: String::new(),
            feedback_context: String::new(),
            last_feedback_undo: None,
            last_feedback_batch_undo: None,
            onboarding,
            pending_onboarding_root: None,
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast_message = Some((msg.into(), Instant::now()));
    }

    /// Recomputes the whole-library facet counts when the catalog snapshot changed (F5.7).
    fn ensure_facets(&mut self) {
        if self.facets_dirty {
            self.facets = compute_facets(
                &self.snapshot.assets,
                &self.snapshot.tags,
                &self.snapshot.people_names,
            );
            self.facets_dirty = false;
        }
    }

    fn notify(&mut self, severity: NotificationSeverity, message: impl Into<String>) -> u64 {
        self.notifications.push(severity, message)
    }

    /// Sets a rating and keeps the inverse snapshot for the notification undo (F5.5).
    fn set_rating_many(&mut self, assets: Vec<AssetId>, rating: i32) {
        let rating = rating.clamp(0, 5);
        let previous: Vec<(AssetId, i32)> = assets
            .iter()
            .filter_map(|id| self.find_asset(*id).map(|asset| (*id, asset.rating)))
            .filter(|(_, previous)| *previous != rating)
            .collect();
        if previous.is_empty() {
            self.notify(
                NotificationSeverity::Info,
                "Nenhuma nota alterada (as mídias já estavam nesse valor).",
            );
            return;
        }
        let changed: Vec<AssetId> = previous.iter().map(|(id, _)| *id).collect();
        let _ = self.service.send(AppCommand::SetRatingMany {
            assets: changed.clone(),
            rating,
        });
        let message = if changed.len() == 1 {
            format!("Nota definida como {rating}★.")
        } else {
            format!("Nota {rating}★ aplicada a {} mídias.", changed.len())
        };
        self.notifications.push_with_undo(
            NotificationSeverity::Success,
            message,
            UndoAction::Rating { previous },
        );
    }

    /// Sets an explicit favorite state on many assets, with undo (F5.5).
    fn set_favorite_many(&mut self, assets: Vec<AssetId>, favorite: bool) {
        let previous: Vec<(AssetId, bool)> = assets
            .iter()
            .filter_map(|id| self.find_asset(*id).map(|asset| (*id, asset.favorite)))
            .filter(|(_, previous)| *previous != favorite)
            .collect();
        if previous.is_empty() {
            self.notify(
                NotificationSeverity::Info,
                if favorite {
                    "As mídias selecionadas já são favoritas."
                } else {
                    "As mídias selecionadas já não são favoritas."
                },
            );
            return;
        }
        let changed: Vec<AssetId> = previous.iter().map(|(id, _)| *id).collect();
        let _ = self.service.send(AppCommand::SetFavoriteMany {
            assets: changed.clone(),
            favorite,
        });
        let message = if favorite {
            format!("{} mídia(s) marcada(s) como favorita(s).", changed.len())
        } else {
            format!("{} mídia(s) desmarcada(s) como favorita(s).", changed.len())
        };
        self.notifications.push_with_undo(
            NotificationSeverity::Success,
            message,
            UndoAction::Favorite { previous },
        );
    }

    /// Toggles the favorite state: a fully favorite selection is cleared, anything else is set.
    fn toggle_favorite_many(&mut self, assets: Vec<AssetId>) {
        let all_favorite = assets
            .iter()
            .all(|id| self.find_asset(*id).is_some_and(|asset| asset.favorite));
        self.set_favorite_many(assets, !all_favorite);
    }

    /// Adds one existing tag to many assets, keeping the inverse for undo (F5.5).
    fn add_tag_many(&mut self, assets: Vec<AssetId>, tag: TagId) {
        let name = self
            .snapshot
            .tags
            .get(&tag)
            .cloned()
            .unwrap_or_else(|| format!("#{tag}"));
        let changes: Vec<(AssetId, TagId)> = assets
            .iter()
            .filter(|id| {
                self.find_asset(**id)
                    .is_some_and(|asset| !asset.tags.contains(&tag))
            })
            .map(|id| (*id, tag))
            .collect();
        if changes.is_empty() {
            self.notify(
                NotificationSeverity::Info,
                format!("A tag #{name} já estava aplicada."),
            );
            return;
        }
        let ids: Vec<AssetId> = changes.iter().map(|(id, _)| *id).collect();
        let _ = self
            .service
            .send(AppCommand::TagAssets { assets: ids, tag });
        self.notifications.push_with_undo(
            NotificationSeverity::Success,
            format!("Tag #{name} aplicada a {} mídia(s).", changes.len()),
            UndoAction::Tags {
                changes,
                added: true,
            },
        );
    }

    /// Creates the tag when needed and applies it to `assets`, with undo (F5.5).
    fn add_tag_by_name_many(&mut self, assets: Vec<AssetId>, name: &str) {
        let name = name.trim();
        if name.is_empty() {
            return;
        }
        let existing = self
            .snapshot
            .tags
            .iter()
            .find(|(_, value)| value.eq_ignore_ascii_case(name))
            .map(|(id, _)| *id);
        let tag = if let Some(tag) = existing {
            tag
        } else {
            let _ = self.service.send(AppCommand::CreateTag {
                name: name.to_owned(),
            });
            // Commands are ordered: `CreateTag` runs before `TagAssets`, and the service assigns
            // the next id, which is exactly what the snapshot predicts here.
            self.snapshot.tags.keys().max().copied().unwrap_or(0) + 1
        };
        let changes: Vec<(AssetId, TagId)> = assets
            .iter()
            .filter(|id| {
                self.find_asset(**id)
                    .is_some_and(|asset| !asset.tags.contains(&tag))
            })
            .map(|id| (*id, tag))
            .collect();
        if changes.is_empty() {
            self.notify(
                NotificationSeverity::Info,
                format!("A tag #{name} já estava aplicada."),
            );
            return;
        }
        let ids: Vec<AssetId> = changes.iter().map(|(id, _)| *id).collect();
        let _ = self
            .service
            .send(AppCommand::TagAssets { assets: ids, tag });
        self.notifications.push_with_undo(
            NotificationSeverity::Success,
            format!("Tag #{name} aplicada a {} mídia(s).", changes.len()),
            UndoAction::Tags {
                changes,
                added: true,
            },
        );
    }

    /// Removes one tag from many assets, keeping the inverse for undo (F5.5).
    fn remove_tag_many(&mut self, assets: Vec<AssetId>, tag: TagId) {
        let name = self
            .snapshot
            .tags
            .get(&tag)
            .cloned()
            .unwrap_or_else(|| format!("#{tag}"));
        let changes: Vec<(AssetId, TagId)> = assets
            .iter()
            .filter(|id| {
                self.find_asset(**id)
                    .is_some_and(|asset| asset.tags.contains(&tag))
            })
            .map(|id| (*id, tag))
            .collect();
        if changes.is_empty() {
            self.notify(
                NotificationSeverity::Info,
                format!("Nenhuma mídia selecionada tinha a tag #{name}."),
            );
            return;
        }
        let ids: Vec<AssetId> = changes.iter().map(|(id, _)| *id).collect();
        let _ = self
            .service
            .send(AppCommand::UntagAssets { assets: ids, tag });
        self.notifications.push_with_undo(
            NotificationSeverity::Success,
            format!("Tag #{name} removida de {} mídia(s).", changes.len()),
            UndoAction::Tags {
                changes,
                added: false,
            },
        );
    }

    /// F6.13: opens the organize panel, pre-filling the first registered root.
    fn open_organize_panel(&mut self) {
        if self.organize_destination.trim().is_empty()
            && let Some(root) = self.snapshot.roots.first()
        {
            self.organize_destination = root.display().to_string();
        }
        if self.organize_scope == OrganizeScope::ComparedGroup && self.duplicate_compare.is_none() {
            self.organize_scope = OrganizeScope::Selected;
        }
        if self.organize_scope == OrganizeScope::Selected && self.selected_assets.is_empty() {
            self.organize_scope = OrganizeScope::All;
        }
        self.organize_open = true;
        self.organize_preview = None;
        self.organize_status.clear();
    }

    /// Asset ids the organize panel will plan.
    fn organize_asset_ids(&self) -> Vec<AssetId> {
        match self.organize_scope {
            OrganizeScope::Selected => self.selected_assets.iter().copied().collect(),
            OrganizeScope::All => self.snapshot.assets.iter().map(|asset| asset.id).collect(),
            OrganizeScope::ComparedGroup => self
                .duplicate_compare
                .as_deref()
                .and_then(|signature| {
                    self.snapshot
                        .duplicate_groups
                        .iter()
                        .find(|group| group.signature == signature)
                })
                .map(|group| group.asset_ids.clone())
                .unwrap_or_default(),
        }
    }

    /// Serializable spec sent to the service for preview/execution.
    fn current_move_spec(&self) -> MovePlanSpec {
        MovePlanSpec {
            destination_root: PathBuf::from(self.organize_destination.trim()),
            template: self.organize_template.clone(),
            copy_instead_of_move: self.organize_copy,
            asset_ids: self.organize_asset_ids(),
            query: {
                let query = self.search_query.trim();
                (!query.is_empty()).then(|| query.to_owned())
            },
            similar_group: None,
        }
    }

    /// F6.13: quarantine every exact-duplicate member except the kept one.
    fn quarantine_duplicate_group(&mut self, group: &crate::service::DuplicateGroupView) {
        let Some(root) = self.snapshot.roots.first().cloned() else {
            self.set_toast(
                "Nenhuma raiz registrada: anexe uma pasta antes de mover para a quarentena.",
            );
            return;
        };
        let keep = group
            .best_asset_id
            .or_else(|| group.asset_ids.first().copied());
        let Some(spec) = quarantine_move_spec(root, &group.group_id, keep, &group.asset_ids) else {
            self.set_toast("Nada para mover: o grupo tem uma única mídia.");
            return;
        };
        let Some(library) = self.snapshot.library_id.clone() else {
            return;
        };
        if let Err(err) = self.service.execute_move_plan(library, spec) {
            self.set_toast(format!("Falha ao mover para a quarentena: {err}"));
            return;
        }
        self.set_toast(format!(
            "Movendo {} duplicata(s) para _Duplicatas/{}...",
            group.asset_ids.len().saturating_sub(1),
            group.group_id
        ));
    }

    /// F6.13: destructive file deletion always goes through the confirmation modal.
    fn request_delete_files(&mut self, ids: Vec<AssetId>) {
        if ids.is_empty() {
            return;
        }
        let Some(library) = self.snapshot.library_id.clone() else {
            return;
        };
        let first_name = self
            .find_asset(ids[0])
            .map(|asset| asset.file_name.clone())
            .unwrap_or_else(|| format!("mídia {}", ids[0]));
        let message = if ids.len() == 1 {
            format!(
                "Apagar \"{first_name}\" definitivamente do disco? Esta ação não pode ser desfeita. Se a mídia for canônica de uma duplicata, a exclusão será recusada."
            )
        } else {
            format!(
                "Apagar {} arquivo(s) definitivamente do disco? Esta ação não pode ser desfeita. Se alguma mídia for canônica de uma duplicata, a exclusão será recusada.",
                ids.len()
            )
        };
        self.request_confirmation(PendingConfirmation {
            title: "Apagar arquivos".into(),
            message,
            confirm_label: "Apagar".into(),
            action: ConfirmAction::DeleteFiles { library, ids },
        });
    }

    /// Destructive catalog removal always goes through the confirmation modal (F5.4).
    fn remove_assets_with_confirmation(&mut self, ids: Vec<AssetId>) {
        if ids.is_empty() {
            return;
        }
        let first_name = self
            .find_asset(ids[0])
            .map(|asset| asset.file_name.clone())
            .unwrap_or_else(|| format!("mídia {}", ids[0]));
        let message = if ids.len() == 1 {
            format!(
                "Remover \"{first_name}\" do catálogo? O arquivo original NÃO será apagado; a entrada fica destacada e pode ser restaurada reanexando a pasta."
            )
        } else {
            format!(
                "Remover {} mídias do catálogo? Os arquivos originais NÃO serão apagados; as entradas ficam destacadas e podem ser restauradas reanexando a pasta.",
                ids.len()
            )
        };
        self.request_confirmation(PendingConfirmation {
            title: "Remover do catálogo".into(),
            message,
            confirm_label: "Remover".into(),
            action: ConfirmAction::RemoveAssets { ids },
        });
    }

    /// F5.4: scores the catalog against one asset's visual vector.
    fn trigger_similar_search(&mut self, asset: &CatalogAsset) {
        if let Some(previous) = self.search_state.active_token {
            let _ = self
                .service
                .send(AppCommand::CancelSearch { token: previous });
        }
        if self.sort_before_search.is_none() && self.sort_by != SortBy::Relevance {
            self.sort_before_search = Some((self.sort_by, self.sort_order));
            self.sort_by = SortBy::Relevance;
            self.sort_order = SortOrder::Desc;
        }
        let token = SearchToken(self.search_state.next_token);
        self.search_state.next_token += 1;
        self.search_state.active_token = Some(token);
        self.search_state.query.clear();
        self.search_state.in_flight = true;
        self.search_state.took_ms = None;
        self.search_state.hits_by_asset.clear();
        self.search_state.ordered_ids.clear();
        self.active_custom_tag = None;
        self.custom_tag_vector_count = 0;
        self.custom_tag_total = 0;
        self.similar_to = Some(asset.id);
        let _ = self.service.send(AppCommand::SearchSimilar {
            asset: asset.id,
            token,
            limit: self.similar_limit.clamp(10, 1000),
        });
        self.notify(
            NotificationSeverity::Info,
            format!("Buscando mídias similares a \"{}\"...", asset.file_name),
        );
    }

    /// Sends the inverse commands of an undo entry and reports the outcome (F5.5).
    fn apply_undo(&mut self, action: UndoAction) {
        let label = action.label();
        let commands = action.commands();
        let count = commands.len();
        for command in commands {
            let _ = self.service.send(command);
        }
        self.notify(
            NotificationSeverity::Info,
            format!("Ação desfeita ({label}; {count} comando(s))."),
        );
    }

    fn undo_last_action(&mut self) {
        match self.notifications.pop_undo() {
            Some(action) => self.apply_undo(action),
            None => {
                self.notify(NotificationSeverity::Info, "Nada para desfazer.");
            }
        }
    }

    fn set_watch_directories_auto(&mut self, enabled: bool) {
        let mut settings = self
            .settings_draft
            .clone()
            .unwrap_or_else(|| self.snapshot.runtime_settings.clone());
        settings.watch_directories_auto = enabled;
        self.settings_draft = Some(settings.clone());
        self.snapshot.runtime_settings.watch_directories_auto = enabled;
        self.service.update_settings(settings);
    }

    fn drain_service_events(&mut self) {
        let events = self.service.drain_events();
        let mut need_snapshot = false;
        for ev in events {
            match ev {
                AppEvent::LibraryOpened { library, counts } => {
                    need_snapshot = true;
                    self.selected_assets.clear();
                    self.primary_selected = None;
                    self.selection_anchor = None;
                    self.player_modal = None;
                    self.palette.open = false;
                    self.confirmation = None;
                    self.active_person_filter = None;
                    self.active_smart_folder = None;
                    self.active_custom_tag = None;
                    self.custom_tag_vector_count = 0;
                    self.custom_tag_total = 0;
                    self.search_query.clear();
                    self.last_dispatched_query.clear();
                    self.search_state = SearchResultsState::default();
                    self.feedback_by_asset.clear();
                    self.feedback_draft_asset = None;
                    self.feedback_grade = None;
                    self.feedback_terms.clear();
                    self.feedback_context.clear();
                    self.last_feedback_undo = None;
                    self.last_feedback_batch_undo = None;
                    self.show_unreviewed_only = false;
                    self.tag_draft.clear();
                    self.people_search_filter.clear();
                    self.settings_draft = None;
                    self.paged_signature = None;
                    self.scan_progress = ProgressView::default();
                    self.thumb_pool.clear();
                    self.similar_to = None;
                    self.context_menu = None;
                    self.autocomplete_suppressed = false;
                    self.autocomplete_index = 0;
                    self.facets_dirty = true;
                    self.set_toast(format!(
                        "Biblioteca carregada ({} mídias).",
                        counts.total_assets
                    ));
                    self.notifications.push(
                        NotificationSeverity::Info,
                        format!("Biblioteca carregada ({} mídias).", counts.total_assets),
                    );
                    // F5.14: the root chosen during onboarding is attached only now, because the
                    // command needs the library id the service just assigned.
                    if let Some(root) = self.pending_onboarding_root.take()
                        && let Err(err) = self.service.send(AppCommand::AddRoot {
                            library,
                            path: root,
                        })
                    {
                        self.notifications.push(
                            NotificationSeverity::Error,
                            format!("Falha ao anexar a pasta escolhida: {err}"),
                        );
                    }
                }
                AppEvent::ScanProgress {
                    done,
                    total,
                    current,
                    stage,
                    rate_per_sec,
                    eta_ms,
                    elapsed_ms,
                    ready_assets,
                } => {
                    self.scan_progress = ProgressView {
                        done,
                        total,
                        stage,
                        current,
                        rate_per_sec,
                        eta_ms,
                        elapsed_ms,
                        ready_assets,
                        active: done < total,
                    };
                    if done == total {
                        need_snapshot = true;
                        self.set_toast(format!("Indexação concluída: {done}/{total} arquivos."));
                    }
                }
                AppEvent::HeavyProgress {
                    total_assets,
                    done_assets,
                    queued_jobs,
                    running_jobs,
                    failed_jobs,
                    active,
                } => {
                    self.snapshot.heavy_progress = HeavyProgressView {
                        total_assets,
                        done_assets,
                        queued_jobs,
                        running_jobs,
                        failed_jobs,
                        active,
                    };
                }
                AppEvent::PeopleClustered { people, faces } => {
                    need_snapshot = true;
                    self.set_toast(format!(
                        "Pessoas identificadas: {people} agrupamento(s) a partir de {faces} rosto(s)."
                    ));
                }
                AppEvent::JobFailed { kind, error, .. } => {
                    self.recent_errors.push(format!("[{kind}] {error}"));
                    if self.recent_errors.len() > 25 {
                        self.recent_errors.remove(0);
                    }
                    self.notifications.push(
                        NotificationSeverity::Error,
                        format!("Falha em {kind}: {error}"),
                    );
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
                        let query = self.search_state.query.trim().to_owned();
                        if !query.is_empty() && self.snapshot.paging_active {
                            let _ = self.service.send(AppCommand::LoadEvalFeedback { query });
                        }
                    }
                }
                AppEvent::EvalFeedbackLoaded { query, items } => {
                    if query == normalize_ptbr(self.search_state.query.trim()) {
                        self.feedback_by_asset =
                            items.into_iter().map(|item| (item.asset, item)).collect();
                        self.feedback_draft_asset = None;
                    }
                }
                AppEvent::EvalFeedbackSaved { query, item } => {
                    if query == normalize_ptbr(self.search_state.query.trim()) {
                        let name = self
                            .find_asset(item.asset)
                            .map(|asset| asset.file_name.clone())
                            .unwrap_or_else(|| format!("mídia {}", item.asset));
                        let verdict = match item.verdict {
                            EvalFeedbackVerdict::Irrelevant => "irrelevante",
                            EvalFeedbackVerdict::Relevant => "relevante",
                            EvalFeedbackVerdict::Graded => "com nota",
                        };
                        self.feedback_by_asset.insert(item.asset, item);
                        self.feedback_draft_asset = None;
                        self.set_toast(format!("Feedback salvo para \"{name}\": {verdict}."));
                    }
                }
                AppEvent::EvalFeedbackDeleted { query, asset } => {
                    if query == normalize_ptbr(self.search_state.query.trim()) {
                        let name = self
                            .find_asset(asset)
                            .map(|asset| asset.file_name.clone())
                            .unwrap_or_else(|| format!("mídia {asset}"));
                        self.feedback_by_asset.remove(&asset);
                        self.feedback_draft_asset = None;
                        self.set_toast(format!("Avaliação removida de \"{name}\"."));
                    }
                }
                AppEvent::EvalFeedbackBatchSaved { query, items } => {
                    if query == normalize_ptbr(self.search_state.query.trim()) {
                        let count = items.len();
                        for item in items {
                            self.feedback_by_asset.insert(item.asset, item);
                        }
                        self.feedback_draft_asset = None;
                        self.set_toast(format!("Feedback em lote salvo ({count} mídias)."));
                    }
                }
                AppEvent::EvalFeedbackBatchDeleted { query, assets } => {
                    if query == normalize_ptbr(self.search_state.query.trim()) {
                        let count = assets.len();
                        for asset in assets {
                            self.feedback_by_asset.remove(&asset);
                        }
                        self.feedback_draft_asset = None;
                        self.set_toast(format!("Feedback em lote desfeito ({count} mídias)."));
                    }
                }
                AppEvent::AssetUpdated { .. } => {
                    need_snapshot = true;
                }
                AppEvent::PersonMerged { library, merge_ids } => {
                    need_snapshot = true;
                    let count = merge_ids.len();
                    self.notifications.push_with_undo(
                        NotificationSeverity::Success,
                        format!("Fusão de pessoas concluída ({count} registro(s))."),
                        UndoAction::Merge { library, merge_ids },
                    );
                }
                AppEvent::AssetPageLoaded { .. } => {
                    need_snapshot = true;
                }
                AppEvent::XmpExported {
                    written,
                    preserved,
                    failed,
                } => {
                    need_snapshot = true;
                    let mut message = format!("Sidecar XMP: {written} escrito(s)");
                    if preserved > 0 {
                        message.push_str(&format!(
                            ", {preserved} preservado(s) por pertencer(em) a outra ferramenta"
                        ));
                    }
                    if failed > 0 {
                        message.push_str(&format!(", {failed} com falha"));
                    }
                    message.push('.');
                    let severity = if failed > 0 {
                        NotificationSeverity::Warning
                    } else {
                        NotificationSeverity::Success
                    };
                    self.notifications.push(severity, message.clone());
                    self.set_toast(message);
                }
                AppEvent::CustomTagSaved { tag, .. } => {
                    need_snapshot = true;
                    self.set_toast(format!("Tag personalizada \"{}\" salva.", tag.name));
                }
                AppEvent::CustomTagRemoved { id, .. } => {
                    let removed_name = self
                        .snapshot
                        .custom_tags
                        .iter()
                        .find(|saved| saved.id == id)
                        .map(|saved| saved.name.clone());
                    if removed_name.is_some() && self.active_custom_tag == removed_name {
                        self.active_custom_tag = None;
                        self.search_state = SearchResultsState::default();
                        self.custom_tag_vector_count = 0;
                        self.custom_tag_total = 0;
                    }
                    need_snapshot = true;
                    self.set_toast("Tag personalizada removida.".to_owned());
                }
                AppEvent::SmartFoldersChanged { .. } => {
                    need_snapshot = true;
                }
                AppEvent::CustomTagScored {
                    tag,
                    threshold,
                    items,
                    total,
                    vector_count,
                    ..
                } => {
                    if self.active_custom_tag.as_deref() == Some(tag.as_str()) {
                        self.search_state.in_flight = false;
                        self.search_state.took_ms = None;
                        self.custom_tag_total = total;
                        self.custom_tag_vector_count = vector_count;
                        self.apply_search_moments(items);
                        self.set_toast(format!(
                            "Tag \"{tag}\": {total} resultado(s) acima de {threshold:.2}."
                        ));
                    }
                }
                AppEvent::MovePlanPreview {
                    moves,
                    skipped,
                    total_bytes,
                    free_bytes,
                    cross_volume,
                    warnings,
                    sample,
                    ..
                } => {
                    self.organize_preview = Some(MovePlanPreviewView {
                        moves,
                        skipped,
                        total_bytes,
                        free_bytes,
                        cross_volume,
                        warnings: warnings.clone(),
                        sample,
                    });
                    self.organize_cross_volume_ok = cross_volume == 0;
                    self.organize_status =
                        format!("Pré-visualização: {moves} move(s), {skipped} fora do plano.");
                    if !warnings.is_empty() {
                        self.notifications.push(
                            NotificationSeverity::Warning,
                            format!("Organização: {}", warnings.join(" · ")),
                        );
                    }
                }
                AppEvent::MovePlanExecuted {
                    moved,
                    copied,
                    failed,
                    skipped,
                    bytes,
                    warnings,
                    failures,
                    ..
                } => {
                    need_snapshot = true;
                    self.organize_preview = None;
                    let message = format!(
                        "Organização concluída: {moved} movido(s), {copied} copiado(s), {failed} falha(s), {skipped} ignorado(s) — {}.",
                        format_file_size(bytes)
                    );
                    self.organize_status = message.clone();
                    let severity = if failed > 0 {
                        NotificationSeverity::Warning
                    } else {
                        NotificationSeverity::Success
                    };
                    self.notifications.push(severity, message.clone());
                    if !warnings.is_empty() {
                        self.notifications.push(
                            NotificationSeverity::Info,
                            format!("Avisos: {}", warnings.join(" · ")),
                        );
                    }
                    for failure in failures.iter().take(5) {
                        self.recent_errors.push(failure.clone());
                    }
                    self.set_toast(message);
                }
                AppEvent::MovesUndone {
                    undone,
                    failed,
                    skipped,
                    warnings,
                    ..
                } => {
                    need_snapshot = true;
                    let message = format!(
                        "Organização desfeita: {undone} restaurado(s), {failed} falha(s), {skipped} ignorado(s)."
                    );
                    self.organize_status = message.clone();
                    let severity = if failed > 0 {
                        NotificationSeverity::Warning
                    } else {
                        NotificationSeverity::Success
                    };
                    self.notifications.push(severity, message.clone());
                    if !warnings.is_empty() {
                        self.notifications.push(
                            NotificationSeverity::Info,
                            format!("Avisos: {}", warnings.join(" · ")),
                        );
                    }
                    self.set_toast(message);
                }
                AppEvent::AssetsDeleted {
                    deleted,
                    failed,
                    failures,
                    ..
                } => {
                    need_snapshot = true;
                    let message = if failed > 0 {
                        format!("Limpeza: {deleted} apagada(s), {failed} falha(s).")
                    } else {
                        format!("Limpeza: {deleted} mídia(s) apagada(s) definitivamente.")
                    };
                    let severity = if failed > 0 {
                        NotificationSeverity::Warning
                    } else {
                        NotificationSeverity::Success
                    };
                    self.notifications.push(severity, message.clone());
                    for failure in failures.iter().take(5) {
                        self.recent_errors.push(failure.clone());
                    }
                    self.set_toast(message);
                }
                AppEvent::VolumeStateChanged { .. } | AppEvent::ModelStateChanged { .. } => {
                    need_snapshot = true;
                }
                AppEvent::Error { message } => {
                    self.recent_errors.push(message.clone());
                    self.set_toast(format!("Aviso: {message}"));
                    self.notifications
                        .push(NotificationSeverity::Error, message);
                }
            }
        }
        if need_snapshot || self.scan_progress.active {
            self.snapshot = self.service.snapshot();
            self.facets_dirty = true;
            // F4.6: the service clears `active` (and the rate/ETA) when a run finishes, even when
            // its last tick was not 100% (failures/skips). Mirror it so the bar does not linger.
            if !self.snapshot.progress.active {
                self.scan_progress.active = false;
            }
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
        self.search_pending_since = None;
        self.last_dispatched_query = self.search_query.clone();
        // A real text search supersedes the custom-tag saved query and the similar-assets view
        // (F3.4/F5.4).
        self.active_custom_tag = None;
        self.similar_to = None;
        self.custom_tag_vector_count = 0;
        self.custom_tag_total = 0;
        let trimmed = self.search_query.trim();
        self.search_state.query = trimmed.to_owned();
        if trimmed.is_empty() && self.active_smart_folder.is_none() {
            self.search_state.active_token = None;
            self.search_state.hits_by_asset.clear();
            self.search_state.ordered_ids.clear();
            self.search_state.took_ms = None;
            self.search_state.in_flight = false;
            if let Some((sort_by, sort_order)) = self.sort_before_search.take()
                && self.sort_by == SortBy::Relevance
            {
                self.sort_by = sort_by;
                self.sort_order = sort_order;
            }
            return;
        }
        // An active query defaults to relevance; restoring the previous sort happens
        // when the query is cleared (unless the user chose another sort meanwhile).
        if self.sort_before_search.is_none() && self.sort_by != SortBy::Relevance {
            self.sort_before_search = Some((self.sort_by, self.sort_order));
            self.sort_by = SortBy::Relevance;
            self.sort_order = SortOrder::Desc;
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
        // F3.8: the app-level default only applies when the query does not say `adulto:`; the
        // parser token always wins (see `merge_filters`).
        if self.snapshot.runtime_settings.adult_filter_default {
            filters.adult = Some(false);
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
        // A custom tag is rendered as an active query too: its hits live in `search_state`
        // (ordered by visual score) but no real tag or filter was changed (F3.4).
        let active_search = !self.search_query.trim().is_empty()
            || self.active_custom_tag.is_some()
            || self.similar_to.is_some();
        // F2.5: in DB mode the grid is served by the keyset pages already loaded. An active
        // search still resolves against the full catalog (F2.6 will page search results too), so
        // it falls back to `assets`.
        let source: &[CatalogAsset] = if self.snapshot.paging_active
            && !self.snapshot.paged_assets.is_empty()
            && !active_search
        {
            &self.snapshot.paged_assets
        } else {
            &self.snapshot.assets
        };

        let mut by_id: HashMap<AssetId, &CatalogAsset> = HashMap::new();
        for a in source {
            by_id.insert(a.id, a);
        }
        // The first keyset page can be newer than the full catalog snapshot; prefer it so search
        // hits and the viewer resolve assets that arrived after the last catalog reload (F5.19).
        for a in &self.snapshot.paged_assets {
            by_id.insert(a.id, a);
        }

        let base: Vec<&CatalogAsset> = if active_search && !self.search_state.ordered_ids.is_empty()
        {
            self.search_state
                .ordered_ids
                .iter()
                .filter_map(|id| by_id.get(id).copied())
                .collect()
        } else if active_search
            && (!self.search_state.in_flight
                || self.active_custom_tag.is_some()
                || self.similar_to.is_some())
        {
            // A custom tag starts empty (and shows its "scoring" state) instead of flashing the
            // whole library while the visual score runs (F3.4).
            Vec::new()
        } else {
            source.iter().collect()
        };

        let mut filtered: Vec<&CatalogAsset> = base
            .into_iter()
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
            .filter(|a| !self.adult_default_hides(a))
            .filter(|a| self.show_duplicates || !self.snapshot.duplicates.contains_key(&a.id))
            .filter(|a| !self.show_unreviewed_only || !self.feedback_by_asset.contains_key(&a.id))
            .filter(|a| color_matches_filter(a.dominant_color.as_deref(), self.color_filter))
            .collect();
        if active_search && self.search_state.in_flight && self.search_state.ordered_ids.is_empty()
        {
            // While first search is running, don't flash unrelated assets if user expects filtered view
            let _ = &mut filtered;
        }

        // Apply Sorting
        filtered.sort_by(|a, b| {
            let ord = match self.sort_by {
                SortBy::Relevance => {
                    let score_a = self
                        .search_state
                        .hits_by_asset
                        .get(&a.id)
                        .map_or(0.0, |m| m.score);
                    let score_b = self
                        .search_state
                        .hits_by_asset
                        .get(&b.id)
                        .map_or(0.0, |m| m.score);
                    score_a
                        .partial_cmp(&score_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }
                SortBy::CaptureDate => {
                    let date_a = a.captured_at_ms.unwrap_or(a.modified_at_ms);
                    let date_b = b.captured_at_ms.unwrap_or(b.modified_at_ms);
                    date_a.cmp(&date_b)
                }
                SortBy::ModifiedDate => a.modified_at_ms.cmp(&b.modified_at_ms),
                SortBy::Name => a.file_name.to_lowercase().cmp(&b.file_name.to_lowercase()),
                SortBy::FileSize => a.file_size_bytes.cmp(&b.file_size_bytes),
                SortBy::Duration => a.duration_ms.unwrap_or(0).cmp(&b.duration_ms.unwrap_or(0)),
                SortBy::Rating => a.rating.cmp(&b.rating),
            };
            match self.sort_order {
                SortOrder::Asc => ord.then_with(|| a.id.cmp(&b.id)),
                SortOrder::Desc => ord.reverse().then_with(|| a.id.cmp(&b.id)),
            }
        });

        filtered
    }

    /// F3.8: whether the opt-in adult default hides `asset` from the current view.
    ///
    /// The explicit `adulto:`/`adult:` token in the query always wins, so `adulto:sim` still
    /// shows adult content with the default filter enabled.
    fn adult_default_hides(&self, asset: &CatalogAsset) -> bool {
        self.snapshot.runtime_settings.adult_filter_default
            && !query_has_adult_filter(&self.search_query)
            && uv_ml::is_adult_score(asset.adult_score)
    }

    /// "Carregar mais" footer (F2.5): requests the next keyset page when pressed.
    fn render_paging_footer(&self, ui: &mut egui::Ui) {
        let loaded = self.snapshot.paged_assets.len();
        let total = usize::try_from(self.snapshot.counts.total_assets).unwrap_or(loaded);
        let label = if total > loaded {
            format!("⬇ Carregar mais ({loaded}/{total})")
        } else {
            format!("⬇ Carregar mais ({loaded})")
        };
        let cursor = self.snapshot.page_cursor;
        if ui
            .button(label)
            .on_hover_text(
                "Carrega a próxima página direto do banco, sem trazer a biblioteca inteira",
            )
            .clicked()
        {
            self.request_asset_page(cursor);
        }
    }

    /// Reads the selected asset from the paged grid first, then from the full catalog.
    fn find_asset(&self, id: AssetId) -> Option<&CatalogAsset> {
        self.snapshot
            .paged_assets
            .iter()
            .find(|asset| asset.id == id)
            .or_else(|| self.snapshot.assets.iter().find(|asset| asset.id == id))
    }

    /// F6.12/F6.13: canonical asset of an exact duplicate, when the map has it.
    fn duplicate_canonical(&self, asset: &CatalogAsset) -> Option<&CatalogAsset> {
        let canonical = self.snapshot.duplicates.get(&asset.id)?;
        self.find_asset(*canonical)
    }

    /// Hover text of the "Duplicata" badge: canonical file name and path.
    fn duplicate_hover_text(&self, asset: &CatalogAsset) -> Option<String> {
        let canonical = self.duplicate_canonical(asset)?;
        Some(format!(
            "Duplicata de \"{}\"\n{}",
            canonical.file_name,
            display_clean_path(&canonical.path)
        ))
    }

    /// F6.22.2: opens the exact-duplicate group of `asset` in the Duplicatas view.
    ///
    /// Search results stay one per content (the canonical), so this is the explicit path to the
    /// copies without flooding the top 10 with identical rows.
    fn open_duplicate_group(&mut self, asset: AssetId) {
        let Some((canonical, members)) = duplicate_group_members(&self.snapshot.duplicates, asset)
        else {
            self.notify(
                NotificationSeverity::Info,
                "Esta mídia não tem cópias exatas.",
            );
            return;
        };
        let group = self
            .snapshot
            .duplicate_groups
            .iter()
            .find(|group| group.is_exact && members.iter().all(|id| group.asset_ids.contains(id)))
            .or_else(|| {
                self.snapshot.duplicate_groups.iter().find(|group| {
                    group.is_exact && group.asset_ids.iter().any(|id| members.contains(id))
                })
            })
            .cloned();
        if let Some(group) = group {
            self.section = SidebarSection::Duplicates;
            self.duplicate_compare = Some(group.signature.clone());
            self.show_ignored_duplicates = true;
            self.primary_selected = Some(canonical);
            self.notify(
                NotificationSeverity::Info,
                format!("Mostrando {} cópias exatas.", members.len()),
            );
        } else {
            self.selected_assets = members.iter().copied().collect();
            self.primary_selected = Some(canonical);
            self.notify(
                NotificationSeverity::Info,
                format!("{} cópias exatas selecionadas.", members.len()),
            );
        }
    }

    /// F6.20: saves a human judgment for the selected result and current query.
    fn save_eval_feedback(
        &mut self,
        asset: AssetId,
        grade: Option<u8>,
        verdict: EvalFeedbackVerdict,
        terms: Vec<String>,
        context: Option<String>,
    ) {
        if !self.snapshot.paging_active {
            self.set_toast("Feedback exige uma biblioteca SQLite.".to_owned());
            return;
        }
        let query = self.search_state.query.trim().to_owned();
        if query.is_empty() {
            self.set_toast("Faça uma busca para avaliar um resultado.".to_owned());
            return;
        }
        let query_norm = normalize_ptbr(&query);
        let previous = self.feedback_by_asset.get(&asset).cloned();
        let undo = FeedbackUndo {
            query: query.clone(),
            query_norm,
            asset,
            previous,
        };
        let mode = self.search_mode;
        match self.service.send(AppCommand::SetEvalFeedback {
            query,
            asset,
            grade,
            verdict,
            terms,
            context,
            mode,
        }) {
            Ok(()) => self.last_feedback_undo = Some(undo),
            Err(err) => self.set_toast(format!("Falha ao salvar feedback: {err}")),
        }
    }

    /// F6.20: restores the previous judgment (or removes a first-time one).
    fn undo_eval_feedback(&mut self) {
        let Some(undo) = self.last_feedback_undo.take() else {
            return;
        };
        match undo.previous {
            Some(previous) => {
                let _ = self.service.send(AppCommand::SetEvalFeedback {
                    query: undo.query,
                    asset: undo.asset,
                    grade: previous.grade,
                    verdict: previous.verdict,
                    terms: previous.terms,
                    context: previous.context,
                    mode: self.search_mode,
                });
            }
            None => {
                let _ = self.service.send(AppCommand::DeleteEvalFeedback {
                    query: undo.query,
                    asset: undo.asset,
                });
            }
        }
    }

    /// F6.20 phase 3: applies the same relevance verdict to several selected assets.
    fn batch_eval_feedback(&mut self, assets: &[AssetId], verdict: EvalFeedbackVerdict) {
        if !self.snapshot.paging_active {
            self.set_toast("Feedback exige uma biblioteca SQLite.".to_owned());
            return;
        }
        let query = self.search_state.query.trim().to_owned();
        if query.is_empty() {
            self.set_toast("Faça uma busca para avaliar os resultados.".to_owned());
            return;
        }
        let assets: Vec<AssetId> = assets.iter().copied().take(500).collect();
        if assets.is_empty() {
            return;
        }
        let grade = match verdict {
            EvalFeedbackVerdict::Irrelevant => Some(0),
            _ => Some(1),
        };
        let previous: Vec<(AssetId, Option<EvalFeedbackView>)> = assets
            .iter()
            .map(|asset| (*asset, self.feedback_by_asset.get(asset).cloned()))
            .collect();
        let updates: Vec<EvalFeedbackUpdate> = assets
            .iter()
            .map(|asset| EvalFeedbackUpdate {
                asset: *asset,
                grade,
                verdict,
                terms: Vec::new(),
                context: None,
            })
            .collect();
        let query_norm = normalize_ptbr(&query);
        let mode = self.search_mode;
        match self.service.send(AppCommand::SetEvalFeedbackBatch {
            query,
            updates,
            mode,
        }) {
            Ok(()) => {
                self.last_feedback_batch_undo = Some(FeedbackBatchUndo {
                    query_norm,
                    query: self.search_state.query.trim().to_owned(),
                    previous,
                });
            }
            Err(err) => self.set_toast(format!("Falha ao salvar feedback em lote: {err}")),
        }
    }

    /// F6.20 phase 3: restores the previous state of the last batch action.
    fn undo_feedback_batch(&mut self) {
        let Some(undo) = self.last_feedback_batch_undo.take() else {
            return;
        };
        let mut restore = Vec::new();
        let mut remove = Vec::new();
        for (asset, previous) in undo.previous {
            match previous {
                Some(previous) => restore.push(EvalFeedbackUpdate {
                    asset,
                    grade: previous.grade,
                    verdict: previous.verdict,
                    terms: previous.terms,
                    context: previous.context,
                }),
                None => remove.push(asset),
            }
        }
        if !restore.is_empty() {
            let _ = self.service.send(AppCommand::SetEvalFeedbackBatch {
                query: undo.query.clone(),
                updates: restore,
                mode: self.search_mode,
            });
        }
        if !remove.is_empty() {
            let _ = self.service.send(AppCommand::DeleteEvalFeedbackBatch {
                query: undo.query,
                assets: remove,
            });
        }
    }

    /// F6.20: one-click relevance with optional grade/terms/context.
    fn render_eval_feedback(&mut self, ui: &mut egui::Ui, asset: &CatalogAsset) {
        if !self.snapshot.paging_active {
            return;
        }
        let query = self.search_state.query.trim().to_owned();
        if query.is_empty() {
            return;
        }
        let theme = self.theme;
        let existing = self.feedback_by_asset.get(&asset.id).cloned();
        if self.feedback_draft_asset != Some(asset.id) {
            self.feedback_draft_asset = Some(asset.id);
            self.feedback_grade = existing.as_ref().and_then(|feedback| feedback.grade);
            self.feedback_terms = existing
                .as_ref()
                .map(|feedback| feedback.terms.join(", "))
                .unwrap_or_default();
            self.feedback_context = existing
                .as_ref()
                .and_then(|feedback| feedback.context.clone())
                .unwrap_or_default();
        }
        let query_norm = normalize_ptbr(&query);
        let mut save: Option<FeedbackSave> = None;
        let mut undo = false;
        let mut remove = false;

        ui.add_space(6.0);
        ui.separator();
        ui.label(RichText::new("Avaliação desta mídia").strong().small());
        ui.label(
            RichText::new(format!("Consulta: {query} · {}", asset.file_name))
                .small()
                .color(theme.colors.text_muted),
        );
        ui.label(
            RichText::new("Vale só para esta mídia nesta consulta.")
                .small()
                .color(theme.colors.text_muted),
        );
        match &existing {
            Some(feedback) => {
                let label = match feedback.verdict {
                    EvalFeedbackVerdict::Irrelevant => "irrelevante",
                    EvalFeedbackVerdict::Relevant => "relevante",
                    EvalFeedbackVerdict::Graded => "com nota",
                };
                let grade = feedback
                    .grade
                    .map(|grade| format!(" (nota {grade})"))
                    .unwrap_or_default();
                ui.label(
                    RichText::new(format!("Avaliada como {label}{grade}."))
                        .small()
                        .color(if feedback.verdict == EvalFeedbackVerdict::Irrelevant {
                            theme.colors.warning
                        } else {
                            theme.colors.success
                        }),
                );
            }
            None => {
                ui.label(
                    RichText::new("Sem avaliação para esta mídia.")
                        .small()
                        .color(theme.colors.text_muted),
                );
            }
        }
        let existing_terms = existing
            .as_ref()
            .map(|feedback| feedback.terms.clone())
            .unwrap_or_default();
        let existing_context = existing
            .as_ref()
            .and_then(|feedback| feedback.context.clone());
        let existing_grade = existing.as_ref().and_then(|feedback| feedback.grade);
        let draft_terms = parse_feedback_terms(&self.feedback_terms);
        let draft_context = (!self.feedback_context.trim().is_empty())
            .then(|| self.feedback_context.trim().to_owned());
        let terms_for_click = if draft_terms.is_empty() {
            existing_terms.clone()
        } else {
            draft_terms.clone()
        };
        let context_for_click = draft_context.clone().or_else(|| existing_context.clone());
        ui.horizontal(|ui| {
            let relevant_selected = existing
                .as_ref()
                .is_some_and(|feedback| feedback.verdict != EvalFeedbackVerdict::Irrelevant);
            let irrelevant_selected = existing
                .as_ref()
                .is_some_and(|feedback| feedback.verdict == EvalFeedbackVerdict::Irrelevant);
            if ui
                .selectable_label(relevant_selected, "Relevante")
                .on_hover_text("Salvar esta mídia como relevante para a busca atual")
                .clicked()
            {
                save = Some(FeedbackSave {
                    grade: Some(1),
                    verdict: EvalFeedbackVerdict::Relevant,
                    terms: terms_for_click.clone(),
                    context: context_for_click.clone(),
                });
            }
            if ui
                .selectable_label(irrelevant_selected, "Irrelevante")
                .on_hover_text("Salvar esta mídia como irrelevante para a busca atual")
                .clicked()
            {
                save = Some(FeedbackSave {
                    grade: Some(0),
                    verdict: EvalFeedbackVerdict::Irrelevant,
                    terms: terms_for_click.clone(),
                    context: context_for_click.clone(),
                });
            }
            if existing.is_some() && ui.small_button("Remover avaliação").clicked() {
                remove = true;
            }
            if self
                .last_feedback_undo
                .as_ref()
                .is_some_and(|undo| undo.query_norm == query_norm)
                && ui.small_button("Desfazer").clicked()
            {
                undo = true;
            }
        });
        egui::CollapsingHeader::new("Detalhes opcionais")
            .id_salt(("feedback_details", asset.id))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Nota:");
                    for grade in 0..=3 {
                        if ui
                            .selectable_label(self.feedback_grade == Some(grade), grade.to_string())
                            .clicked()
                        {
                            self.feedback_grade = Some(grade);
                        }
                    }
                });
                ui.add(
                    egui::TextEdit::singleline(&mut self.feedback_terms)
                        .hint_text("Termos (opcional, separados por vírgula)"),
                );
                ui.add(
                    egui::TextEdit::multiline(&mut self.feedback_context)
                        .hint_text("Contexto (opcional)")
                        .desired_rows(2),
                );
                let terms_now = parse_feedback_terms(&self.feedback_terms);
                let context_now = (!self.feedback_context.trim().is_empty())
                    .then(|| self.feedback_context.trim().to_owned());
                let dirty = self.feedback_grade != existing_grade
                    || terms_now != existing_terms
                    || context_now != existing_context;
                if dirty {
                    if ui.button("Salvar detalhes desta mídia").clicked() {
                        let grade = self.feedback_grade;
                        let verdict = match grade {
                            Some(0) => EvalFeedbackVerdict::Irrelevant,
                            Some(_) => EvalFeedbackVerdict::Graded,
                            None => EvalFeedbackVerdict::Relevant,
                        };
                        save = Some(FeedbackSave {
                            grade,
                            verdict,
                            terms: terms_now,
                            context: context_now,
                        });
                    }
                } else {
                    ui.label(
                        RichText::new("Sem alterações nos detalhes.")
                            .small()
                            .color(theme.colors.text_muted),
                    );
                }
            });
        if remove && let Some(previous) = existing.clone() {
            self.last_feedback_undo = Some(FeedbackUndo {
                query: query.clone(),
                query_norm: query_norm.clone(),
                asset: asset.id,
                previous: Some(previous),
            });
            let _ = self.service.send(AppCommand::DeleteEvalFeedback {
                query: query.clone(),
                asset: asset.id,
            });
        }
        if undo {
            self.undo_eval_feedback();
        }
        if let Some(save) = save {
            self.save_eval_feedback(asset.id, save.grade, save.verdict, save.terms, save.context);
        }
    }

    /// DB-side filter pushed into the keyset page (F2.5).
    ///
    /// Only constraints the database evaluates exactly are pushed down: kinds, minimum rating,
    /// favorites and people. Color, speech/text, date and aspect ratio stay client-side until
    /// F1.7 unifies both predicates (`db_store` does not load transcripts/OCR yet, so pushing
    /// `has_speech`/`has_text` down would empty the grid).
    fn current_db_filter(&self) -> AssetFilter {
        let mut filter = AssetFilter::default();
        match self.section {
            SidebarSection::Photos => filter.kinds = Some(vec![AssetKind::Photo]),
            SidebarSection::Videos => filter.kinds = Some(vec![AssetKind::Video]),
            SidebarSection::Audios => filter.kinds = Some(vec![AssetKind::Audio]),
            _ => {}
        }
        if self.min_rating_filter > 0 {
            filter.min_rating = Some(self.min_rating_filter);
        }
        if self.favorite_only {
            filter.favorite_only = true;
        }
        if let Some(person) = self.active_person_filter {
            filter.people.push(person);
        }
        // F3.8: optional adult filter, off by default. Pushed down because the DB evaluates it
        // exactly (`adult_score` is a column); unscored assets count as "not adult".
        if self.snapshot.runtime_settings.adult_filter_default {
            filter.adult = Some(false);
        }
        filter
    }

    /// Asks the actor for the first page (`cursor: None`) or the page after `cursor`.
    fn request_asset_page(&self, cursor: Option<(i64, i64)>) {
        let Some(library) = self.snapshot.library_id.clone() else {
            return;
        };
        let _ = self.service.send(AppCommand::LoadAssetPage {
            library,
            filter: self.current_db_filter(),
            cursor,
            limit: ASSET_PAGE_SIZE,
        });
    }

    /// Identity of the current grid filters; a change restarts paging from the first page.
    fn paged_filter_signature(&self) -> String {
        format!(
            "{:?}|{}|{}|{}|{}|{}|{:?}|{:?}|{:?}|{:?}|{}",
            self.section,
            self.search_query.trim(),
            self.min_rating_filter,
            self.favorite_only,
            self.has_speech_only,
            self.has_text_only,
            self.active_person_filter,
            self.color_filter,
            self.active_smart_folder,
            self.active_custom_tag,
            self.snapshot.runtime_settings.adult_filter_default,
        )
    }
    /// Clears and reloads the grid pages whenever the library/filter/search changes (F2.5).
    fn sync_paged_filter(&mut self) {
        if !self.snapshot.paging_active {
            return;
        }
        // An active search renders the full catalog until F2.6 pages search results.
        if !self.search_query.trim().is_empty() || self.active_custom_tag.is_some() {
            return;
        }
        let signature = self.paged_filter_signature();
        if self.paged_signature.as_ref() != Some(&signature) {
            self.paged_signature = Some(signature);
            self.request_asset_page(None);
        }
    }

    fn has_active_filters(&self) -> bool {
        self.color_filter != ColorFilter::All
            || self.min_rating_filter > 0
            || self.favorite_only
            || self.has_speech_only
            || self.has_text_only
            || self.active_person_filter.is_some()
            || self.active_smart_folder.is_some()
            || self.active_custom_tag.is_some()
            || self.similar_to.is_some()
    }

    fn clear_all_filters(&mut self) {
        self.color_filter = ColorFilter::All;
        self.min_rating_filter = 0;
        self.favorite_only = false;
        self.has_speech_only = false;
        self.has_text_only = false;
        self.active_person_filter = None;
        self.active_smart_folder = None;
        self.active_custom_tag = None;
        self.custom_tag_vector_count = 0;
        self.custom_tag_total = 0;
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
                    tracing::warn!(
                        path = %asset.path.display(),
                        error = %err,
                        "internal video player failed to open the file; using a synthetic preview"
                    );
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
                    if controller.is_none() {
                        status_note = Some(format!("Falha ao abrir o player: {err}"));
                    }
                }
            }
        }
        if let Some(ctrl) = &controller
            && let Some(note) = audio_output_note(ctrl)
        {
            status_note = Some(match status_note {
                Some(existing) => format!("{existing} · {note}"),
                None => note.to_owned(),
            });
        }

        self.player_modal = Some(PlayerModalState {
            asset_id: asset.id,
            asset: asset.clone(),
            controller,
            frame_texture: None,
            photo_texture: None,
            last_frame_ts: -1,
            last_tick: Instant::now(),
            zoom_factor: 0.0,
            pan: Vec2::ZERO,
            is_fullscreen: false,
            prefetch: None,
            status_note,
            last_active_segment: None,
        });
    }

    fn switch_modal_asset(&mut self, modal: &mut PlayerModalState, next_asset: &CatalogAsset) {
        modal.asset_id = next_asset.id;
        modal.asset = next_asset.clone();
        modal.frame_texture = None;
        modal.photo_texture = None;
        modal.last_frame_ts = -1;
        modal.last_tick = Instant::now();
        modal.zoom_factor = 0.0;
        modal.pan = Vec2::ZERO;
        modal.status_note = None;
        modal.last_active_segment = None;

        let mut markers = Vec::new();
        for sc in &next_asset.scenes {
            markers.push(MomentMarker {
                start_ms: sc.start_ms,
                end_ms: sc.end_ms,
                label: "Cena".into(),
                confidence: 0.9,
            });
        }
        for seg in &next_asset.transcript_segments {
            markers.push(MomentMarker {
                start_ms: seg.start_ms,
                end_ms: seg.end_ms,
                label: format!("Fala: {}", seg.text),
                confidence: 0.95,
            });
        }
        for blk in &next_asset.ocr_blocks {
            markers.push(MomentMarker {
                start_ms: blk.ts_ms,
                end_ms: blk.ts_ms + 1000,
                label: format!("OCR: {}", blk.text),
                confidence: 0.9,
            });
        }

        if matches!(next_asset.kind, AssetKind::Video | AssetKind::Audio) {
            match VideoPlayerController::open_file(&next_asset.path) {
                Ok(mut ctrl) => {
                    ctrl.set_retain_rgba(true);
                    ctrl.markers = markers;
                    modal.controller = Some(ctrl);
                }
                Err(err) => {
                    if let Ok(mut ctrl) = VideoPlayerController::open_synthetic(
                        next_asset.width.unwrap_or(640).min(1280),
                        next_asset.height.unwrap_or(360).min(720),
                        24.0,
                        next_asset.duration_ms.unwrap_or(5_000).max(1_000),
                        0,
                    ) {
                        ctrl.set_retain_rgba(true);
                        ctrl.markers = markers;
                        modal.controller = Some(ctrl);
                        modal.status_note = Some(format!("Preview em memória ({err})"));
                    } else {
                        modal.controller = None;
                    }
                }
            }
        } else {
            modal.controller = None;
        }
        if let Some(ctrl) = &modal.controller
            && let Some(note) = audio_output_note(ctrl)
        {
            modal.status_note = Some(match modal.status_note.take() {
                Some(existing) => format!("{existing} · {note}"),
                None => note.to_owned(),
            });
        }
    }

    fn resolve_asset_thumb(
        &mut self,
        asset: &CatalogAsset,
        size_px: f32,
    ) -> Option<egui::TextureId> {
        // F3.8 discrete mode: presentation-only blur for high adult scores. It changes which
        // texture is requested, never which assets are listed or searchable.
        let discrete = self.snapshot.runtime_settings.discrete_mode
            && uv_ml::is_adult_score(asset.adult_score);
        let use_high_res = should_use_high_res_thumb(size_px);

        if use_high_res {
            if let Some(rel) = asset.thumb_1024_path.as_deref()
                && let Some(tex) = self.request_thumb_texture(rel, discrete)
            {
                return Some(tex);
            }
            if let Some(rel) = asset.thumb_256_path.as_deref() {
                return self.request_thumb_texture(rel, discrete);
            }
        } else {
            if let Some(rel) = asset.thumb_256_path.as_deref()
                && let Some(tex) = self.request_thumb_texture(rel, discrete)
            {
                return Some(tex);
            }
            if let Some(rel) = asset.thumb_1024_path.as_deref() {
                return self.request_thumb_texture(rel, discrete);
            }
        }
        None
    }

    /// Requests a thumbnail texture, optionally through the presentation-only blur variant.
    fn request_thumb_texture(&mut self, rel: &str, discrete: bool) -> Option<egui::TextureId> {
        let cache_dir = self.snapshot.cache_dir.as_ref()?;
        let full = cache_dir.join(rel);
        if discrete {
            let key = format!("{rel}#discrete");
            self.thumb_pool.get_or_request_blurred(&key, &full)
        } else {
            self.thumb_pool.get_or_request(rel, &full)
        }
    }

    fn resolve_thumb_path(&self, rel: Option<&str>) -> Option<PathBuf> {
        let rel_str = rel?;
        let cache = self.snapshot.cache_dir.as_ref()?;
        Some(cache.join(rel_str))
    }

    /// File the viewer prefetch worker should decode for `asset` (F5.10).
    ///
    /// Prefers the 1024px derivative (cheap and already cached on disk) and falls back to the
    /// original when no thumbnail exists.
    fn viewer_prefetch_path(&self, asset: &CatalogAsset) -> PathBuf {
        self.resolve_thumb_path(asset.thumb_1024_path.as_deref())
            .filter(|path| path.is_file())
            .or_else(|| {
                self.resolve_thumb_path(asset.thumb_256_path.as_deref())
                    .filter(|path| path.is_file())
            })
            .unwrap_or_else(|| asset.path.clone())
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

        let (ctrl_k, ctrl_f, ctrl_z, esc) = ctx.input(|i| {
            (
                i.modifiers.ctrl && i.key_pressed(egui::Key::K),
                i.modifiers.ctrl && i.key_pressed(egui::Key::F),
                i.modifiers.ctrl && i.key_pressed(egui::Key::Z),
                i.key_pressed(egui::Key::Escape),
            )
        });
        if ctrl_k {
            self.palette.open = !self.palette.open;
        }
        if ctrl_f {
            self.focus_search_requested = true;
        }
        if ctrl_z && !text_field_has_focus(ctx) {
            self.undo_last_action();
        }
        if esc {
            if self.context_menu.is_some() {
                self.context_menu = None;
            } else if self.palette.open {
                self.palette.open = false;
            } else if let Some(modal) = self.player_modal.as_mut() {
                // F5.10: Esc leaves native fullscreen before it closes the viewer.
                if modal.is_fullscreen {
                    modal.is_fullscreen = false;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                } else {
                    self.player_modal = None;
                }
            } else if !text_field_has_focus(ctx) {
                // F5.3: Escape clears the grid selection when no panel/modal consumed it.
                self.selected_assets.clear();
                self.primary_selected = None;
                self.selection_anchor = None;
                self.type_ahead.clear();
            }
        }
    }

    fn render_top_header(&mut self, ctx: &egui::Context) {
        let theme = self.theme;
        egui::TopBottomPanel::top("uv_header")
            .min_height(78.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                // F5.13: decide which controls stay inline for the current window width.
                let header = header_layout(ui.available_width());
                // F5.14: persistent degraded-mode banner, with what is missing and how to fix it.
                let degraded =
                    degraded_mode_status(&self.snapshot.dependencies, &self.snapshot.model_inventory);
                if degraded.active {
                    egui::Frame::group(ui.style())
                        .fill(theme.colors.warning.gamma_multiply(0.12))
                        .stroke(Stroke::new(1.0_f32, theme.colors.warning))
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("⚠ Modo degradado")
                                        .strong()
                                        .color(theme.colors.warning),
                                );
                                ui.label(
                                    RichText::new(&degraded.message)
                                        .small()
                                        .color(theme.colors.text),
                                );
                                if ui.button("⚙ Configurações & Modelos").clicked() {
                                    self.section = SidebarSection::Settings;
                                    self.service.refresh_environment();
                                }
                            });
                        });
                    ui.add_space(2.0);
                }
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(!self.sidebar_collapsed, "☰ Painel")
                        .on_hover_text("Mostrar / Ocultar Barra Lateral Esquerda")
                        .clicked()
                    {
                        self.sidebar_collapsed = !self.sidebar_collapsed;
                    }

                    ui.heading(
                        RichText::new("UltraVision")
                            .strong()
                            .color(theme.colors.text),
                    );
                    ui.add_space(8.0);

                    let search_edit = egui::TextEdit::singleline(&mut self.search_query)
                        .hint_text(
                            "Buscar momentos, objetos, fala, OCR, pessoas (ex: coração, praia)...",
                        )
                        .desired_width(header.search_width);
                    let resp = ui.add(search_edit);
                    if self.focus_search_requested {
                        resp.request_focus();
                        self.focus_search_requested = false;
                    }
                    if resp.changed() {
                        self.search_pending_since = Some(Instant::now());
                        self.autocomplete_index = 0;
                        self.autocomplete_suppressed = false;
                    }

                    // F5.7: `tag:`/`pessoa:`/`#`/`@` suggestions from the real catalog values.
                    let autocomplete = if resp.has_focus() && !self.autocomplete_suppressed {
                        autocomplete_context(&self.search_query)
                    } else {
                        None
                    };
                    if autocomplete.is_some() {
                        self.ensure_facets();
                    }
                    let suggestions = autocomplete.as_ref().map_or_else(Vec::new, |context| {
                        facet_suggestions(&self.facets, context.kind, &context.prefix, 8)
                    });
                    let mut picked_suggestion: Option<usize> = None;
                    let mut applied_suggestion = false;
                    if resp.has_focus() && !suggestions.is_empty() {
                        let (down, up, enter, escape) = ui.input(|input| {
                            (
                                input.key_pressed(egui::Key::ArrowDown),
                                input.key_pressed(egui::Key::ArrowUp),
                                input.key_pressed(egui::Key::Enter),
                                input.key_pressed(egui::Key::Escape),
                            )
                        });
                        if down {
                            self.autocomplete_index =
                                (self.autocomplete_index + 1) % suggestions.len();
                        }
                        if up {
                            self.autocomplete_index = if self.autocomplete_index == 0 {
                                suggestions.len() - 1
                            } else {
                                self.autocomplete_index - 1
                            };
                        }
                        if escape {
                            self.autocomplete_suppressed = true;
                        }
                        if enter {
                            let index = self.autocomplete_index.min(suggestions.len() - 1);
                            if let Some(context) = &autocomplete {
                                self.search_query = apply_autocomplete(
                                    &self.search_query,
                                    context,
                                    &suggestions[index].label,
                                );
                            }
                            self.autocomplete_index = 0;
                            self.trigger_search();
                            applied_suggestion = true;
                        }
                    }

                    if let Some(context) = &autocomplete
                        && !self.autocomplete_suppressed
                    {
                        let popup_pos = resp.rect.left_bottom() + egui::vec2(0.0, 2.0);
                        egui::Area::new(egui::Id::new("uv_search_autocomplete"))
                            .order(egui::Order::Foreground)
                            .fixed_pos(popup_pos)
                            .show(ui.ctx(), |ui| {
                                egui::Frame::popup(ui.style()).show(ui, |ui| {
                                    ui.set_min_width(resp.rect.width().max(240.0));
                                    if suggestions.is_empty() {
                                        ui.label(
                                            RichText::new(format!(
                                                "Nenhum valor existente para {}:{}",
                                                match context.kind {
                                                    AutocompleteKind::Tag => "tag",
                                                    AutocompleteKind::Person => "pessoa",
                                                },
                                                context.prefix
                                            ))
                                            .small()
                                            .color(theme.colors.text_muted),
                                        );
                                    } else {
                                        for (index, suggestion) in suggestions.iter().enumerate() {
                                            let selected = index
                                                == self
                                                    .autocomplete_index
                                                    .min(suggestions.len() - 1);
                                            let label = format!(
                                                "{}  ({} mídia(s))",
                                                suggestion.label, suggestion.count
                                            );
                                            if ui.selectable_label(selected, label).clicked() {
                                                picked_suggestion = Some(index);
                                            }
                                        }
                                    }
                                });
                            });
                    }
                    if let Some(index) = picked_suggestion
                        && let Some(context) = &autocomplete
                        && let Some(suggestion) = suggestions.get(index)
                    {
                        self.search_query = apply_autocomplete(
                            &self.search_query,
                            context,
                            &suggestion.label,
                        );
                        self.autocomplete_index = 0;
                        self.trigger_search();
                        applied_suggestion = true;
                    }
                    if !applied_suggestion
                        && resp.lost_focus()
                        && ui.input(|i| i.key_pressed(egui::Key::Enter))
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
                    if header.has(HeaderItem::SearchMode) {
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
                    }

                    if header.has(HeaderItem::SearchHelp)
                        && ui
                            .small_button("❓")
                            .on_hover_text("Explicar como funcionam a busca e os filtros")
                            .clicked()
                    {
                        self.show_search_help = !self.show_search_help;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .selectable_label(!self.inspector_collapsed, "ℹ Inspetor")
                            .on_hover_text("Mostrar / Ocultar Painel Inspetor à Direita")
                            .clicked()
                        {
                            self.inspector_collapsed = !self.inspector_collapsed;
                        }
                        let bell_label = format!("🔔 {}", self.notifications.len());
                        if ui
                            .selectable_label(self.show_notifications, bell_label)
                            .on_hover_text(
                                "Histórico de notificações (severidade, hora e desfazer). Ctrl+Z desfaz a última ação.",
                            )
                            .clicked()
                        {
                            self.show_notifications = !self.show_notifications;
                        }
                        if header.has(HeaderItem::Palette)
                            && ui
                                .button("⌨ Paleta (Ctrl+K)")
                                .on_hover_text("Abrir paleta de comandos rápidos (atalho Ctrl+K)")
                                .clicked()
                        {
                            self.palette.open = !self.palette.open;
                        }
                        // F5.13: every control that does not fit inline lives here.
                        if !header.overflow.is_empty() {
                            let overflow = header.overflow.clone();
                            self.render_header_overflow_menu(ui, &overflow);
                        }
                        if self.search_state.in_flight {
                            ui.label(
                                RichText::new("⏳ Buscando...")
                                    .color(theme.colors.warning)
                                    .small(),
                            );
                        } else if let Some(ms) = self.search_state.took_ms {
                            let count = self.search_state.ordered_ids.len();
                            ui.label(
                                RichText::new(format!("{count} resultados ({ms} ms)"))
                                    .color(theme.colors.success)
                                    .small(),
                            );
                        }
                    });
                });

                if self.show_search_help {
                    egui::Frame::group(ui.style())
                        .fill(theme.colors.surface)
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
                // F5.13: toolbar with only the controls that fit; the rest is in the `⋯` menu.
                if !header.primary_toolbar().is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        if header.has(HeaderItem::ViewMode) {
                            ui.label(
                                RichText::new("Visualização:").small().color(theme.colors.text_muted),
                            );
                            if ui
                                .selectable_label(
                                    self.view_mode == ViewMode::SquareGrid,
                                    "🔲 Grade",
                                )
                                .on_hover_text(
                                    "Grade Quadrada Uniforme (colunas adaptáveis ao zoom)",
                                )
                                .clicked()
                            {
                                self.view_mode = ViewMode::SquareGrid;
                            }
                            if ui
                                .selectable_label(
                                    self.view_mode == ViewMode::ProportionalGrid,
                                    "🖼 Proporcional",
                                )
                                .on_hover_text(
                                    "Grade Proporcional (preserva a proporção natural de cada foto/vídeo)",
                                )
                                .clicked()
                            {
                                self.view_mode = ViewMode::ProportionalGrid;
                            }
                            if ui
                                .selectable_label(
                                    self.view_mode == ViewMode::DetailedList,
                                    "☰ Lista",
                                )
                                .on_hover_text(
                                    "Lista Detalhada (linhas compactas com resolução, tamanho, data, tags e legendas)",
                                )
                                .clicked()
                            {
                                self.view_mode = ViewMode::DetailedList;
                            }
                        }

                        if header.has(HeaderItem::Sort) {
                            ui.separator();
                            ui.label(
                                RichText::new("Ordem:").small().color(theme.colors.text_muted),
                            );
                            egui::ComboBox::from_id_salt("header_sort_by_combo")
                                .selected_text(self.sort_by.label())
                                .show_ui(ui, |ui| {
                                    for sb in SortBy::ALL {
                                        if ui
                                            .selectable_label(self.sort_by == sb, sb.label())
                                            .clicked()
                                        {
                                            self.sort_by = sb;
                                        }
                                    }
                                });

                            let sort_btn_txt =
                                format!("{} {}", self.sort_order.icon(), self.sort_order.label());
                            if ui
                                .button(sort_btn_txt)
                                .on_hover_text(
                                    "Alternar entre ordenação Crescente e Decrescente",
                                )
                                .clicked()
                            {
                                self.sort_order = self.sort_order.toggle();
                            }
                        }

                        if header.has(HeaderItem::Color) {
                            ui.separator();
                            ui.label(
                                RichText::new("Cor:").small().color(theme.colors.text_muted),
                            );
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
                        }

                        if header.has(HeaderItem::Rating) {
                            ui.separator();
                            ui.label(
                                RichText::new("Estrelas:")
                                    .small()
                                    .color(theme.colors.text_muted),
                            );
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
                        }

                        if header.has(HeaderItem::Favorite)
                            || header.has(HeaderItem::Speech)
                            || header.has(HeaderItem::Text)
                        {
                            ui.separator();
                        }
                        if header.has(HeaderItem::Favorite) {
                            ui.toggle_value(&mut self.favorite_only, "⭐ Favoritos")
                                .on_hover_text(
                                    "Mostrar apenas mídias marcadas como favoritas.",
                                );
                            ui.toggle_value(&mut self.show_duplicates, "👥 Duplicatas")
                                .on_hover_text(
                                    "Mostrar cópias exatas. Desligue para filtrar as mídias marcadas como duplicata.",
                                );
                            if !self.search_state.query.trim().is_empty()
                                && self.snapshot.paging_active
                            {
                                ui.toggle_value(&mut self.show_unreviewed_only, "Não avaliados")
                                    .on_hover_text(
                                        "Mostrar apenas resultados desta busca que ainda não receberam feedback humano.",
                                    );
                            }
                        }
                        if header.has(HeaderItem::Speech) {
                            ui.toggle_value(&mut self.has_speech_only, "🎤 Fala")
                                .on_hover_text(
                                    "Filtrar apenas mídias com fala transcrita (ASR).",
                                );
                        }
                        if header.has(HeaderItem::Text) {
                            ui.toggle_value(&mut self.has_text_only, "🔤 OCR")
                                .on_hover_text(
                                    "Filtrar apenas mídias com texto reconhecido (OCR).",
                                );
                        }

                        if header.has(HeaderItem::ClearFilters) && self.has_active_filters() {
                            ui.separator();
                            if ui
                                .small_button("✖ Limpar filtros")
                                .on_hover_text("Remover todos os filtros ativos")
                                .clicked()
                            {
                                self.clear_all_filters();
                            }
                        }

                        if header.has(HeaderItem::Zoom) {
                            ui.separator();
                            ui.label(
                                RichText::new("Zoom:").small().color(theme.colors.text_muted),
                            );
                            if ui
                                .selectable_label(
                                    self.zoom_scale == ZoomScale::Day
                                        && (self.thumb_size_px - 192.0).abs() < 1.0,
                                    "Dia",
                                )
                                .on_hover_text("Miniaturas grandes (192px)")
                                .clicked()
                            {
                                self.zoom_scale = ZoomScale::Day;
                                self.thumb_size_px = 192.0;
                            }
                            if ui
                                .selectable_label(
                                    self.zoom_scale == ZoomScale::Month
                                        && (self.thumb_size_px - 136.0).abs() < 1.0,
                                    "Mês",
                                )
                                .on_hover_text("Miniaturas médias (136px)")
                                .clicked()
                            {
                                self.zoom_scale = ZoomScale::Month;
                                self.thumb_size_px = 136.0;
                            }
                            if ui
                                .selectable_label(
                                    self.zoom_scale == ZoomScale::Year
                                        && (self.thumb_size_px - 96.0).abs() < 1.0,
                                    "Ano",
                                )
                                .on_hover_text("Miniaturas compactas (96px)")
                                .clicked()
                            {
                                self.zoom_scale = ZoomScale::Year;
                                self.thumb_size_px = 96.0;
                            }
                            if ui
                                .add(
                                    egui::Slider::new(
                                        &mut self.thumb_size_px,
                                        MIN_ZOOM_PX..=MAX_ZOOM_PX,
                                    )
                                    .show_value(false),
                                )
                                .on_hover_text(
                                    "Zoom contínuo (64px - 420px) — também ajustável via Ctrl + Scroll",
                                )
                                .changed()
                            {
                                self.thumb_size_px = clamp_zoom_px(self.thumb_size_px);
                                if self.thumb_size_px >= 180.0 {
                                    self.zoom_scale = ZoomScale::Day;
                                } else if self.thumb_size_px >= 120.0 {
                                    self.zoom_scale = ZoomScale::Month;
                                } else {
                                    self.zoom_scale = ZoomScale::Year;
                                }
                            }
                            ui.label(
                                RichText::new(format!("{:.0}px", self.thumb_size_px))
                                    .small()
                                    .color(Color32::GRAY),
                            );
                        }
                    });
                }
            });
    }

    /// F5.13: overflow menu of the header controls that do not fit inline.
    fn render_header_overflow_menu(&mut self, ui: &mut egui::Ui, items: &[HeaderItem]) {
        ui.menu_button("⋯", |ui| {
            ui.set_min_width(240.0);
            for item in items {
                match item {
                    HeaderItem::SearchMode => {
                        ui.menu_button("Modo de busca", |ui| {
                            if ui
                                .selectable_label(
                                    self.search_mode == SearchMode::Fast,
                                    "⚡ Fast (<150ms)",
                                )
                                .clicked()
                            {
                                self.search_mode = SearchMode::Fast;
                                self.trigger_search();
                                ui.close_menu();
                            }
                            if ui
                                .selectable_label(
                                    self.search_mode == SearchMode::Deep,
                                    "🧠 Deep (Rerank)",
                                )
                                .clicked()
                            {
                                self.search_mode = SearchMode::Deep;
                                self.trigger_search();
                                ui.close_menu();
                            }
                        });
                    }
                    HeaderItem::SearchHelp => {
                        if ui.button("❓ Ajuda da busca").clicked() {
                            self.show_search_help = !self.show_search_help;
                            ui.close_menu();
                        }
                    }
                    HeaderItem::ViewMode => {
                        ui.menu_button("Visualização", |ui| {
                            for (mode, label) in [
                                (ViewMode::SquareGrid, "🔲 Grade"),
                                (ViewMode::ProportionalGrid, "🖼 Proporcional"),
                                (ViewMode::DetailedList, "☰ Lista"),
                            ] {
                                if ui.selectable_label(self.view_mode == mode, label).clicked() {
                                    self.view_mode = mode;
                                    ui.close_menu();
                                }
                            }
                        });
                    }
                    HeaderItem::Sort => {
                        ui.menu_button("Ordem", |ui| {
                            for sort in SortBy::ALL {
                                if ui
                                    .selectable_label(self.sort_by == sort, sort.label())
                                    .clicked()
                                {
                                    self.sort_by = sort;
                                    ui.close_menu();
                                }
                            }
                            ui.separator();
                            if ui
                                .button(format!(
                                    "{} {}",
                                    self.sort_order.icon(),
                                    self.sort_order.label()
                                ))
                                .clicked()
                            {
                                self.sort_order = self.sort_order.toggle();
                                ui.close_menu();
                            }
                        });
                    }
                    HeaderItem::Color => {
                        ui.menu_button("Cor", |ui| {
                            for cf in [
                                ColorFilter::All,
                                ColorFilter::Red,
                                ColorFilter::OrangeYellow,
                                ColorFilter::Green,
                                ColorFilter::CyanBlue,
                                ColorFilter::PurplePink,
                                ColorFilter::Neutral,
                            ] {
                                if ui
                                    .selectable_label(self.color_filter == cf, cf.label())
                                    .clicked()
                                {
                                    self.color_filter = cf;
                                    ui.close_menu();
                                }
                            }
                        });
                    }
                    HeaderItem::Rating => {
                        ui.menu_button("Estrelas", |ui| {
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
                                    ui.close_menu();
                                }
                            }
                        });
                    }
                    HeaderItem::Favorite => {
                        if ui
                            .selectable_label(self.favorite_only, "⭐ Favoritos")
                            .clicked()
                        {
                            self.favorite_only = !self.favorite_only;
                            ui.close_menu();
                        }
                    }
                    HeaderItem::Speech => {
                        if ui
                            .selectable_label(self.has_speech_only, "🎤 Fala")
                            .clicked()
                        {
                            self.has_speech_only = !self.has_speech_only;
                            ui.close_menu();
                        }
                    }
                    HeaderItem::Text => {
                        if ui.selectable_label(self.has_text_only, "🔤 OCR").clicked() {
                            self.has_text_only = !self.has_text_only;
                            ui.close_menu();
                        }
                    }
                    HeaderItem::ClearFilters => {
                        if self.has_active_filters() && ui.button("✖ Limpar filtros").clicked() {
                            self.clear_all_filters();
                            ui.close_menu();
                        }
                    }
                    HeaderItem::Zoom => {
                        ui.menu_button("Zoom", |ui| {
                            if ui.button("Dia (192px)").clicked() {
                                self.zoom_scale = ZoomScale::Day;
                                self.thumb_size_px = 192.0;
                                ui.close_menu();
                            }
                            if ui.button("Mês (136px)").clicked() {
                                self.zoom_scale = ZoomScale::Month;
                                self.thumb_size_px = 136.0;
                                ui.close_menu();
                            }
                            if ui.button("Ano (96px)").clicked() {
                                self.zoom_scale = ZoomScale::Year;
                                self.thumb_size_px = 96.0;
                                ui.close_menu();
                            }
                            if ui
                                .add(egui::Slider::new(
                                    &mut self.thumb_size_px,
                                    MIN_ZOOM_PX..=MAX_ZOOM_PX,
                                ))
                                .changed()
                            {
                                self.thumb_size_px = clamp_zoom_px(self.thumb_size_px);
                            }
                        });
                    }
                    HeaderItem::Palette => {
                        if ui.button("⌨ Paleta (Ctrl+K)").clicked() {
                            self.palette.open = !self.palette.open;
                            ui.close_menu();
                        }
                    }
                    HeaderItem::Search
                    | HeaderItem::Sidebar
                    | HeaderItem::Inspector
                    | HeaderItem::Notifications => {}
                }
            }
        })
        .response
        .on_hover_text("Mais controles (a janela está estreita para mostrá-los todos)");
    }

    /// F5.14: welcome screen, library/root choice and model provisioning summary.
    fn render_onboarding(&mut self, ctx: &egui::Context) {
        let Some(mut onboarding) = self.onboarding.clone() else {
            return;
        };
        let theme = self.theme;
        let models = self.snapshot.model_inventory.clone();
        let degraded = degraded_mode_status(&self.snapshot.dependencies, &models);
        let mut choice: Option<OnboardingChoice> = None;
        let mut pick_library = false;
        let mut pick_root = false;
        let mut provision = false;

        egui::Modal::new(egui::Id::new("uv-onboarding")).show(ctx, |ui| {
            ui.set_max_width(720.0);
            ui.heading("Bem-vindo ao UltraVision");
            ui.label(
                RichText::new(
                    "Antes de indexar qualquer coisa, escolha onde fica a biblioteca e qual pasta será indexada. Nada é escaneado sem essa escolha.",
                )
                .small()
                .color(theme.colors.text_muted),
            );
            ui.add_space(8.0);

            egui::Frame::group(ui.style())
                .fill(theme.colors.surface)
                .inner_margin(theme.spacing.sm)
                .show(ui, |ui| {
                    ui.label(RichText::new("1. Biblioteca").strong());
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(display_clean_path(&onboarding.library_dir)).small());
                        if ui.button("📂 Escolher biblioteca...").clicked() {
                            pick_library = true;
                        }
                    });
                    ui.label(
                        RichText::new(
                            "Uma biblioteca guarda o catálogo, as miniaturas e o índice. Escolher uma pasta existente com library.json/library.db reabre a biblioteca.",
                        )
                        .small()
                        .color(theme.colors.text_muted),
                    );
                });
            ui.add_space(6.0);

            egui::Frame::group(ui.style())
                .fill(theme.colors.surface)
                .inner_margin(theme.spacing.sm)
                .show(ui, |ui| {
                    ui.label(RichText::new("2. Pasta raiz (opcional)").strong());
                    ui.horizontal_wrapped(|ui| {
                        let label = onboarding
                            .root
                            .as_deref()
                            .map_or_else(|| "Nenhuma pasta escolhida".to_owned(), display_clean_path);
                        ui.label(RichText::new(label).small());
                        if ui.button("📁 Escolher pasta raiz...").clicked() {
                            pick_root = true;
                        }
                    });
                    ui.label(
                        RichText::new(
                            "Sem uma pasta raiz, nenhum scan é iniciado. Você pode adicionar pastas depois em \"➕ Adicionar Pasta\".",
                        )
                        .small()
                        .color(theme.colors.text_muted),
                    );
                });
            ui.add_space(6.0);

            egui::Frame::group(ui.style())
                .fill(theme.colors.surface)
                .inner_margin(theme.spacing.sm)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("3. Modelos de IA").strong());
                        if ui.button("⚙ Provisionar modelos").clicked() {
                            provision = true;
                        }
                    });
                    let present = models.iter().filter(|model| model.files_present).count();
                    let total = models.len();
                    ui.label(
                        RichText::new(format!("{present}/{total} modelo(s) instalado(s)"))
                            .small()
                            .color(if degraded.ai_available {
                                theme.colors.success
                            } else {
                                theme.colors.warning
                            }),
                    );
                    if models.is_empty() {
                        ui.label(
                            RichText::new(
                                "Nenhum manifesto de modelos encontrado. A IA não está instalada: busca visual, legendas, tags automáticas, rostos, OCR e fala não funcionarão.",
                            )
                            .small()
                            .color(theme.colors.warning),
                        );
                    } else {
                        for model in &models {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(if model.files_present {
                                    RichText::new("✓").color(theme.colors.success)
                                } else {
                                    RichText::new("✗").color(theme.colors.danger)
                                });
                                ui.label(RichText::new(&model.name).small().strong());
                                ui.label(
                                    RichText::new(format_file_size(model.total_bytes))
                                        .small()
                                        .color(theme.colors.text_muted),
                                );
                                ui.label(
                                    RichText::new(if model.license.trim().is_empty() {
                                        "licença não declarada".to_owned()
                                    } else {
                                        format!("licença: {}", model.license)
                                    })
                                    .small()
                                    .color(theme.colors.text_muted),
                                );
                            });
                        }
                    }
                    if !degraded.missing_models.is_empty() {
                        ui.label(
                            RichText::new(format!(
                                "Faltando: {}",
                                degraded.missing_models.join(", ")
                            ))
                            .small()
                            .color(theme.colors.warning),
                        );
                    }
                    if !degraded.ai_available {
                        ui.label(
                            RichText::new(
                                "Sem todos os modelos, a IA não é prometida. O app continua com grade, notas, favoritos, tags manuais e busca por texto/FTS.",
                            )
                            .small()
                            .color(theme.colors.text_muted),
                        );
                    }
                });

            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let can_start = true;
                if ui
                    .add_enabled(
                        can_start,
                        egui::Button::new(RichText::new("Começar").strong()),
                    )
                    .on_disabled_hover_text("Escolha uma pasta raiz para indexar")
                    .clicked()
                {
                    choice = Some(OnboardingChoice::StartWithAi);
                }
                if ui
                    .button("Continuar sem IA")
                    .on_hover_text(
                        "Conclui o onboarding sem indexar nada e desliga as etapas de IA. Grade, notas, tags manuais e busca FTS continuam funcionando.",
                    )
                    .clicked()
                {
                    choice = Some(OnboardingChoice::ContinueWithoutAi);
                }
            });
        });

        if pick_library
            && let Some(folder) = rfd::FileDialog::new()
                .set_title("Escolher ou criar a pasta da biblioteca")
                .pick_folder()
        {
            onboarding.library_dir = normalize_local_path(&folder);
        }
        if pick_root
            && let Some(folder) = rfd::FileDialog::new()
                .set_title("Escolher a pasta raiz para indexar")
                .pick_folder()
        {
            onboarding.root = Some(normalize_local_path(&folder));
        }
        if provision {
            self.service.provision_dependencies();
            self.set_toast("Provisionando modelos... O resumo será atualizado.");
        }

        if let Some(choice) = choice {
            self.apply_onboarding_choice(choice, onboarding);
        } else {
            self.onboarding = Some(onboarding);
        }
    }

    /// Applies the onboarding choice: persists "concluído", opens/creates the library and, only
    /// when the user asked for it, attaches the root (which is what starts a scan) (F5.14).
    fn apply_onboarding_choice(&mut self, choice: OnboardingChoice, state: OnboardingState) {
        let plan = plan_onboarding(choice, state.root.as_deref());
        persist_onboarding_completed(&state.library_dir);
        self.pending_onboarding_root = plan.add_root;
        if !plan.ai_enabled {
            let mut settings = self.snapshot.runtime_settings.clone();
            settings.enable_visual_embeddings = false;
            settings.enable_ocr = false;
            settings.enable_asr = false;
            settings.enable_face_detection = false;
            settings.enable_scene_detection = false;
            self.snapshot.runtime_settings = settings.clone();
            self.service.update_settings(settings);
            self.notifications.push(
                NotificationSeverity::Warning,
                "Continuando sem IA: etapas de IA desligadas. Grade, notas, tags manuais e busca FTS continuam disponíveis.",
            );
        }
        let library_exists = state.library_dir.join("library.json").is_file()
            || state.library_dir.join("library.db").is_file();
        if library_exists {
            let _ = self.service.send(AppCommand::OpenLibrary {
                path: state.library_dir,
            });
        } else {
            let _ = self.service.send(AppCommand::CreateLibrary {
                path: state.library_dir,
                name: "Biblioteca Principal".into(),
            });
        }
        self.onboarding = None;
    }

    fn render_left_sidebar(&mut self, ctx: &egui::Context) {
        if self.sidebar_collapsed {
            return;
        }
        let theme = self.theme;
        egui::SidePanel::left("uv_sidebar")
            .default_width(248.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("PAINEL").strong().small().color(theme.colors.text_muted));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("◀")
                            .on_hover_text("Recolher barra lateral (reabra pelo botão '☰ Painel' no topo)")
                            .clicked()
                        {
                            self.sidebar_collapsed = true;
                        }
                    });
                });
                ui.add_space(4.0);
                if ui
                    .add_sized(
                        [ui.available_width(), 32.0],
                        egui::Button::new(RichText::new("➕ Adicionar Pasta...").strong())
                            .fill(theme.colors.accent),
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
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    if ui
                        .button("🔄 Atualizar Indexação")
                        .on_hover_text(
                            "Indexa novos arquivos ou incompletos, ignora os já concluídos e restaura pastas reconectadas",
                        )
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        let _ = self.service.send(AppCommand::UpdateLibraryIndex {
                            library: lib,
                            root: None,
                        });
                        self.set_toast("Atualizando indexação (arquivos novos e incompletos)...");
                    }
                    if ui
                        .button("⚡ Reindexar Tudo")
                        .on_hover_text("Reindexa todos os arquivos da biblioteca do zero")
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        self.request_confirmation(PendingConfirmation {
                            title: "Reindexar tudo".into(),
                            message: confirm_reindex_message(self.snapshot.assets.len(), None),
                            confirm_label: "Reindexar".into(),
                            action: ConfirmAction::Reindex {
                                library: lib,
                                root: None,
                            },
                        });
                    }
                });

                if !self.snapshot.roots.is_empty() {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("PASTAS ANEXADAS")
                            .small()
                            .strong()
                            .color(theme.colors.text_muted),
                    );
                    let roots = self.snapshot.roots.clone();
                    for root in roots {
                        ui.horizontal(|ui| {
                            let fname = root
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_else(|| display_clean_path(&root));
                            ui.label(format!("📁 {fname}"))
                                .on_hover_text(display_clean_path(&root));
                            if ui
                                .small_button("🔄")
                                .on_hover_text("Atualizar indexação desta pasta")
                                .clicked()
                                && let Some(lib) = self.snapshot.library_id.clone()
                            {
                                let _ = self.service.send(AppCommand::UpdateLibraryIndex {
                                    library: lib,
                                    root: Some(root.clone()),
                                });
                                self.set_toast(format!(
                                    "Atualizando indexação de {}",
                                    display_clean_path(&root)
                                ));
                            }
                            if ui
                                .small_button("⚡")
                                .on_hover_text("Reindexar esta pasta do zero")
                                .clicked()
                                && let Some(lib) = self.snapshot.library_id.clone()
                            {
                                self.request_confirmation(PendingConfirmation {
                                    title: "Reindexar pasta".into(),
                                    message: confirm_reindex_message(
                                        self.count_assets_under(&root),
                                        Some(&root),
                                    ),
                                    confirm_label: "Reindexar".into(),
                                    action: ConfirmAction::Reindex {
                                        library: lib,
                                        root: Some(root.clone()),
                                    },
                                });
                            }
                            if ui
                                .small_button("⏏")
                                .on_hover_text(
                                    "Ejetar / Remover pasta da biblioteca (mantém o cache de indexação)",
                                )
                                .clicked()
                                && let Some(lib) = self.snapshot.library_id.clone()
                            {
                                self.request_confirmation(PendingConfirmation {
                                    title: "Ejetar pasta".into(),
                                    message: confirm_remove_root_message(
                                        &root,
                                        self.count_assets_under(&root),
                                        false,
                                    ),
                                    confirm_label: "Ejetar".into(),
                                    action: ConfirmAction::RemoveRoot {
                                        library: lib,
                                        path: root.clone(),
                                        remove_assets: false,
                                    },
                                });
                            }
                        });
                    }
                }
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
                    self.request_confirmation(PendingConfirmation {
                        title: "Reprocessar IA".into(),
                        message: format!(
                            "Reprocessar IA em {} mídia(s)? OCR, fala, embeddings e rostos serão recalculados; estrelas, favoritos e tags são preservados.",
                            self.snapshot.assets.len()
                        ),
                        confirm_label: "Reprocessar".into(),
                        action: ConfirmAction::ReprocessAi,
                    });
                }

                if self.scan_progress.active && self.scan_progress.total > 0 {
                    ui.add_space(6.0);
                    let done = self.scan_progress.done;
                    let total = self.scan_progress.total;
                    let frac = (done as f32) / (total.max(1) as f32);
                    let status_txt = if self.snapshot.paused {
                        format!("⏸ Pausado {done}/{total}")
                    } else {
                        format!("Indexando {done}/{total}")
                    };
                    ui.add(egui::ProgressBar::new(frac).text(status_txt));
                    // F4.6: "etapa · N/M · X arq/s · ETA mm:ss · decorrido mm:ss"; rate and ETA
                    // read "calculando…" until a real sample window exists.
                    ui.label(
                        RichText::new(self.scan_progress.summary_line())
                            .small()
                            .color(theme.colors.text_muted),
                    );
                    if let Some(curr) = &self.scan_progress.current {
                        ui.label(RichText::new(curr).small().color(theme.colors.text_muted));
                    }
                } else if self.snapshot.heavy_progress.active {
                    ui.add_space(6.0);
                    let heavy = &self.snapshot.heavy_progress;
                    let frac = if heavy.total_assets > 0 {
                        heavy.done_assets as f32 / heavy.total_assets as f32
                    } else {
                        0.0
                    };
                    ui.add(egui::ProgressBar::new(frac).text(format!(
                        "Enriquecendo {}/{}",
                        heavy.done_assets, heavy.total_assets
                    )));
                    ui.label(
                        RichText::new(heavy.summary_line())
                            .small()
                            .color(theme.colors.text_muted),
                    );
                } else if self.snapshot.paused && !self.snapshot.roots.is_empty() {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("⏸ Indexação pausada — clique em ▶ Retomar")
                            .small()
                            .color(theme.colors.warning),
                    );
                }

                ui.separator();
                ui.label(
                    RichText::new("COLEÇÃO")
                        .small()
                        .strong()
                        .color(theme.colors.text_muted),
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
                        .color(theme.colors.text_muted),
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
                if ui
                    .selectable_label(
                        self.section == SidebarSection::CustomTags,
                        format!(
                            "🏷 Tags personalizadas ({})",
                            self.snapshot.custom_tags.len()
                        ),
                    )
                    .on_hover_text(
                        "Tags de texto livre pontuadas pelo modelo visual em toda a biblioteca, sem reindexar",
                    )
                    .clicked()
                {
                    self.section = SidebarSection::CustomTags;
                }

                ui.separator();
                ui.label(
                    RichText::new("AVALIAÇÃO")
                        .small()
                        .strong()
                        .color(theme.colors.text_muted),
                );
                if ui
                    .selectable_label(
                        self.section == SidebarSection::Review,
                        "📋 Revisão de avaliação",
                    )
                    .on_hover_text(
                        "Fila do conjunto de avaliação (F3.12): mídia, consulta e pré-rótulo de IA; a revisão grava labels.jsonl (0–3)",
                    )
                    .clicked()
                {
                    self.section = SidebarSection::Review;
                }

                ui.separator();
                ui.label(
                    RichText::new("SISTEMA")
                        .small()
                        .strong()
                        .color(theme.colors.text_muted),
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

                ui.add_space(4.0);
                let mut watch_auto = self.snapshot.runtime_settings.watch_directories_auto;
                if ui
                    .checkbox(&mut watch_auto, "👁 Monitorar pastas automaticamente")
                    .on_hover_text(
                        "Observa pastas e unidades anexadas em tempo real e indexa novos arquivos automaticamente",
                    )
                    .changed()
                {
                    self.set_watch_directories_auto(watch_auto);
                    self.set_toast(if watch_auto {
                        "Monitoramento automático de pastas ativado."
                    } else {
                        "Monitoramento automático de pastas desativado."
                    });
                }

                self.render_facets_panel(ui);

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
                if let Some(tag) = self.active_custom_tag.clone() {
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Tag personalizada: {tag}"))
                                .small()
                                .color(Color32::LIGHT_GREEN),
                        );
                        if ui
                            .small_button("✖")
                            .on_hover_text("Sair da consulta da tag personalizada")
                            .clicked()
                        {
                            self.active_custom_tag = None;
                            self.search_state = SearchResultsState::default();
                            self.custom_tag_vector_count = 0;
                            self.custom_tag_total = 0;
                        }
                    });
                }
                if let Some(source) = self.similar_to {
                    ui.separator();
                    let name = self
                        .find_asset(source)
                        .map(|asset| asset.file_name.clone())
                        .unwrap_or_else(|| format!("mídia {source}"));
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Similares a: {name}"))
                                .small()
                                .color(theme.colors.accent),
                        );
                        if ui
                            .small_button("✖")
                            .on_hover_text("Sair da busca por similares")
                            .clicked()
                        {
                            self.similar_to = None;
                            self.search_state = SearchResultsState::default();
                        }
                    });
                }
            });
    }

    /// F5.7: whole-library facet panel. Clicking a value appends its filter token to the query.
    fn render_facets_panel(&mut self, ui: &mut egui::Ui) {
        self.ensure_facets();
        if self.facets.is_empty() {
            return;
        }
        let theme = self.theme;
        let facets = self.facets.clone();
        ui.separator();
        ui.label(
            RichText::new("FACETAS (biblioteca inteira)")
                .small()
                .strong()
                .color(theme.colors.text_muted),
        )
        .on_hover_text(
            "Contagens de toda a biblioteca (não apenas da página carregada). Clique para aplicar o filtro sem digitar.",
        );

        let mut clicked: Option<FacetValue> = None;
        let groups = [
            ("🏷 Tags", facets.tags.clone(), "uv_facet_tags", true),
            (
                "👤 Pessoas",
                facets.people.clone(),
                "uv_facet_people",
                false,
            ),
            ("📅 Anos", facets.years.clone(), "uv_facet_years", false),
        ];
        for (title, values, salt, default_open) in groups {
            egui::CollapsingHeader::new(format!("{title} ({})", values.len()))
                .id_salt(salt)
                .default_open(default_open)
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt(format!("{salt}_scroll"))
                        .max_height(150.0)
                        .show(ui, |ui| {
                            for facet in &values {
                                let active = query_has_facet(&self.search_query, facet);
                                let label = format!("{} ({})", facet.label, facet.count);
                                if ui.selectable_label(active, label).clicked() {
                                    clicked = Some(facet.clone());
                                }
                            }
                        });
                });
        }
        if let Some(facet) = clicked {
            self.search_query = facet_query_after_click(&self.search_query, &facet);
            self.autocomplete_suppressed = false;
            self.trigger_search();
        }
    }

    fn render_right_inspector(&mut self, ctx: &egui::Context) {
        if self.inspector_collapsed {
            return;
        }
        let theme = self.theme;
        egui::SidePanel::right("uv_inspector")
            .default_width(320.0)
            .min_width(280.0)
            .max_width(420.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading("Inspetor");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("▶")
                            .on_hover_text("Recolher painel inspetor (reabra pelo botão 'ℹ Inspetor' no topo)")
                            .clicked()
                        {
                            self.inspector_collapsed = true;
                        }
                    });
                });
                ui.separator();

                let Some(sel_id) = self.primary_selected else {
                    ui.label(
                        RichText::new("Selecione uma foto, vídeo ou áudio na grade para inspecionar metadados, evidências de busca, tags e rostos.")
                            .color(theme.colors.text_muted),
                    );
                    return;
                };

                let Some(asset) = self.find_asset(sel_id).cloned() else {
                    return;
                };

                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.label(RichText::new(&asset.file_name).strong().size(15.0));
                    ui.add(
                        egui::Label::new(
                            RichText::new(display_clean_path(&asset.path))
                                .small()
                                .color(theme.colors.text_muted),
                        )
                        .truncate(),
                    );
                    if let Some(hover) = self.duplicate_hover_text(&asset) {
                        ui.label(
                            RichText::new("👥 Duplicata")
                                .small()
                                .strong()
                                .color(theme.colors.accent),
                        )
                        .on_hover_text(hover);
                    }
                    let duplicate_members =
                        duplicate_group_members(&self.snapshot.duplicates, asset.id);
                    if let Some((_, members)) = duplicate_members
                        && ui
                            .small_button(format!("Ver cópias exatas ({})", members.len()))
                            .clicked()
                    {
                        self.open_duplicate_group(asset.id);
                    }
                    if asset.preview_unavailable {
                        ui.label(
                            RichText::new("Sem preview: formato sem decodificador disponível")
                                .small()
                                .color(theme.colors.warning),
                        );
                    }
                    for (stage_name, stage) in asset.stages.failures() {
                        ui.label(
                            RichText::new(format!(
                                "{stage_name}: {}",
                                stage.error.as_deref().unwrap_or("falhou")
                            ))
                            .small()
                            .color(theme.colors.danger),
                        );
                    }
                    if asset.stages.has_legacy() {
                        ui.label(
                            RichText::new("IA legada não verificada")
                                .small()
                                .color(theme.colors.warning),
                        );
                    }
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
                    ui.horizontal(|ui| {
                        if ui
                            .button("🔍 Buscar similares")
                            .on_hover_text("kNN visual real a partir desta mídia (o próprio item é excluído)")
                            .clicked()
                        {
                            self.trigger_similar_search(&asset);
                        }
                        ui.label(RichText::new("Limite:").small().color(theme.colors.text_muted));
                        ui.add(
                            egui::DragValue::new(&mut self.similar_limit)
                                .range(10..=1000)
                                .speed(10.0),
                        );
                    });

                    ui.add_space(8.0);
                    // Why did it appear? (Evidence chips)
                    let moment_opt = self.search_state.hits_by_asset.get(&asset.id).cloned();
                    if let Some(moment) = moment_opt {
                        egui::Frame::group(ui.style())
                            .fill(theme.colors.surface)
                            .show(ui, |ui| {
                                ui.label(RichText::new("💡 Por que apareceu?").strong());
                                let chips = evidence_chips(&moment);
                                if chips.is_empty() {
                                    ui.label(
                                        RichText::new("Sem evidências registradas para este resultado.")
                                            .small()
                                            .color(theme.colors.text_muted),
                                    );
                                }
                                ui.horizontal_wrapped(|ui| {
                                    for chip in &chips {
                                        let color = chip.color(&theme);
                                        let label = match chip.ts_ms {
                                            Some(ts) => format!("{} {}", chip.kind.label(), format_ts_ms(ts)),
                                            None => chip.kind.label().to_owned(),
                                        };
                                        let response = ui.add(
                                            egui::Button::new(RichText::new(label).small().color(color))
                                                .fill(color.gamma_multiply(0.16))
                                                .stroke(Stroke::new(1.0_f32, color))
                                                .small(),
                                        )
                                        .on_hover_text(&chip.detail);
                                        if response.clicked() {
                                            match chip_jump(asset.kind, chip) {
                                                ChipJump::Seek(ts) => {
                                                    self.open_player_modal(&asset, Some(ts));
                                                }
                                                ChipJump::Open => {
                                                    self.open_player_modal(&asset, None);
                                                }
                                            }
                                        }
                                    }
                                });
                                if matches!(asset.kind, AssetKind::Video | AssetKind::Audio)
                                    && let Some(ts) = moment_jump_ts(&moment)
                                    && ui
                                        .small_button(format!("⏩ Ir ao momento ({})", format_ts_ms(ts)))
                                        .on_hover_text("Abrir o player no instante da evidência")
                                        .clicked()
                                {
                                    self.open_player_modal(&asset, Some(ts));
                                }
                            });
                        ui.add_space(6.0);
                    }

                    self.render_eval_feedback(ui, &asset);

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
                                self.set_rating_many(vec![asset.id], next);
                            }
                        }
                        let fav_txt = if asset.favorite { "⭐ Favorito" } else { "☆ Favoritar" };
                        if ui.button(fav_txt).clicked() {
                            self.toggle_favorite_many(vec![asset.id]);
                        }
                    });

                    // AI Caption if available
                    if let Some(caption) = &asset.ai_caption {
                        ui.add_space(6.0);
                        egui::Frame::group(ui.style())
                            .fill(theme.colors.surface)
                            .inner_margin(8.0)
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("🤖 Legenda IA")
                                        .strong()
                                        .color(theme.colors.accent),
                                );
                                ui.label(RichText::new(caption).italics().small());
                            });
                    }

                    // AI Tags if available (F5.8: remove, correct or promote each one)
                    if !asset.ai_tags.is_empty() {
                        ui.add_space(6.0);
                        ui.label(RichText::new("🏷 Tags IA (evidência):").strong().small());
                        ui.label(
                            RichText::new(
                                "Clique no nome para filtrar. ✎ corrige o texto, ⬆ promove a manual (uma reindexação não apaga o manual) e ✖ remove só esta tag.",
                            )
                            .small()
                            .color(theme.colors.text_muted),
                        );
                        let editing = self
                            .ai_tag_edit
                            .clone()
                            .filter(|edit| edit.asset == asset.id);
                        let mut start_edit: Option<AiTagEdit> = None;
                        let mut cancel_edit = false;
                        let mut command: Option<AppCommand> = None;
                        let mut filter_tag: Option<String> = None;
                        for tag in &asset.ai_tags {
                                let is_editing = editing
                                    .as_ref()
                                    .is_some_and(|edit| edit.original.eq_ignore_ascii_case(tag));
                                if is_editing {
                                    let mut draft = editing
                                        .as_ref()
                                        .map_or_else(|| tag.clone(), |edit| edit.draft.clone());
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut draft)
                                            .hint_text("Tag corrigida...")
                                            .desired_width(120.0),
                                    );
                                    let enter = resp.lost_focus()
                                        && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                    let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
                                    match inline_edit_outcome(enter, escape, &draft) {
                                        InlineEditOutcome::Commit(name) => {
                                            command = Some(AppCommand::RenameAiTag {
                                                asset: asset.id,
                                                from: tag.clone(),
                                                to: name,
                                            });
                                            cancel_edit = true;
                                        }
                                        InlineEditOutcome::Cancel => cancel_edit = true,
                                        InlineEditOutcome::KeepEditing => {
                                            if let Some(edit) = &mut self.ai_tag_edit {
                                                edit.draft = draft;
                                            }
                                        }
                                    }
                                } else {
                                    ui.horizontal(|ui| {
                                        let tag_width = (ui.available_width() - 92.0).max(60.0);
                                        let tag_resp = ui
                                            .add_sized(
                                                [tag_width, 18.0],
                                                egui::Label::new(
                                                    RichText::new(format!("#{tag}"))
                                                        .small()
                                                        .color(theme.colors.accent),
                                                )
                                                .truncate()
                                                .sense(egui::Sense::click()),
                                            )
                                            .on_hover_text(format!(
                                                "Filtrar busca por esta tag IA\n{tag}"
                                            ));
                                        if tag_resp.clicked() {
                                            filter_tag = Some(tag.clone());
                                        }
                                        if ui
                                            .small_button("✎")
                                            .on_hover_text("Corrigir (renomear) esta tag de IA")
                                            .clicked()
                                        {
                                            start_edit = Some(AiTagEdit {
                                                asset: asset.id,
                                                original: tag.clone(),
                                                draft: tag.clone(),
                                            });
                                        }
                                        if ui
                                            .small_button("⬆")
                                            .on_hover_text(
                                                "Promover a tag manual: passa a ser sua e sobrevive à reindexação",
                                            )
                                            .clicked()
                                        {
                                            command = Some(AppCommand::PromoteAiTag {
                                                asset: asset.id,
                                                tag: tag.clone(),
                                            });
                                        }
                                        if ui
                                            .small_button("✖")
                                            .on_hover_text("Remover esta tag de IA")
                                            .clicked()
                                        {
                                            command = Some(AppCommand::RemoveAiTag {
                                                asset: asset.id,
                                                tag: tag.clone(),
                                            });
                                        }
                                    });
                                }
                            }
                        if cancel_edit {
                            self.ai_tag_edit = None;
                        }
                        if let Some(edit) = start_edit {
                            self.ai_tag_edit = Some(edit);
                        }
                        if let Some(tag) = filter_tag {
                            self.search_query = tag;
                            self.trigger_search();
                        }
                        if let Some(command) = command {
                            let _ = self.service.send(command);
                            self.ai_tag_edit = None;
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("Metadados & EXIF").strong());
                    ui.label(format!("Tamanho: {}", format_file_size(asset.file_size_bytes)));
                    if let Some(cap) = asset.captured_at_ms {
                        ui.label(format!("Data de captura: {}", format_unix_timestamp_ms(cap)));
                    }
                    ui.label(format!("Data de modificação: {}", format_unix_timestamp_ms(asset.modified_at_ms)));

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
                        ui.label(RichText::new(format!("Hash xxh3: {short}…")).small().color(theme.colors.text_muted));
                    }

                    // Scenes if present
                    if !asset.scenes.is_empty() {
                        ui.separator();
                        ui.label(RichText::new("🎬 Cenas Detectadas").strong());
                        for (i, sc) in asset.scenes.iter().enumerate() {
                            let time_str = format!("{}-{}", format_ts_ms(sc.start_ms), format_ts_ms(sc.end_ms));
                            let cap_str = sc.caption.as_deref().unwrap_or("");
                            let label = if cap_str.is_empty() {
                                format!("Cena {} [{}]", i + 1, time_str)
                            } else {
                                format!("Cena {} [{}] — {}", i + 1, time_str, cap_str)
                            };
                            if ui.selectable_label(false, format!("⏩ {label}")).clicked() {
                                let jump = sc.rep_ts_ms.unwrap_or(sc.start_ms);
                                self.open_player_modal(&asset, Some(jump));
                            }
                        }
                    }

                    ui.separator();
                    ui.label(RichText::new("Tags").strong());
                    let mut remove_manual: Option<TagId> = None;
                    ui.horizontal_wrapped(|ui| {
                        for tid in &asset.tags {
                            if let Some(tname) = self.snapshot.tags.get(tid) {
                                ui.horizontal(|ui| {
                                    let tag_width = (ui.available_width() - 30.0).max(60.0);
                                    ui.add_sized(
                                        [tag_width, 18.0],
                                        egui::Label::new(
                                            RichText::new(format!("#{tname}"))
                                                .small()
                                                .background_color(theme.colors.selection),
                                        )
                                        .truncate(),
                                    );
                                    if ui
                                        .small_button("✖")
                                        .on_hover_text("Remover esta tag manual")
                                        .clicked()
                                    {
                                        remove_manual = Some(*tid);
                                    }
                                });
                            }
                        }
                    });
                    if let Some(tid) = remove_manual {
                        self.remove_tag_many(vec![asset.id], tid);
                    }
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.tag_draft)
                                .hint_text("Nova tag...")
                                .desired_width(170.0),
                        );
                        if ui.button("➕ Tag").clicked() && !self.tag_draft.trim().is_empty() {
                            let tag_name = self.tag_draft.trim().to_owned();
                            self.add_tag_by_name_many(vec![asset.id], &tag_name);
                            self.tag_draft.clear();
                        }
                    });

                    ui.separator();
                    ui.label(RichText::new("Rostos Detectados").strong());
                    if asset.face_entries.is_empty() {
                        ui.label(RichText::new("Nenhum rosto detectado neste item.").small().color(theme.colors.text_muted));
                    } else {
                        let asset_thumb = asset
                            .thumb_1024_path
                            .as_deref()
                            .or(asset.thumb_256_path.as_deref());
                        for face in &asset.face_entries {
                            let pid = face.person_id.unwrap_or(0);
                            let current_name = face
                                .person_id
                                .and_then(|id| self.snapshot.people_names.get(&id))
                                .cloned()
                                .unwrap_or_else(|| "Sem nome / Desconhecida".to_string());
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
                                        theme.colors.surface_hover,
                                    );
                                }

                                if face.locked_person {
                                    ui.label(RichText::new("🔒").small().color(theme.colors.warning))
                                        .on_hover_text("Pessoa fixada manualmente");
                                }

                                egui::ComboBox::from_id_salt(format!("reassign_face_{}", face.face_id))
                                    .selected_text(RichText::new(&current_name).small())
                                    .width(110.0)
                                    .show_ui(ui, |ui| {
                                        for p in &self.snapshot.people {
                                            let is_cur = face.person_id == Some(p.person_id);
                                            if ui.selectable_label(is_cur, &p.name).clicked() {
                                                let _ = self.service.send(AppCommand::AssignFaceToPerson {
                                                    face: face.face_id,
                                                    target_person: Some(p.person_id),
                                                });
                                            }
                                        }
                                    });

                                if ui
                                    .small_button("Separar")
                                    .on_hover_text("Separar este rosto em uma nova pessoa independente")
                                    .clicked()
                                {
                                    let _ = self.service.send(AppCommand::AssignFaceToPerson {
                                        face: face.face_id,
                                        target_person: None,
                                    });
                                }

                                if ui
                                    .small_button("✖")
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
                                .color(theme.colors.text_muted),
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
                                .color(theme.colors.text_muted),
                        );
                    } else {
                        egui::Frame::group(ui.style())
                            .fill(theme.colors.bg)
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
                                .color(theme.colors.success),
                        );
                    }
                });
            });
    }

    fn render_bottom_bar(&mut self, ctx: &egui::Context) {
        let theme = self.theme;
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
                        ui.label(RichText::new(msg).small().color(theme.colors.accent));
                    }
                });
            });
    }

    fn render_central(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            if self.sidebar_collapsed
                || (self.inspector_collapsed && self.primary_selected.is_some())
            {
                ui.horizontal(|ui| {
                    if self.sidebar_collapsed
                        && ui
                            .small_button("▶ Expandir Painel")
                            .on_hover_text("Reabrir barra lateral esquerda")
                            .clicked()
                    {
                        self.sidebar_collapsed = false;
                    }
                    if self.inspector_collapsed
                        && self.primary_selected.is_some()
                        && ui
                            .small_button("◀ Expandir Inspetor")
                            .on_hover_text("Reabrir painel inspetor à direita")
                            .clicked()
                    {
                        self.inspector_collapsed = false;
                    }
                });
                ui.add_space(2.0);
            }

            match self.section {
                SidebarSection::Library
                | SidebarSection::Photos
                | SidebarSection::Videos
                | SidebarSection::Audios
                | SidebarSection::Favorites => self.render_virtual_grid(ctx, ui),
                SidebarSection::People => self.render_people_view(ui),
                SidebarSection::Duplicates => self.render_duplicates_view(ui),
                SidebarSection::SmartFolders => self.render_smart_folders_view(ui),
                SidebarSection::CustomTags => self.render_custom_tags_view(ui),
                SidebarSection::Review => self.render_review_view(ctx, ui),
                SidebarSection::Volumes => self.render_volumes_view(ui),
                SidebarSection::Settings => self.render_settings_view(ui),
            }
        });
    }

    /// Applies a click on a card body to the selection model.
    fn select_asset_at(
        &mut self,
        asset: &CatalogAsset,
        flat_idx: usize,
        items: &[CatalogAsset],
        ctrl: bool,
        shift: bool,
    ) {
        self.type_ahead.clear();
        if shift && !items.is_empty() {
            let anchor = self
                .selection_anchor
                .unwrap_or(flat_idx)
                .min(items.len().saturating_sub(1));
            let (lo, hi) = if anchor <= flat_idx {
                (anchor, flat_idx)
            } else {
                (flat_idx, anchor)
            };
            self.selected_assets.clear();
            for item in &items[lo..=hi.min(items.len() - 1)] {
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

    /// Overlay action: toggles the card in the selection without opening it.
    fn toggle_asset_selection(&mut self, asset: &CatalogAsset, flat_idx: usize) {
        self.type_ahead.clear();
        if !self.selected_assets.remove(&asset.id) {
            self.selected_assets.insert(asset.id);
        }
        self.selection_anchor = Some(flat_idx);
        self.primary_selected = Some(asset.id);
    }

    /// F6.13/F6.22.2: small always-visible badge for an exact duplicate or a canonical with copies.
    fn paint_duplicate_badge(
        &self,
        ui: &egui::Ui,
        image_rect: egui::Rect,
        asset: &CatalogAsset,
        theme: &ThemeTokens,
    ) {
        let (label, hover) = if let Some(hover) = self.duplicate_hover_text(asset) {
            ("Duplicata".to_owned(), hover)
        } else if let Some((canonical, members)) =
            duplicate_group_members(&self.snapshot.duplicates, asset.id)
        {
            if asset.id != canonical {
                return;
            }
            (
                format!("{} cópias", members.len()),
                format!(
                    "{} cópias exatas; abra o inspetor ou o menu de contexto para vê-las",
                    members.len()
                ),
            )
        } else {
            return;
        };
        let badge = egui::Rect::from_min_size(
            image_rect.left_bottom() + egui::vec2(6.0, -19.0),
            egui::vec2(76.0, 15.0),
        );
        ui.painter()
            .rect_filled(badge, CornerRadius::same(4), Color32::from_black_alpha(180));
        ui.painter().text(
            badge.center(),
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(9.0),
            theme.colors.text,
        );
        ui.interact(
            badge,
            ui.id().with(("uv_dup_badge", asset.id)),
            egui::Sense::hover(),
        )
        .on_hover_text(hover);
    }

    /// Paints the hover overlay and returns the action rectangles in screen coordinates.
    ///
    /// Actions are painted only while the card is hovered (or selected), and the overlay never
    /// changes layout, so moving the pointer onto a button does not make the card flicker.
    fn paint_card_overlay(
        &self,
        ui: &egui::Ui,
        image_rect: egui::Rect,
        asset: &CatalogAsset,
        selected: bool,
        theme: &ThemeTokens,
    ) -> (Option<egui::Rect>, Option<egui::Rect>) {
        let hovered = ui.rect_contains_pointer(image_rect);
        if !hovered && !selected {
            return (None, None);
        }
        let radius = theme.radii.card();
        if hovered {
            ui.painter()
                .rect_filled(image_rect, radius, Color32::from_black_alpha(70));
        }

        let button = (image_rect.width() * 0.16).clamp(18.0, 28.0);
        let pad = theme.spacing.xs;
        let button_radius = CornerRadius::same((button * 0.5).round() as u8);
        let favorite_rect = egui::Rect::from_min_size(
            egui::pos2(image_rect.right() - pad - button, image_rect.top() + pad),
            Vec2::splat(button),
        );
        let select_rect = egui::Rect::from_min_size(
            egui::pos2(image_rect.left() + pad, image_rect.top() + pad),
            Vec2::splat(button),
        );

        let favorite_hovered = ui.rect_contains_pointer(favorite_rect);
        let select_hovered = ui.rect_contains_pointer(select_rect);
        ui.painter().rect_filled(
            favorite_rect,
            button_radius,
            if favorite_hovered {
                theme.colors.surface_hover
            } else {
                Color32::from_black_alpha(150)
            },
        );
        ui.painter().rect_filled(
            select_rect,
            button_radius,
            if select_hovered {
                theme.colors.surface_hover
            } else {
                Color32::from_black_alpha(150)
            },
        );
        paint_icon(
            ui.painter(),
            favorite_rect.shrink(button * 0.27),
            IconKind::Heart,
            if asset.favorite {
                theme.colors.warning
            } else {
                theme.colors.text
            },
            asset.favorite,
        );
        paint_icon(
            ui.painter(),
            select_rect.shrink(button * 0.27),
            IconKind::Check,
            if selected {
                theme.colors.accent
            } else {
                theme.colors.text
            },
            selected,
        );

        (Some(favorite_rect), Some(select_rect))
    }

    /// Mirrors the asset-id selection into the index-based [`SelectionState`] used by navigation.
    fn nav_selection_from(&self, items: &[CatalogAsset]) -> SelectionState {
        let mut nav = SelectionState::default();
        for (index, asset) in items.iter().enumerate() {
            if self.selected_assets.contains(&asset.id) {
                nav.selected.insert(index);
            }
            if self.primary_selected == Some(asset.id) {
                nav.focused = Some(index);
            }
        }
        nav.anchor = self.selection_anchor.filter(|index| *index < items.len());
        if nav.focused.is_none() {
            nav.focused = nav.anchor;
        }
        nav
    }

    /// Writes the index-based selection back into the asset-id state used by the views.
    fn apply_nav_selection(&mut self, nav: &SelectionState, items: &[CatalogAsset]) {
        self.selected_assets.clear();
        for index in &nav.selected {
            if let Some(asset) = items.get(*index) {
                self.selected_assets.insert(asset.id);
            }
        }
        self.primary_selected = nav
            .focused
            .and_then(|index| items.get(index))
            .map(|asset| asset.id);
        self.selection_anchor = nav.anchor;
    }

    /// Builds a layout whose columns/row pitch match the rendered grid exactly.
    fn nav_layout(
        &self,
        cols: usize,
        cell_width: f32,
        row_pitch: f32,
        viewport_height: f32,
    ) -> GridLayout {
        let gap = 10.0_f32;
        let cell_width = cell_width.max(1.0);
        let metrics = GridMetrics {
            cell_width,
            cell_height: (row_pitch - gap).max(1.0),
            gap,
        };
        // Force `columns()` to the rendered column count.
        let viewport_width = cols as f32 * (cell_width + gap) + gap;
        GridLayout::with_metrics(viewport_width, viewport_height.max(1.0), metrics)
    }

    /// Queues a one-frame absolute scroll offset that keeps `index` visible.
    fn queue_scroll_to_index(
        &mut self,
        index: usize,
        cols: usize,
        row_pitch: f32,
        viewport_height: f32,
        item_count: usize,
    ) {
        if cols == 0 || item_count == 0 {
            return;
        }
        let rows = item_count.div_ceil(cols);
        let max_offset = (rows as f32 * row_pitch - viewport_height).max(0.0);
        let row = index / cols;
        self.pending_scroll_offset = Some((row as f32 * row_pitch).clamp(0.0, max_offset));
    }

    /// F5.3: full keyboard navigation for the grid (skipped while a text field has focus).
    fn handle_grid_keys(
        &mut self,
        ctx: &egui::Context,
        items: &[CatalogAsset],
        cols: usize,
        cell_width: f32,
        row_pitch: f32,
        viewport_height: f32,
    ) {
        if items.is_empty()
            || self.player_modal.is_some()
            || self.palette.open
            || self.confirmation.is_some()
        {
            return;
        }
        // Never steal keys from a focused text field (search, palette, drafts...).
        if text_field_has_focus(ctx) {
            return;
        }

        let (shift, ctrl, alt) = ctx.input(|input| {
            (
                input.modifiers.shift,
                input.modifiers.ctrl || input.modifiers.command,
                input.modifiers.alt,
            )
        });
        let nav_key = ctx.input(|input| {
            if input.key_pressed(egui::Key::ArrowLeft) {
                Some(NavKey::Left)
            } else if input.key_pressed(egui::Key::ArrowRight) {
                Some(NavKey::Right)
            } else if input.key_pressed(egui::Key::ArrowUp) {
                Some(NavKey::Up)
            } else if input.key_pressed(egui::Key::ArrowDown) {
                Some(NavKey::Down)
            } else if input.key_pressed(egui::Key::Home) {
                Some(NavKey::Home)
            } else if input.key_pressed(egui::Key::End) {
                Some(NavKey::End)
            } else if input.key_pressed(egui::Key::PageUp) {
                Some(NavKey::PageUp)
            } else if input.key_pressed(egui::Key::PageDown) {
                Some(NavKey::PageDown)
            } else {
                None
            }
        });

        let mut nav = self.nav_selection_from(items);
        let mut layout = self.nav_layout(cols, cell_width, row_pitch, viewport_height);

        if let Some(key) = nav_key {
            let outcome = apply_grid_key(
                GridKey::Navigate(key),
                &mut nav,
                &mut layout,
                items.len(),
                shift,
                ctrl && !shift,
            );
            if let GridKeyOutcome::Navigated(index) = outcome {
                self.queue_scroll_to_index(index, cols, row_pitch, viewport_height, items.len());
                self.apply_nav_selection(&nav, items);
            }
            return;
        }

        if ctrl && !alt && ctx.input(|input| input.key_pressed(egui::Key::A)) {
            apply_grid_key(
                GridKey::SelectAll,
                &mut nav,
                &mut layout,
                items.len(),
                false,
                false,
            );
            self.apply_nav_selection(&nav, items);
            return;
        }

        if ctx.input(|input| {
            input.key_pressed(egui::Key::Enter) || input.key_pressed(egui::Key::Space)
        }) {
            if let GridKeyOutcome::Open(index) = apply_grid_key(
                GridKey::Open,
                &mut nav,
                &mut layout,
                items.len(),
                false,
                false,
            ) && let Some(asset) = items.get(index)
            {
                let jump = self
                    .search_state
                    .hits_by_asset
                    .get(&asset.id)
                    .and_then(|moment| moment.start_ms);
                self.open_player_modal(asset, jump);
            }
            return;
        }

        if !ctrl && !alt && ctx.input(|input| input.key_pressed(egui::Key::F)) {
            if let GridKeyOutcome::Favorite(index) = apply_grid_key(
                GridKey::Favorite,
                &mut nav,
                &mut layout,
                items.len(),
                false,
                false,
            ) && let Some(asset) = items.get(index)
            {
                self.toggle_favorite_many(vec![asset.id]);
            }
            return;
        }

        if !ctrl && !alt {
            let digit = ctx.input(|input| {
                [
                    (egui::Key::Num0, '0'),
                    (egui::Key::Num1, '1'),
                    (egui::Key::Num2, '2'),
                    (egui::Key::Num3, '3'),
                    (egui::Key::Num4, '4'),
                    (egui::Key::Num5, '5'),
                ]
                .into_iter()
                .find_map(|(key, digit)| input.key_pressed(key).then_some(digit))
            });
            if let Some(digit) = digit
                && let Some(rating) = digit_rating(digit)
                && let GridKeyOutcome::Rating(index, rating) = apply_grid_key(
                    GridKey::Rating(rating),
                    &mut nav,
                    &mut layout,
                    items.len(),
                    false,
                    false,
                )
                && let Some(asset) = items.get(index)
            {
                self.set_rating_many(vec![asset.id], i32::from(rating));
                return;
            }
        }

        // Type-ahead: printable text, 800 ms window, matched against the file names.
        if !ctrl && !alt {
            let texts = ctx.input(|input| {
                input
                    .events
                    .iter()
                    .filter_map(|event| match event {
                        egui::Event::Text(text) => Some(text.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            });
            let mut typed = false;
            for text in texts {
                for character in text.chars() {
                    if character.is_control() || character.is_whitespace() {
                        continue;
                    }
                    self.type_ahead.push(character, Instant::now());
                    typed = true;
                }
            }
            if typed && !self.type_ahead.buffer().is_empty() {
                let labels: Vec<&str> =
                    items.iter().map(|asset| asset.file_name.as_str()).collect();
                if let Some(index) =
                    type_ahead_jump(&labels, self.type_ahead.buffer(), &mut nav, &mut layout)
                {
                    self.queue_scroll_to_index(
                        index,
                        cols,
                        row_pitch,
                        viewport_height,
                        items.len(),
                    );
                    self.apply_nav_selection(&nav, items);
                }
            }
        }
    }

    /// F5.4: batch action bar for a real multi-selection.
    fn render_batch_bar(&mut self, ui: &mut egui::Ui) {
        let theme = self.theme;
        let ids: Vec<AssetId> = self.selected_assets.iter().copied().collect();
        let count = ids.len();
        let tags: Vec<(TagId, String)> = {
            let mut tags: Vec<(TagId, String)> = self
                .snapshot
                .tags
                .iter()
                .map(|(id, name)| (*id, name.clone()))
                .collect();
            tags.sort_by_key(|a| a.1.to_lowercase());
            tags
        };
        egui::Frame::group(ui.style())
            .fill(theme.colors.surface)
            .stroke(Stroke::new(1.5_f32, theme.colors.accent))
            .corner_radius(theme.radii.card())
            .inner_margin(theme.spacing.sm)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("🗂 {count} selecionados"))
                            .strong()
                            .color(theme.colors.accent),
                    );
                    ui.separator();
                    if ui
                        .button("⭐ Favoritar")
                        .on_hover_text("Marcar todas as mídias selecionadas como favoritas")
                        .clicked()
                    {
                        self.set_favorite_many(ids.clone(), true);
                    }
                    if ui
                        .button("☆ Desfavoritar")
                        .on_hover_text("Desmarcar todas as mídias selecionadas como favoritas")
                        .clicked()
                    {
                        self.set_favorite_many(ids.clone(), false);
                    }
                    ui.separator();
                    ui.label(RichText::new("Nota:").small().color(theme.colors.text_muted));
                    for rating in 0..=5 {
                        if ui
                            .small_button(if rating == 0 {
                                "0".to_owned()
                            } else {
                                format!("{rating}★")
                            })
                            .on_hover_text(format!("Aplicar nota {rating} a todas as mídias selecionadas"))
                            .clicked()
                        {
                            self.set_rating_many(ids.clone(), rating);
                        }
                    }
                    ui.separator();
                    egui::ComboBox::from_id_salt("uv_batch_tag_combo")
                        .selected_text("🏷 Aplicar tag...")
                        .show_ui(ui, |ui| {
                            for (tag, name) in &tags {
                                if ui.selectable_label(false, format!("#{name}")).clicked() {
                                    self.add_tag_many(ids.clone(), *tag);
                                }
                            }
                        });
                    egui::ComboBox::from_id_salt("uv_batch_untag_combo")
                        .selected_text("🚫 Remover tag...")
                        .show_ui(ui, |ui| {
                            for (tag, name) in &tags {
                                if ui.selectable_label(false, format!("#{name}")).clicked() {
                                    self.remove_tag_many(ids.clone(), *tag);
                                }
                            }
                        });
                    ui.add(
                        egui::TextEdit::singleline(&mut self.batch_tag_draft)
                            .hint_text("Nova tag em lote...")
                            .desired_width(140.0),
                    );
                    if ui.small_button("➕").clicked() && !self.batch_tag_draft.trim().is_empty() {
                        let name = self.batch_tag_draft.trim().to_owned();
                        self.add_tag_by_name_many(ids.clone(), &name);
                        self.batch_tag_draft.clear();
                    }
                    if !self.search_state.query.trim().is_empty() && self.snapshot.paging_active {
                        ui.separator();
                        ui.label(
                            RichText::new("Busca:")
                                .small()
                                .color(theme.colors.text_muted),
                        );
                        if ui
                            .button("Relevante")
                            .on_hover_text("Marcar todas as mídias selecionadas como relevantes para a busca atual")
                            .clicked()
                        {
                            self.batch_eval_feedback(&ids, EvalFeedbackVerdict::Relevant);
                        }
                        if ui
                            .button("Irrelevante")
                            .on_hover_text("Marcar todas as mídias selecionadas como irrelevantes para a busca atual")
                            .clicked()
                        {
                            self.batch_eval_feedback(&ids, EvalFeedbackVerdict::Irrelevant);
                        }
                        let query_norm = normalize_ptbr(self.search_state.query.trim());
                        if self
                            .last_feedback_batch_undo
                            .as_ref()
                            .is_some_and(|undo| undo.query_norm == query_norm)
                            && ui.small_button("Desfazer avaliação").clicked()
                        {
                            self.undo_feedback_batch();
                        }
                    }
                    ui.separator();
                    if ui
                        .button("📄 Exportar XMP")
                        .on_hover_text(
                            "Escreve um sidecar .xmp ao lado de cada mídia selecionada (nunca altera o original e nunca sobrescreve um sidecar de outra ferramenta)",
                        )
                        .clicked()
                    {
                        let _ = self.service.send(AppCommand::ExportXmp { assets: ids.clone() });
                    }
                    if ui
                        .button("🗑 Remover do catálogo")
                        .on_hover_text("Remove as entradas do catálogo; os arquivos originais NÃO são apagados")
                        .clicked()
                        && BatchAction::RemoveFromCatalog.is_destructive()
                    {
                        self.remove_assets_with_confirmation(ids.clone());
                    }
                    if ui
                        .small_button("✖ Limpar seleção")
                        .on_hover_text("Desmarcar todas as mídias")
                        .clicked()
                    {
                        self.selected_assets.clear();
                        self.primary_selected = None;
                        self.selection_anchor = None;
                    }
                });
            });
    }

    /// F5.4: context menu opened by right-clicking a card or list row.
    fn render_card_context_menu(&mut self, ctx: &egui::Context) {
        let Some(menu) = self.context_menu.clone() else {
            return;
        };
        let Some(asset) = self.find_asset(menu.asset).cloned() else {
            self.context_menu = None;
            return;
        };
        let theme = self.theme;
        let mut tags: Vec<(TagId, String)> = self
            .snapshot
            .tags
            .iter()
            .map(|(id, name)| (*id, name.clone()))
            .collect();
        tags.sort_by_key(|a| a.1.to_lowercase());
        let mut action: Option<CardMenuAction> = None;
        let area = egui::Area::new(egui::Id::new("uv_card_context_menu"))
            .order(egui::Order::Foreground)
            .fixed_pos(menu.pos)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.set_min_width(250.0);
                    ui.label(RichText::new(&asset.file_name).strong().small());
                    ui.separator();
                    if ui.button("🔍 Abrir").clicked() {
                        action = Some(CardMenuAction::Open);
                    }
                    let favorite_label = if asset.favorite {
                        "⭐ Desfavoritar"
                    } else {
                        "☆ Favoritar"
                    };
                    if ui.button(favorite_label).clicked() {
                        action = Some(CardMenuAction::ToggleFavorite);
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Nota:").small());
                        for rating in 0..=5 {
                            let label = if rating == 0 {
                                "0".to_owned()
                            } else {
                                format!("{rating}★")
                            };
                            if ui.selectable_label(asset.rating == rating, label).clicked() {
                                action = Some(CardMenuAction::SetRating(rating));
                            }
                        }
                    });
                    ui.separator();
                    ui.menu_button("🏷 Adicionar tag", |ui| {
                        if tags.is_empty() {
                            ui.label(
                                RichText::new("Nenhuma tag no catálogo")
                                    .small()
                                    .color(theme.colors.text_muted),
                            );
                        }
                        for (tag, name) in &tags {
                            if ui.selectable_label(false, format!("#{name}")).clicked() {
                                action = Some(CardMenuAction::AddTag(*tag));
                                ui.close_menu();
                            }
                        }
                    });
                    ui.menu_button("🚫 Remover tag", |ui| {
                        let mut asset_tags: Vec<(TagId, String)> = asset
                            .tags
                            .iter()
                            .filter_map(|tag| {
                                self.snapshot.tags.get(tag).map(|name| (*tag, name.clone()))
                            })
                            .collect();
                        asset_tags.sort_by_key(|a| a.1.to_lowercase());
                        if asset_tags.is_empty() {
                            ui.label(
                                RichText::new("A mídia não tem tags")
                                    .small()
                                    .color(theme.colors.text_muted),
                            );
                        }
                        for (tag, name) in &asset_tags {
                            if ui.selectable_label(false, format!("#{name}")).clicked() {
                                action = Some(CardMenuAction::RemoveTag(*tag));
                                ui.close_menu();
                            }
                        }
                    });
                    ui.separator();
                    if ui.button("🔎 Buscar similares").clicked() {
                        action = Some(CardMenuAction::SearchSimilar);
                    }
                    if let Some((_, members)) =
                        duplicate_group_members(&self.snapshot.duplicates, asset.id)
                        && ui
                            .button(format!("Ver cópias exatas ({})", members.len()))
                            .clicked()
                    {
                        action = Some(CardMenuAction::ShowDuplicateGroup);
                    }
                    if ui.button("📁 Revelar no Explorer").clicked() {
                        action = Some(CardMenuAction::RevealInExplorer);
                    }
                    if ui.button("📋 Copiar caminho").clicked() {
                        action = Some(CardMenuAction::CopyPath);
                    }
                    ui.separator();
                    if ui.button("🗑 Remover do catálogo...").clicked() {
                        action = Some(CardMenuAction::RemoveFromCatalog);
                    }
                });
            });
        let mut close =
            ctx.input(|input| input.pointer.any_click()) && !area.response.contains_pointer();
        if let Some(action) = action {
            close = true;
            self.apply_card_menu_action(&asset, action, ctx);
        }
        if close {
            self.context_menu = None;
        }
    }

    fn apply_card_menu_action(
        &mut self,
        asset: &CatalogAsset,
        action: CardMenuAction,
        ctx: &egui::Context,
    ) {
        match action {
            CardMenuAction::Open => {
                let jump = self
                    .search_state
                    .hits_by_asset
                    .get(&asset.id)
                    .and_then(|moment| moment.start_ms);
                self.open_player_modal(asset, jump);
            }
            CardMenuAction::ToggleFavorite => self.toggle_favorite_many(vec![asset.id]),
            CardMenuAction::SetRating(rating) => self.set_rating_many(vec![asset.id], rating),
            CardMenuAction::AddTag(tag) => self.add_tag_many(vec![asset.id], tag),
            CardMenuAction::RemoveTag(tag) => self.remove_tag_many(vec![asset.id], tag),
            CardMenuAction::SearchSimilar => self.trigger_similar_search(asset),
            CardMenuAction::ShowDuplicateGroup => self.open_duplicate_group(asset.id),
            CardMenuAction::RevealInExplorer => {
                let _ = self.service.show_in_explorer(&asset.path);
                self.notify(
                    NotificationSeverity::Info,
                    format!("Abrindo {} no Explorer.", asset.file_name),
                );
            }
            CardMenuAction::CopyPath => {
                let path = display_clean_path(&asset.path);
                ctx.copy_text(path.clone());
                self.notify(
                    NotificationSeverity::Info,
                    format!("Caminho copiado: {path}"),
                );
            }
            CardMenuAction::RemoveFromCatalog => {
                self.remove_assets_with_confirmation(vec![asset.id]);
            }
        }
    }

    /// F5.5: toast stack (bottom-right) plus the bounded history window.
    fn render_notifications(&mut self, ctx: &egui::Context) {
        let theme = self.theme;
        let toasts: Vec<Notification> = self
            .notifications
            .active_toasts(3)
            .into_iter()
            .cloned()
            .collect();
        let mut dismiss: Option<u64> = None;
        let mut undo: Option<u64> = None;
        for (index, notification) in toasts.iter().enumerate() {
            let offset = 44.0 + index as f32 * 76.0;
            egui::Area::new(egui::Id::new(("uv_notification_toast", notification.id)))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -offset])
                .show(ctx, |ui| {
                    egui::Frame::group(ui.style())
                        .fill(theme.colors.surface)
                        .stroke(Stroke::new(1.5_f32, notification.severity.color(&theme)))
                        .corner_radius(theme.radii.card())
                        .inner_margin(theme.spacing.sm)
                        .show(ui, |ui| {
                            ui.set_max_width(380.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(notification.severity.icon())
                                        .color(notification.severity.color(&theme)),
                                );
                                ui.label(RichText::new(&notification.message).small());
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button("✖")
                                            .on_hover_text("Dispensar esta notificação")
                                            .clicked()
                                        {
                                            dismiss = Some(notification.id);
                                        }
                                    },
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{} · {}",
                                        notification.severity.label(),
                                        format_notification_time(notification.at_ms)
                                    ))
                                    .small()
                                    .color(theme.colors.text_muted),
                                );
                                if notification.undo.is_some()
                                    && ui
                                        .small_button("↶ Desfazer")
                                        .on_hover_text("Desfazer esta ação")
                                        .clicked()
                                {
                                    undo = Some(notification.id);
                                }
                            });
                        });
                });
        }
        if let Some(id) = dismiss {
            self.notifications.dismiss(id);
        }
        if let Some(id) = undo
            && let Some(action) = self.notifications.undo_for(id)
        {
            self.apply_undo(action);
        }

        if !self.show_notifications {
            return;
        }
        let entries: Vec<Notification> = self.notifications.history().cloned().collect();
        let undo_depth = self.notifications.undo_depth();
        let mut open = true;
        let mut undo_last = false;
        egui::Window::new("🔔 Notificações")
            .open(&mut open)
            .default_width(480.0)
            .max_height(460.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} notificação(ões) · {} ação(ões) desfazível(is) · histórico máx. {}",
                            entries.len(),
                            undo_depth,
                            NOTIFICATION_HISTORY_LIMIT
                        ))
                        .small()
                        .color(theme.colors.text_muted),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("↶ Desfazer última (Ctrl+Z)").clicked() {
                            undo_last = true;
                        }
                    });
                });
                ui.separator();
                if entries.is_empty() {
                    ui.label("Nenhuma notificação nesta sessão.");
                }
                egui::ScrollArea::vertical()
                    .max_height(360.0)
                    .show(ui, |ui| {
                        for entry in &entries {
                            egui::Frame::group(ui.style())
                                .fill(theme.colors.surface)
                                .inner_margin(theme.spacing.sm)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(entry.severity.icon())
                                                .color(entry.severity.color(&theme)),
                                        );
                                        ui.label(RichText::new(&entry.message).small());
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "{} · {}",
                                                entry.severity.label(),
                                                format_notification_time(entry.at_ms)
                                            ))
                                            .small()
                                            .color(theme.colors.text_muted),
                                        );
                                        if entry.undo.is_some()
                                            && ui.small_button("↶ Desfazer").clicked()
                                        {
                                            undo = Some(entry.id);
                                        }
                                        if !entry.dismissed
                                            && ui.small_button("Dispensar").clicked()
                                        {
                                            dismiss = Some(entry.id);
                                        }
                                    });
                                });
                        }
                    });
            });
        self.show_notifications = open;
        if let Some(id) = dismiss {
            self.notifications.dismiss(id);
        }
        if let Some(id) = undo
            && let Some(action) = self.notifications.undo_for(id)
        {
            self.apply_undo(action);
        }
        if undo_last {
            self.undo_last_action();
        }
    }

    fn render_virtual_grid(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        // F2.5: a library/filter/search change restarts the keyset paging.
        self.sync_paged_filter();

        // F5.9: the similar-media query is an active query, shown as a chip above the grid.
        if let Some(source) = self.similar_to {
            let name = self
                .find_asset(source)
                .map(|asset| asset.file_name.clone())
                .unwrap_or_else(|| format!("mídia {source}"));
            let color = self.theme.colors.accent;
            ui.horizontal(|ui| {
                egui::Frame::group(ui.style())
                    .fill(color.gamma_multiply(0.14))
                    .stroke(Stroke::new(1.0_f32, color))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("🔍 Similares a: {name}"))
                                .small()
                                .color(color),
                        );
                        if ui
                            .small_button("✖ Limpar")
                            .on_hover_text(
                                "Sair da consulta por similares e voltar à grade completa",
                            )
                            .clicked()
                        {
                            self.similar_to = None;
                            self.search_state = SearchResultsState::default();
                        }
                    });
            });
            ui.add_space(4.0);
        }

        // Continuous zoom via Ctrl + Mouse Wheel over the grid
        let (ctrl_down, scroll_dy) = ctx.input(|i| (i.modifiers.ctrl, i.raw_scroll_delta.y));
        if ctrl_down && scroll_dy.abs() > 0.0 {
            self.thumb_size_px = clamp_zoom_px(self.thumb_size_px + scroll_dy * 0.35);
            if self.thumb_size_px >= 180.0 {
                self.zoom_scale = ZoomScale::Day;
            } else if self.thumb_size_px >= 120.0 {
                self.zoom_scale = ZoomScale::Month;
            } else {
                self.zoom_scale = ZoomScale::Year;
            }
        }

        // F5.4: the batch bar is rendered above the grid and only while a real multi-selection
        // exists. It reserves its own height, so the grid never scrolls underneath it.
        if batch_bar_visible(self.selected_assets.len()) {
            self.render_batch_bar(ui);
            ui.add_space(4.0);
        }

        // Reserve a strip for the "Carregar mais" button so it never overlaps the grid.
        let paging_footer = self.snapshot.paging_active
            && self.snapshot.page_has_more
            && self.search_query.trim().is_empty()
            && self.active_custom_tag.is_none()
            && self.similar_to.is_none();
        let footer_height = if paging_footer { 40.0 } else { 0.0 };
        let grid_height = (ui.available_height() - footer_height).max(80.0);

        let items: Vec<CatalogAsset> = self.filtered_assets().into_iter().cloned().collect();
        if items.is_empty() {
            let active_search = !self.search_query.trim().is_empty()
                || self.active_custom_tag.is_some()
                || self.similar_to.is_some();
            let custom_tag = self.active_custom_tag.clone();
            ui.vertical_centered(|ui| {
                ui.add_space(90.0);
                if let Some(tag) = &custom_tag {
                    if self.search_state.in_flight {
                        ui.heading(
                            RichText::new(format!("⏳ Pontuando a tag \"{tag}\"..."))
                                .color(Color32::YELLOW),
                        );
                    } else if self.custom_tag_vector_count == 0 {
                        ui.heading(
                            RichText::new("Sem vetores visuais para pontuar esta tag")
                                .color(Color32::GRAY),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            "Nenhuma mídia desta biblioteca tem embedding visual verificável. Indexe ou reprocesse as mídias com o modelo visual antes de usar tags personalizadas.",
                        );
                        ui.add_space(10.0);
                        if ui.button("⚙ Abrir Configurações & Modelos").clicked() {
                            self.section = SidebarSection::Settings;
                            self.service.refresh_environment();
                        }
                    } else {
                        ui.heading(
                            RichText::new(format!("Nenhum resultado para a tag \"{tag}\""))
                                .color(Color32::GRAY),
                        );
                        ui.add_space(8.0);
                        ui.label(format!(
                            "Nenhuma das {} mídias com vetor visual passou do limiar da tag. Reduza o limiar na seção Tags personalizadas para ampliar o conjunto.",
                            self.custom_tag_vector_count
                        ));
                        ui.add_space(10.0);
                        if ui.button("🏷 Ajustar tag personalizada").clicked() {
                            self.section = SidebarSection::CustomTags;
                            self.active_custom_tag = None;
                            self.search_state = SearchResultsState::default();
                            self.custom_tag_vector_count = 0;
                            self.custom_tag_total = 0;
                        }
                    }
                } else if active_search && self.search_state.in_flight {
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
                // A filtered page may be empty while later pages still have matches.
                if paging_footer {
                    ui.add_space(12.0);
                    self.render_paging_footer(ui);
                }
            });
            return;
        }

        let mut open_modal_for: Option<(CatalogAsset, Option<TsMs>)> = None;

        // F5.13: group by capture date at the current zoom. The grid keeps the user's sort inside
        // each group; undated assets always go last ("Sem data").
        let grouping = if self.sort_by == SortBy::CaptureDate {
            DateGrouping::for_thumb_size(self.thumb_size_px)
        } else {
            DateGrouping::Off
        };
        let mut items = items;
        let mut group_starts: Vec<(usize, String)> = Vec::new();
        if grouping != DateGrouping::Off {
            let refs: Vec<&CatalogAsset> = items.iter().collect();
            let groups = group_assets_by_date(&refs, grouping, self.sort_order == SortOrder::Desc);
            let mut ordered = Vec::with_capacity(items.len());
            for group in &groups {
                if group.indices.is_empty() {
                    continue;
                }
                group_starts.push((ordered.len(), group.label.clone()));
                for &index in &group.indices {
                    ordered.push(items[index].clone());
                }
            }
            if !ordered.is_empty() {
                items = ordered;
            }
        }
        // Height reserved for one date header row (and for the sticky copy of it).
        let date_header_height = 26.0_f32;
        let date_theme = self.theme;

        // F5.3: keyboard navigation uses the same columns and row pitch as the rendered grid.
        let spacing_y = ui.spacing().item_spacing.y;
        let (nav_cols, nav_cell_w, nav_row_pitch) = match self.view_mode {
            ViewMode::DetailedList => (1, ui.available_width().max(1.0), 54.0 + spacing_y),
            ViewMode::ProportionalGrid => {
                let cell_w = self.thumb_size_px;
                let gap = 12.0_f32;
                let avail_w = (ui.available_width() - 18.0).max(cell_w + gap);
                let cols = ((avail_w / (cell_w + gap)).floor() as usize).max(1);
                (cols, cell_w, cell_w * 0.85 + 54.0 + spacing_y)
            }
            ViewMode::SquareGrid => {
                let cell_w = self.thumb_size_px;
                let gap = 10.0_f32;
                let avail_w = (ui.available_width() - 18.0).max(cell_w + gap);
                let cols = ((avail_w / (cell_w + gap)).floor() as usize).max(1);
                (cols, cell_w, cell_w + 54.0 + spacing_y)
            }
        };
        self.handle_grid_keys(
            ctx,
            &items,
            nav_cols,
            nav_cell_w,
            nav_row_pitch,
            grid_height,
        );

        match self.view_mode {
            ViewMode::DetailedList => {
                let row_height = 54.0f32;
                let mut area = egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(grid_height);
                if let Some(offset) = self.pending_scroll_offset.take() {
                    area = area.vertical_scroll_offset(offset);
                }
                let rows = build_grid_rows(
                    items.len(),
                    &group_starts,
                    1,
                    date_header_height,
                    row_height,
                );
                let total_height = grouped_rows_height(&rows);
                render_grouped_rows(
                    ui,
                    area,
                    &rows,
                    total_height,
                    date_header_height,
                    &date_theme,
                    |ui, row| {
                        let idx = row.start;
                        let asset = &items[idx];
                        let is_selected = self.selected_assets.contains(&asset.id);
                        let bg_color = if is_selected {
                            Color32::from_rgb(30, 58, 138)
                        } else if idx % 2 == 0 {
                            Color32::from_rgb(20, 25, 34)
                        } else {
                            Color32::from_rgb(16, 20, 28)
                        };

                        let frame_resp = egui::Frame::group(ui.style())
                            .fill(bg_color)
                            .stroke(if is_selected {
                                Stroke::new(1.5_f32, Color32::from_rgb(96, 165, 250))
                            } else {
                                Stroke::NONE
                            })
                            .corner_radius(4)
                            .inner_margin(4.0)
                            .show(ui, |ui| {
                                ui.set_height(row_height - 8.0);
                                ui.horizontal(|ui| {
                                    // Small 42x42 thumbnail
                                    let thumb_size = Vec2::new(42.0, 42.0);
                                    let (thumb_rect, _) =
                                        ui.allocate_exact_size(thumb_size, egui::Sense::hover());
                                    let tex_id = self.resolve_asset_thumb(asset, 42.0);
                                    if let Some(tid) = tex_id {
                                        let uv = asset_cover_uv(asset, 42.0, 42.0);
                                        paint_cover_texture(
                                            ui,
                                            tid,
                                            thumb_rect,
                                            uv,
                                            CornerRadius::same(4),
                                        );
                                    } else {
                                        let bg = asset
                                            .dominant_color
                                            .as_deref()
                                            .and_then(parse_hex_rgb)
                                            .map_or(Color32::from_rgb(34, 42, 58), |(r, g, b)| {
                                                Color32::from_rgb(r, g, b)
                                            });
                                        ui.painter().rect_filled(thumb_rect, 4.0, bg);
                                        let icon = match asset.kind {
                                            AssetKind::Photo => "📷",
                                            AssetKind::Video => "🎬",
                                            AssetKind::Audio => "🎵",
                                            AssetKind::Other => "📄",
                                        };
                                        ui.painter().text(
                                            thumb_rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            icon,
                                            egui::FontId::proportional(18.0),
                                            Color32::WHITE,
                                        );
                                    }

                                    ui.add_space(6.0);
                                    // File name and resolution/duration
                                    ui.vertical(|ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(&asset.file_name).strong().size(13.0),
                                            );
                                            if asset.favorite {
                                                ui.label(RichText::new("⭐").color(Color32::GOLD));
                                            }
                                            if asset.is_best_shot {
                                                ui.label(
                                                    RichText::new("✨ Melhor")
                                                        .small()
                                                        .color(Color32::from_rgb(134, 239, 172)),
                                                );
                                            }
                                            if let Some(hover) = self.duplicate_hover_text(asset) {
                                                ui.label(
                                                    RichText::new("👥 Duplicata")
                                                        .small()
                                                        .color(Color32::from_rgb(96, 165, 250)),
                                                )
                                                .on_hover_text(hover);
                                            }
                                        });

                                        ui.horizontal(|ui| {
                                            if let (Some(w), Some(h)) = (asset.width, asset.height)
                                            {
                                                ui.label(
                                                    RichText::new(format!("{w}×{h}"))
                                                        .small()
                                                        .color(Color32::GRAY),
                                                );
                                            }
                                            if let Some(dur) = asset.duration_ms {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "• {}",
                                                        format_ts_ms(dur)
                                                    ))
                                                    .small()
                                                    .color(Color32::GRAY),
                                                );
                                            }
                                            ui.label(
                                                RichText::new(format!(
                                                    "• {}",
                                                    format_file_size(asset.file_size_bytes)
                                                ))
                                                .small()
                                                .color(Color32::GRAY),
                                            );
                                            let date_ts = asset
                                                .captured_at_ms
                                                .unwrap_or(asset.modified_at_ms);
                                            ui.label(
                                                RichText::new(format!(
                                                    "• {}",
                                                    format_unix_timestamp_ms(date_ts)
                                                ))
                                                .small()
                                                .color(Color32::GRAY),
                                            );
                                        });
                                    });

                                    // Rating stars and caption preview
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if asset.rating > 0 {
                                                ui.label(
                                                    RichText::new(format!("{}★", asset.rating))
                                                        .color(Color32::from_rgb(250, 204, 21)),
                                                );
                                            }
                                            if let Some(caption) = &asset.ai_caption {
                                                let preview = caption_preview(caption);
                                                ui.label(
                                                    RichText::new(preview)
                                                        .italics()
                                                        .small()
                                                        .color(Color32::from_rgb(147, 197, 253)),
                                                );
                                            } else if !asset.ai_tags.is_empty() {
                                                let tag_str = asset
                                                    .ai_tags
                                                    .iter()
                                                    .take(3)
                                                    .map(|t| format!("#{t}"))
                                                    .collect::<Vec<_>>()
                                                    .join(" ");
                                                ui.label(
                                                    RichText::new(tag_str)
                                                        .small()
                                                        .color(Color32::from_rgb(147, 197, 253)),
                                                );
                                            }
                                        },
                                    );
                                });
                            });

                        let row_resp = frame_resp.response.interact(egui::Sense::click());
                        if row_resp.secondary_clicked() {
                            let pos = row_resp
                                .interact_pointer_pos()
                                .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                                .unwrap_or(row_resp.rect.left_top());
                            self.context_menu = Some(CardContextMenu {
                                asset: asset.id,
                                pos,
                            });
                        }
                        if row_resp.clicked() {
                            let (ctrl, shift) =
                                ctx.input(|i| (i.modifiers.ctrl, i.modifiers.shift));
                            if shift && let Some(anchor) = self.selection_anchor {
                                let (lo, hi) = if anchor <= idx {
                                    (anchor, idx)
                                } else {
                                    (idx, anchor)
                                };
                                self.selected_assets.clear();
                                for item in &items[lo..=hi] {
                                    self.selected_assets.insert(item.id);
                                }
                            } else if ctrl {
                                if !self.selected_assets.remove(&asset.id) {
                                    self.selected_assets.insert(asset.id);
                                }
                                self.selection_anchor = Some(idx);
                            } else {
                                self.selected_assets.clear();
                                self.selected_assets.insert(asset.id);
                                self.selection_anchor = Some(idx);
                            }
                            self.primary_selected = Some(asset.id);
                        }
                        if row_resp.double_clicked() {
                            let jump = self
                                .search_state
                                .hits_by_asset
                                .get(&asset.id)
                                .and_then(|m| m.start_ms);
                            open_modal_for = Some((asset.clone(), jump));
                        }
                    },
                );
            }

            ViewMode::ProportionalGrid => {
                let theme = self.theme;
                let cell_w = self.thumb_size_px;
                let gap = 12.0f32;
                let avail_w = (ui.available_width() - 18.0).max(cell_w + gap);
                let cols = ((avail_w / (cell_w + gap)).floor() as usize).max(1);
                let max_thumb_h = cell_w * 0.85;
                let row_height = max_thumb_h + 54.0;

                let mut area = egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(grid_height);
                if let Some(offset) = self.pending_scroll_offset.take() {
                    area = area.vertical_scroll_offset(offset);
                }
                let rows = build_grid_rows(
                    items.len(),
                    &group_starts,
                    cols,
                    date_header_height,
                    row_height,
                );
                let total_height = grouped_rows_height(&rows);
                render_grouped_rows(
                    ui,
                    area,
                    &rows,
                    total_height,
                    date_header_height,
                    &theme,
                    |ui, row| {
                        ui.horizontal(|ui| {
                            let start = row.start;
                            let end = row.end;
                            for (offset, asset) in items[start..end].iter().enumerate() {
                                let flat_idx = start + offset;
                                let is_selected = self.selected_assets.contains(&asset.id);
                                let is_focused = self.primary_selected == Some(asset.id);
                                let card_bg = if is_selected {
                                    theme.colors.selection
                                } else {
                                    theme.colors.surface
                                };
                                let border = if is_selected {
                                    Stroke::new(2.0_f32, theme.colors.accent)
                                } else {
                                    Stroke::new(1.0_f32, theme.colors.border)
                                };

                                let mut card_chip_jump: Option<ChipJump> = None;
                                let frame_resp = ui
                                    .vertical(|ui| {
                                        egui::Frame::group(ui.style())
                                            .fill(card_bg)
                                            .stroke(border)
                                            .corner_radius(theme.radii.card())
                                            .inner_margin(theme.spacing.xs + 2.0)
                                            .show(ui, |ui| {
                                                ui.set_width(cell_w - 14.0);
                                                ui.set_height(row_height - 16.0);

                                                // Calculate proportional image size without awkward cropping
                                                let ar = asset.aspect_ratio.unwrap_or_else(|| {
                                                    if let (Some(w), Some(h)) =
                                                        (asset.width, asset.height)
                                                    {
                                                        (w as f32 / (h.max(1) as f32))
                                                            .clamp(0.4, 2.5)
                                                    } else {
                                                        1.33
                                                    }
                                                });
                                                let max_w = cell_w - 18.0;
                                                let max_h = max_thumb_h - 10.0;
                                                let (img_w, img_h) = if max_w / max_h > ar {
                                                    (max_h * ar, max_h)
                                                } else {
                                                    (max_w, max_w / ar)
                                                };

                                                let (box_rect, _box_resp) = ui.allocate_exact_size(
                                                    Vec2::new(max_w, max_h),
                                                    egui::Sense::hover(),
                                                );
                                                let img_center = box_rect.center();
                                                let img_rect = egui::Rect::from_center_size(
                                                    img_center,
                                                    Vec2::new(img_w, img_h),
                                                );

                                                let tex_id = self
                                                    .resolve_asset_thumb(asset, self.thumb_size_px);
                                                if let Some(tid) = tex_id {
                                                    paint_cover_texture(
                                                        ui,
                                                        tid,
                                                        img_rect,
                                                        UvRect::FULL,
                                                        CornerRadius::same(6),
                                                    );
                                                } else {
                                                    let bg = asset
                                                        .dominant_color
                                                        .as_deref()
                                                        .and_then(parse_hex_rgb)
                                                        .map_or(
                                                            Color32::from_rgb(34, 42, 58),
                                                            |(r, g, b)| Color32::from_rgb(r, g, b),
                                                        );
                                                    ui.painter().rect_filled(img_rect, 6.0, bg);
                                                    if asset.preview_unavailable {
                                                        ui.painter().text(
                                                            img_rect.center(),
                                                            egui::Align2::CENTER_CENTER,
                                                            "sem preview",
                                                            egui::FontId::proportional(11.0),
                                                            Color32::from_rgb(250, 204, 21),
                                                        );
                                                    }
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
                                                        img_rect.right_top()
                                                            + egui::vec2(-6.0, 6.0),
                                                        egui::Align2::RIGHT_TOP,
                                                        "⭐",
                                                        egui::FontId::proportional(14.0),
                                                        Color32::GOLD,
                                                    );
                                                }
                                                if let Some(dur) = asset.duration_ms {
                                                    ui.painter().text(
                                                        img_rect.right_bottom()
                                                            + egui::vec2(-6.0, -4.0),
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
                                                        theme.colors.success,
                                                    );
                                                }
                                                self.paint_duplicate_badge(
                                                    ui, img_rect, asset, &theme,
                                                );

                                                let (favorite_rect, select_rect) = self
                                                    .paint_card_overlay(
                                                        ui,
                                                        img_rect,
                                                        asset,
                                                        is_selected || is_focused,
                                                        &theme,
                                                    );

                                                ui.add_space(2.0);
                                                let evaluated =
                                                    self.feedback_by_asset.contains_key(&asset.id);
                                                let file_label = if evaluated {
                                                    format!("✓ {}", asset.file_name)
                                                } else {
                                                    asset.file_name.clone()
                                                };
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(file_label).small(),
                                                    )
                                                    .truncate(),
                                                );
                                                if let Some(moment) =
                                                    self.search_state.hits_by_asset.get(&asset.id)
                                                {
                                                    let chips = evidence_chips(moment);
                                                    if !chips.is_empty() {
                                                        ui.horizontal_wrapped(|ui| {
                                                            for chip in chips.iter().take(3) {
                                                                let color = chip.color(&theme);
                                                                let response = ui
                                                                    .add(
                                                                        egui::Button::new(
                                                                            RichText::new(
                                                                                chip.kind.label(),
                                                                            )
                                                                            .small()
                                                                            .color(color),
                                                                        )
                                                                        .fill(
                                                                            color.gamma_multiply(
                                                                                0.16,
                                                                            ),
                                                                        )
                                                                        .stroke(Stroke::new(
                                                                            1.0_f32, color,
                                                                        ))
                                                                        .small(),
                                                                    )
                                                                    .on_hover_text(&chip.detail);
                                                                if response.clicked() {
                                                                    card_chip_jump = Some(
                                                                        chip_jump(asset.kind, chip),
                                                                    );
                                                                }
                                                            }
                                                            if chips.len() > 3 {
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "+{}",
                                                                        chips.len() - 3
                                                                    ))
                                                                    .small()
                                                                    .color(theme.colors.text_muted),
                                                                );
                                                            }
                                                        });
                                                    }
                                                }
                                                (favorite_rect, select_rect, card_chip_jump)
                                            })
                                    })
                                    .inner;

                                let card_resp = frame_resp.response.interact(egui::Sense::click());
                                let (favorite_rect, select_rect, chip_jump) = frame_resp.inner;
                                let regions = CardHitRegions {
                                    card: grid_rect_from_egui(card_resp.rect),
                                    favorite: favorite_rect.map_or(
                                        grid_rect_from_egui(egui::Rect::NOTHING),
                                        grid_rect_from_egui,
                                    ),
                                    select: select_rect.map_or(
                                        grid_rect_from_egui(egui::Rect::NOTHING),
                                        grid_rect_from_egui,
                                    ),
                                };
                                let hit = ctx.input(|i| {
                                    i.pointer.interact_pos().map_or(CardHit::None, |pos| {
                                        hit_test_card(pos.x, pos.y, &regions)
                                    })
                                });
                                if card_resp.secondary_clicked() {
                                    let pos = card_resp
                                        .interact_pointer_pos()
                                        .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                                        .unwrap_or(card_resp.rect.left_top());
                                    self.context_menu = Some(CardContextMenu {
                                        asset: asset.id,
                                        pos,
                                    });
                                }
                                if let Some(jump) = chip_jump {
                                    let jump_ms = match jump {
                                        ChipJump::Seek(ts) => Some(ts),
                                        ChipJump::Open => None,
                                    };
                                    open_modal_for = Some((asset.clone(), jump_ms));
                                } else if card_resp.clicked() || card_resp.double_clicked() {
                                    match hit {
                                        CardHit::Favorite => {
                                            self.toggle_favorite_many(vec![asset.id]);
                                        }
                                        CardHit::ToggleSelection => {
                                            self.toggle_asset_selection(asset, flat_idx);
                                        }
                                        CardHit::Card if card_resp.double_clicked() => {
                                            let jump = self
                                                .search_state
                                                .hits_by_asset
                                                .get(&asset.id)
                                                .and_then(moment_jump_ts);
                                            open_modal_for = Some((asset.clone(), jump));
                                        }
                                        CardHit::Card => {
                                            let (ctrl, shift) = ctx
                                                .input(|i| (i.modifiers.ctrl, i.modifiers.shift));
                                            self.select_asset_at(
                                                asset, flat_idx, &items, ctrl, shift,
                                            );
                                        }
                                        CardHit::None => {}
                                    }
                                }
                            }
                        });
                        ui.add_space(6.0);
                    },
                );
            }

            ViewMode::SquareGrid => {
                let theme = self.theme;
                let cell_w = self.thumb_size_px;
                let gap = 10.0f32;
                let avail_w = (ui.available_width() - 18.0).max(cell_w + gap);
                let cols = ((avail_w / (cell_w + gap)).floor() as usize).max(1);
                let row_height = cell_w + 54.0;
                let image_side = cell_w - 18.0;

                let mut area = egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .max_height(grid_height);
                if let Some(offset) = self.pending_scroll_offset.take() {
                    area = area.vertical_scroll_offset(offset);
                }
                let rows = build_grid_rows(
                    items.len(),
                    &group_starts,
                    cols,
                    date_header_height,
                    row_height,
                );
                let total_height = grouped_rows_height(&rows);
                render_grouped_rows(
                    ui,
                    area,
                    &rows,
                    total_height,
                    date_header_height,
                    &theme,
                    |ui, row| {
                        ui.horizontal(|ui| {
                            let start = row.start;
                            let end = row.end;
                            for (offset, asset) in items[start..end].iter().enumerate() {
                                let flat_idx = start + offset;
                                let is_selected = self.selected_assets.contains(&asset.id);
                                let is_focused = self.primary_selected == Some(asset.id);
                                let card_bg = if is_selected {
                                    theme.colors.selection
                                } else {
                                    theme.colors.surface
                                };
                                let border = if is_selected {
                                    Stroke::new(2.0_f32, theme.colors.accent)
                                } else {
                                    Stroke::new(1.0_f32, theme.colors.border)
                                };

                                let mut card_chip_jump: Option<ChipJump> = None;
                                let frame_resp = ui
                                    .vertical(|ui| {
                                        egui::Frame::group(ui.style())
                                            .fill(card_bg)
                                            .stroke(border)
                                            .corner_radius(theme.radii.card())
                                            .inner_margin(theme.spacing.xs + 2.0)
                                            .show(ui, |ui| {
                                                ui.set_width(cell_w - 14.0);
                                                ui.set_height(row_height - 16.0);

                                                let tex_id = self
                                                    .resolve_asset_thumb(asset, self.thumb_size_px);
                                                let (img_rect, _img_resp) = ui.allocate_exact_size(
                                                    Vec2::splat(image_side),
                                                    egui::Sense::hover(),
                                                );
                                                let radius = theme.radii.card();
                                                if let Some(tid) = tex_id {
                                                    let uv = asset_cover_uv(
                                                        asset, image_side, image_side,
                                                    );
                                                    paint_cover_texture(
                                                        ui, tid, img_rect, uv, radius,
                                                    );
                                                } else {
                                                    let bg = asset
                                                        .dominant_color
                                                        .as_deref()
                                                        .and_then(parse_hex_rgb)
                                                        .map_or(
                                                            theme.colors.surface_hover,
                                                            |(r, g, b)| Color32::from_rgb(r, g, b),
                                                        );
                                                    ui.painter().rect_filled(img_rect, radius, bg);
                                                    if asset.preview_unavailable {
                                                        ui.painter().text(
                                                            img_rect.center(),
                                                            egui::Align2::CENTER_CENTER,
                                                            "sem preview",
                                                            egui::FontId::proportional(11.0),
                                                            theme.colors.warning,
                                                        );
                                                    }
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
                                                        theme.colors.text,
                                                    );
                                                }
                                                // Subtle border so the cover crop reads as a card.
                                                ui.painter().rect_stroke(
                                                    img_rect,
                                                    radius,
                                                    Stroke::new(1.0_f32, theme.colors.border),
                                                    egui::StrokeKind::Inside,
                                                );

                                                if let Some(dur) = asset.duration_ms {
                                                    ui.painter().text(
                                                        img_rect.right_bottom()
                                                            + egui::vec2(-6.0, -4.0),
                                                        egui::Align2::RIGHT_BOTTOM,
                                                        format_ts_ms(dur),
                                                        egui::FontId::proportional(11.0),
                                                        theme.colors.text,
                                                    );
                                                }
                                                if asset.is_best_shot {
                                                    ui.painter().text(
                                                        img_rect.left_top() + egui::vec2(6.0, 6.0),
                                                        egui::Align2::LEFT_TOP,
                                                        "✨ Melhor",
                                                        egui::FontId::proportional(11.0),
                                                        theme.colors.success,
                                                    );
                                                }
                                                self.paint_duplicate_badge(
                                                    ui, img_rect, asset, &theme,
                                                );

                                                let (favorite_rect, select_rect) = self
                                                    .paint_card_overlay(
                                                        ui,
                                                        img_rect,
                                                        asset,
                                                        is_selected || is_focused,
                                                        &theme,
                                                    );

                                                ui.add_space(2.0);
                                                let evaluated =
                                                    self.feedback_by_asset.contains_key(&asset.id);
                                                let file_label = if evaluated {
                                                    format!("✓ {}", asset.file_name)
                                                } else {
                                                    asset.file_name.clone()
                                                };
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(file_label).small(),
                                                    )
                                                    .truncate(),
                                                );
                                                if let Some(moment) =
                                                    self.search_state.hits_by_asset.get(&asset.id)
                                                {
                                                    let chips = evidence_chips(moment);
                                                    if !chips.is_empty() {
                                                        ui.horizontal_wrapped(|ui| {
                                                            for chip in chips.iter().take(3) {
                                                                let color = chip.color(&theme);
                                                                let response = ui
                                                                    .add(
                                                                        egui::Button::new(
                                                                            RichText::new(
                                                                                chip.kind.label(),
                                                                            )
                                                                            .small()
                                                                            .color(color),
                                                                        )
                                                                        .fill(
                                                                            color.gamma_multiply(
                                                                                0.16,
                                                                            ),
                                                                        )
                                                                        .stroke(Stroke::new(
                                                                            1.0_f32, color,
                                                                        ))
                                                                        .small(),
                                                                    )
                                                                    .on_hover_text(&chip.detail);
                                                                if response.clicked() {
                                                                    card_chip_jump = Some(
                                                                        chip_jump(asset.kind, chip),
                                                                    );
                                                                }
                                                            }
                                                            if chips.len() > 3 {
                                                                ui.label(
                                                                    RichText::new(format!(
                                                                        "+{}",
                                                                        chips.len() - 3
                                                                    ))
                                                                    .small()
                                                                    .color(theme.colors.text_muted),
                                                                );
                                                            }
                                                        });
                                                    }
                                                }
                                                (favorite_rect, select_rect, card_chip_jump)
                                            })
                                    })
                                    .inner;

                                let card_resp = frame_resp.response.interact(egui::Sense::click());
                                let (favorite_rect, select_rect, chip_jump) = frame_resp.inner;
                                let regions = CardHitRegions {
                                    card: grid_rect_from_egui(card_resp.rect),
                                    favorite: favorite_rect.map_or(
                                        grid_rect_from_egui(egui::Rect::NOTHING),
                                        grid_rect_from_egui,
                                    ),
                                    select: select_rect.map_or(
                                        grid_rect_from_egui(egui::Rect::NOTHING),
                                        grid_rect_from_egui,
                                    ),
                                };
                                let hit = ctx.input(|i| {
                                    i.pointer.interact_pos().map_or(CardHit::None, |pos| {
                                        hit_test_card(pos.x, pos.y, &regions)
                                    })
                                });
                                if card_resp.secondary_clicked() {
                                    let pos = card_resp
                                        .interact_pointer_pos()
                                        .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                                        .unwrap_or(card_resp.rect.left_top());
                                    self.context_menu = Some(CardContextMenu {
                                        asset: asset.id,
                                        pos,
                                    });
                                }
                                if let Some(jump) = chip_jump {
                                    let jump_ms = match jump {
                                        ChipJump::Seek(ts) => Some(ts),
                                        ChipJump::Open => None,
                                    };
                                    open_modal_for = Some((asset.clone(), jump_ms));
                                } else if card_resp.clicked() || card_resp.double_clicked() {
                                    match hit {
                                        CardHit::Favorite => {
                                            self.toggle_favorite_many(vec![asset.id]);
                                        }
                                        CardHit::ToggleSelection => {
                                            self.toggle_asset_selection(asset, flat_idx);
                                        }
                                        CardHit::Card if card_resp.double_clicked() => {
                                            let jump = self
                                                .search_state
                                                .hits_by_asset
                                                .get(&asset.id)
                                                .and_then(moment_jump_ts);
                                            open_modal_for = Some((asset.clone(), jump));
                                        }
                                        CardHit::Card => {
                                            let (ctrl, shift) = ctx
                                                .input(|i| (i.modifiers.ctrl, i.modifiers.shift));
                                            self.select_asset_at(
                                                asset, flat_idx, &items, ctrl, shift,
                                            );
                                        }
                                        CardHit::None => {}
                                    }
                                }
                            }
                        });
                        ui.add_space(6.0);
                    },
                );
            }
        }

        if paging_footer {
            ui.add_space(6.0);
            ui.vertical_centered(|ui| {
                self.render_paging_footer(ui);
            });
        }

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

        // Action bar when 2 or more people are selected via checkboxes
        if self.selected_people.len() >= 2 {
            let n = self.selected_people.len();
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(26, 36, 54))
                .stroke(Stroke::new(1.5_f32, Color32::from_rgb(59, 130, 246)))
                .inner_margin(8.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("🔗 Mesclar selecionadas ({n}):"))
                                .strong()
                                .color(Color32::from_rgb(147, 197, 253)),
                        );

                        // Find primary target (first named person or first in selection)
                        let default_target = self
                            .selected_people
                            .iter()
                            .copied()
                            .find(|pid| {
                                self.snapshot.people.iter().any(|p| {
                                    p.person_id == *pid
                                        && !p.name.starts_with("Pessoa #")
                                        && !p.name.is_empty()
                                })
                            })
                            .unwrap_or_else(|| *self.selected_people.iter().next().unwrap());
                        let target_pid = self.people_merge_target.unwrap_or(default_target);

                        ui.label("Destino principal:");
                        let target_name = self
                            .snapshot
                            .people_names
                            .get(&target_pid)
                            .cloned()
                            .unwrap_or_else(|| format!("Pessoa {target_pid}"));
                        egui::ComboBox::from_id_salt("people_merge_target_combo")
                            .selected_text(RichText::new(&target_name).strong())
                            .show_ui(ui, |ui| {
                                for &pid in &self.selected_people {
                                    let name = self
                                        .snapshot
                                        .people_names
                                        .get(&pid)
                                        .cloned()
                                        .unwrap_or_else(|| format!("Pessoa {pid}"));
                                    if ui.selectable_label(target_pid == pid, &name).clicked() {
                                        self.people_merge_target = Some(pid);
                                    }
                                }
                            });

                        if ui
                            .button(RichText::new("Confirmar Mesclagem").strong())
                            .clicked()
                        {
                            let sources: Vec<PersonId> = self
                                .selected_people
                                .iter()
                                .copied()
                                .filter(|&p| p != target_pid)
                                .collect();
                            let _ = self.service.send(AppCommand::MergePeople {
                                target: target_pid,
                                sources,
                            });
                            self.set_toast(format!("Mesclando {n} pessoas em '{target_name}'."));
                            self.selected_people.clear();
                            self.people_merge_target = None;
                        }

                        if ui.small_button("Desmarcar todas").clicked() {
                            self.selected_people.clear();
                            self.people_merge_target = None;
                        }
                    });
                });
            ui.add_space(6.0);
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

        let card_w = 210.0_f32;
        let card_h = 380.0_f32;
        let spacing = 12.0_f32;
        let avail_w = (ui.available_width() - 18.0).max(card_w + 16.0);
        let cols = ((avail_w + spacing) / (card_w + spacing)).floor().max(1.0) as usize;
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
                            let is_checked = self.selected_people.contains(&person.person_id);
                            let card_border = if is_checked {
                                Stroke::new(2.0_f32, Color32::from_rgb(59, 130, 246))
                            } else {
                                Stroke::new(1.0_f32, Color32::from_rgb(38, 46, 61))
                            };

                            egui::Frame::group(ui.style())
                                .fill(Color32::from_rgb(24, 29, 39))
                                .stroke(card_border)
                                .inner_margin(10.0)
                                .show(ui, |ui| {
                                    ui.set_min_size(Vec2::new(card_w - 20.0, card_h - 20.0));
                                    ui.set_max_size(Vec2::new(card_w - 20.0, card_h - 20.0));
                                    // The card lives inside the grid's horizontal row; without an
                                    // explicit top-down layout every control is laid out sideways
                                    // and overflows the 190 px content width.
                                    ui.vertical(|ui| {

                                    // Top row with multi-select checkbox and count
                                    ui.horizontal(|ui| {
                                        let mut checked = is_checked;
                                        if ui.checkbox(&mut checked, "").changed() {
                                            if checked {
                                                self.selected_people.insert(person.person_id);
                                            } else {
                                                self.selected_people.remove(&person.person_id);
                                            }
                                        }
                                        ui.label(
                                            RichText::new(format!(
                                                "{} rostos • {} mídias",
                                                person.face_count,
                                                person.asset_ids.len()
                                            ))
                                            .small()
                                            .color(Color32::GRAY),
                                        );
                                    });

                                    let thumb_size = Vec2::new(card_w - 24.0, 130.0);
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
                                            egui::FontId::proportional(38.0),
                                            Color32::GRAY,
                                        );
                                    }
                                    if img_resp.clicked() {
                                        self.active_person_filter = Some(person.person_id);
                                        self.section = SidebarSection::Library;
                                    }

                                    ui.add_space(4.0);
                                    let draft = self
                                        .person_rename_drafts
                                        .entry(person.person_id)
                                        .or_insert_with(|| person.name.clone());
                                    ui.horizontal(|ui| {
                                        let resp = ui.add(
                                            egui::TextEdit::singleline(draft).desired_width(150.0),
                                        );
                                        let resp = resp.on_hover_text(draft.as_str());
                                        let enter = resp.lost_focus()
                                            && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                        let escape =
                                            ui.input(|i| i.key_pressed(egui::Key::Escape));
                                        let clicked_confirm = ui.button("✓").clicked();
                                        let outcome = if clicked_confirm {
                                            let trimmed = draft.trim();
                                            if trimmed.is_empty() {
                                                InlineEditOutcome::Cancel
                                            } else {
                                                InlineEditOutcome::Commit(trimmed.to_owned())
                                            }
                                        } else {
                                            inline_edit_outcome(enter, escape, draft)
                                        };
                                        match outcome {
                                            InlineEditOutcome::Commit(name) => {
                                                let _ =
                                                    self.service.send(AppCommand::RenamePerson {
                                                        person: person.person_id,
                                                        name: name.clone(),
                                                    });
                                                *draft = name;
                                            }
                                            InlineEditOutcome::Cancel => {
                                                *draft = person.name.clone();
                                            }
                                            InlineEditOutcome::KeepEditing => {}
                                        }
                                    });
                                    ui.label(
                                        RichText::new("ℹ Renomear para nome existente mescla automaticamente.")
                                            .size(9.0)
                                            .color(Color32::GRAY),
                                    );

                                    // Per-card "Agrupar com..." dropdown
                                    let other_options: Vec<(PersonId, String)> = self
                                        .snapshot
                                        .people
                                        .iter()
                                        .filter(|p| p.person_id != person.person_id)
                                        .map(|p| (p.person_id, p.name.clone()))
                                        .collect();
                                    let mut merge_cmd: Option<(PersonId, String)> = None;
                                    egui::ComboBox::from_id_salt(format!("group_with_combo_{}", person.person_id))
                                        .selected_text(RichText::new("Agrupar com...").small())
                                        .width(card_w - 36.0)
                                        .show_ui(ui, |ui| {
                                            for (other_id, other_name) in other_options {
                                                if ui.selectable_label(false, &other_name).clicked() {
                                                    merge_cmd = Some((other_id, other_name));
                                                }
                                            }
                                        });
                                    if let Some((target_id, target_name)) = merge_cmd {
                                        let _ = self.service.send(AppCommand::MergePeople {
                                            target: target_id,
                                            sources: vec![person.person_id],
                                        });
                                        self.set_toast(format!("Mesclando '{}' em '{}'.", person.name, target_name));
                                    }

                                    // Surface suggested merges
                                    if !person.suggested_merges.is_empty() {
                                        ui.add_space(2.0);
                                        for sug in &person.suggested_merges {
                                            let pct = (sug.similarity * 100.0).round() as i32;
                                            // Stack the suggestion and its action: the old
                                            // horizontal row overflowed the 190 px card and the
                                            // "Mesclar" button overlapped the label.
                                            ui.vertical(|ui| {
                                                ui.label(
                                                    RichText::new(format!("{}: {}%", sug.name, pct))
                                                        .size(10.0)
                                                        .color(Color32::from_rgb(147, 197, 253)),
                                                );
                                                if ui
                                                    .small_button("Mesclar")
                                                    .on_hover_text(format!("Mesclar com {}", sug.name))
                                                    .clicked()
                                                {
                                                    self.request_confirmation(PendingConfirmation {
                                                        title: "Mesclar pessoas".into(),
                                                        message: format!(
                                                            "Mesclar \"{}\" em \"{}\"? A fusão pode ser desfeita pela notificação.",
                                                            person.name, sug.name
                                                        ),
                                                        confirm_label: "Mesclar".into(),
                                                        action: ConfirmAction::MergePeople {
                                                            target: sug.person_id,
                                                            sources: vec![person.person_id],
                                                        },
                                                    });
                                                }
                                            });
                                        }
                                    }

                                    ui.add_space(2.0);
                                    if ui
                                        .add_sized(
                                            [card_w - 24.0, 22.0],
                                            egui::Button::new("🖼 Ver Mídias"),
                                        )
                                        .clicked()
                                    {
                                        self.active_person_filter = Some(person.person_id);
                                        self.section = SidebarSection::Library;
                                    }
                                    });
                                });
                        }
                    });
                    ui.add_space(spacing);
                }
            });
    }

    fn render_duplicates_view(&mut self, ui: &mut egui::Ui) {
        let theme = self.theme;
        let mut open_organize = false;
        ui.horizontal(|ui| {
            ui.heading("🧹 Duplicatas & Limpeza Inteligente");
            if ui
                .button("🗂 Organizar...")
                .on_hover_text("Dry-run, mover/copiar por template e desfazer pelo journal")
                .clicked()
            {
                open_organize = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.checkbox(
                    &mut self.show_ignored_duplicates,
                    "Mostrar grupos ignorados",
                );
                ui.checkbox(&mut self.show_duplicates, "Mostrar duplicatas na grade");
            });
        });
        ui.label(
            RichText::new(
                "Compare lado a lado e escolha o que fica. \"Manter melhor\" escolhe a maior resolução/qualidade e marca os demais como não mantidos; nada é apagado. \"Ignorar grupo\" esconde o grupo e é lembrado na próxima sessão.",
            )
            .small()
            .color(theme.colors.text_muted),
        );
        ui.separator();
        if self.snapshot.duplicate_groups.is_empty() {
            ui.label(
                "Nenhuma duplicata exata ou quase-duplicata (pHash Hamming ≤ 6) detectada nesta indexação.",
            );
            return;
        }

        let groups = self.snapshot.duplicate_groups.clone();
        let visible: Vec<_> = groups
            .iter()
            .filter(|group| self.show_ignored_duplicates || !group.ignored)
            .collect();
        if visible.is_empty() {
            ui.label(
                RichText::new(
                    "Todos os grupos foram ignorados. Marque \"Mostrar grupos ignorados\" para revisá-los ou restaurar.",
                )
                .color(theme.colors.text_muted),
            );
            return;
        }

        let mut command: Option<(String, DuplicateGroupAction)> = None;
        let mut next_compare: Option<String> = None;
        let mut inspect: Option<AssetId> = None;
        let mut reveal: Option<PathBuf> = None;
        let mut quarantine_group: Option<crate::service::DuplicateGroupView> = None;
        let mut delete_group: Option<crate::service::DuplicateGroupView> = None;
        let mut delete_one: Option<AssetId> = None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            for grp in &visible {
                let comparing = self.duplicate_compare.as_deref() == Some(grp.signature.as_str());
                let thumb = if comparing {
                    Vec2::new(240.0, 180.0)
                } else {
                    Vec2::new(128.0, 96.0)
                };
                egui::Frame::group(ui.style())
                    .fill(if grp.ignored {
                        theme.colors.bg
                    } else {
                        theme.colors.surface
                    })
                    .stroke(Stroke::new(
                        1.0_f32,
                        if grp.ignored {
                            theme.colors.border
                        } else {
                            theme.colors.accent.gamma_multiply(0.5)
                        },
                    ))
                    .inner_margin(theme.spacing.sm)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "{} · {} mídia(s) · {}",
                                    if grp.is_exact {
                                        "Cópia exata"
                                    } else {
                                        "Quase-duplicata (pHash)"
                                    },
                                    grp.asset_ids.len(),
                                    grp.group_id
                                ))
                                .strong(),
                            );
                            if grp.ignored {
                                ui.label(
                                    RichText::new("ignorado")
                                        .small()
                                        .color(theme.colors.warning),
                                );
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if grp.ignored {
                                        if ui.button("↩ Restaurar").clicked() {
                                            command = Some((
                                                grp.signature.clone(),
                                                DuplicateGroupAction::Restore,
                                            ));
                                        }
                                    } else {
                                        if grp.is_exact
                                            && ui
                                                .button("📦 Quarentena")
                                                .on_hover_text(
                                                    "Move as cópias (menos a mantida) para _Duplicatas/<grupo>/ usando o executor, sem reindexar.",
                                                )
                                                .clicked()
                                        {
                                            quarantine_group = Some((*grp).clone());
                                        }
                                        if grp.is_exact
                                            && ui
                                                .button("🗑 Apagar não mantidas")
                                                .on_hover_text(
                                                    "Apaga os arquivos das cópias (menos a mantida). Pede confirmação.",
                                                )
                                                .clicked()
                                        {
                                            delete_group = Some((*grp).clone());
                                        }
                                        if ui.button("🚫 Ignorar grupo").clicked() {
                                            command = Some((
                                                grp.signature.clone(),
                                                DuplicateGroupAction::Ignore,
                                            ));
                                        }
                                        if ui
                                            .button("✨ Manter melhor")
                                            .on_hover_text(
                                                "Escolhe a mídia de maior resolução/qualidade e marca as outras como não mantidas (sem apagar arquivos)",
                                            )
                                            .clicked()
                                        {
                                            command = Some((
                                                grp.signature.clone(),
                                                DuplicateGroupAction::KeepBest,
                                            ));
                                        }
                                    }
                                    if ui
                                        .button(if comparing {
                                            "🔍 Fechar comparação"
                                        } else {
                                            "🔍 Comparar lado a lado"
                                        })
                                        .clicked()
                                    {
                                        next_compare = if comparing {
                                            Some(String::new())
                                        } else {
                                            Some(grp.signature.clone())
                                        };
                                    }
                                },
                            );
                        });

                        ui.add_space(4.0);
                        egui::ScrollArea::horizontal()
                            .id_salt(format!("dup_scroll_{}", grp.signature))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    for aid in &grp.asset_ids {
                                        let Some(asset) = self.find_asset(*aid).cloned() else {
                                            continue;
                                        };
                                        let is_best = grp.best_asset_id == Some(*aid);
                                        ui.vertical(|ui| {
                                            let (rect, _) = ui
                                                .allocate_exact_size(thumb, egui::Sense::hover());
                                            ui.painter().rect_filled(
                                                rect,
                                                theme.radii.card(),
                                                theme.colors.bg,
                                            );
                                            let tex =
                                                self.resolve_asset_thumb(&asset, thumb.x);
                                            if let Some(tid) = tex {
                                                paint_cover_texture(
                                                    ui,
                                                    tid,
                                                    rect,
                                                    asset_cover_uv(
                                                        &asset,
                                                        thumb.x,
                                                        thumb.y,
                                                    ),
                                                    theme.radii.card(),
                                                );
                                            } else {
                                                let bg = asset
                                                    .dominant_color
                                                    .as_deref()
                                                    .and_then(parse_hex_rgb)
                                                    .map_or(theme.colors.surface, |(r, g, b)| {
                                                        Color32::from_rgb(r, g, b)
                                                    });
                                                ui.painter().rect_filled(
                                                    rect,
                                                    theme.radii.card(),
                                                    bg,
                                                );
                                                ui.painter().text(
                                                    rect.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    "sem preview",
                                                    egui::FontId::proportional(11.0),
                                                    theme.colors.warning,
                                                );
                                            }
                                            ui.label(
                                                RichText::new(if is_best {
                                                    format!("✨ {}", asset.file_name)
                                                } else {
                                                    asset.file_name.clone()
                                                })
                                                .small()
                                                .strong()
                                                .color(if is_best {
                                                    theme.colors.success
                                                } else {
                                                    theme.colors.text
                                                }),
                                            );
                                            let resolution = match (asset.width, asset.height) {
                                                (Some(w), Some(h)) => format!("{w}×{h}"),
                                                _ => "resolução desconhecida".to_owned(),
                                            };
                                            ui.label(
                                                RichText::new(format!(
                                                    "{resolution} · {} · qualidade {:.2}",
                                                    format_file_size(asset.file_size_bytes),
                                                    asset.best_shot_score
                                                ))
                                                .small()
                                                .color(theme.colors.text_muted),
                                            );
                                            ui.horizontal(|ui| {
                                                if asset.rating > 0 {
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{}★",
                                                            asset.rating
                                                        ))
                                                        .small()
                                                        .color(theme.colors.warning),
                                                    );
                                                }
                                                if is_best {
                                                    ui.label(
                                                        RichText::new("mantida")
                                                            .small()
                                                            .color(theme.colors.success),
                                                    );
                                                } else if grp.best_asset_id.is_some() {
                                                    ui.label(
                                                        RichText::new("não mantida")
                                                            .small()
                                                            .color(theme.colors.text_muted),
                                                    );
                                                }
                                                if ui.small_button("Inspecionar").clicked() {
                                                    inspect = Some(*aid);
                                                }
                                                if ui.small_button("Explorer").clicked() {
                                                    reveal = Some(asset.path.clone());
                                                }
                                                if grp.is_exact
                                                    && ui
                                                        .small_button("🗑")
                                                        .on_hover_text(
                                                            "Apagar este arquivo definitivamente (confirmação)",
                                                        )
                                                        .clicked()
                                                {
                                                    delete_one = Some(*aid);
                                                }
                                            });
                                        });
                                    }
                                });
                            });
                    });
                ui.add_space(6.0);
            }
        });

        if open_organize {
            self.open_organize_panel();
        }
        if let Some(group) = quarantine_group {
            self.quarantine_duplicate_group(&group);
        }
        if let Some(group) = delete_group {
            let keep = group
                .best_asset_id
                .or_else(|| group.asset_ids.first().copied());
            let ids: Vec<AssetId> = group
                .asset_ids
                .iter()
                .copied()
                .filter(|asset| Some(*asset) != keep)
                .collect();
            self.request_delete_files(ids);
        }
        if let Some(asset) = delete_one {
            self.request_delete_files(vec![asset]);
        }
        match next_compare {
            Some(signature) if signature.is_empty() => self.duplicate_compare = None,
            Some(signature) => self.duplicate_compare = Some(signature),
            None => {}
        }
        if let Some(aid) = inspect {
            self.primary_selected = Some(aid);
            self.selected_assets.clear();
            self.selected_assets.insert(aid);
        }
        if let Some(path) = reveal {
            let _ = self.service.show_in_explorer(&path);
        }
        if let Some((signature, action)) = command
            && let Some(library) = self.snapshot.library_id.clone()
        {
            let _ = self.service.send(AppCommand::ResolveDuplicateGroup {
                library,
                signature,
                action,
            });
        }
    }

    fn render_smart_folders_view(&mut self, ui: &mut egui::Ui) {
        let theme = self.theme;
        ui.heading("✨ Smart Folders");
        ui.label(
            RichText::new(
                "Consultas salvas (nome + filtro). Editar ou remover uma pasta inteligente não altera nenhuma mídia.",
            )
            .small()
            .color(theme.colors.text_muted),
        );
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

        let folders = self.snapshot.smart_folders.clone();
        let mut save_edit: Option<SmartFolder> = None;
        let mut remove_folder: Option<(String, String)> = None;
        let mut apply_folder: Option<SmartFolder> = None;
        let mut cancel_edit = false;

        egui::ScrollArea::vertical().show(ui, |ui| {
            for sf in &folders {
                let editing = self
                    .smart_folder_edit
                    .as_ref()
                    .is_some_and(|edit| edit.id == sf.id);
                egui::Frame::group(ui.style())
                    .fill(theme.colors.surface)
                    .inner_margin(theme.spacing.sm)
                    .show(ui, |ui| {
                        if editing {
                            let (mut name, mut query) = self
                                .smart_folder_edit
                                .as_ref()
                                .map_or_else(Default::default, |edit| {
                                    (edit.name.clone(), edit.query.clone())
                                });
                            let mut commit = false;
                            let mut cancel = false;
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Nome:").small());
                                ui.add(
                                    egui::TextEdit::singleline(&mut name).desired_width(220.0),
                                );
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Filtro:").small());
                                ui.add(
                                    egui::TextEdit::singleline(&mut query)
                                        .hint_text("ex.: tag:praia pessoa:Ana 4★+")
                                        .desired_width(320.0),
                                );
                            });
                            let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
                            ui.horizontal(|ui| {
                                if ui.button("💾 Salvar").clicked()
                                    || ui.input(|i| i.key_pressed(egui::Key::Enter))
                                {
                                    commit = true;
                                }
                                if ui.button("Cancelar").clicked() || escape {
                                    cancel = true;
                                }
                            });
                            if cancel {
                                cancel_edit = true;
                            }
                            if commit {
                                let trimmed = name.trim();
                                if trimmed.is_empty() {
                                    cancel_edit = true;
                                } else {
                                    save_edit = Some(SmartFolder {
                                        id: sf.id.clone(),
                                        name: trimmed.to_owned(),
                                        query: query.trim().to_owned(),
                                        min_rating: sf.min_rating,
                                        favorite_only: sf.favorite_only,
                                        has_speech: sf.has_speech,
                                        has_text: sf.has_text,
                                    });
                                }
                            } else if let Some(edit) = &mut self.smart_folder_edit {
                                edit.name = name;
                                edit.query = query;
                            }
                        } else {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(&sf.name).strong());
                                ui.label(
                                    RichText::new(if sf.query.trim().is_empty() {
                                        "(sem termo de busca; usa só os filtros salvos)".to_owned()
                                    } else {
                                        format!("filtro: {}", sf.query)
                                    })
                                    .small()
                                    .color(theme.colors.text_muted),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .button("🗑 Remover")
                                            .on_hover_text(
                                                "Remove a consulta salva; as mídias não são alteradas",
                                            )
                                            .clicked()
                                        {
                                            remove_folder =
                                                Some((sf.id.clone(), sf.name.clone()));
                                        }
                                        if ui.button("✎ Editar").clicked() {
                                            self.smart_folder_edit = Some(SmartFolderEdit {
                                                id: sf.id.clone(),
                                                name: sf.name.clone(),
                                                query: sf.query.clone(),
                                            });
                                        }
                                        if ui.button("Aplicar").clicked() {
                                            apply_folder = Some(sf.clone());
                                        }
                                    },
                                );
                            });
                        }
                    });
                ui.add_space(4.0);
            }
        });

        if cancel_edit {
            self.smart_folder_edit = None;
        }
        if save_edit.is_some() {
            self.smart_folder_edit = None;
        }
        if let Some(folder) = save_edit {
            self.service.add_smart_folder(folder);
        }
        if let Some(folder) = apply_folder {
            self.search_query = folder.query;
            self.min_rating_filter = folder.min_rating.unwrap_or(0);
            self.favorite_only = folder.favorite_only;
            self.has_speech_only = folder.has_speech == Some(true);
            self.has_text_only = folder.has_text == Some(true);
            self.active_smart_folder = Some(folder.id);
            self.section = SidebarSection::Library;
            self.trigger_search();
        }
        if let Some((id, name)) = remove_folder {
            self.request_confirmation(PendingConfirmation {
                title: "Remover smart folder".into(),
                message: format!(
                    "Remover a smart folder \"{name}\"? É uma consulta salva: nenhuma mídia, tag ou nota é alterada."
                ),
                confirm_label: "Remover".into(),
                action: ConfirmAction::RemoveSmartFolder { id, name },
            });
        }
    }

    fn render_custom_tags_view(&mut self, ui: &mut egui::Ui) {
        ui.heading("🏷 Tags personalizadas");
        ui.label(
            RichText::new(
                "Tags de texto livre (ex.: \"surfista de camisa azul\", \"gótica\") pontuadas pelo modelo visual em toda a biblioteca, sem reindexar. São consultas salvas: nada é gravado como tag real nos arquivos.",
            )
            .small()
            .color(Color32::GRAY),
        );
        ui.separator();
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.custom_tag_name_draft)
                    .hint_text("Texto da nova tag personalizada...")
                    .desired_width(280.0),
            );
            ui.add(
                egui::Slider::new(&mut self.custom_tag_threshold_draft, 0.0..=1.0)
                    .step_by(0.01)
                    .text("Limiar"),
            )
            .on_hover_text(
                "Similaridade mínima (cosseno) para um item entrar no resultado. Valores maiores trazem menos itens e mais precisão.",
            );
            if ui
                .button("➕ Salvar tag")
                .on_hover_text("Salva a consulta; não altera as tags reais das mídias")
                .clicked()
                && !self.custom_tag_name_draft.trim().is_empty()
            {
                let tag = CustomTag {
                    id: String::new(),
                    name: self.custom_tag_name_draft.trim().to_owned(),
                    threshold: CustomTag::clamped_threshold(self.custom_tag_threshold_draft),
                    created_at_ms: 0,
                };
                match self.service.save_custom_tag(tag) {
                    Ok(()) => {
                        self.custom_tag_name_draft.clear();
                    }
                    Err(error) => self.set_toast(format!("Falha ao salvar a tag: {error}")),
                }
            }
        });
        ui.label(
            RichText::new(format!(
                "Limiar padrão: {DEFAULT_CUSTOM_TAG_THRESHOLD:.2}. Ajuste por tag conforme os resultados."
            ))
            .small()
            .color(Color32::GRAY),
        );
        ui.add_space(8.0);

        if self.snapshot.custom_tags.is_empty() {
            ui.label(
                RichText::new(
                    "Nenhuma tag personalizada ainda. Crie uma acima; o app pontua a biblioteca inteira com o modelo visual já indexado.",
                )
                .color(Color32::GRAY),
            );
            return;
        }

        egui::ScrollArea::vertical().show(ui, |ui| {
            for tag in self.snapshot.custom_tags.clone() {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&tag.name).strong());
                        ui.label(
                            RichText::new(format!("limiar {:.2}", tag.threshold))
                                .small()
                                .color(Color32::GRAY),
                        );
                        if ui
                            .button("▶ Pontuar")
                            .on_hover_text(
                                "Compara o texto com os vetores visuais de toda a biblioteca e mostra os itens acima do limiar",
                            )
                            .clicked()
                        {
                            self.run_custom_tag(&tag);
                        }
                        if ui
                            .button("🗑 Remover")
                            .on_hover_text("Remove apenas a consulta salva; as mídias não mudam")
                            .clicked()
                            && let Err(error) = self.service.remove_custom_tag(tag.id.clone())
                        {
                            self.set_toast(format!("Falha ao remover a tag: {error}"));
                        }
                    });
                });
            }
        });
    }

    /// Runs a saved custom tag as an active grid query (F3.4).
    fn run_custom_tag(&mut self, tag: &CustomTag) {
        self.section = SidebarSection::Library;
        self.search_query.clear();
        self.last_dispatched_query.clear();
        self.active_smart_folder = None;
        self.active_custom_tag = Some(tag.name.clone());
        self.custom_tag_vector_count = 0;
        self.custom_tag_total = 0;
        self.search_state = SearchResultsState::default();
        self.search_state.in_flight = true;
        self.sort_by = SortBy::Relevance;
        self.sort_order = SortOrder::Desc;
        if let Err(error) =
            self.service
                .score_custom_tag(tag.name.clone(), Some(tag.threshold), 500)
        {
            self.search_state.in_flight = false;
            self.active_custom_tag = None;
            self.set_toast(format!("Falha ao pontuar a tag: {error}"));
        }
    }

    /// F3.12: opens the typed set directory into the review queue.
    fn open_review_set(&mut self) {
        let path = self.review_path_draft.trim().to_owned();
        if path.is_empty() {
            self.review_message = Some("Informe a pasta do conjunto de avaliação.".to_owned());
            return;
        }
        match EvalReviewSet::open(&path) {
            Ok(set) => {
                let total = set.total();
                let frozen = set.is_frozen();
                self.review_set = Some(set);
                self.review_textures.clear();
                self.review_message = Some(if frozen {
                    format!("Conjunto aberto: {total} item(ns). 🔒 Congelado: somente leitura.")
                } else {
                    format!("Conjunto aberto: {total} item(ns) para revisar.")
                });
            }
            Err(error) => {
                self.review_set = None;
                self.review_textures.clear();
                self.review_message = Some(format!("Falha ao abrir o conjunto: {error}"));
            }
        }
    }

    fn review_jump_query(&mut self, query_id: &str) {
        let result = self
            .review_set
            .as_mut()
            .map(|set| set.jump_to_query(query_id));
        match result {
            None => {}
            Some(Ok(())) => {}
            Some(Err(error)) => self.review_message = Some(error.to_string()),
        }
    }

    fn review_set_grade(&mut self, grade: u8) {
        let result = self.review_set.as_mut().map(|set| set.set_grade(grade));
        match result {
            None => {
                self.review_message =
                    Some("Abra um conjunto de avaliação antes de dar notas.".to_owned());
            }
            Some(Ok(())) => {
                self.review_message = Some(format!(
                    "Nota {grade} registrada em memória; Ctrl+S grava labels.jsonl."
                ));
            }
            Some(Err(error)) => self.review_message = Some(error.to_string()),
        }
    }

    /// `Enter`: accepts the AI prelabel, or keeps the current grade when there is none.
    fn review_accept_prelabel(&mut self) {
        let result: Option<Result<String, String>> = self.review_set.as_mut().map(|set| {
            if set.current_prelabel().is_some() {
                set.accept_prelabel()
                    .map(|grade| format!("Pré-rótulo {grade} aceito; Ctrl+S grava labels.jsonl."))
                    .map_err(|error| error.to_string())
            } else if let Some(grade) = set.current_grade() {
                Ok(format!(
                    "Sem pré-rótulo de IA; nota atual {grade} mantida. Ctrl+S grava labels.jsonl."
                ))
            } else {
                Err("sem pré-rótulo de IA para este item: escolha uma nota 0–3.".to_owned())
            }
        });
        match result {
            None => {
                self.review_message =
                    Some("Abra um conjunto de avaliação antes de aceitar pré-rótulos.".to_owned());
            }
            Some(Ok(message)) => self.review_message = Some(message),
            Some(Err(error)) => self.review_message = Some(error),
        }
    }

    fn review_step(&mut self, forward: bool) {
        if self.review_set.is_none() {
            return;
        }
        let moved = self
            .review_set
            .as_mut()
            .is_some_and(|set| if forward { set.next() } else { set.prev() });
        if !moved {
            self.review_message = Some(if forward {
                "Fim da fila de revisão.".to_owned()
            } else {
                "Início da fila de revisão.".to_owned()
            });
        }
    }

    fn review_save(&mut self) {
        let result = self.review_set.as_ref().map(EvalReviewSet::save_labels);
        match result {
            None => {
                self.review_message =
                    Some("Abra um conjunto de avaliação antes de salvar.".to_owned());
            }
            Some(Ok(count)) => {
                let message = format!("{count} rótulo(s) gravado(s) em labels.jsonl.");
                self.review_message = Some(message.clone());
                self.set_toast(message);
            }
            Some(Err(error)) => {
                self.review_message = Some(format!("Não foi possível salvar: {error}"));
            }
        }
    }

    /// Keyboard queue controls: `0..3` grade, `Enter` accept, `Espaço`/`→` next, `←` prev, `Ctrl+S` save.
    fn handle_review_keys(&mut self, ctx: &egui::Context) {
        if self.section != SidebarSection::Review || self.review_set.is_none() {
            return;
        }
        // Never steal keys from the path field (or any other text widget).
        if ctx.wants_keyboard_input() {
            return;
        }
        let grade = ctx.input_mut(|input| {
            [
                egui::Key::Num0,
                egui::Key::Num1,
                egui::Key::Num2,
                egui::Key::Num3,
            ]
            .into_iter()
            .position(|key| input.consume_key(egui::Modifiers::NONE, key))
            .map(|index| index as u8)
        });
        let enter =
            ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
        let forward = ctx.input_mut(|input| {
            input.consume_key(egui::Modifiers::NONE, egui::Key::Space)
                || input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight)
        });
        let back =
            ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft));
        let save = ctx.input_mut(|input| input.consume_key(egui::Modifiers::CTRL, egui::Key::S));

        if let Some(grade) = grade {
            self.review_set_grade(grade);
        }
        if enter {
            self.review_accept_prelabel();
        }
        if save {
            self.review_save();
        }
        if forward {
            self.review_step(true);
        }
        if back {
            self.review_step(false);
        }
    }

    /// Decodes a review preview (`image::open` -> `ColorImage` -> `load_texture`) and caches it.
    fn review_texture(
        &mut self,
        ctx: &egui::Context,
        key: &str,
        path: &Path,
    ) -> Option<TextureHandle> {
        if let Some(cached) = self.review_textures.get(key) {
            return cached.clone();
        }
        let texture = image::open(path).ok().map(|image| {
            // Bound GPU memory: previews are capped at 1280 px on the long edge.
            let image = if image.width() > 1280 || image.height() > 1280 {
                image.thumbnail(1280, 1280)
            } else {
                image
            };
            let rgba = image.to_rgba8();
            let size = [rgba.width() as usize, rgba.height() as usize];
            let color = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
            ctx.load_texture(key, color, egui::TextureOptions::LINEAR)
        });
        self.review_textures.insert(key.to_owned(), texture.clone());
        texture
    }

    /// F3.12: media, query and AI prelabel queue with fast human accept/adjust.
    fn render_review_view(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        ui.heading("📋 Revisão de avaliação");
        ui.label(
            RichText::new(
                "Fila do conjunto real de avaliação (F3.1): mídia, consulta e pré-rótulo de IA. A revisão humana grava labels.jsonl com relevância 0–3, e é esse arquivo que `uv-cli eval freeze` congela. Conjunto congelado é somente leitura.",
            )
            .small()
            .color(Color32::GRAY),
        );
        ui.separator();

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.review_path_draft)
                    .hint_text("Pasta do conjunto (manifest.json, queries.jsonl, labels.jsonl)...")
                    .desired_width(420.0),
            );
            if ui
                .button("📂 Escolher...")
                .on_hover_text("Selecionar a pasta gerada por `uv-cli eval build`")
                .clicked()
                && let Some(folder) = rfd::FileDialog::new()
                    .set_title("Selecionar conjunto de avaliação")
                    .pick_folder()
            {
                self.review_path_draft = folder.display().to_string();
                self.open_review_set();
            }
            if ui.button("Abrir").clicked() {
                self.open_review_set();
            }
            if self.review_set.is_some()
                && ui
                    .button("🔄 Recarregar")
                    .on_hover_text("Reler o conjunto do disco, descartando notas não salvas")
                    .clicked()
            {
                self.open_review_set();
            }
        });
        if let Some(message) = self.review_message.clone() {
            ui.label(
                RichText::new(message)
                    .small()
                    .color(Color32::from_rgb(148, 163, 184)),
            );
        }
        ui.add_space(4.0);

        let Some(set) = self.review_set.as_ref() else {
            ui.add_space(20.0);
            ui.label(
                RichText::new(
                    "Nenhum conjunto aberto. Informe a pasta gerada por `uv-cli eval build` e clique em Abrir.",
                )
                .color(Color32::GRAY),
            );
            return;
        };
        if set.total() == 0 {
            ui.label(
                RichText::new(
                    "O conjunto não tem pré-rótulos de IA nem rótulos humanos: rode `uv-cli eval build` e confira queries.draft.jsonl / labels.draft.jsonl.",
                )
                .color(Color32::from_rgb(250, 204, 21)),
            );
            return;
        }

        let is_frozen = set.is_frozen();
        let total = set.total();
        let reviewed = set.reviewed();
        let cursor = set.cursor();
        let queries = set.queries().to_vec();
        let current = set.current().cloned();
        let current_query = set.current_query().cloned();
        let current_grade = set.current_grade();
        let current_prelabel = set.current_prelabel();
        let media_kind = current
            .as_ref()
            .and_then(|item| set.media_kind(&item.media).map(str::to_owned));
        let media_path = current
            .as_ref()
            .and_then(|item| set.media_path(&item.media).ok());
        let media_name = current.as_ref().map(|item| item.media.clone());

        if is_frozen {
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(69, 26, 3))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(
                            "🔒 Conjunto congelado (frozen.json): somente leitura. Notas e Ctrl+S são recusados; edite uma cópia do conjunto para revisar.",
                        )
                        .color(Color32::from_rgb(253, 186, 116)),
                    );
                });
            ui.add_space(4.0);
        }

        ui.horizontal(|ui| {
            ui.label("Consulta:");
            let selected_label = current_query
                .as_ref()
                .map(|query| format!("{} — {}", query.id, query.query))
                .unwrap_or_else(|| "—".to_owned());
            egui::ComboBox::from_id_salt("uv_review_query")
                .selected_text(selected_label)
                .width(520.0)
                .show_ui(ui, |ui| {
                    for query in &queries {
                        let selected = current_query
                            .as_ref()
                            .is_some_and(|current| current.id == query.id);
                        let text = if query.negative {
                            format!("{} — {} (negativa)", query.id, query.query)
                        } else {
                            format!("{} — {}", query.id, query.query)
                        };
                        if ui.selectable_label(selected, text).clicked() {
                            self.review_jump_query(&query.id);
                        }
                    }
                });
        });
        ui.add(
            egui::ProgressBar::new(reviewed as f32 / total as f32).text(format!(
                "{reviewed} de {total} revisados · item {}/{total}",
                cursor + 1
            )),
        );
        ui.separator();

        ui.horizontal_top(|ui| {
            let thumb_width = (ui.available_width() * 0.42).clamp(240.0, 620.0);
            egui::Frame::group(ui.style())
                .fill(Color32::from_rgb(17, 24, 39))
                .show(ui, |ui| {
                    ui.set_width(thumb_width);
                    ui.set_min_height(thumb_width * 0.62);
                    ui.vertical_centered(|ui| {
                        let texture = media_path.as_deref().zip(media_name.as_deref()).and_then(
                            |(path, name)| {
                                self.review_texture(ctx, &format!("review:{name}"), path)
                            },
                        );
                        match texture {
                            Some(texture) => {
                                let size = texture.size_vec2();
                                let scale = (thumb_width / size.x.max(1.0))
                                    .min((thumb_width * 0.62) / size.y.max(1.0))
                                    .max(0.01);
                                ui.add(egui::Image::new(egui::load::SizedTexture::new(
                                    texture.id(),
                                    size * scale,
                                )));
                            }
                            None => {
                                ui.add_space(24.0);
                                ui.label(
                                    RichText::new(
                                        "Prévia indisponível (vídeo/áudio ou arquivo ausente)",
                                    )
                                    .small()
                                    .color(Color32::GRAY),
                                );
                            }
                        }
                    });
                });
            ui.add_space(12.0);
            ui.vertical(|ui| {
                if let Some(query) = &current_query {
                    ui.label(RichText::new(&query.query).heading());
                    let lang = if query.lang.is_empty() {
                        "und"
                    } else {
                        query.lang.as_str()
                    };
                    let split = if query.split.is_empty() {
                        "?"
                    } else {
                        query.split.as_str()
                    };
                    ui.label(
                        RichText::new(format!("{} · {} · split {}", query.id, lang, split))
                            .small()
                            .color(Color32::GRAY),
                    );
                    if query.negative {
                        ui.label(
                            RichText::new(
                                "Consulta negativa: nenhuma mídia deve ser relevante (nota 0).",
                            )
                            .small()
                            .color(Color32::from_rgb(250, 204, 21)),
                        );
                    }
                }
                if let Some(name) = &media_name {
                    let kind = media_kind
                        .as_deref()
                        .map(|kind| format!(" · {kind}"))
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!("Mídia: {name}{kind}"))
                            .small()
                            .color(Color32::GRAY),
                    );
                }
                ui.add_space(8.0);
                match current_prelabel {
                    Some(grade) => ui.label(
                        RichText::new(format!(
                            "Pré-rótulo de IA: {grade} — {}",
                            grade_label(grade)
                        ))
                        .color(Color32::from_rgb(147, 197, 253)),
                    ),
                    None => ui.label(
                        RichText::new(
                            "⚠ Sem pré-rótulo de IA para este item: escolha uma nota 0–3.",
                        )
                        .color(Color32::from_rgb(250, 204, 21)),
                    ),
                };
                ui.label(match current_grade {
                    Some(grade) => format!("Nota atual: {grade} — {}", grade_label(grade)),
                    None => "Nota atual: sem nota".to_owned(),
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    for grade in 0..=MAX_GRADE {
                        let label = if current_grade == Some(grade) {
                            format!("[{grade}]")
                        } else {
                            format!("{grade}")
                        };
                        if ui
                            .add_enabled(!is_frozen, egui::Button::new(label))
                            .on_hover_text(format!("Nota {grade}: {}", grade_label(grade)))
                            .clicked()
                        {
                            self.review_set_grade(grade);
                        }
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            !is_frozen,
                            egui::Button::new("✔ Aceitar pré-rótulo (Enter)"),
                        )
                        .clicked()
                    {
                        self.review_accept_prelabel();
                    }
                    if ui.button("← Anterior").clicked() {
                        self.review_step(false);
                    }
                    if ui.button("→ Próximo (Espaço)").clicked() {
                        self.review_step(true);
                    }
                    if ui
                        .add_enabled(!is_frozen, egui::Button::new("💾 Salvar (Ctrl+S)"))
                        .clicked()
                    {
                        self.review_save();
                    }
                });
            });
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
            let mut watch_auto = self.snapshot.runtime_settings.watch_directories_auto;
            if ui
                .checkbox(&mut watch_auto, "👁 Monitorar pastas automaticamente")
                .on_hover_text(
                    "Observa alterações no disco em tempo real e indexa novos arquivos automaticamente",
                )
                .changed()
            {
                self.set_watch_directories_auto(watch_auto);
                self.set_toast(if watch_auto {
                    "Monitoramento automático de pastas ativado."
                } else {
                    "Monitoramento automático de pastas desativado."
                });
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
                        .small_button("🔄")
                        .on_hover_text("Atualizar indexação desta pasta")
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        let _ = self.service.send(AppCommand::UpdateLibraryIndex {
                            library: lib,
                            root: Some(root.clone()),
                        });
                        self.set_toast(format!(
                            "Atualizando indexação de {}",
                            display_clean_path(&root)
                        ));
                    }
                    if ui
                        .small_button("⚡")
                        .on_hover_text("Reindexar esta pasta do zero")
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        self.request_confirmation(PendingConfirmation {
                            title: "Reindexar pasta".into(),
                            message: confirm_reindex_message(
                                self.count_assets_under(&root),
                                Some(&root),
                            ),
                            confirm_label: "Reindexar".into(),
                            action: ConfirmAction::Reindex {
                                library: lib,
                                root: Some(root.clone()),
                            },
                        });
                    }
                    if ui
                        .small_button("⏏")
                        .on_hover_text(
                            "Ejetar / Remover pasta da biblioteca (mantém o cache de indexação)",
                        )
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        let remove_assets = self.remove_root_delete_assets;
                        self.request_confirmation(PendingConfirmation {
                            title: if remove_assets {
                                "Remover pasta da biblioteca"
                            } else {
                                "Ejetar pasta"
                            }
                            .into(),
                            message: confirm_remove_root_message(
                                &root,
                                self.count_assets_under(&root),
                                remove_assets,
                            ),
                            confirm_label: if remove_assets { "Remover" } else { "Ejetar" }.into(),
                            action: ConfirmAction::RemoveRoot {
                                library: lib,
                                path: root.clone(),
                                remove_assets,
                            },
                        });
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
                                .small_button("⏏ Ejetar Volume")
                                .on_hover_text("Solicitar ejeção segura deste volume no Windows (as mídias indexadas e o cache são preservados na biblioteca)")
                                .clicked()
                        {
                            self.request_confirmation(PendingConfirmation {
                                title: "Ejetar volume".into(),
                                message: format!(
                                    "Solicitar a ejeção segura de {} ({})? A biblioteca e o cache são preservados.",
                                    vol.label, vol.id
                                ),
                                confirm_label: "Ejetar".into(),
                                action: ConfirmAction::EjectVolume {
                                    mount_path: m.clone(),
                                },
                            });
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
                ui.label(format!(
                    "Providers em uso: {}",
                    if dep.providers_in_use.is_empty() {
                        "nenhum modelo carregado ainda".to_owned()
                    } else {
                        dep.providers_in_use.join(" · ")
                    }
                ));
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
                        && let Ok(exe) = std::env::current_exe() {
                            let _ = std::process::Command::new(exe).spawn();
                            let _ = self.service.send(AppCommand::Shutdown);
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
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
                    let label = if secs == 0 {
                        "0 = Ilimitado (100% do vídeo)".to_string()
                    } else {
                        format!("{secs}s")
                    };
                    if ui.add(egui::Slider::new(&mut secs, 0..=300).text(label)).changed() {
                        edited.max_audio_transcribe_secs = u64::from(secs);
                        apply_settings = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Predefinições:").small().color(Color32::GRAY));
                    for (lbl, val) in [
                        ("0s (Ilimitado / 100%)", 0u64),
                        ("30s", 30),
                        ("60s", 60),
                        ("120s", 120),
                        ("300s", 300),
                    ] {
                        if ui
                            .selectable_label(edited.max_audio_transcribe_secs == val, lbl)
                            .clicked()
                        {
                            edited.max_audio_transcribe_secs = val;
                            apply_settings = true;
                        }
                    }
                });
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(
                    RichText::new("4. Conteúdo Adulto (local, opcional e sem censura)").strong(),
                );
                ui.label(
                    RichText::new(
                        "O score adulto é calculado localmente por mídia. Nada é censurado: \
                         conteúdo adulto continua indexado, tagueado e buscável.",
                    )
                    .small()
                    .color(Color32::GRAY),
                );
                if ui
                    .checkbox(
                        &mut edited.adult_filter_default,
                        "Filtrar conteúdo adulto por padrão (filtro opcional, local, desligado por padrão)",
                    )
                    .on_hover_text(
                        "Quando ligado, a grade e a busca escondem itens com score adulto local alto. \
                         É uma escolha sua, apenas local: nada é enviado para fora nem removido do índice. \
                         Digite adulto:sim na busca para ver o conteúdo adulto mesmo com o filtro ligado.",
                    )
                    .changed()
                {
                    apply_settings = true;
                }
                if ui
                    .checkbox(
                        &mut edited.discrete_mode,
                        "Modo discreto: desfocar miniaturas com score adulto alto (modo discreto apenas visual)",
                    )
                    .on_hover_text(
                        "Apenas apresentação: desfoca as miniaturas de itens com score adulto local alto. \
                         Nada é removido, ocultado da busca ou reordenado; abrir a mídia continua funcionando.",
                    )
                    .changed()
                {
                    apply_settings = true;
                }
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(
                    RichText::new("5. Armazenamento, Monitoramento & Cache de Indexação").strong(),
                );
                if ui
                    .checkbox(
                        &mut edited.watch_directories_auto,
                        "Monitorar diretórios/unidades anexadas automaticamente para indexar novos arquivos",
                    )
                    .on_hover_text(
                        "Observa pastas e unidades anexadas em tempo real e indexa novos arquivos automaticamente",
                    )
                    .changed()
                {
                    apply_settings = true;
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .button("🔄 Atualizar Indexação (Novos e Incompletos)")
                        .on_hover_text(
                            "Varre as pastas e indexa arquivos novos ou incompletos, ignorando os já concluídos e restaurando pastas reconectadas",
                        )
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        let _ = self.service.send(AppCommand::UpdateLibraryIndex {
                            library: lib,
                            root: None,
                        });
                        self.set_toast("Atualização incremental da indexação iniciada.");
                    }
                    if ui
                        .button("⚡ Reindexar Biblioteca Completa")
                        .on_hover_text("Força a reindexação de todos os arquivos da biblioteca do zero")
                        .clicked()
                        && let Some(lib) = self.snapshot.library_id.clone()
                    {
                        self.request_confirmation(PendingConfirmation {
                            title: "Reindexar biblioteca completa".into(),
                            message: confirm_reindex_message(self.snapshot.assets.len(), None),
                            confirm_label: "Reindexar".into(),
                            action: ConfirmAction::Reindex {
                                library: lib,
                                root: None,
                            },
                        });
                    }
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Arquivos destacados/não ativos em cache: {}",
                            self.snapshot.detached_asset_count
                        ))
                        .small(),
                    );
                    ui.label(RichText::new("|").small().color(Color32::GRAY));
                    ui.label(
                        RichText::new(format!(
                            "Espaço em cache não utilizado: {}",
                            format_file_size(self.snapshot.unused_cache_bytes)
                        ))
                        .small(),
                    );
                });

                ui.add_space(4.0);
                if ui
                    .button("🧹 Limpar arquivos de indexação não utilizados")
                    .on_hover_text(
                        "Exclui registros de arquivos desanexados e apaga miniaturas órfãs do disco para liberar espaço",
                    )
                    .clicked()
                    && let Some(lib) = self.snapshot.library_id.clone()
                {
                    self.request_confirmation(PendingConfirmation {
                        title: "Limpar indexação não utilizada".into(),
                        message: format!(
                            "Excluir {} registro(s) desanexado(s) e apagar miniaturas órfãs ({} em cache)? Os arquivos originais não são tocados.",
                            self.snapshot.detached_asset_count,
                            format_file_size(self.snapshot.unused_cache_bytes)
                        ),
                        confirm_label: "Limpar".into(),
                        action: ConfirmAction::PurgeUnusedCache { library: lib },
                    });
                }
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new("6. Inventário de Modelos de IA (models/manifest.json)").strong());
                if self.snapshot.model_inventory.is_empty() {
                    ui.label(RichText::new("Nenhum manifesto carregado.").color(Color32::GRAY));
                } else {
                    let runtime_warning =
                        model_runtime_warning(edited.execution_provider, &self.snapshot.model_inventory);
                    if let Some(warning) = runtime_warning {
                        ui.label(RichText::new(warning).color(Color32::from_rgb(251, 191, 36)));
                    }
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
                            ui.label(
                                RichText::new(model_runtime_label(m))
                                    .small()
                                    .color(model_runtime_color(&m.active_provider)),
                            );
                        });
                    }
                }
            });

            ui.add_space(8.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(RichText::new("7. Integrações & Manutenção").strong());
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
                    if ui.button("📂 Abrir Pasta de Logs").clicked() {
                        let ldir = default_app_data_dir().join("logs");
                        let _ = std::fs::create_dir_all(&ldir);
                        let _ = self.service.show_in_explorer(&ldir);
                    }
                    if ui
                        .button("🧹 Limpar Cache de Miniaturas")
                        .on_hover_text("Remove miniaturas em disco; serão regeneradas na próxima reindexação")
                        .clicked()
                    {
                        self.request_confirmation(PendingConfirmation {
                            title: "Limpar cache de miniaturas".into(),
                            message: "Apagar as miniaturas em disco? Elas serão regeneradas na próxima indexação; nada da biblioteca é perdido.".into(),
                            confirm_label: "Limpar".into(),
                            action: ConfirmAction::ClearThumbCache,
                        });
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
                        self.request_confirmation(PendingConfirmation {
                            title: "Reprocessar IA".into(),
                            message: format!(
                                "Reprocessar IA em {} mídia(s)? OCR, fala, embeddings e rostos serão recalculados; estrelas, favoritos e tags são preservados.",
                                self.snapshot.assets.len()
                            ),
                            confirm_label: "Reprocessar".into(),
                            action: ConfirmAction::ReprocessAi,
                        });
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

        let filtered_ids: Vec<AssetId> = self.filtered_assets().iter().map(|a| a.id).collect();
        let total_count = filtered_ids.len();
        let current_idx = filtered_ids.iter().position(|&id| id == modal.asset_id);
        let has_prev = current_idx.is_some_and(|idx| idx > 0);
        let has_next = current_idx.is_some_and(|idx| idx + 1 < total_count);

        let wants_kb = ctx.wants_keyboard_input();
        // F5.10: F and F11 toggle native fullscreen; leaving it restores the previous window.
        let fullscreen_pressed = !wants_kb
            && ctx.input(|i| i.key_pressed(egui::Key::F) || i.key_pressed(egui::Key::F11));
        if fullscreen_pressed {
            modal.is_fullscreen = !modal.is_fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(modal.is_fullscreen));
        }

        let left_pressed = !wants_kb && ctx.input(|i| i.key_pressed(egui::Key::ArrowLeft));
        let right_pressed = !wants_kb && ctx.input(|i| i.key_pressed(egui::Key::ArrowRight));

        if left_pressed && has_prev {
            if let Some(idx) = current_idx {
                let prev_id = filtered_ids[idx - 1];
                if let Some(target) = self.find_asset(prev_id).cloned() {
                    self.switch_modal_asset(&mut modal, &target);
                }
            }
        } else if right_pressed
            && has_next
            && let Some(idx) = current_idx
        {
            let next_id = filtered_ids[idx + 1];
            if let Some(target) = self.find_asset(next_id).cloned() {
                self.switch_modal_asset(&mut modal, &target);
            }
        }

        let asset = modal.asset.clone();

        let current_idx = filtered_ids.iter().position(|&id| id == modal.asset_id);
        let has_prev = current_idx.is_some_and(|idx| idx > 0);
        let has_next = current_idx.is_some_and(|idx| idx + 1 < total_count);

        // F5.10: preload the previous/next media in the background and upload finished previews.
        if modal.prefetch.is_none() {
            modal.prefetch = Some(ViewerCache::new(ctx.clone(), 4));
        }
        if let Some(prefetch) = modal.prefetch.as_mut() {
            prefetch.poll(ctx);
        }
        let (previous_id, next_id) = viewer_neighbours(&filtered_ids, modal.asset_id);
        for neighbour in [previous_id, next_id].into_iter().flatten() {
            if let Some(target) = self.find_asset(neighbour).cloned() {
                let path = self.viewer_prefetch_path(&target);
                if let Some(prefetch) = modal.prefetch.as_mut() {
                    prefetch.request(neighbour, path);
                }
            }
        }

        let mut keep_open = true;
        let title = format!("Visualizador & Player — {}", asset.file_name);
        let screen_rect = ctx.screen_rect();
        let mut window = egui::Window::new(title)
            .open(&mut keep_open)
            .collapsible(false)
            // A remembered position from a previous monitor/session must never leave the player
            // off-screen (which looks exactly like "the player did not open").
            .constrain_to(screen_rect);

        if modal.is_fullscreen {
            window = window
                .fixed_pos(screen_rect.min)
                .fixed_size(screen_rect.size())
                .resizable(false);
        } else {
            window = window
                .default_size([960.0, 680.0])
                .min_size([480.0, 360.0])
                .resizable(true);
        }

        let mut switch_to_id: Option<AssetId> = None;

        window.show(ctx, |ui| {
            ui.horizontal(|ui| {
                let prev_btn = ui
                    .add_enabled(has_prev, egui::Button::new("◀ Anterior (←)"))
                    .on_hover_text("Arquivo anterior na lista filtrada (atalho: Seta Esquerda)");
                if prev_btn.clicked()
                    && has_prev
                    && let Some(idx) = current_idx
                {
                    switch_to_id = Some(filtered_ids[idx - 1]);
                }

                let next_btn = ui
                    .add_enabled(has_next, egui::Button::new("Próximo (→) ▶"))
                    .on_hover_text("Próximo arquivo na lista filtrada (atalho: Seta Direita)");
                if next_btn.clicked()
                    && has_next
                    && let Some(idx) = current_idx
                {
                    switch_to_id = Some(filtered_ids[idx + 1]);
                }

                if let Some(idx) = current_idx {
                    ui.label(
                        RichText::new(format!("{}/{}", idx + 1, total_count))
                            .small()
                            .color(Color32::GRAY),
                    );
                }

                ui.separator();

                let max_label = if modal.is_fullscreen {
                    "🗗 Restaurar (F/F11)"
                } else {
                    "⛶ Tela Cheia (F/F11)"
                };
                if ui
                    .button(max_label)
                    .on_hover_text("Fullscreen nativo do sistema; Esc sai do fullscreen antes de fechar")
                    .clicked()
                {
                    modal.is_fullscreen = !modal.is_fullscreen;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(
                        modal.is_fullscreen,
                    ));
                }

                ui.separator();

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
                        let video_h = (ui.available_height() - 130.0).max(280.0);
                        let avail = Vec2::new(ui.available_width().max(320.0), video_h);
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
                            .add(
                                egui::Slider::new(&mut pos_f, 0.0..=(dur as f64)).text(format!(
                                    "{} / {}",
                                    format_ts_ms(ctrl.position_ms),
                                    format_ts_ms(dur)
                                )),
                            )
                            .changed()
                        {
                            let _ = ctrl.seek(pos_f.round() as i64);
                        }

                        // Interactive marker timeline strip
                        let strip_w = ui.available_width().max(240.0);
                        let (strip_rect, strip_resp) =
                            ui.allocate_exact_size(Vec2::new(strip_w, 22.0), egui::Sense::click());
                        ui.painter()
                            .rect_filled(strip_rect, 4.0, Color32::from_rgb(20, 25, 34));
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
                            ui.separator();
                            // F5.11: volume lives on the controller and is applied to the sink.
                            let mut volume = ctrl.volume();
                            if ui
                                .add(
                                    egui::Slider::new(&mut volume, 0.0..=1.0)
                                        .show_value(false)
                                        .text("🔊 Volume"),
                                )
                                .changed()
                            {
                                ctrl.set_volume(volume);
                            }
                            let muted = ctrl.is_muted();
                            if ui
                                .selectable_label(muted, "🔇 Mudo")
                                .on_hover_text("Silenciar sem perder o volume ajustado")
                                .clicked()
                            {
                                ctrl.set_muted(!muted);
                            }
                        });
                    });

                    cols[1].vertical(|ui| {
                        ui.label(RichText::new("Momentos & Transcrição Clicável").strong());
                        ui.separator();
                        let markers_h = (ui.available_height() - 30.0).max(280.0);
                        egui::ScrollArea::vertical()
                            .max_height(markers_h)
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
                                let spans: Vec<(TsMs, TsMs)> =
                                    markers.iter().map(|mk| (mk.start_ms, mk.end_ms)).collect();
                                // F5.11: highlight the segment being spoken right now.
                                let active_idx = active_segment_index(&spans, ctrl.position_ms);
                                let mut active_response = None;
                                for (idx, mk) in markers.iter().enumerate() {
                                    let active = active_idx == Some(idx);
                                    let response = ui.selectable_label(
                                        active,
                                        format!("[{}] {}", format_ts_ms(mk.start_ms), mk.label),
                                    );
                                    if response.clicked() {
                                        let _ = ctrl.seek(mk.start_ms);
                                    }
                                    if active {
                                        active_response = Some(response);
                                    }
                                }
                                // Follow playback only when the active line changes.
                                if active_idx != modal.last_active_segment {
                                    modal.last_active_segment = active_idx;
                                    if let Some(response) = active_response {
                                        response.scroll_to_me(Some(egui::Align::Center));
                                    }
                                }
                            });
                    });
                });
            } else {
                // High-resolution photo viewer (asset.path -> thumb_1024 -> thumb_256)
                // F5.10: a prefetched neighbour texture is already decoded and ready.
                if modal.photo_texture.is_none()
                    && let Some((texture, _)) =
                        modal.prefetch.as_mut().and_then(|cache| cache.get(asset.id))
                {
                    modal.photo_texture = Some(texture);
                }
                if modal.photo_texture.is_none() {
                    let mut opened_img = None;
                    if asset.path.is_file()
                        && let Ok(img) = image::open(&asset.path)
                    {
                        opened_img = Some(img);
                    }
                    if opened_img.is_none()
                        && let Some(p1024) =
                            self.resolve_thumb_path(asset.thumb_1024_path.as_deref())
                        && p1024.is_file()
                        && let Ok(img) = image::open(&p1024)
                    {
                        opened_img = Some(img);
                    }
                    if opened_img.is_none()
                        && let Some(p256) = self.resolve_thumb_path(asset.thumb_256_path.as_deref())
                        && p256.is_file()
                        && let Ok(img) = image::open(&p256)
                    {
                        opened_img = Some(img);
                    }
                    if let Some(img) = opened_img {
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

                // Photo Zoom controls: Ajustar, 1:1, continuous 50%..400% slider
                ui.horizontal(|ui| {
                    let is_fit = modal.zoom_factor <= 0.0;
                    if ui
                        .selectable_label(is_fit, "↔ Ajustar")
                        .on_hover_text("Ajustar imagem proporcionalmente ao viewport")
                        .clicked()
                    {
                        modal.zoom_factor = 0.0;
                        modal.pan = Vec2::ZERO;
                    }
                    let is_1to1 = (modal.zoom_factor - 1.0).abs() < 0.01;
                    if ui
                        .selectable_label(is_1to1, "🔍 1:1")
                        .on_hover_text("Escala real 100% de pixels")
                        .clicked()
                    {
                        modal.zoom_factor = 1.0;
                        modal.pan = Vec2::ZERO;
                    }

                    ui.label("Zoom:");
                    let mut current_pct = if modal.zoom_factor <= 0.0 {
                        100.0
                    } else {
                        modal.zoom_factor * 100.0
                    };
                    if ui
                        .add(
                            egui::Slider::new(&mut current_pct, 50.0..=400.0)
                                .suffix("%")
                                .show_value(true),
                        )
                        .changed()
                    {
                        modal.zoom_factor = clamp_photo_zoom(current_pct / 100.0);
                        modal.pan = Vec2::ZERO;
                    }

                    if let (Some(w), Some(h)) = (asset.width, asset.height) {
                        ui.label(
                            RichText::new(format!("{w} × {h} px"))
                                .small()
                                .color(Color32::GRAY),
                        );
                    }
                });
                ui.separator();

                if let Some(tex) = &modal.photo_texture {
                    let tex_size = tex.size_vec2();
                    let orig = Vec2::new(
                        asset.width.unwrap_or(tex_size.x as u32).max(1) as f32,
                        asset.height.unwrap_or(tex_size.y as u32).max(1) as f32,
                    );
                    let available = ui.available_size();
                    let viewport = Vec2::new(available.x.max(64.0), available.y.max(64.0));
                    let (rect, response) =
                        ui.allocate_exact_size(viewport, egui::Sense::click_and_drag());
                    let center = rect.center();

                    // F5.10: plain scroll zooms at the cursor, keeping that image point fixed.
                    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                    if response.hovered() && scroll_y.abs() > 0.1 {
                        let cursor = ui
                            .input(|i| i.pointer.hover_pos())
                            .unwrap_or(center);
                        let (zoom, pan) = zoom_at_cursor(
                            modal.zoom_factor,
                            modal.pan,
                            cursor,
                            center,
                            scroll_y,
                            orig,
                            viewport,
                        );
                        modal.zoom_factor = zoom;
                        modal.pan = pan;
                        ctx.request_repaint();
                    }

                    // F5.10: drag with the left or middle mouse button to pan.
                    if response.dragged() {
                        modal.pan += response.drag_delta();
                    } else if response.hovered()
                        && ui.input(|i| i.pointer.button_down(egui::PointerButton::Middle))
                    {
                        modal.pan += ui.input(|i| i.pointer.delta());
                    }

                    // F5.10: double click toggles 1:1 / fit.
                    if response.double_clicked() {
                        modal.zoom_factor = if modal.zoom_factor <= 0.0 { 1.0 } else { 0.0 };
                        modal.pan = Vec2::ZERO;
                    }

                    let display = viewer_display_size(modal.zoom_factor, orig, viewport);
                    modal.pan = clamp_viewer_pan(modal.pan, display, viewport);
                    let image_rect = egui::Rect::from_center_size(center + modal.pan, display);
                    ui.painter().with_clip_rect(rect).image(
                        tex.id(),
                        image_rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    ui.painter().text(
                        rect.left_bottom() + egui::vec2(8.0, -6.0),
                        egui::Align2::LEFT_BOTTOM,
                        "Arraste para mover · scroll amplia no cursor · duplo clique alterna 1:1/Ajustar",
                        egui::FontId::proportional(11.0),
                        self.theme.colors.text_muted,
                    );
                } else {
                    ui.label("Não foi possível decodificar a imagem para preview.");
                }
            }
        });

        if let Some(target_id) = switch_to_id
            && let Some(target) = self
                .snapshot
                .assets
                .iter()
                .find(|a| a.id == target_id)
                .cloned()
        {
            self.switch_modal_asset(&mut modal, &target);
            ctx.request_repaint();
        }

        if keep_open {
            self.player_modal = Some(modal);
        } else if modal.is_fullscreen {
            // F5.10: leaving the viewer always restores the native window.
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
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
                        let _ = self.service.send(AppCommand::UpdateLibraryIndex {
                            library: lib,
                            root: None,
                        });
                        self.set_toast("Atualizando indexação da biblioteca...");
                    }
                }
                "reindex.all" => {
                    if let Some(lib) = self.snapshot.library_id.clone() {
                        let _ = self.service.send(AppCommand::ReindexLibrary {
                            library: lib,
                            root: None,
                        });
                        self.set_toast("Reindexando biblioteca completa do zero...");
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

impl UltraVisionGui {
    fn request_confirmation(&mut self, confirmation: PendingConfirmation) {
        self.confirmation = Some(confirmation);
    }

    fn count_assets_under(&self, root: &Path) -> usize {
        self.snapshot
            .assets
            .iter()
            .filter(|asset| asset.path.starts_with(root))
            .count()
    }

    fn execute_confirmed(&mut self, action: ConfirmAction) {
        match action {
            ConfirmAction::Reindex { library, root } => {
                let _ = self.service.send(AppCommand::ReindexLibrary {
                    library,
                    root: root.clone(),
                });
                self.set_toast(match root {
                    Some(root) => format!("Reindexando do zero: {}", display_clean_path(&root)),
                    None => "Reindexando biblioteca completa do zero...".to_owned(),
                });
            }
            ConfirmAction::RemoveRoot {
                library,
                path,
                remove_assets,
            } => {
                let _ = self.service.send(AppCommand::RemoveRoot {
                    library,
                    path: path.clone(),
                    remove_assets,
                });
                self.set_toast(if remove_assets {
                    format!(
                        "Pasta removida da biblioteca: {}",
                        display_clean_path(&path)
                    )
                } else {
                    format!(
                        "Pasta ejetada da biblioteca (cache mantido): {}",
                        display_clean_path(&path)
                    )
                });
            }
            ConfirmAction::ReprocessAi => {
                self.service.reprocess_all_ai();
                self.set_toast("Reprocessando IA em todas as mídias...");
            }
            ConfirmAction::PurgeUnusedCache { library } => {
                let _ = self
                    .service
                    .send(AppCommand::PurgeUnusedIndexCache { library });
                self.snapshot.detached_asset_count = 0;
                self.snapshot.unused_cache_bytes = 0;
                self.set_toast("Arquivos de indexação não utilizados limpos com sucesso.");
            }
            ConfirmAction::ClearThumbCache => {
                self.service.clear_thumb_cache();
                self.thumb_pool.clear();
                self.set_toast("Cache de miniaturas limpo.");
            }
            ConfirmAction::EjectVolume { mount_path } => {
                let _ = self.service.send(AppCommand::EjectVolume {
                    mount_path: mount_path.clone(),
                });
                self.set_toast(format!(
                    "Ejeção solicitada para {}",
                    display_clean_path(&mount_path)
                ));
            }
            ConfirmAction::DeleteFiles { library, ids } => {
                let count = ids.len();
                let removed: HashSet<AssetId> = ids.iter().copied().collect();
                let _ = self.service.send(AppCommand::DeleteAssets {
                    library,
                    assets: ids,
                });
                self.selected_assets.retain(|id| !removed.contains(id));
                if self
                    .primary_selected
                    .is_some_and(|id| removed.contains(&id))
                {
                    self.primary_selected = None;
                }
                self.set_toast(format!("Apagando {count} arquivo(s) definitivamente..."));
                self.notifications.push(
                    NotificationSeverity::Warning,
                    format!(
                        "{count} arquivo(s) serão apagados do disco. Esta ação não pode ser desfeita."
                    ),
                );
            }
            ConfirmAction::RemoveAssets { ids } => {
                let count = ids.len();
                let removed: HashSet<AssetId> = ids.iter().copied().collect();
                let _ = self.service.send(AppCommand::RemoveAssets {
                    assets: ids.clone(),
                });
                self.selected_assets.retain(|id| !removed.contains(id));
                if self
                    .primary_selected
                    .is_some_and(|id| removed.contains(&id))
                {
                    self.primary_selected = None;
                }
                self.set_toast(format!(
                    "{count} mídia(s) removida(s) do catálogo (arquivos preservados)."
                ));
                self.notifications.push(
                    NotificationSeverity::Warning,
                    format!(
                        "{count} mídia(s) removida(s) do catálogo. Os arquivos originais foram preservados; reanexar a pasta restaura as entradas."
                    ),
                );
            }
            ConfirmAction::MergePeople { target, sources } => {
                let merge_count = sources.len();
                let _ = self
                    .service
                    .send(AppCommand::MergePeople { target, sources });
                self.set_toast(format!(
                    "Mesclando {merge_count} pessoa(s) no destino escolhido."
                ));
            }
            ConfirmAction::RemoveSmartFolder { id, name } => {
                self.service.remove_smart_folder(id.clone());
                if self.active_smart_folder.as_deref() == Some(id.as_str()) {
                    self.active_smart_folder = None;
                }
                self.smart_folder_edit = None;
                self.set_toast(format!("Smart folder \"{name}\" removida."));
            }
        }
    }

    /// F6.13: dry-run preview, template order, move/copy and destination root.
    fn render_organize_panel(&mut self, ctx: &egui::Context) {
        if !self.organize_open {
            return;
        }
        let theme = self.theme;
        let mut open = self.organize_open;
        let mut pick_folder = false;
        let mut action: Option<AppCommand> = None;
        egui::Window::new("🗂 Organizar mídias")
            .open(&mut open)
            .default_width(560.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.label(
                    RichText::new(
                        "Dry-run primeiro. Nada é reindexado: o asset_id, as derivadas e os vetores continuam válidos; só o caminho e o FTS mudam.",
                    )
                    .small()
                    .color(theme.colors.text_muted),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label("Destino:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.organize_destination)
                            .desired_width(380.0)
                            .hint_text("E:\\Organizado"),
                    );
                    if ui.button("Escolher...").clicked() {
                        pick_folder = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Modo:");
                    ui.selectable_value(&mut self.organize_copy, false, "Mover (padrão)");
                    ui.selectable_value(&mut self.organize_copy, true, "Copiar (teste)");
                });
                ui.horizontal(|ui| {
                    ui.label("Escopo:");
                    ui.radio_value(
                        &mut self.organize_scope,
                        OrganizeScope::Selected,
                        format!("Selecionados ({})", self.selected_assets.len()),
                    );
                    ui.radio_value(
                        &mut self.organize_scope,
                        OrganizeScope::All,
                        format!("Todas ({})", self.snapshot.assets.len()),
                    );
                    ui.add_enabled_ui(self.duplicate_compare.is_some(), |ui| {
                        ui.radio_value(
                            &mut self.organize_scope,
                            OrganizeScope::ComparedGroup,
                            "Grupo comparado",
                        );
                    });
                });
                ui.add_space(4.0);
                ui.label(RichText::new("Ordem das pastas (marque e reordene):").strong());
                for key in MOVE_CRITERIA {
                    let checked = self.organize_template.iter().any(|item| item == key);
                    let position = self
                        .organize_template
                        .iter()
                        .position(|item| item == key);
                    ui.horizontal(|ui| {
                        let mut is_checked = checked;
                        if ui
                            .checkbox(&mut is_checked, move_criterion_label(key))
                            .changed()
                        {
                            if is_checked {
                                if !self.organize_template.iter().any(|item| item == key) {
                                    self.organize_template.push(key.to_owned());
                                }
                            } else {
                                self.organize_template.retain(|item| item != key);
                            }
                        }
                        if let Some(index) = position {
                            if ui.small_button("↑").on_hover_text("Subir").clicked() && index > 0 {
                                self.organize_template.swap(index, index - 1);
                            }
                            if ui.small_button("↓").on_hover_text("Descer").clicked()
                                && index + 1 < self.organize_template.len()
                            {
                                self.organize_template.swap(index, index + 1);
                            }
                        }
                    });
                }
                ui.add_space(6.0);
                let library = self.snapshot.library_id.clone();
                ui.horizontal(|ui| {
                    let ids = self.organize_asset_ids();
                    if ui.button("🔎 Pré-visualizar").clicked()
                        && let Some(library) = library.clone()
                    {
                        if ids.is_empty() {
                            self.organize_status =
                                "Nenhuma mídia no escopo escolhido.".to_owned();
                        } else if self.organize_template.is_empty() {
                            self.organize_status =
                                "Escolha pelo menos um critério de pasta.".to_owned();
                        } else {
                            action = Some(AppCommand::PreviewMovePlan {
                                library,
                                spec: self.current_move_spec(),
                            });
                        }
                    }
                    if ui.button("🗂 Organizar agora").clicked()
                        && let Some(library) = library.clone()
                    {
                        if self.organize_destination.trim().is_empty() {
                            self.organize_status =
                                "Escolha uma pasta de destino antes de organizar.".to_owned();
                        } else if ids.is_empty() {
                            self.organize_status =
                                "Nenhuma mídia no escopo escolhido.".to_owned();
                        } else if self.organize_template.is_empty() {
                            self.organize_status =
                                "Escolha pelo menos um critério de pasta.".to_owned();
                        } else if self
                            .organize_preview
                            .as_ref()
                            .is_some_and(|preview| preview.cross_volume > 0)
                            && !self.organize_cross_volume_ok
                        {
                            self.organize_status =
                                "Confirme a movimentação entre volumes antes de executar."
                                    .to_owned();
                        } else {
                            action = Some(AppCommand::ExecuteMovePlan {
                                library,
                                spec: self.current_move_spec(),
                            });
                        }
                    }
                    if ui
                        .button("↶ Desfazer última organização")
                        .on_hover_text(
                            "Reverte os moves do journal dentro do prazo configurado (padrão 7 dias).",
                        )
                        .clicked()
                        && let Some(library) = library
                    {
                        action = Some(AppCommand::UndoMoves { library });
                    }
                });
                ui.label(
                    RichText::new(format!(
                        "Desfazer disponível por {} dia(s) (retenção do journal em runtime_settings.json).",
                        self.snapshot.runtime_settings.move_journal_retention_days
                    ))
                    .small()
                    .color(theme.colors.text_muted),
                );
                if let Some(preview) = &self.organize_preview {
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "Pré-visualização: {} move(s) · {} fora do plano · {}",
                            preview.moves,
                            preview.skipped,
                            format_file_size(preview.total_bytes)
                        ))
                        .strong(),
                    );
                    if let Some(free) = preview.free_bytes {
                        ui.label(
                            RichText::new(format!("Espaço livre no destino: {}", format_file_size(free)))
                                .small()
                                .color(theme.colors.text_muted),
                        );
                    }
                    if preview.cross_volume > 0 {
                        ui.checkbox(
                            &mut self.organize_cross_volume_ok,
                            format!(
                                "Confirmo mover {} mídia(s) entre volumes (cópia verificada por hash antes de apagar a origem)",
                                preview.cross_volume
                            ),
                        );
                    }
                    for warning in &preview.warnings {
                        ui.label(
                            RichText::new(format!("⚠ {warning}"))
                                .small()
                                .color(theme.colors.warning),
                        );
                    }
                    if !preview.sample.is_empty() {
                        ui.collapsing("Primeiros destinos", |ui| {
                            for line in &preview.sample {
                                ui.label(RichText::new(line).small());
                            }
                        });
                    }
                }
                if !self.organize_status.is_empty() {
                    ui.separator();
                    ui.label(
                        RichText::new(&self.organize_status)
                            .small()
                            .color(theme.colors.text_muted),
                    );
                }
            });
        self.organize_open = open;
        if pick_folder
            && let Some(folder) = rfd::FileDialog::new()
                .set_directory(&self.organize_destination)
                .pick_folder()
        {
            self.organize_destination = normalize_local_path(&folder).display().to_string();
            self.organize_preview = None;
        }
        if let Some(command) = action
            && let Err(err) = self.service.send(command)
        {
            self.set_toast(format!("Falha ao organizar: {err}"));
        }
    }

    fn render_confirmation_modal(&mut self, ctx: &egui::Context) {
        let Some(pending) = self.confirmation.clone() else {
            return;
        };

        let mut confirmed = false;
        let mut cancelled = false;
        let modal = egui::Modal::new(egui::Id::new("uv-confirmation-modal")).show(ctx, |ui| {
            ui.set_max_width(480.0);
            ui.heading(&pending.title);
            ui.add_space(6.0);
            ui.label(&pending.message);
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if ui.button("Cancelar").clicked() {
                    cancelled = true;
                }
                if ui
                    .button(RichText::new(&pending.confirm_label).strong())
                    .clicked()
                {
                    confirmed = true;
                }
            });
        });

        if confirmed {
            self.confirmation = None;
            self.execute_confirmed(pending.action);
        } else if cancelled || modal.should_close() {
            self.confirmation = None;
        }
    }
}

impl eframe::App for UltraVisionGui {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_service_events();
        // F5.14: while onboarding is open, keep the model/dependency summary live so the welcome
        // screen shows what is really installed (and never a stale "all good").
        if self.onboarding.is_some() {
            self.snapshot = self.service.snapshot();
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        self.thumb_pool.drain(ctx);
        self.handle_shortcuts_and_drops(ctx);

        if let Some(since) = self.search_pending_since {
            let elapsed = since.elapsed();
            if elapsed >= Duration::from_millis(250) {
                self.search_pending_since = None;
                if self.search_query != self.last_dispatched_query
                    || self.active_smart_folder.is_some()
                {
                    self.trigger_search();
                }
            } else {
                ctx.request_repaint_after(Duration::from_millis(250) - elapsed);
            }
        }

        self.render_top_header(ctx);
        self.render_left_sidebar(ctx);
        self.handle_review_keys(ctx);
        self.render_right_inspector(ctx);
        self.render_bottom_bar(ctx);
        self.render_central(ctx);
        self.render_card_context_menu(ctx);
        self.render_player_modal(ctx);
        self.render_command_palette(ctx);
        self.render_organize_panel(ctx);
        self.render_confirmation_modal(ctx);
        self.render_onboarding(ctx);
        self.render_notifications(ctx);

        if self.scan_progress.active || self.search_state.in_flight {
            ctx.request_repaint_after(Duration::from_millis(50));
        } else if self.snapshot.heavy_progress.active {
            ctx.request_repaint_after(Duration::from_millis(1_000));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_format_file_size() {
        assert_eq!(format_file_size(0), "0 B");
        assert_eq!(format_file_size(512), "512 B");
        assert_eq!(format_file_size(1024), "1.0 KB");
        assert_eq!(format_file_size(1536), "1.5 KB");
        assert_eq!(format_file_size(1024 * 1024), "1.0 MB");
        assert_eq!(format_file_size(1024 * 1024 * 1024 * 3), "3.0 GB");
    }

    #[test]
    fn duplicate_group_members_resolve_canonical_and_copies() {
        let mut duplicates = HashMap::new();
        duplicates.insert(2, 1);
        duplicates.insert(3, 1);
        duplicates.insert(9, 8);
        assert_eq!(
            duplicate_group_members(&duplicates, 1),
            Some((1, vec![1, 2, 3]))
        );
        assert_eq!(
            duplicate_group_members(&duplicates, 2),
            Some((1, vec![1, 2, 3]))
        );
        assert_eq!(
            duplicate_group_members(&duplicates, 8),
            Some((8, vec![8, 9]))
        );
        assert_eq!(duplicate_group_members(&duplicates, 99), None);
    }

    #[test]
    fn feedback_terms_are_split_trimmed_and_deduplicated() {
        assert_eq!(
            parse_feedback_terms("praia, piscina; Praia\n biquíni ,, "),
            vec![
                "praia".to_owned(),
                "piscina".to_owned(),
                "biquíni".to_owned()
            ]
        );
        assert!(parse_feedback_terms("  , ; \n ").is_empty());
    }

    #[test]
    fn caption_preview_is_utf8_safe() {
        let accents = "á".repeat(39);
        assert_eq!(caption_preview(&accents), format!("\"{accents}\""));

        let long = "Ação rápida com coração e emoji 😀😀😀😀😀😀😀😀😀😀😀😀";
        let preview = caption_preview(long);
        assert!(preview.starts_with('"'));
        assert!(preview.ends_with("…\""));
        assert_eq!(preview.chars().count(), 41);
    }

    #[test]
    fn confirmation_messages_include_scope_and_preservation() {
        let msg = confirm_reindex_message(1234, None);
        assert!(msg.contains("1234"));
        assert!(msg.contains("preservados"));

        let path = PathBuf::from(r"C:\Fotos\2023");
        let remove = confirm_remove_root_message(&path, 42, true);
        assert!(remove.contains("42"));
        assert!(remove.contains("NÃO são apagados"));

        let eject = confirm_remove_root_message(&path, 7, false);
        assert!(eject.contains("7"));
        assert!(eject.contains("cache são mantidos"));
    }

    #[test]
    fn test_format_unix_timestamp_ms() {
        // Unknown or unset timestamp
        assert_eq!(format_unix_timestamp_ms(0), "Desconhecido");
        assert_eq!(format_unix_timestamp_ms(-1), "Desconhecido");

        // 1700000000_000 ms: 14/11/2023 22:13:20
        let s = format_unix_timestamp_ms(1_700_000_000_000);
        assert_eq!(s, "14/11/2023 22:13:20");
    }

    #[test]
    fn test_sort_filtered_assets() {
        let make_asset = |id: i64,
                          name: &str,
                          size: u64,
                          mod_ms: i64,
                          cap_ms: Option<i64>,
                          dur_ms: Option<i64>,
                          rating: i32| CatalogAsset {
            id,
            path: PathBuf::from(name),
            rel_path: name.to_string(),
            file_name: name.to_string(),
            kind: AssetKind::Photo,
            file_size_bytes: size,
            modified_at_ms: mod_ms,
            width: Some(1920),
            height: Some(1080),
            duration_ms: dur_ms,
            captured_at_ms: cap_ms,
            gps_lat: None,
            gps_lon: None,
            camera_make: None,
            camera_model: None,
            content_hash: format!("hash_{id}"),
            phash: None,
            dominant_color: None,
            aspect_ratio: Some(1.77),
            rating,
            favorite: false,
            thumb_256_path: None,
            thumb_1024_path: None,
            ai_caption: None,
            ai_tags: Vec::new(),
            tags: Vec::new(),
            people: Vec::new(),
            faces: Vec::new(),
            transcript_segments: Vec::new(),
            ocr_blocks: Vec::new(),
            scenes: Vec::new(),
            face_entries: Vec::new(),
            duplicate_group: None,
            best_shot_score: 0.0,
            is_best_shot: false,
            text_blob: String::new(),
            visual_vec_f32: None,
            xmp_exported: false,
            ..Default::default()
        };

        let a1 = make_asset(1, "zebra.jpg", 1000, 100, Some(500), None, 3);
        let a2 = make_asset(2, "apple.jpg", 5000, 300, Some(200), Some(4000), 5);
        let a3 = make_asset(3, "banana.jpg", 2000, 200, None, Some(10000), 1);

        let assets = vec![a1, a2, a3];

        // Test sorting by Name Asc
        let mut by_name_asc = assets.clone();
        by_name_asc.sort_by(|x, y| {
            let o = x.file_name.to_lowercase().cmp(&y.file_name.to_lowercase());
            o.then_with(|| x.id.cmp(&y.id))
        });
        assert_eq!(by_name_asc[0].file_name, "apple.jpg");
        assert_eq!(by_name_asc[1].file_name, "banana.jpg");
        assert_eq!(by_name_asc[2].file_name, "zebra.jpg");

        // Test sorting by FileSize Desc
        let mut by_size_desc = assets.clone();
        by_size_desc.sort_by(|x, y| {
            let o = x.file_size_bytes.cmp(&y.file_size_bytes);
            o.reverse().then_with(|| x.id.cmp(&y.id))
        });
        assert_eq!(by_size_desc[0].id, 2); // 5000 B
        assert_eq!(by_size_desc[1].id, 3); // 2000 B
        assert_eq!(by_size_desc[2].id, 1); // 1000 B

        // Test sorting by Rating Desc
        let mut by_rating_desc = assets.clone();
        by_rating_desc.sort_by(|x, y| {
            let o = x.rating.cmp(&y.rating);
            o.reverse().then_with(|| x.id.cmp(&y.id))
        });
        assert_eq!(by_rating_desc[0].id, 2); // 5 stars
        assert_eq!(by_rating_desc[1].id, 1); // 3 stars
        assert_eq!(by_rating_desc[2].id, 3); // 1 star

        // Test sorting by CaptureDate Desc (falling back to modified_at_ms)
        let mut by_cap_desc = assets.clone();
        by_cap_desc.sort_by(|x, y| {
            let tx = x.captured_at_ms.unwrap_or(x.modified_at_ms);
            let ty = y.captured_at_ms.unwrap_or(y.modified_at_ms);
            let o = tx.cmp(&ty);
            o.reverse().then_with(|| x.id.cmp(&y.id))
        });
        assert_eq!(by_cap_desc[0].id, 1); // cap 500
        assert_eq!(by_cap_desc[1].id, 2); // cap 200
        assert_eq!(by_cap_desc[2].id, 3); // mod 200
    }

    #[test]
    fn test_photo_zoom_and_high_res_thresholds() {
        assert!(!should_use_high_res_thumb(64.0));
        assert!(!should_use_high_res_thumb(200.0));
        assert!(should_use_high_res_thumb(201.0));
        assert!(should_use_high_res_thumb(420.0));

        // Clamping photo zoom
        assert_eq!(clamp_photo_zoom(0.10), 0.50);
        assert_eq!(clamp_photo_zoom(5.00), 4.00);
        assert_eq!(clamp_photo_zoom(1.50), 1.50);

        // Fit calculation (zoom <= 0.0)
        let (fit_w, fit_h) = calculate_photo_display_size(800.0, 600.0, 1600, 1200, 0.0);
        assert!((fit_w - 800.0).abs() < 1e-3);
        assert!((fit_h - 600.0).abs() < 1e-3);

        // 1:1 calculation (zoom = 1.0)
        let (one_w, one_h) = calculate_photo_display_size(800.0, 600.0, 1600, 1200, 1.0);
        assert!((one_w - 1600.0).abs() < 1e-3);
        assert!((one_h - 1200.0).abs() < 1e-3);

        // 200% zoom
        let (two_w, two_h) = calculate_photo_display_size(800.0, 600.0, 1600, 1200, 2.0);
        assert!((two_w - 3200.0).abs() < 1e-3);
        assert!((two_h - 2400.0).abs() < 1e-3);
    }

    #[test]
    fn test_step2_ui_controls_and_settings_state() {
        let snap = UiSnapshot {
            detached_asset_count: 42,
            unused_cache_bytes: 1024 * 1024 * 75, // 75 MB
            runtime_settings: RuntimeSettings {
                watch_directories_auto: true,
                ..Default::default()
            },
            ..Default::default()
        };

        assert_eq!(snap.detached_asset_count, 42);
        assert_eq!(format_file_size(snap.unused_cache_bytes), "75.0 MB");
        assert!(snap.runtime_settings.watch_directories_auto);

        let mut edited = snap.runtime_settings.clone();
        edited.watch_directories_auto = false;
        assert!(!edited.watch_directories_auto);
    }

    /// F4.6: the sidebar renders exactly the fields the service propagated into the snapshot, and
    /// an unknown total (0) neither panics nor shows an invented rate/ETA.
    #[test]
    fn progress_line_comes_from_the_snapshot_view() {
        let snap = UiSnapshot {
            progress: ProgressView {
                done: 4,
                total: 10,
                stage: Some("Pesado: caption".to_owned()),
                current: Some("fotos/b.png".to_owned()),
                rate_per_sec: Some(2.5),
                eta_ms: Some(2_400),
                elapsed_ms: 1_000,
                ready_assets: 7,
                active: true,
            },
            ..Default::default()
        };
        let line = snap.progress.summary_line();
        assert!(line.contains("Pesado: caption"), "{line}");
        assert!(line.contains("4/10"), "{line}");
        assert!(line.contains("2.5 arq/s"), "{line}");
        assert!(line.contains("ETA 00:02"), "{line}");
        assert!(line.contains("decorrido 00:01"), "{line}");

        // Unknown total: no panic, no invented numbers.
        let empty = UiSnapshot::default();
        assert!(!empty.progress.active);
        let line = empty.progress.summary_line();
        assert!(line.contains("0/0"), "{line}");
        assert!(line.contains("calculando…"), "{line}");
    }

    // -----------------------------------------------------------------------
    // F5.4 — context menu and batch action bar
    // -----------------------------------------------------------------------

    #[test]
    fn card_menu_maps_to_the_expected_commands() {
        assert_eq!(
            CardMenuAction::SetRating(4).direct_command(7),
            Some(AppCommand::SetRating {
                asset: 7,
                rating: 4
            })
        );
        assert_eq!(
            CardMenuAction::ToggleFavorite.direct_command(7),
            Some(AppCommand::ToggleFavorite { asset: 7 })
        );
        assert_eq!(
            CardMenuAction::AddTag(3).direct_command(7),
            Some(AppCommand::TagAssets {
                assets: vec![7],
                tag: 3
            })
        );
        assert_eq!(
            CardMenuAction::RemoveTag(3).direct_command(7),
            Some(AppCommand::UntagAssets {
                assets: vec![7],
                tag: 3
            })
        );
        // UI-owned actions have no direct command.
        for action in [
            CardMenuAction::Open,
            CardMenuAction::SearchSimilar,
            CardMenuAction::RevealInExplorer,
            CardMenuAction::CopyPath,
        ] {
            assert!(action.direct_command(7).is_none(), "{action:?}");
        }
    }

    #[test]
    fn destructive_actions_never_expose_a_direct_command() {
        assert!(CardMenuAction::RemoveFromCatalog.is_destructive());
        assert!(
            CardMenuAction::RemoveFromCatalog
                .direct_command(7)
                .is_none()
        );
        assert!(BatchAction::RemoveFromCatalog.is_destructive());
        assert!(BatchAction::RemoveFromCatalog.command(&[1, 2]).is_none());
    }

    #[test]
    fn batch_commands_apply_to_every_selected_id() {
        let ids = vec![11, 12, 13];
        assert_eq!(
            BatchAction::Favorite.command(&ids),
            Some(AppCommand::SetFavoriteMany {
                assets: ids.clone(),
                favorite: true
            })
        );
        assert_eq!(
            BatchAction::Unfavorite.command(&ids),
            Some(AppCommand::SetFavoriteMany {
                assets: ids.clone(),
                favorite: false
            })
        );
        assert_eq!(
            BatchAction::SetRating(3).command(&ids),
            Some(AppCommand::SetRatingMany {
                assets: ids.clone(),
                rating: 3
            })
        );
        assert_eq!(
            BatchAction::AddTag(5).command(&ids),
            Some(AppCommand::TagAssets {
                assets: ids.clone(),
                tag: 5
            })
        );
        assert_eq!(
            BatchAction::RemoveTag(5).command(&ids),
            Some(AppCommand::UntagAssets {
                assets: ids.clone(),
                tag: 5
            })
        );
        assert!(BatchAction::Favorite.command(&[]).is_none());
    }

    #[test]
    fn batch_bar_only_appears_with_a_real_multi_selection() {
        assert!(!batch_bar_visible(0));
        assert!(!batch_bar_visible(1));
        assert!(batch_bar_visible(2));
        assert!(batch_bar_visible(10));
    }

    // -----------------------------------------------------------------------
    // F5.5 — notifications, history and undo
    // -----------------------------------------------------------------------

    #[test]
    fn notification_history_is_capped_at_fifty() {
        let mut center = NotificationCenter::default();
        for index in 0..60 {
            center.push(NotificationSeverity::Info, format!("n{index}"));
        }
        assert_eq!(center.len(), NOTIFICATION_HISTORY_LIMIT);
        let messages: Vec<&str> = center
            .history()
            .map(|entry| entry.message.as_str())
            .collect();
        assert_eq!(messages.first().copied(), Some("n59"));
        assert_eq!(messages.last().copied(), Some("n10"));
        assert!(!messages.contains(&"n0"));
    }

    #[test]
    fn undo_stack_is_lifo() {
        let mut center = NotificationCenter::default();
        center.push_with_undo(
            NotificationSeverity::Success,
            "nota",
            UndoAction::Rating {
                previous: vec![(1, 2)],
            },
        );
        center.push_with_undo(
            NotificationSeverity::Success,
            "favorito",
            UndoAction::Favorite {
                previous: vec![(1, false)],
            },
        );
        assert_eq!(center.undo_depth(), 2);
        assert!(matches!(
            center.pop_undo(),
            Some(UndoAction::Favorite { .. })
        ));
        assert!(matches!(center.pop_undo(), Some(UndoAction::Rating { .. })));
        assert!(center.pop_undo().is_none());
        assert!(center.history().all(|entry| entry.undo.is_none()));
    }

    #[test]
    fn targeted_undo_removes_only_its_own_entry() {
        let mut center = NotificationCenter::default();
        let first = center.push_with_undo(
            NotificationSeverity::Info,
            "tags",
            UndoAction::Tags {
                changes: vec![(1, 7)],
                added: true,
            },
        );
        center.push_with_undo(
            NotificationSeverity::Info,
            "nota",
            UndoAction::Rating {
                previous: vec![(2, 3)],
            },
        );
        let action = center.undo_for(first).expect("targeted undo");
        assert_eq!(
            action.commands(),
            vec![AppCommand::UntagAssets {
                assets: vec![1],
                tag: 7
            }]
        );
        assert!(center.undo_for(first).is_none());
        assert_eq!(center.undo_depth(), 1);
    }

    #[test]
    fn undo_commands_restore_rating_favorite_tags_and_merge() {
        let rating = UndoAction::Rating {
            previous: vec![(1, 2), (2, 5)],
        };
        assert_eq!(
            rating.commands(),
            vec![
                AppCommand::SetRating {
                    asset: 1,
                    rating: 2
                },
                AppCommand::SetRating {
                    asset: 2,
                    rating: 5
                },
            ]
        );

        let favorite = UndoAction::Favorite {
            previous: vec![(1, true), (2, false), (3, true)],
        };
        assert_eq!(
            favorite.commands(),
            vec![
                AppCommand::SetFavoriteMany {
                    assets: vec![1, 3],
                    favorite: true
                },
                AppCommand::SetFavoriteMany {
                    assets: vec![2],
                    favorite: false
                },
            ]
        );

        let tags = UndoAction::Tags {
            changes: vec![(1, 7), (2, 7)],
            added: true,
        };
        assert_eq!(
            tags.commands(),
            vec![AppCommand::UntagAssets {
                assets: vec![1, 2],
                tag: 7
            }]
        );
        let restored_tags = UndoAction::Tags {
            changes: vec![(1, 7)],
            added: false,
        };
        assert_eq!(
            restored_tags.commands(),
            vec![AppCommand::TagAssets {
                assets: vec![1],
                tag: 7
            }]
        );

        let library = LibraryId::new("lib-1");
        let merge = UndoAction::Merge {
            library: library.clone(),
            merge_ids: vec![3, 4],
        };
        assert_eq!(
            merge.commands(),
            vec![
                AppCommand::UndoMerge {
                    library: library.clone(),
                    merge_id: 4
                },
                AppCommand::UndoMerge {
                    library,
                    merge_id: 3
                },
            ]
        );
    }

    #[test]
    fn notification_severity_renders_without_panic() {
        let theme = ThemeTokens::default_theme();
        for severity in NotificationSeverity::ALL {
            assert!(!severity.label().is_empty());
            assert!(!severity.icon().is_empty());
            assert_ne!(severity.color(&theme), Color32::TRANSPARENT);
        }
        assert_eq!(format_notification_time(0), "00:00:00");
        assert_eq!(format_notification_time(3_723_000), "01:02:03");

        let mut center = NotificationCenter::default();
        for severity in NotificationSeverity::ALL {
            center.push(severity, severity.label());
        }
        assert_eq!(center.len(), 4);
        assert_eq!(center.active_toasts(10).len(), 4);
    }

    #[test]
    fn dismissing_hides_the_toast_but_keeps_history() {
        let mut center = NotificationCenter::default();
        let id = center.push(NotificationSeverity::Warning, "aviso");
        center.dismiss(id);
        assert!(center.active_toasts(10).is_empty());
        assert_eq!(center.len(), 1);
        assert!(center.history().next().is_some_and(|entry| entry.dismissed));
    }

    // -----------------------------------------------------------------------
    // F5.7 — facets and autocomplete
    // -----------------------------------------------------------------------

    fn facet_asset(
        id: AssetId,
        tags: Vec<TagId>,
        people: Vec<PersonId>,
        captured_ms: i64,
    ) -> CatalogAsset {
        CatalogAsset {
            id,
            tags,
            people,
            captured_at_ms: Some(captured_ms),
            modified_at_ms: captured_ms,
            ..CatalogAsset::default()
        }
    }

    #[test]
    fn facets_count_tags_people_and_years() {
        let tags: HashMap<TagId, String> = [(1, "praia".to_owned()), (2, "família".to_owned())]
            .into_iter()
            .collect();
        let people: HashMap<PersonId, String> = [(10, "Ana".to_owned()), (20, "Bruno".to_owned())]
            .into_iter()
            .collect();
        let assets = vec![
            facet_asset(1, vec![1], vec![10], 1_704_067_200_000),
            facet_asset(2, vec![1, 2], vec![10, 20], 1_704_067_200_000),
            facet_asset(3, vec![2], vec![], 1_735_689_600_000),
        ];
        let facets = compute_facets(&assets, &tags, &people);
        let tag_count = |name: &str| {
            facets
                .tags
                .iter()
                .find(|facet| facet.label == name)
                .map(|facet| facet.count)
        };
        assert_eq!(tag_count("praia"), Some(2));
        assert_eq!(tag_count("família"), Some(2));
        let person_count = |name: &str| {
            facets
                .people
                .iter()
                .find(|facet| facet.label == name)
                .map(|facet| facet.count)
        };
        assert_eq!(person_count("Ana"), Some(2));
        assert_eq!(person_count("Bruno"), Some(1));
        let year = |value: &str| {
            facets
                .years
                .iter()
                .find(|facet| facet.label == value)
                .map(|facet| facet.count)
        };
        assert_eq!(year("2024"), Some(2));
        assert_eq!(year("2025"), Some(1));
        // Values not present in the catalog maps are never invented.
        let empty_tags: HashMap<TagId, String> = HashMap::new();
        let no_names = compute_facets(&assets, &empty_tags, &people);
        assert!(no_names.tags.is_empty());
    }

    #[test]
    fn facets_are_ordered_by_count_then_name() {
        let tags: HashMap<TagId, String> = [
            (1, "beta".to_owned()),
            (2, "alfa".to_owned()),
            (3, "gama".to_owned()),
            (4, "delta".to_owned()),
        ]
        .into_iter()
        .collect();
        let assets = vec![
            facet_asset(1, vec![1, 2, 3], vec![], 1_704_067_200_000),
            facet_asset(2, vec![1, 2, 4], vec![], 1_704_067_200_000),
            facet_asset(3, vec![1, 4], vec![], 1_704_067_200_000),
        ];
        let facets = compute_facets(&assets, &tags, &HashMap::new());
        let labels: Vec<&str> = facets
            .tags
            .iter()
            .map(|facet| facet.label.as_str())
            .collect();
        assert_eq!(labels, vec!["beta", "alfa", "delta", "gama"]);
    }

    #[test]
    fn clicking_a_facet_applies_and_toggles_its_filter() {
        let tag = FacetValue {
            kind: FacetKind::Tag,
            key: 1,
            label: "praia".to_owned(),
            count: 3,
        };
        assert_eq!(facet_query_after_click("", &tag), "tag:praia");
        assert_eq!(
            facet_query_after_click("céu azul", &tag),
            "céu azul tag:praia"
        );
        assert_eq!(
            facet_query_after_click("céu azul tag:praia", &tag),
            "céu azul"
        );
        assert!(query_has_facet("tag:praia", &tag));
        assert!(!query_has_facet("tag:praia2", &tag));

        let person = FacetValue {
            kind: FacetKind::Person,
            key: 10,
            label: "Ana".to_owned(),
            count: 1,
        };
        assert_eq!(facet_query_after_click("", &person), "pessoa:Ana");

        let year = FacetValue {
            kind: FacetKind::Year,
            key: 2024,
            label: "2024".to_owned(),
            count: 2,
        };
        assert_eq!(facet_query_after_click("", &year), "ano:2024");
    }

    #[test]
    fn autocomplete_detects_tag_and_person_prefixes() {
        let tag = autocomplete_context("praia tag:pa").expect("tag context");
        assert_eq!(tag.kind, AutocompleteKind::Tag);
        assert_eq!(tag.prefix, "pa");

        let person = autocomplete_context("pessoa:An").expect("person context");
        assert_eq!(person.kind, AutocompleteKind::Person);
        assert_eq!(person.prefix, "An");

        let hash = autocomplete_context("#pr").expect("hash context");
        assert_eq!(hash.kind, AutocompleteKind::Tag);
        assert_eq!(hash.prefix, "pr");

        let at = autocomplete_context("@An").expect("at context");
        assert_eq!(at.kind, AutocompleteKind::Person);

        assert!(autocomplete_context("praia").is_none());
        assert!(autocomplete_context("").is_none());
        // A trailing space closes the context: the token is complete.
        assert!(autocomplete_context("tag:praia ").is_none());
    }

    #[test]
    fn autocomplete_suggests_only_existing_values_by_prefix() {
        let facets = Facets {
            tags: vec![
                FacetValue {
                    kind: FacetKind::Tag,
                    key: 1,
                    label: "praia".to_owned(),
                    count: 3,
                },
                FacetValue {
                    kind: FacetKind::Tag,
                    key: 2,
                    label: "prado".to_owned(),
                    count: 1,
                },
                FacetValue {
                    kind: FacetKind::Tag,
                    key: 3,
                    label: "montanha".to_owned(),
                    count: 5,
                },
            ],
            people: vec![FacetValue {
                kind: FacetKind::Person,
                key: 10,
                label: "Ana".to_owned(),
                count: 2,
            }],
            years: Vec::new(),
        };
        let tags = facet_suggestions(&facets, AutocompleteKind::Tag, "pr", 8);
        let labels: Vec<&str> = tags.iter().map(|facet| facet.label.as_str()).collect();
        assert_eq!(labels, vec!["praia", "prado"]);
        assert!(
            facet_suggestions(&facets, AutocompleteKind::Tag, "zzz", 8).is_empty(),
            "an unknown prefix must not invent values"
        );
        let people = facet_suggestions(&facets, AutocompleteKind::Person, "an", 8);
        assert_eq!(people.len(), 1);
        assert_eq!(people[0].label, "Ana");
        // Accent-insensitive prefix matching.
        let accented = FacetValue {
            kind: FacetKind::Tag,
            key: 4,
            label: "Praia Grande".to_owned(),
            count: 1,
        };
        let accented_facets = Facets {
            tags: vec![accented],
            ..Facets::default()
        };
        assert_eq!(
            facet_suggestions(&accented_facets, AutocompleteKind::Tag, "prá", 8).len(),
            1
        );
    }

    #[test]
    fn applying_autocomplete_replaces_only_the_typed_token() {
        let context = autocomplete_context("céu azul tag:pr").expect("tag context");
        assert_eq!(
            apply_autocomplete("céu azul tag:pr", &context, "praia"),
            "céu azul tag:praia "
        );
        let context = autocomplete_context("@An").expect("person context");
        assert_eq!(apply_autocomplete("@An", &context, "Ana"), "pessoa:Ana ");
    }

    fn evidence_moment(evidence: Vec<Evidence>, start_ms: Option<TsMs>) -> Moment {
        Moment {
            asset: 1,
            kind: AssetKind::Video,
            start_ms,
            end_ms: None,
            score: 0.9,
            evidence,
            thumbnail: None,
        }
    }

    /// F5.6: every real channel maps to its short chip, never to a made-up one.
    #[test]
    fn evidence_chips_map_real_channels_to_short_labels() {
        let moment = evidence_moment(
            vec![
                Evidence::Visual {
                    score: 0.82,
                    scene: None,
                    ts_ms: Some(1_500),
                },
                Evidence::Speech {
                    segment: 1,
                    text: "a astronomia do céu".to_owned(),
                    start_ms: 2_000,
                    end_ms: 3_000,
                },
                Evidence::Ocr {
                    block: 2,
                    text: "IMPERIAL".to_owned(),
                    ts_ms: 4_000,
                },
                Evidence::Person {
                    person: 7,
                    name: "Ana".to_owned(),
                    score: 0.91,
                },
                Evidence::Meta {
                    label: "legenda_ia".to_owned(),
                    value: "praia ao pôr do sol".to_owned(),
                },
                Evidence::Meta {
                    label: "tag_ia".to_owned(),
                    value: "surf".to_owned(),
                },
            ],
            Some(1_500),
        );
        let chips = evidence_chips(&moment);
        let kinds: Vec<EvidenceChipKind> = chips.iter().map(|chip| chip.kind).collect();
        assert_eq!(
            kinds,
            vec![
                EvidenceChipKind::Visual,
                EvidenceChipKind::Speech,
                EvidenceChipKind::Ocr,
                EvidenceChipKind::Person,
                EvidenceChipKind::Caption,
                EvidenceChipKind::Tag,
            ]
        );
        assert_eq!(chips[0].label(), "Visual");
        assert_eq!(chips[1].ts_ms, Some(2_000));
        assert_eq!(chips[2].ts_ms, Some(4_000));
        assert_eq!(moment_jump_ts(&moment), Some(1_500));
    }

    /// F5.6: no evidence means no chip — the card must not invent a channel.
    #[test]
    fn no_evidence_means_no_chip() {
        let moment = evidence_moment(Vec::new(), None);
        assert!(evidence_chips(&moment).is_empty());
        assert_eq!(moment_jump_ts(&moment), None);
    }

    /// F5.6: a video chip seeks to the evidence timestamp; a photo opens the viewer.
    #[test]
    fn chip_click_seeks_video_and_opens_photo() {
        let video = evidence_moment(
            vec![Evidence::Speech {
                segment: 3,
                text: "fala".to_owned(),
                start_ms: 7_250,
                end_ms: 8_000,
            }],
            Some(7_250),
        );
        let chip = &evidence_chips(&video)[0];
        assert_eq!(chip_jump(AssetKind::Video, chip), ChipJump::Seek(7_250));
        assert_eq!(chip_jump(AssetKind::Audio, chip), ChipJump::Seek(7_250));
        assert_eq!(chip_jump(AssetKind::Photo, chip), ChipJump::Open);

        // A video moment without a timestamp opens at the beginning instead of inventing one.
        let untimed = EvidenceChip::from_evidence(&Evidence::Person {
            person: 1,
            name: "Ana".to_owned(),
            score: 0.9,
        });
        assert_eq!(chip_jump(AssetKind::Video, &untimed), ChipJump::Open);
    }

    /// F5.10: previous/next follow the filtered order, with no wrap-around.
    #[test]
    fn viewer_neighbours_select_previous_and_next() {
        let ids = vec![10, 20, 30];
        assert_eq!(viewer_neighbours(&ids, 20), (Some(10), Some(30)));
        assert_eq!(viewer_neighbours(&ids, 10), (None, Some(20)));
        assert_eq!(viewer_neighbours(&ids, 30), (Some(20), None));
        assert_eq!(viewer_neighbours(&ids, 99), (None, None));
        assert_eq!(viewer_neighbours(&[], 10), (None, None));
    }

    /// F5.10: the image point under the cursor must not move when the wheel zooms.
    #[test]
    fn viewer_zoom_keeps_the_cursor_anchor() {
        let orig = Vec2::new(1000.0, 500.0);
        let viewport = Vec2::new(500.0, 500.0);
        let center = egui::pos2(250.0, 250.0);
        let cursor = egui::pos2(350.0, 250.0);

        let before = viewer_display_size(0.0, orig, viewport);
        let anchor_before = Vec2::new(
            (cursor.x - center.x) / before.x,
            (cursor.y - center.y) / before.y,
        );
        let (zoom, pan) = zoom_at_cursor(0.0, Vec2::ZERO, cursor, center, 200.0, orig, viewport);
        assert!(zoom > 0.0, "fit mode must switch to an explicit zoom");
        let after = viewer_display_size(zoom, orig, viewport);
        let anchor_after = Vec2::new(
            (cursor.x - center.x - pan.x) / after.x,
            (cursor.y - center.y - pan.y) / after.y,
        );
        assert!((anchor_before.x - anchor_after.x).abs() < 1e-4);
        assert!((anchor_before.y - anchor_after.y).abs() < 1e-4);
        assert!(after.x > before.x, "positive scroll must zoom in");
    }

    /// F5.10: pan cannot push the image completely out of the viewport.
    #[test]
    fn viewer_pan_is_clamped_to_keep_the_image_visible() {
        let display = Vec2::new(1000.0, 800.0);
        let viewport = Vec2::new(500.0, 400.0);
        assert_eq!(
            clamp_viewer_pan(Vec2::new(900.0, -900.0), display, viewport),
            Vec2::new(250.0, -200.0)
        );
        // A fit image is centered: no pan is allowed.
        assert_eq!(
            clamp_viewer_pan(Vec2::new(50.0, 50.0), Vec2::new(400.0, 300.0), viewport),
            Vec2::ZERO
        );
    }

    /// F5.10: the prefetch cache is bounded and evicts the least recently used neighbour.
    #[test]
    fn viewer_lru_evicts_the_least_recently_used() {
        let mut lru = LruOrder::new(2);
        assert_eq!(lru.insert(1), None);
        assert_eq!(lru.insert(2), None);
        lru.touch(1);
        assert_eq!(lru.insert(3), Some(2));

        assert!(lru.contains(1));
        assert!(lru.contains(3));
        assert!(!lru.contains(2));
        assert_eq!(lru.len(), 2);
    }

    /// F5.6: repeated rows of the same channel at the same timestamp are one chip.
    #[test]
    fn evidence_chips_are_deduplicated_by_channel_and_timestamp() {
        let moment = evidence_moment(
            vec![
                Evidence::Ocr {
                    block: 1,
                    text: "A".to_owned(),
                    ts_ms: 100,
                },
                Evidence::Ocr {
                    block: 2,
                    text: "B".to_owned(),
                    ts_ms: 100,
                },
                Evidence::Ocr {
                    block: 3,
                    text: "C".to_owned(),
                    ts_ms: 200,
                },
            ],
            None,
        );
        let chips = evidence_chips(&moment);
        assert_eq!(chips.len(), 2);
        assert_eq!(chips[0].ts_ms, Some(100));
        assert_eq!(chips[1].ts_ms, Some(200));
    }

    /// F5.8/F5.12: Enter confirms, Esc cancels and an empty value never commits.
    #[test]
    fn inline_edit_commits_on_enter_and_cancels_on_escape() {
        assert_eq!(
            inline_edit_outcome(true, false, "  litoral  "),
            InlineEditOutcome::Commit("litoral".to_owned())
        );
        assert_eq!(
            inline_edit_outcome(false, true, "litoral"),
            InlineEditOutcome::Cancel
        );
        assert_eq!(
            inline_edit_outcome(true, true, "litoral"),
            InlineEditOutcome::Cancel
        );
        assert_eq!(
            inline_edit_outcome(true, false, "   "),
            InlineEditOutcome::Cancel
        );
        assert_eq!(
            inline_edit_outcome(false, false, "litoral"),
            InlineEditOutcome::KeepEditing
        );
    }

    /// F5.13: search and the panel toggles never leave the header, and every control is reachable.
    #[test]
    fn header_layout_keeps_primary_items_and_moves_the_rest_to_overflow() {
        for width in [600.0_f32, 900.0, 1100.0, 1300.0, 1600.0, 2200.0] {
            let layout = header_layout(width);
            for always in [
                HeaderItem::Search,
                HeaderItem::Sidebar,
                HeaderItem::Inspector,
                HeaderItem::Notifications,
            ] {
                assert!(
                    layout.primary.contains(&always),
                    "{always:?} must stay inline at {width}px"
                );
                assert!(!layout.overflow.contains(&always));
            }
            assert!(
                layout.search_width >= MIN_SEARCH_WIDTH,
                "search must stay usable at {width}px: {}",
                layout.search_width
            );
            let mut all = layout.primary.clone();
            all.extend(layout.overflow.iter().copied());
            all.sort_by_key(|item| HeaderItem::ALL.iter().position(|i| i == item));
            let mut expected = HeaderItem::ALL.to_vec();
            expected.sort_by_key(|item| HeaderItem::ALL.iter().position(|i| i == item));
            assert_eq!(
                all, expected,
                "every control must be reachable at {width}px"
            );
        }
        assert!(
            header_layout(600.0).overflow.len() > header_layout(1600.0).overflow.len(),
            "a narrow window moves more controls to the menu"
        );
        assert!(header_layout(600.0).primary_toolbar().is_empty());
        assert!(!header_layout(1600.0).primary_toolbar().is_empty());
    }

    fn dated_asset(id: i64, captured_at_ms: Option<i64>) -> CatalogAsset {
        CatalogAsset {
            id,
            captured_at_ms,
            ..CatalogAsset::default()
        }
    }

    /// F5.13: day/month/year grouping follows the zoom.
    #[test]
    fn date_grouping_follows_zoom() {
        assert_eq!(DateGrouping::for_thumb_size(192.0), DateGrouping::Day);
        assert_eq!(DateGrouping::for_thumb_size(136.0), DateGrouping::Month);
        assert_eq!(DateGrouping::for_thumb_size(96.0), DateGrouping::Year);
    }

    /// F5.13: groups are ordered by date, undated assets always go last and labels are PT-BR.
    #[test]
    fn date_groups_order_by_date_and_put_undated_last() {
        // 2024-01-15 12:00Z, 2024-02-20 12:00Z, 2024-02-20 18:00Z.
        let assets = [
            dated_asset(1, Some(1_705_320_000_000)),
            dated_asset(2, Some(1_708_387_200_000)),
            dated_asset(3, Some(1_708_408_800_000)),
            dated_asset(4, None),
        ];
        let refs: Vec<&CatalogAsset> = assets.iter().collect();

        let groups = group_assets_by_date(&refs, DateGrouping::Day, true);
        let labels: Vec<&str> = groups.iter().map(|group| group.label.as_str()).collect();
        assert_eq!(
            labels,
            vec![
                "20 de fevereiro de 2024",
                "15 de janeiro de 2024",
                "Sem data"
            ]
        );
        assert_eq!(groups[0].indices, vec![1, 2]);
        assert_eq!(groups[1].indices, vec![0]);
        assert_eq!(groups[2].indices, vec![3]);

        let groups = group_assets_by_date(&refs, DateGrouping::Day, false);
        assert_eq!(groups[0].label, "15 de janeiro de 2024");
        assert_eq!(groups.last().expect("undated group").label, "Sem data");

        let groups = group_assets_by_date(&refs, DateGrouping::Month, true);
        let labels: Vec<&str> = groups.iter().map(|group| group.label.as_str()).collect();
        assert_eq!(
            labels,
            vec!["Fevereiro de 2024", "Janeiro de 2024", "Sem data"]
        );

        let groups = group_assets_by_date(&refs, DateGrouping::Year, true);
        assert_eq!(groups[0].label, "2024");
        assert_eq!(groups[0].indices, vec![0, 1, 2]);
    }

    /// F5.13: the sticky header pins to the viewport and is pushed by the next group.
    #[test]
    fn sticky_header_offset_clamps_to_viewport_and_next_group() {
        assert_eq!(sticky_header_y(100.0, 0.0, Some(300.0), 26.0), 100.0);
        assert_eq!(sticky_header_y(100.0, 150.0, Some(300.0), 26.0), 150.0);
        assert_eq!(sticky_header_y(280.0, 150.0, Some(300.0), 26.0), 274.0);
        assert_eq!(sticky_header_y(500.0, 100.0, None, 26.0), 500.0);
        // A very short group pushes the header out of the viewport instead of overlapping.
        assert_eq!(sticky_header_y(280.0, 150.0, Some(290.0), 26.0), 264.0);
    }

    /// F5.13: header rows are interleaved and item rows never cross a group boundary.
    #[test]
    fn grouped_rows_interleave_headers_and_respect_group_boundaries() {
        let rows = build_grid_rows(
            4,
            &[(0, "A".to_owned()), (2, "B".to_owned())],
            2,
            26.0,
            100.0,
        );
        let shape: Vec<(Option<&str>, usize, usize)> = rows
            .iter()
            .map(|row| (row.header.as_deref(), row.start, row.end))
            .collect();
        assert_eq!(
            shape,
            vec![
                (Some("A"), 0, 0),
                (None, 0, 2),
                (Some("B"), 2, 2),
                (None, 2, 4),
            ]
        );
        assert_eq!(grouped_rows_height(&rows), 26.0 + 100.0 + 26.0 + 100.0);
        assert_eq!(rows[2].top, 126.0);

        // Three items in one group with two columns: one full row and one partial row.
        let rows = build_grid_rows(3, &[(0, "A".to_owned())], 2, 26.0, 100.0);
        assert_eq!((rows[1].start, rows[1].end), (0, 2));
        assert_eq!((rows[2].start, rows[2].end), (2, 3));

        let active = sticky_header_row(&rows, 0.0).expect("sticky header");
        assert_eq!(active.0, "A");
        assert_eq!(active.1, 0.0);
        assert_eq!(active.2, None);
    }
}
