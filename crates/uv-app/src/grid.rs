//! Virtualized 50,000+ item media grid, bounded LRU texture cache, multi-selection,
//! keyboard navigation, Ctrl+K command palette, Inspector, Tasks panel, and Spike 8.1 benchmark.

use std::collections::{HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use uv_core::{AssetId, Evidence, Moment};

/// Grid zoom level (spec section 5.3 / Spike 8.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ZoomScale {
    Day,
    Month,
    Year,
}

impl ZoomScale {
    #[must_use]
    pub fn cell_size(self) -> (f32, f32) {
        match self {
            Self::Day => (192.0, 192.0),
            Self::Month => (128.0, 128.0),
            Self::Year => (84.0, 84.0),
        }
    }

    #[must_use]
    pub fn gap(self) -> f32 {
        match self {
            Self::Day => 8.0,
            Self::Month => 6.0,
            Self::Year => 4.0,
        }
    }
}

/// Media grid display mode (Square Grid, Proportional Aspect Grid, Detailed List).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ViewMode {
    #[default]
    SquareGrid,
    ProportionalGrid,
    DetailedList,
}

impl ViewMode {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::SquareGrid => "Grade Quadrada",
            Self::ProportionalGrid => "Grade Proporcional",
            Self::DetailedList => "Lista Detalhada",
        }
    }

    #[must_use]
    pub fn icon(self) -> &'static str {
        match self {
            Self::SquareGrid => "🔲",
            Self::ProportionalGrid => "🖼",
            Self::DetailedList => "☰",
        }
    }
}

/// Field to sort media assets by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SortBy {
    #[default]
    CaptureDate,
    ModifiedDate,
    Name,
    FileSize,
    Duration,
    Rating,
    Relevance,
}

impl SortBy {
    pub const ALL: [SortBy; 7] = [
        SortBy::CaptureDate,
        SortBy::ModifiedDate,
        SortBy::Name,
        SortBy::FileSize,
        SortBy::Duration,
        SortBy::Rating,
        SortBy::Relevance,
    ];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::CaptureDate => "Data de Criação/Captura",
            Self::ModifiedDate => "Data de Modificação",
            Self::Name => "Nome",
            Self::FileSize => "Tamanho",
            Self::Duration => "Duração",
            Self::Rating => "Avaliação",
            Self::Relevance => "Relevância",
        }
    }
}

/// Direction of sorting (Ascending / Descending).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SortOrder {
    Asc,
    #[default]
    Desc,
}

impl SortOrder {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Asc => "Crescente",
            Self::Desc => "Decrescente",
        }
    }

    #[must_use]
    pub fn icon(self) -> &'static str {
        match self {
            Self::Asc => "▲",
            Self::Desc => "▼",
        }
    }

    #[must_use]
    pub fn toggle(self) -> Self {
        match self {
            Self::Asc => Self::Desc,
            Self::Desc => Self::Asc,
        }
    }
}

/// Continuous thumbnail zoom limits (in logical pixels).
pub const MIN_ZOOM_PX: f32 = 64.0;
pub const MAX_ZOOM_PX: f32 = 420.0;
pub const THUMB_1024_THRESHOLD_PX: f32 = 200.0;

/// Clamps zoom value to `[64.0, 420.0]`.
#[must_use]
pub fn clamp_zoom_px(zoom: f32) -> f32 {
    zoom.clamp(MIN_ZOOM_PX, MAX_ZOOM_PX)
}

/// Returns `true` if thumbnail size is above threshold and should request high-res 1024px.
#[must_use]
pub fn should_use_high_res_thumb(zoom_px: f32) -> bool {
    zoom_px > THUMB_1024_THRESHOLD_PX
}

/// Continuous photo zoom limits.
pub const MIN_PHOTO_ZOOM: f32 = 0.50; // 50%
pub const MAX_PHOTO_ZOOM: f32 = 4.00; // 400%

/// Clamps photo zoom factor to `[50%, 400%]`.
#[must_use]
pub fn clamp_photo_zoom(factor: f32) -> f32 {
    factor.clamp(MIN_PHOTO_ZOOM, MAX_PHOTO_ZOOM)
}

/// Calculates image rendering dimensions given available container size,
/// image dimensions, and zoom factor (zoom <= 0.0 means Fit to viewport).
#[must_use]
pub fn calculate_photo_display_size(
    container_w: f32,
    container_h: f32,
    img_w: u32,
    img_h: u32,
    zoom_factor: f32,
) -> (f32, f32) {
    let w = (img_w as f32).max(1.0);
    let h = (img_h as f32).max(1.0);
    if zoom_factor <= 0.0 {
        // Fit mode: contain proportionally inside container
        let scale_w = (container_w.max(10.0)) / w;
        let scale_h = (container_h.max(10.0)) / h;
        let scale = scale_w.min(scale_h);
        ((w * scale).max(1.0), (h * scale).max(1.0))
    } else {
        // 1:1 or custom continuous factor (0.5..=4.0)
        let factor = clamp_photo_zoom(zoom_factor);
        (w * factor, h * factor)
    }
}

/// Lightweight grid item kept in memory for O(1) layout/virtualization (<= ~200 B/item).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridItem {
    pub asset_id: AssetId,
    pub label: String,
    pub content_hash: String,
    pub captured_ts_ms: i64,
    pub duration_ms: Option<i64>,
    pub dominant_color: String,
    pub aspect_ratio: f32,
    pub rating: u8,
    pub favorite: bool,
    pub evidence: Vec<Evidence>,
}

impl GridItem {
    #[must_use]
    pub fn from_moment(hit: &Moment, label: String, content_hash: String) -> Self {
        Self {
            asset_id: hit.asset,
            label,
            content_hash,
            captured_ts_ms: 0,
            duration_ms: hit.end_ms.and_then(|e| hit.start_ms.map(|s| e - s)),
            dominant_color: "#334155".to_string(),
            aspect_ratio: 1.5,
            rating: 0,
            favorite: false,
            evidence: hit.evidence.clone(),
        }
    }
}

/// 2D rectangle in logical DIP coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl GridRect {
    #[must_use]
    pub fn intersects(self, other: Self) -> bool {
        self.x < other.x + other.width
            && self.x + self.width > other.x
            && self.y < other.y + other.height
            && self.y + self.height > other.y
    }

    /// `true` when `(px, py)` lies inside the rectangle (edges included).
    #[must_use]
    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.width && py >= self.y && py <= self.y + self.height
    }
}

/// Normalized texture coordinates `(u, v)` used by the grid's cover crop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvRect {
    pub min_u: f32,
    pub min_v: f32,
    pub max_u: f32,
    pub max_v: f32,
}

impl UvRect {
    /// Full texture, used as the fallback when the image aspect is unknown.
    pub const FULL: Self = Self {
        min_u: 0.0,
        min_v: 0.0,
        max_u: 1.0,
        max_v: 1.0,
    };

    #[must_use]
    pub fn is_full(self) -> bool {
        (self.min_u - 0.0).abs() < f32::EPSILON
            && (self.min_v - 0.0).abs() < f32::EPSILON
            && (self.max_u - 1.0).abs() < f32::EPSILON
            && (self.max_v - 1.0).abs() < f32::EPSILON
    }

    #[must_use]
    pub fn width(self) -> f32 {
        self.max_u - self.min_u
    }

    #[must_use]
    pub fn height(self) -> f32 {
        self.max_v - self.min_v
    }
}

/// Computes the texture crop that fills a cell without distorting the image (CSS `object-fit:
/// cover`).
///
/// `cell_aspect` and `image_aspect` are width / height. A wider image is cropped on the sides; a
/// taller image is cropped on the top/bottom. Invalid or unknown aspects fall back to
/// [`UvRect::FULL`] (the caller then draws the texture as-is, e.g. a placeholder).
#[must_use]
pub fn cover_uv(cell_aspect: f32, image_aspect: f32) -> UvRect {
    if !cell_aspect.is_finite()
        || !image_aspect.is_finite()
        || cell_aspect <= 0.0
        || image_aspect <= 0.0
    {
        return UvRect::FULL;
    }
    if image_aspect > cell_aspect {
        // Image is wider than the cell: keep full height, crop left/right symmetrically.
        let visible = (cell_aspect / image_aspect).clamp(0.0, 1.0);
        let inset = (1.0 - visible) * 0.5;
        UvRect {
            min_u: inset,
            min_v: 0.0,
            max_u: 1.0 - inset,
            max_v: 1.0,
        }
    } else if image_aspect < cell_aspect {
        // Image is taller than the cell: keep full width, crop top/bottom symmetrically.
        let visible = (image_aspect / cell_aspect).clamp(0.0, 1.0);
        let inset = (1.0 - visible) * 0.5;
        UvRect {
            min_u: 0.0,
            min_v: inset,
            max_u: 1.0,
            max_v: 1.0 - inset,
        }
    } else {
        UvRect::FULL
    }
}

/// [`cover_uv`] from pixel dimensions. Any zero/negative dimension returns [`UvRect::FULL`].
#[must_use]
pub fn cover_uv_from_dims(cell_w: f32, cell_h: f32, image_w: f32, image_h: f32) -> UvRect {
    if !cell_w.is_finite()
        || !cell_h.is_finite()
        || !image_w.is_finite()
        || !image_h.is_finite()
        || cell_w <= 0.0
        || cell_h <= 0.0
        || image_w <= 0.0
        || image_h <= 0.0
    {
        return UvRect::FULL;
    }
    cover_uv(cell_w / cell_h, image_w / image_h)
}

/// Interactive region hit by a pointer inside a grid card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardHit {
    /// Pointer outside the card.
    None,
    /// Favorite overlay action.
    Favorite,
    /// Select/toggle overlay action.
    ToggleSelection,
    /// Anywhere else on the card (select on click, open on double click).
    Card,
}

/// Rectangles used by [`hit_test_card`], in the same coordinate space as the pointer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CardHitRegions {
    pub card: GridRect,
    pub favorite: GridRect,
    pub select: GridRect,
}

/// Hit-tests a pointer against a card and its overlay actions.
///
/// Actions win over the card body, so a click on the favorite/select overlay never selects or opens
/// the card (including the first click of a double click).
#[must_use]
pub fn hit_test_card(px: f32, py: f32, regions: &CardHitRegions) -> CardHit {
    if regions.favorite.contains(px, py) {
        CardHit::Favorite
    } else if regions.select.contains(px, py) {
        CardHit::ToggleSelection
    } else if regions.card.contains(px, py) {
        CardHit::Card
    } else {
        CardHit::None
    }
}

/// Visible slice computed in O(1) with `overscan_rows` buffer above and below viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisibleSlice {
    pub start_index: usize,
    pub end_index: usize,
    pub first_visible_row: usize,
    pub last_visible_row: usize,
    pub total_rows: usize,
    pub columns: usize,
}

/// Explicit cell metrics, used when the UI zoom is continuous (F5.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridMetrics {
    pub cell_width: f32,
    pub cell_height: f32,
    pub gap: f32,
}

impl GridMetrics {
    #[must_use]
    pub fn from_zoom(zoom: ZoomScale) -> Self {
        let (cell_width, cell_height) = zoom.cell_size();
        Self {
            cell_width,
            cell_height,
            gap: zoom.gap(),
        }
    }
}

/// Virtualized layout engine supporting 50,000+ media cells at >= 120 FPS.
#[derive(Debug, Clone)]
pub struct GridLayout {
    pub viewport_width: f32,
    pub viewport_height: f32,
    pub zoom: ZoomScale,
    /// Optional explicit metrics; `None` uses `zoom.cell_size()` / `zoom.gap()`.
    pub metrics_override: Option<GridMetrics>,
    pub overscan_rows: usize,
    pub scroll_y: f32,
    pub velocity_y: f32,
}

impl Default for GridLayout {
    fn default() -> Self {
        Self {
            viewport_width: 1280.0,
            viewport_height: 800.0,
            zoom: ZoomScale::Day,
            metrics_override: None,
            overscan_rows: 2,
            scroll_y: 0.0,
            velocity_y: 0.0,
        }
    }
}

impl GridLayout {
    /// Layout with continuous zoom metrics matching the actual UI columns and row pitch.
    #[must_use]
    pub fn with_metrics(viewport_width: f32, viewport_height: f32, metrics: GridMetrics) -> Self {
        Self {
            viewport_width,
            viewport_height,
            zoom: ZoomScale::Day,
            metrics_override: Some(metrics),
            overscan_rows: 2,
            scroll_y: 0.0,
            velocity_y: 0.0,
        }
    }

    #[must_use]
    pub fn metrics(&self) -> GridMetrics {
        self.metrics_override
            .unwrap_or_else(|| GridMetrics::from_zoom(self.zoom))
    }

    #[must_use]
    pub fn columns(&self) -> usize {
        let metrics = self.metrics();
        let usable = (self.viewport_width - metrics.gap).max(metrics.cell_width);
        ((usable / (metrics.cell_width + metrics.gap)).floor() as usize).max(1)
    }

    #[must_use]
    pub fn row_pitch(&self) -> f32 {
        let metrics = self.metrics();
        metrics.cell_height + metrics.gap
    }

    #[must_use]
    pub fn total_height(&self, item_count: usize) -> f32 {
        if item_count == 0 {
            return 0.0;
        }
        let cols = self.columns();
        let rows = item_count.div_ceil(cols);
        rows as f32 * self.row_pitch()
    }

    /// Clamps scroll position cleanly to valid bounds.
    pub fn clamp_scroll(&mut self, item_count: usize) {
        let max_scroll = (self.total_height(item_count) - self.viewport_height).max(0.0);
        self.scroll_y = self.scroll_y.clamp(0.0, max_scroll);
    }

    /// Applies wheel delta and inertial velocity tick for smooth scrolling.
    pub fn apply_scroll_delta(&mut self, delta_y: f32, item_count: usize) {
        self.velocity_y = self.velocity_y * 0.55 + delta_y * 0.45;
        self.scroll_y += delta_y;
        self.clamp_scroll(item_count);
    }

    /// Advances inertial scroll by `dt_secs` with exponential damping.
    pub fn step_inertia(&mut self, dt_secs: f32, item_count: usize) {
        if self.velocity_y.abs() < 0.05 {
            self.velocity_y = 0.0;
            return;
        }
        self.scroll_y += self.velocity_y * (dt_secs * 60.0);
        self.velocity_y *= (-10.0 * dt_secs).exp();
        self.clamp_scroll(item_count);
    }

    /// O(1) calculation of the visible item index range including `overscan_rows`.
    #[must_use]
    pub fn visible_slice(&self, item_count: usize) -> VisibleSlice {
        let cols = self.columns();
        if item_count == 0 {
            return VisibleSlice {
                start_index: 0,
                end_index: 0,
                first_visible_row: 0,
                last_visible_row: 0,
                total_rows: 0,
                columns: cols,
            };
        }
        let total_rows = item_count.div_ceil(cols);
        let pitch = self.row_pitch();
        let first_row = (self.scroll_y.max(0.0) / pitch).floor() as usize;
        let last_row = (((self.scroll_y.max(0.0) + self.viewport_height) / pitch).ceil() as usize)
            .min(total_rows.saturating_sub(1));

        let overscan_start_row = first_row.saturating_sub(self.overscan_rows);
        let overscan_end_row = (last_row + self.overscan_rows).min(total_rows.saturating_sub(1));

        let start_index = overscan_start_row * cols;
        let end_index = ((overscan_end_row + 1) * cols).min(item_count);

        VisibleSlice {
            start_index,
            end_index,
            first_visible_row: first_row,
            last_visible_row: last_row,
            total_rows,
            columns: cols,
        }
    }

    /// Returns the layout rect of cell `index` in content coordinates.
    #[must_use]
    pub fn item_rect(&self, index: usize) -> GridRect {
        let cols = self.columns();
        let metrics = self.metrics();
        let row = index / cols;
        let col = index % cols;
        GridRect {
            x: metrics.gap + col as f32 * (metrics.cell_width + metrics.gap),
            y: metrics.gap + row as f32 * (metrics.cell_height + metrics.gap),
            width: metrics.cell_width,
            height: metrics.cell_height,
        }
    }
}

/// Decoded RGBA texture entry kept in the bounded LRU cache.
#[derive(Debug, Clone)]
pub struct CachedTexture {
    pub key: String,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Bounded-RAM LRU texture cache for decoded 256px thumbnails.
#[derive(Debug)]
pub struct LruTextureCache {
    max_bytes: usize,
    current_bytes: usize,
    entries: HashMap<String, CachedTexture>,
    order: VecDeque<String>,
    hits: u64,
    misses: u64,
}

impl LruTextureCache {
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1024),
            current_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
            hits: 0,
            misses: 0,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn get(&mut self, key: &str) -> Option<&CachedTexture> {
        if self.entries.contains_key(key) {
            self.hits += 1;
            self.touch(key);
            self.entries.get(key)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, texture: CachedTexture) {
        let size = texture.pixels.len();
        if size > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&texture.key) {
            self.current_bytes = self.current_bytes.saturating_sub(old.pixels.len());
            self.order.retain(|k| k != &texture.key);
        }
        while self.current_bytes + size > self.max_bytes {
            let Some(evict_key) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&evict_key) {
                self.current_bytes = self.current_bytes.saturating_sub(removed.pixels.len());
            }
        }
        let key = texture.key.clone();
        self.current_bytes += size;
        self.entries.insert(key.clone(), texture);
        self.order.push_back(key);
    }

    fn touch(&mut self, key: &str) {
        self.order.retain(|k| k != key);
        self.order.push_back(key.to_string());
    }
}

/// Multi-selection state supporting click, Shift range, Ctrl toggle, and rubber-band drag.
#[derive(Debug, Default, Clone)]
pub struct SelectionState {
    pub selected: HashSet<usize>,
    pub anchor: Option<usize>,
    pub focused: Option<usize>,
}

impl SelectionState {
    pub fn select_single(&mut self, index: usize) {
        self.selected.clear();
        self.selected.insert(index);
        self.anchor = Some(index);
        self.focused = Some(index);
    }

    pub fn toggle_ctrl(&mut self, index: usize) {
        if !self.selected.remove(&index) {
            self.selected.insert(index);
        }
        self.anchor = Some(index);
        self.focused = Some(index);
    }

    pub fn select_shift_range(&mut self, index: usize) {
        let anchor = self.anchor.unwrap_or(index);
        let (start, end) = if anchor <= index {
            (anchor, index)
        } else {
            (index, anchor)
        };
        self.selected.clear();
        for idx in start..=end {
            self.selected.insert(idx);
        }
        self.focused = Some(index);
    }

    pub fn select_rubber_band(
        &mut self,
        drag_rect: GridRect,
        layout: &GridLayout,
        item_count: usize,
        additive: bool,
    ) {
        if !additive {
            self.selected.clear();
        }
        let slice = layout.visible_slice(item_count);
        for idx in slice.start_index..slice.end_index {
            if layout.item_rect(idx).intersects(drag_rect) {
                self.selected.insert(idx);
                self.focused = Some(idx);
            }
        }
    }
}

/// Keyboard navigation primitives for the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavKey {
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
}

/// Moves focus cleanly inside `[0, item_count)` and ensures the focused row stays visible.
///
/// `extend_shift` extends the range from the anchor (Shift); `move_only` moves the focus without
/// changing the selection (Ctrl).
pub fn navigate_grid_ext(
    key: NavKey,
    selection: &mut SelectionState,
    layout: &mut GridLayout,
    item_count: usize,
    extend_shift: bool,
    move_only: bool,
) -> Option<usize> {
    if item_count == 0 {
        return None;
    }
    let cols = layout.columns();
    let current = selection.focused.unwrap_or(0).min(item_count - 1);
    let page_rows = ((layout.viewport_height / layout.row_pitch()).floor() as usize).max(1);
    let next = match key {
        NavKey::Left => current.saturating_sub(1),
        NavKey::Right => (current + 1).min(item_count - 1),
        NavKey::Up => current.saturating_sub(cols),
        NavKey::Down => (current + cols).min(item_count - 1),
        NavKey::Home => 0,
        NavKey::End => item_count - 1,
        NavKey::PageUp => current.saturating_sub(page_rows * cols),
        NavKey::PageDown => (current + page_rows * cols).min(item_count - 1),
    };
    if move_only && !extend_shift {
        selection.focused = Some(next);
    } else if extend_shift {
        selection.select_shift_range(next);
    } else {
        selection.select_single(next);
    }
    let rect = layout.item_rect(next);
    if rect.y < layout.scroll_y {
        layout.scroll_y = rect.y;
    } else if rect.y + rect.height > layout.scroll_y + layout.viewport_height {
        layout.scroll_y = (rect.y + rect.height) - layout.viewport_height;
    }
    layout.clamp_scroll(item_count);
    Some(next)
}

/// Moves focus/selection inside `[0, item_count)` (see [`navigate_grid_ext`]).
pub fn navigate_grid(
    key: NavKey,
    selection: &mut SelectionState,
    layout: &mut GridLayout,
    item_count: usize,
    extend_shift: bool,
) -> Option<usize> {
    navigate_grid_ext(key, selection, layout, item_count, extend_shift, false)
}

/// Semantic keyboard command applied to the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridKey {
    Navigate(NavKey),
    Open,
    Favorite,
    Rating(u8),
    SelectAll,
    ClearSelection,
}

/// Result of [`apply_grid_key`]; the UI turns it into commands/toasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridKeyOutcome {
    None,
    Navigated(usize),
    Open(usize),
    Favorite(usize),
    Rating(usize, u8),
    SelectAll,
    ClearSelection,
}

/// Applies a keyboard command to the selection model.
///
/// Pure (no `egui` input), so keyboard transitions are unit-testable.
pub fn apply_grid_key(
    key: GridKey,
    selection: &mut SelectionState,
    layout: &mut GridLayout,
    item_count: usize,
    extend_shift: bool,
    move_only: bool,
) -> GridKeyOutcome {
    let focused = selection.focused.filter(|index| *index < item_count);
    match key {
        GridKey::Navigate(nav) => {
            navigate_grid_ext(nav, selection, layout, item_count, extend_shift, move_only)
                .map_or(GridKeyOutcome::None, GridKeyOutcome::Navigated)
        }
        GridKey::Open => focused.map_or(GridKeyOutcome::None, GridKeyOutcome::Open),
        GridKey::Favorite => focused.map_or(GridKeyOutcome::None, GridKeyOutcome::Favorite),
        GridKey::Rating(rating) => focused.map_or(GridKeyOutcome::None, |index| {
            GridKeyOutcome::Rating(index, rating)
        }),
        GridKey::SelectAll => {
            if item_count == 0 {
                selection.selected.clear();
                selection.anchor = None;
                selection.focused = None;
            } else {
                selection.selected = (0..item_count).collect();
                selection.anchor = Some(0);
                selection.focused = focused.or(Some(0));
            }
            GridKeyOutcome::SelectAll
        }
        GridKey::ClearSelection => {
            selection.selected.clear();
            selection.anchor = None;
            selection.focused = None;
            GridKeyOutcome::ClearSelection
        }
    }
}

/// Parses a `0..=5` rating shortcut. Returns `None` for other characters.
#[must_use]
pub fn digit_rating(digit: char) -> Option<u8> {
    match digit {
        '0'..='5' => Some(digit as u8 - b'0'),
        _ => None,
    }
}

/// Type-ahead timeout: a new character after this idle period starts a fresh prefix.
pub const TYPE_AHEAD_TIMEOUT: Duration = Duration::from_millis(800);

/// Type-ahead buffer with an injectable clock, so timeout behavior is deterministic in tests.
#[derive(Debug, Clone, Default)]
pub struct TypeAheadState {
    buffer: String,
    last_input: Option<Instant>,
}

impl TypeAheadState {
    /// Appends `character`, starting a new prefix when the previous one expired.
    pub fn push(&mut self, character: char, now: Instant) -> &str {
        if self.is_expired(now) {
            self.buffer.clear();
        }
        self.buffer.push(character);
        self.last_input = Some(now);
        &self.buffer
    }

    /// Clears the buffer (Escape, mouse selection, section change).
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.last_input = None;
    }

    #[must_use]
    pub fn buffer(&self) -> &str {
        &self.buffer
    }

    #[must_use]
    pub fn is_expired(&self, now: Instant) -> bool {
        self.last_input
            .is_some_and(|last| now.duration_since(last) > TYPE_AHEAD_TIMEOUT)
    }
}

/// Label source for [`type_ahead_jump`]; implemented by [`GridItem`] and `&str`.
pub trait GridLabel {
    fn grid_label(&self) -> &str;
}

impl GridLabel for GridItem {
    fn grid_label(&self) -> &str {
        &self.label
    }
}

impl GridLabel for &str {
    fn grid_label(&self) -> &str {
        self
    }
}

/// Type-ahead jump to the first item whose lowercase label starts with `prefix`.
pub fn type_ahead_jump<T: GridLabel>(
    items: &[T],
    prefix: &str,
    selection: &mut SelectionState,
    layout: &mut GridLayout,
) -> Option<usize> {
    let needle = prefix.trim().to_lowercase();
    if needle.is_empty() {
        return None;
    }
    let idx = items
        .iter()
        .position(|item| item.grid_label().to_lowercase().starts_with(&needle))?;
    selection.select_single(idx);
    let rect = layout.item_rect(idx);
    layout.scroll_y = rect.y;
    layout.clamp_scroll(items.len());
    Some(idx)
}

/// Entry inside the `Ctrl+K` command palette.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PaletteAction {
    pub id: String,
    pub title: String,
    pub shortcut: String,
    pub category: String,
}

/// Filterable `Ctrl+K` command palette.
#[derive(Debug, Clone)]
pub struct CommandPalette {
    pub open: bool,
    pub query: String,
    pub actions: Vec<PaletteAction>,
}

impl Default for CommandPalette {
    fn default() -> Self {
        Self {
            open: false,
            query: String::new(),
            actions: vec![
                PaletteAction {
                    id: "search.focus".into(),
                    title: "Focar Busca Global".into(),
                    shortcut: "Ctrl+F".into(),
                    category: "Busca".into(),
                },
                PaletteAction {
                    id: "scan.now".into(),
                    title: "Atualizar Indexação (Novos e Incompletos)".into(),
                    shortcut: "Ctrl+R".into(),
                    category: "Indexação".into(),
                },
                PaletteAction {
                    id: "reindex.all".into(),
                    title: "Reindexar Biblioteca Completa (Do Zero)".into(),
                    shortcut: "Ctrl+Shift+R".into(),
                    category: "Indexação".into(),
                },
                PaletteAction {
                    id: "zoom.day".into(),
                    title: "Zoom: Dia".into(),
                    shortcut: "1".into(),
                    category: "Grade".into(),
                },
                PaletteAction {
                    id: "zoom.month".into(),
                    title: "Zoom: Mês".into(),
                    shortcut: "2".into(),
                    category: "Grade".into(),
                },
                PaletteAction {
                    id: "zoom.year".into(),
                    title: "Zoom: Ano".into(),
                    shortcut: "3".into(),
                    category: "Grade".into(),
                },
                PaletteAction {
                    id: "xmp.export".into(),
                    title: "Exportar Sidecar XMP".into(),
                    shortcut: "Ctrl+Shift+X".into(),
                    category: "Metadados".into(),
                },
            ],
        }
    }
}

impl CommandPalette {
    #[must_use]
    pub fn filtered(&self) -> Vec<&PaletteAction> {
        let q = self.query.trim().to_lowercase();
        if q.is_empty() {
            return self.actions.iter().collect();
        }
        self.actions
            .iter()
            .filter(|a| {
                a.title.to_lowercase().contains(&q) || a.category.to_lowercase().contains(&q)
            })
            .collect()
    }
}

/// Inspector panel state showing metadata and "Por que apareceu" evidence chips.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct InspectorPanel {
    pub asset_id: Option<AssetId>,
    pub label: String,
    pub evidence_chips: Vec<String>,
    pub rating: u8,
    pub favorite: bool,
}

impl InspectorPanel {
    pub fn inspect(&mut self, item: &GridItem) {
        self.asset_id = Some(item.asset_id);
        self.label = item.label.clone();
        self.rating = item.rating;
        self.favorite = item.favorite;
        self.evidence_chips = item
            .evidence
            .iter()
            .map(|ev| match ev {
                Evidence::Visual { score, ts_ms, .. } => {
                    format!("[Visual] {:.2} ({}ms)", score, ts_ms.unwrap_or(0))
                }
                Evidence::Speech { text, start_ms, .. } => {
                    format!("[Fala {}ms] {}", start_ms, text)
                }
                Evidence::Ocr { text, ts_ms, .. } => format!("[OCR {}ms] {}", ts_ms, text),
                Evidence::Person { name, score, .. } => format!("[Pessoa] {} ({:.2})", name, score),
                Evidence::Place { name, distance_m } => {
                    format!("[Lugar] {} ({}m)", name, distance_m.unwrap_or(0))
                }
                Evidence::Meta { label, value } => format!("[Meta] {}: {}", label, value),
            })
            .collect();
    }
}

/// Background tasks drawer status.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TasksPanel {
    pub active_jobs: usize,
    pub done_jobs: usize,
    pub failed_jobs: usize,
    pub paused: bool,
}

/// Measured results from Spike 8.1 (Criterion D5: 50,000 items smooth grid).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridSpikeReport {
    pub item_count: usize,
    pub first_frame_ms: f64,
    pub frames_simulated: usize,
    pub fps: f64,
    pub frame_time_p50_ms: f64,
    pub frame_time_p99_ms: f64,
    pub cache_ram_mb: f64,
    pub total_estimated_ram_mb: f64,
    pub cache_hit_rate: f64,
    pub passed: bool,
}

/// Runs the deterministic Spike 8.1 benchmark for 50,000 virtualized items.
#[must_use]
pub fn run_spike_grid_50k(item_count: usize) -> GridSpikeReport {
    let t_start = Instant::now();

    let mut items = Vec::with_capacity(item_count);
    for i in 0..item_count {
        items.push(GridItem {
            asset_id: (i + 1) as i64,
            label: format!("IMG_{i:05}.jpg"),
            content_hash: format!("{i:032x}"),
            captured_ts_ms: 1_700_000_000_000 + (i as i64) * 1_000,
            duration_ms: None,
            dominant_color: "#224466".to_string(),
            aspect_ratio: 1.5,
            rating: (i % 6) as u8,
            favorite: i % 11 == 0,
            evidence: Vec::new(),
        });
    }

    // Bounded 256 MiB texture cache (~1,024 decoded 256x256 RGBA textures of 256 KiB each).
    let mut cache = LruTextureCache::new(256 * 1024 * 1024);
    let mut layout = GridLayout {
        viewport_width: 1440.0,
        viewport_height: 900.0,
        zoom: ZoomScale::Day,
        metrics_override: None,
        overscan_rows: 2,
        scroll_y: 0.0,
        velocity_y: 0.0,
    };

    // Pre-warm initial viewport + overscan for first frame measurement.
    let initial_slice = layout.visible_slice(items.len());
    for item in &items[initial_slice.start_index..initial_slice.end_index] {
        let key = item.content_hash.clone();
        if cache.get(&key).is_none() {
            cache.insert(CachedTexture {
                key,
                width: 256,
                height: 256,
                pixels: vec![128; 256 * 256 * 4],
            });
        }
    }
    let first_frame_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    // Simulate 240 scroll frames across 50k items (compute visible slice + cache lookup + layout).
    let frames_simulated = 240usize;
    let mut frame_times_ms = Vec::with_capacity(frames_simulated);
    let scroll_t0 = Instant::now();
    for frame in 0..frames_simulated {
        let f_t0 = Instant::now();
        layout.apply_scroll_delta(140.0, items.len());
        let slice = layout.visible_slice(items.len());
        let mut checksum = 0usize;
        for (offset, item) in items[slice.start_index..slice.end_index].iter().enumerate() {
            let idx = slice.start_index + offset;
            let key = &item.content_hash;
            if cache.get(key).is_none() {
                cache.insert(CachedTexture {
                    key: key.clone(),
                    width: 256,
                    height: 256,
                    pixels: vec![(frame & 0xff) as u8; 256 * 256 * 4],
                });
            }
            let rect = layout.item_rect(idx);
            checksum = checksum.wrapping_add(rect.x as usize);
        }
        std::hint::black_box(checksum);
        frame_times_ms.push(f_t0.elapsed().as_secs_f64() * 1000.0);
    }
    let sim_elapsed_s = scroll_t0.elapsed().as_secs_f64().max(1e-6);

    frame_times_ms.sort_by(f64::total_cmp);
    let p50 = frame_times_ms[frames_simulated / 2];
    let p99_idx = ((frames_simulated as f64) * 0.99).ceil() as usize;
    let p99 = frame_times_ms[p99_idx.min(frames_simulated - 1)];

    let avg_frame_ms = (sim_elapsed_s * 1000.0) / frames_simulated as f64;
    let fps = 1000.0 / avg_frame_ms.max(1e-4);

    let cache_ram_mb = cache.current_bytes() as f64 / (1024.0 * 1024.0);
    let metadata_ram_mb =
        (items.len() * std::mem::size_of::<GridItem>()) as f64 / (1024.0 * 1024.0);
    let total_estimated_ram_mb = cache_ram_mb + metadata_ram_mb + 24.0;

    let passed =
        fps >= 60.0 && p99 <= 32.0 && total_estimated_ram_mb < 800.0 && first_frame_ms < 500.0;

    GridSpikeReport {
        item_count,
        first_frame_ms,
        frames_simulated,
        fps,
        frame_time_p50_ms: p50,
        frame_time_p99_ms: p99,
        cache_ram_mb,
        total_estimated_ram_mb,
        cache_hit_rate: cache.hit_rate(),
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sorting_enums_and_toggle() {
        assert_eq!(SortBy::default(), SortBy::CaptureDate);
        assert_eq!(SortBy::CaptureDate.label(), "Data de Criação/Captura");
        assert_eq!(SortBy::ModifiedDate.label(), "Data de Modificação");
        assert_eq!(SortBy::Name.label(), "Nome");
        assert_eq!(SortBy::FileSize.label(), "Tamanho");
        assert_eq!(SortBy::Duration.label(), "Duração");
        assert_eq!(SortBy::Rating.label(), "Avaliação");
        assert_eq!(SortBy::Relevance.label(), "Relevância");
        assert_eq!(SortBy::ALL.len(), 7);

        assert_eq!(SortOrder::default(), SortOrder::Desc);
        assert_eq!(SortOrder::Desc.label(), "Decrescente");
        assert_eq!(SortOrder::Asc.label(), "Crescente");
        assert_eq!(SortOrder::Desc.toggle(), SortOrder::Asc);
        assert_eq!(SortOrder::Asc.toggle(), SortOrder::Desc);

        assert_eq!(ViewMode::default(), ViewMode::SquareGrid);
        assert_eq!(ViewMode::SquareGrid.label(), "Grade Quadrada");
        assert_eq!(ViewMode::ProportionalGrid.label(), "Grade Proporcional");
        assert_eq!(ViewMode::DetailedList.label(), "Lista Detalhada");
    }

    #[test]
    fn test_continuous_zoom_clamping_and_high_res_threshold() {
        assert_eq!(clamp_zoom_px(30.0), 64.0);
        assert_eq!(clamp_zoom_px(64.0), 64.0);
        assert_eq!(clamp_zoom_px(192.0), 192.0);
        assert_eq!(clamp_zoom_px(420.0), 420.0);
        assert_eq!(clamp_zoom_px(600.0), 420.0);

        assert!(!should_use_high_res_thumb(64.0));
        assert!(!should_use_high_res_thumb(192.0));
        assert!(!should_use_high_res_thumb(200.0));
        assert!(should_use_high_res_thumb(200.5));
        assert!(should_use_high_res_thumb(256.0));
        assert!(should_use_high_res_thumb(420.0));
    }

    #[test]
    fn test_photo_zoom_clamping_and_display_size() {
        assert_eq!(clamp_photo_zoom(0.1), 0.5);
        assert_eq!(clamp_photo_zoom(1.0), 1.0);
        assert_eq!(clamp_photo_zoom(4.0), 4.0);
        assert_eq!(clamp_photo_zoom(10.0), 4.0);

        // Fit mode (zoom_factor <= 0.0) with container 800x600 and image 1920x1080
        let (fit_w, fit_h) = calculate_photo_display_size(800.0, 600.0, 1920, 1080, 0.0);
        let scale = 800.0 / 1920.0;
        assert!((fit_w - 800.0).abs() < 1e-2);
        assert!((fit_h - (1080.0 * scale)).abs() < 1e-2);

        // 1:1 mode (zoom_factor = 1.0)
        let (w1, h1) = calculate_photo_display_size(800.0, 600.0, 1920, 1080, 1.0);
        assert_eq!((w1, h1), (1920.0, 1080.0));

        // 200% zoom (zoom_factor = 2.0)
        let (w2, h2) = calculate_photo_display_size(800.0, 600.0, 1920, 1080, 2.0);
        assert_eq!((w2, h2), (3840.0, 2160.0));
    }

    #[test]
    fn cover_uv_crops_landscape_portrait_square_and_invalid_aspects() {
        // Square cell, landscape 16:9 image: crop left/right, keep full height.
        let landscape = cover_uv(1.0, 16.0 / 9.0);
        assert!((landscape.width() - 9.0 / 16.0).abs() < 1e-6);
        assert!((landscape.min_u - (1.0 - 9.0 / 16.0) / 2.0).abs() < 1e-6);
        assert!((landscape.max_u + landscape.min_u - 1.0).abs() < 1e-6);
        assert!((landscape.height() - 1.0).abs() < 1e-6);

        // Square cell, portrait 9:16 image: crop top/bottom, keep full width.
        let portrait = cover_uv(1.0, 9.0 / 16.0);
        assert!((portrait.height() - 9.0 / 16.0).abs() < 1e-6);
        assert!((portrait.min_v - (1.0 - 9.0 / 16.0) / 2.0).abs() < 1e-6);
        assert!((portrait.max_v + portrait.min_v - 1.0).abs() < 1e-6);
        assert!((portrait.width() - 1.0).abs() < 1e-6);

        // Matching aspect: no crop.
        assert!(cover_uv(1.0, 1.0).is_full());
        assert!(cover_uv(4.0 / 3.0, 4.0 / 3.0).is_full());

        // Unknown/invalid aspects: full texture fallback, never a NaN or inverted rect.
        for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let uv = cover_uv(1.0, invalid);
            assert!(uv.is_full(), "image aspect {invalid} should fall back");
            let uv = cover_uv(invalid, 1.0);
            assert!(uv.is_full(), "cell aspect {invalid} should fall back");
        }
        assert!(cover_uv_from_dims(100.0, 100.0, 0.0, 100.0).is_full());
        assert!(cover_uv_from_dims(0.0, 100.0, 100.0, 100.0).is_full());
    }

    #[test]
    fn cover_uv_from_dims_matches_aspect_math() {
        let uv = cover_uv_from_dims(200.0, 200.0, 1920.0, 1080.0);
        assert!((uv.width() - 1080.0 / 1920.0).abs() < 1e-6);
        let uv = cover_uv_from_dims(200.0, 200.0, 1080.0, 1920.0);
        assert!((uv.height() - 1080.0 / 1920.0).abs() < 1e-6);
    }

    #[test]
    fn card_hit_testing_prefers_overlay_actions() {
        let regions = CardHitRegions {
            card: GridRect {
                x: 10.0,
                y: 20.0,
                width: 100.0,
                height: 100.0,
            },
            favorite: GridRect {
                x: 88.0,
                y: 22.0,
                width: 20.0,
                height: 20.0,
            },
            select: GridRect {
                x: 12.0,
                y: 22.0,
                width: 20.0,
                height: 20.0,
            },
        };
        assert_eq!(hit_test_card(98.0, 32.0, &regions), CardHit::Favorite);
        assert_eq!(
            hit_test_card(22.0, 32.0, &regions),
            CardHit::ToggleSelection
        );
        assert_eq!(hit_test_card(60.0, 80.0, &regions), CardHit::Card);
        assert_eq!(hit_test_card(9.0, 32.0, &regions), CardHit::None);
        assert_eq!(hit_test_card(60.0, 119.0, &regions), CardHit::Card);
        assert_eq!(hit_test_card(60.0, 121.0, &regions), CardHit::None);
    }

    #[test]
    fn keyboard_navigation_updates_selection_and_shift_range() {
        let mut layout = GridLayout::default();
        let mut selection = SelectionState::default();
        selection.select_single(2);

        // Right selects the next cell and moves the anchor.
        let outcome = apply_grid_key(
            GridKey::Navigate(NavKey::Right),
            &mut selection,
            &mut layout,
            10,
            false,
            false,
        );
        assert_eq!(outcome, GridKeyOutcome::Navigated(3));
        assert_eq!(selection.focused, Some(3));
        assert_eq!(selection.selected, HashSet::from([3]));

        // Shift+Right extends from the anchor.
        let outcome = apply_grid_key(
            GridKey::Navigate(NavKey::Right),
            &mut selection,
            &mut layout,
            10,
            true,
            false,
        );
        assert_eq!(outcome, GridKeyOutcome::Navigated(4));
        assert_eq!(selection.selected, HashSet::from([3, 4]));
        assert_eq!(selection.anchor, Some(3));

        // Home/End and page keys clamp at the edges.
        assert_eq!(
            apply_grid_key(
                GridKey::Navigate(NavKey::Home),
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::Navigated(0)
        );
        assert_eq!(
            apply_grid_key(
                GridKey::Navigate(NavKey::End),
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::Navigated(9)
        );
        assert_eq!(
            apply_grid_key(
                GridKey::Navigate(NavKey::PageUp),
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::Navigated(0)
        );
        assert_eq!(
            apply_grid_key(
                GridKey::Navigate(NavKey::PageDown),
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::Navigated(9)
        );
    }

    #[test]
    fn ctrl_navigation_moves_focus_without_changing_selection() {
        let mut layout = GridLayout::default();
        let mut selection = SelectionState::default();
        selection.select_single(2);

        let outcome = apply_grid_key(
            GridKey::Navigate(NavKey::Right),
            &mut selection,
            &mut layout,
            10,
            false,
            true,
        );
        assert_eq!(outcome, GridKeyOutcome::Navigated(3));
        assert_eq!(selection.focused, Some(3));
        assert_eq!(selection.selected, HashSet::from([2]));
        assert_eq!(selection.anchor, Some(2));

        // Ctrl+Home also moves only the focus.
        apply_grid_key(
            GridKey::Navigate(NavKey::Home),
            &mut selection,
            &mut layout,
            10,
            false,
            true,
        );
        assert_eq!(selection.focused, Some(0));
        assert_eq!(selection.selected, HashSet::from([2]));
    }

    #[test]
    fn select_all_and_clear_selection() {
        let mut layout = GridLayout::default();
        let mut selection = SelectionState::default();
        selection.select_single(4);

        assert_eq!(
            apply_grid_key(
                GridKey::SelectAll,
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::SelectAll
        );
        assert_eq!(selection.selected.len(), 10);
        assert_eq!(selection.focused, Some(4));
        assert_eq!(selection.anchor, Some(0));

        assert_eq!(
            apply_grid_key(
                GridKey::ClearSelection,
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::ClearSelection
        );
        assert!(selection.selected.is_empty());
        assert_eq!(selection.focused, None);
        assert_eq!(selection.anchor, None);
    }

    #[test]
    fn rating_and_favorite_target_the_focused_item() {
        let mut layout = GridLayout::default();
        let mut selection = SelectionState::default();
        selection.select_single(2);

        assert_eq!(
            apply_grid_key(
                GridKey::Favorite,
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::Favorite(2)
        );
        assert_eq!(
            apply_grid_key(
                GridKey::Rating(4),
                &mut selection,
                &mut layout,
                10,
                false,
                false,
            ),
            GridKeyOutcome::Rating(2, 4)
        );
        assert_eq!(digit_rating('0'), Some(0));
        assert_eq!(digit_rating('5'), Some(5));
        assert_eq!(digit_rating('6'), None);
        assert_eq!(digit_rating('f'), None);

        // Empty grids and missing focus are no-ops, never panics.
        let mut empty = SelectionState::default();
        assert_eq!(
            apply_grid_key(GridKey::Open, &mut empty, &mut layout, 0, false, false,),
            GridKeyOutcome::None
        );
        assert_eq!(
            apply_grid_key(GridKey::Favorite, &mut empty, &mut layout, 0, false, false,),
            GridKeyOutcome::None
        );
    }

    #[test]
    fn type_ahead_timeout_is_deterministic_without_sleeping() {
        let start = Instant::now();
        let mut state = TypeAheadState::default();
        assert_eq!(state.push('p', start), "p");
        assert_eq!(state.push('r', start + Duration::from_millis(500)), "pr");
        // 900 ms after the last key: the buffer restarts instead of accumulating.
        assert_eq!(state.push('a', start + Duration::from_millis(1400)), "a");
        assert!(!state.is_expired(start + Duration::from_millis(1400)));
        assert!(state.is_expired(start + Duration::from_millis(2300)));
        state.clear();
        assert!(state.buffer().is_empty());
        assert!(!state.is_expired(start + Duration::from_millis(2300)));
    }

    #[test]
    fn type_ahead_jump_accepts_labels_and_grid_items() {
        let labels = vec!["alpha.jpg", "praia.jpg", "Prédio.jpg"];
        let mut selection = SelectionState::default();
        let mut layout = GridLayout::default();
        assert_eq!(
            type_ahead_jump(&labels, "pr", &mut selection, &mut layout),
            Some(1)
        );
        assert_eq!(selection.focused, Some(1));

        let items = vec![GridItem {
            asset_id: 7,
            label: "Zebra.jpg".into(),
            content_hash: "07".into(),
            captured_ts_ms: 0,
            duration_ms: None,
            dominant_color: "#000000".into(),
            aspect_ratio: 1.0,
            rating: 0,
            favorite: false,
            evidence: Vec::new(),
        }];
        assert_eq!(
            type_ahead_jump(&items, "ze", &mut selection, &mut layout),
            Some(0)
        );
        assert_eq!(
            type_ahead_jump(&labels, "", &mut selection, &mut layout),
            None
        );
    }

    #[test]
    fn test_grid_layout_metrics() {
        let layout = GridLayout {
            viewport_width: 1000.0,
            viewport_height: 600.0,
            zoom: ZoomScale::Day,
            metrics_override: None,
            overscan_rows: 1,
            scroll_y: 0.0,
            velocity_y: 0.0,
        };
        // Day: cell = 192, gap = 8 => pitch = 200. usable = 1000 - 8 = 992. cols = 992 / 200 = 4.
        assert_eq!(layout.columns(), 4);
        assert_eq!(layout.row_pitch(), 200.0);
        let r0 = layout.item_rect(0);
        assert_eq!(r0.width, 192.0);
        assert_eq!(r0.height, 192.0);
    }
}
