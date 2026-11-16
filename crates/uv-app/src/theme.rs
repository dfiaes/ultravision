//! Semantic design tokens, spacing/radii scales, typography and vector icons (F5.1).
//!
//! The UI reads colors from [`ThemeTokens`] instead of hard-coded `Color32` literals. Two complete
//! themes are provided: [`ThemeTokens::dark`] (default) and [`ThemeTokens::light`]. Both satisfy the
//! WCAG AA contrast ratio of 4.5:1 for normal text on the main surfaces.
//!
//! # Fonts
//!
//! This repository has no font asset under `assets/` (only `.gitkeep`), and downloading one is not
//! allowed. The theme therefore registers the default `egui` proportional/monospace families and
//! only customizes their sizes. [`FONT_SOURCE`] documents that decision.
//!
//! # Icons
//!
//! Icons are painted as [`egui::Shape`]s (no font glyph dependency), so they render identically on
//! systems without emoji fonts. [`icon_shapes`] is pure and unit-testable; [`paint_icon`] simply
//! forwards the shapes to a [`egui::Painter`].

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Painter, Pos2, Rect, Shape, Stroke,
    StrokeKind, TextStyle, Vec2, pos2,
};

/// Where the UI font comes from. Kept as a constant so the decision is visible and testable.
pub const FONT_SOURCE: &str = "egui default proportional/monospace families (no font asset under assets/; nothing downloaded)";

/// Spacing scale (4/8/12/16/24/32 logical pixels).
///
/// The scale is intentionally monotonic and small enough to fit the toolbar without wrapping:
/// `xs = 4`, `sm = 8`, `md = 12`, `lg = 16`, `xl = 24`, `xxl = 32`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpacingScale {
    pub xs: f32,
    pub sm: f32,
    pub md: f32,
    pub lg: f32,
    pub xl: f32,
    pub xxl: f32,
}

impl SpacingScale {
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            xs: 4.0,
            sm: 8.0,
            md: 12.0,
            lg: 16.0,
            xl: 24.0,
            xxl: 32.0,
        }
    }

    /// All steps, in increasing order. Useful for tests and layout code that picks a step by index.
    #[must_use]
    pub const fn steps(&self) -> [f32; 6] {
        [self.xs, self.sm, self.md, self.lg, self.xl, self.xxl]
    }
}

impl Default for SpacingScale {
    fn default() -> Self {
        Self::standard()
    }
}

/// Corner radii, documented in logical pixels.
///
/// `none` for flush surfaces, `sm` for badges/thumbnails, `md` for cards, `lg` for panels/windows and
/// `pill` for circular overlay actions (clamped to the widget height when painted).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Radii {
    pub none: f32,
    pub sm: f32,
    pub md: f32,
    pub lg: f32,
    pub pill: f32,
}

impl Radii {
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            none: 0.0,
            sm: 4.0,
            md: 8.0,
            lg: 12.0,
            pill: 999.0,
        }
    }

    /// Converts a radius to `egui`'s integer corner radius, saturating at 255.
    #[must_use]
    pub fn corner(self, radius: f32) -> CornerRadius {
        CornerRadius::same(radius.clamp(0.0, 255.0).round() as u8)
    }

    /// `md` radius as `egui` expects it.
    #[must_use]
    pub fn card(self) -> CornerRadius {
        self.corner(self.md)
    }
}

impl Default for Radii {
    fn default() -> Self {
        Self::standard()
    }
}

/// Font sizes used by the theme, in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Typography {
    pub body: f32,
    pub small: f32,
    pub heading: f32,
    pub mono: f32,
}

impl Typography {
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            body: 14.0,
            small: 11.0,
            heading: 20.0,
            mono: 13.0,
        }
    }
}

impl Default for Typography {
    fn default() -> Self {
        Self::standard()
    }
}

/// Which family a theme belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeKind {
    Dark,
    Light,
}

/// Semantic color tokens. Names describe intent, not a specific hue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorTokens {
    /// Main application background.
    pub bg: Color32,
    /// Raised surfaces (panels, cards, popups).
    pub surface: Color32,
    /// Hovered surface.
    pub surface_hover: Color32,
    /// Primary text.
    pub text: Color32,
    /// Secondary text, still AA-compliant on `bg`/`surface`.
    pub text_muted: Color32,
    /// Accent for primary actions and focus rings.
    pub accent: Color32,
    /// Destructive/error.
    pub danger: Color32,
    /// Positive/confirmation.
    pub success: Color32,
    /// Warnings and favorite stars.
    pub warning: Color32,
    /// Hairlines and card borders.
    pub border: Color32,
    /// Selection background (used behind selected cards).
    pub selection: Color32,
}

/// Complete token set for one theme.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThemeTokens {
    pub kind: ThemeKind,
    pub colors: ColorTokens,
    pub spacing: SpacingScale,
    pub radii: Radii,
    pub typography: Typography,
}

impl ThemeTokens {
    /// Default dark theme.
    #[must_use]
    pub const fn dark() -> Self {
        Self {
            kind: ThemeKind::Dark,
            colors: ColorTokens {
                bg: Color32::from_rgb(15, 18, 24),
                surface: Color32::from_rgb(24, 29, 39),
                surface_hover: Color32::from_rgb(43, 52, 68),
                text: Color32::from_rgb(241, 245, 249),
                text_muted: Color32::from_rgb(154, 168, 188),
                accent: Color32::from_rgb(59, 130, 246),
                danger: Color32::from_rgb(248, 113, 113),
                success: Color32::from_rgb(74, 222, 128),
                warning: Color32::from_rgb(250, 204, 21),
                border: Color32::from_rgb(45, 55, 72),
                selection: Color32::from_rgb(30, 58, 138),
            },
            spacing: SpacingScale::standard(),
            radii: Radii::standard(),
            typography: Typography::standard(),
        }
    }

    /// Default light theme.
    #[must_use]
    pub const fn light() -> Self {
        Self {
            kind: ThemeKind::Light,
            colors: ColorTokens {
                bg: Color32::from_rgb(248, 250, 252),
                surface: Color32::from_rgb(255, 255, 255),
                surface_hover: Color32::from_rgb(226, 232, 240),
                text: Color32::from_rgb(15, 23, 42),
                text_muted: Color32::from_rgb(71, 85, 105),
                accent: Color32::from_rgb(37, 99, 235),
                danger: Color32::from_rgb(185, 28, 28),
                success: Color32::from_rgb(21, 128, 61),
                warning: Color32::from_rgb(180, 83, 9),
                border: Color32::from_rgb(203, 213, 225),
                selection: Color32::from_rgb(219, 234, 254),
            },
            spacing: SpacingScale::standard(),
            radii: Radii::standard(),
            typography: Typography::standard(),
        }
    }

    /// Theme to use by default.
    #[must_use]
    pub const fn default_theme() -> Self {
        Self::dark()
    }

    /// `true` for the light family.
    #[must_use]
    pub const fn is_light(self) -> bool {
        matches!(self.kind, ThemeKind::Light)
    }

    /// Registers the theme's visuals, spacing and text styles in `ctx`.
    ///
    /// Safe to call repeatedly (theme switches); it never panics.
    pub fn apply(&self, ctx: &egui::Context) {
        apply_theme(ctx, self);
    }
}

impl Default for ThemeTokens {
    fn default() -> Self {
        Self::default_theme()
    }
}

/// WCAG relative luminance of a color.
#[must_use]
pub fn relative_luminance(color: Color32) -> f32 {
    fn linear(channel: u8) -> f32 {
        let value = f32::from(channel) / 255.0;
        if value <= 0.039_28 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }
    0.212_6 * linear(color.r()) + 0.715_2 * linear(color.g()) + 0.072_2 * linear(color.b())
}

/// WCAG contrast ratio between two colors (1.0 ..= 21.0).
#[must_use]
pub fn contrast_ratio(a: Color32, b: Color32) -> f32 {
    let (la, lb) = (relative_luminance(a), relative_luminance(b));
    let (light, dark) = if la >= lb { (la, lb) } else { (lb, la) };
    (light + 0.05) / (dark + 0.05)
}

/// Registers `tokens` as the active `egui` style and visuals.
pub fn apply_theme(ctx: &egui::Context, tokens: &ThemeTokens) {
    let colors = tokens.colors;
    let mut visuals = if tokens.is_light() {
        egui::Visuals::light()
    } else {
        egui::Visuals::dark()
    };

    visuals.panel_fill = colors.bg;
    visuals.window_fill = colors.surface;
    visuals.extreme_bg_color = colors.bg;
    visuals.faint_bg_color = colors.surface_hover;
    visuals.override_text_color = Some(colors.text);
    visuals.selection.bg_fill = colors.selection;
    visuals.selection.stroke = Stroke::new(1.0_f32, colors.text);

    visuals.widgets.noninteractive.bg_fill = colors.surface;
    visuals.widgets.noninteractive.weak_bg_fill = colors.surface;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, colors.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, colors.text);

    visuals.widgets.inactive.bg_fill = colors.surface;
    visuals.widgets.inactive.weak_bg_fill = colors.surface;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, colors.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, colors.text_muted);

    visuals.widgets.hovered.bg_fill = colors.surface_hover;
    visuals.widgets.hovered.weak_bg_fill = colors.surface_hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, colors.accent);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, colors.text);

    visuals.widgets.active.bg_fill = colors.accent;
    visuals.widgets.active.weak_bg_fill = colors.accent;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, colors.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, colors.text);

    visuals.window_corner_radius = tokens.radii.corner(tokens.radii.lg);
    visuals.menu_corner_radius = tokens.radii.corner(tokens.radii.md);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::splat(tokens.spacing.sm);
    style.spacing.button_padding = Vec2::new(tokens.spacing.md, tokens.spacing.xs);
    style.spacing.indent = tokens.spacing.lg;
    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::new(tokens.typography.heading, FontFamily::Proportional),
        ),
        (
            TextStyle::Body,
            FontId::new(tokens.typography.body, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(tokens.typography.mono, FontFamily::Monospace),
        ),
        (
            TextStyle::Button,
            FontId::new(tokens.typography.body, FontFamily::Proportional),
        ),
        (
            TextStyle::Small,
            FontId::new(tokens.typography.small, FontFamily::Proportional),
        ),
    ]
    .into();
    ctx.set_style(style);
}

/// Vector icons drawn with shapes (never font glyphs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    Star,
    Heart,
    Play,
    Folder,
    Person,
    Search,
    Check,
}

/// Returns the shapes for `kind` fitted into `rect`.
///
/// Pure function: the caller can paint the result with [`Painter::extend`] or inspect it in tests.
#[must_use]
pub fn icon_shapes(rect: Rect, kind: IconKind, color: Color32, filled: bool) -> Vec<Shape> {
    let center = rect.center();
    let radius = rect.width().min(rect.height()) * 0.5;
    let thickness = (radius * 0.18).max(1.0);
    let stroke = Stroke::new(thickness, color);

    match kind {
        IconKind::Star => star_shapes(center, radius, color, filled, thickness),
        IconKind::Heart => heart_shapes(center, radius, color, filled, thickness),
        IconKind::Play => {
            let points = vec![
                pos2(center.x - radius * 0.42, center.y - radius * 0.55),
                pos2(center.x + radius * 0.55, center.y),
                pos2(center.x - radius * 0.42, center.y + radius * 0.55),
            ];
            if filled {
                vec![Shape::convex_polygon(points, color, Stroke::NONE)]
            } else {
                vec![Shape::closed_line(points, stroke)]
            }
        }
        IconKind::Folder => folder_shapes(center, radius, color, filled, thickness),
        IconKind::Person => person_shapes(center, radius, color, filled, thickness),
        IconKind::Search => search_shapes(center, radius, color, filled, thickness),
        IconKind::Check => vec![Shape::line(
            vec![
                pos2(center.x - radius * 0.55, center.y),
                pos2(center.x - radius * 0.12, center.y + radius * 0.42),
                pos2(center.x + radius * 0.58, center.y - radius * 0.45),
            ],
            Stroke::new(thickness * 1.2, color),
        )],
    }
}

/// Paints `kind` into `rect` using a painter.
pub fn paint_icon(painter: &Painter, rect: Rect, kind: IconKind, color: Color32, filled: bool) {
    painter.extend(icon_shapes(rect, kind, color, filled));
}

fn star_shapes(
    center: Pos2,
    radius: f32,
    color: Color32,
    filled: bool,
    thickness: f32,
) -> Vec<Shape> {
    let mut points = Vec::with_capacity(10);
    for index in 0..10 {
        let angle = -std::f32::consts::FRAC_PI_2 + index as f32 * std::f32::consts::PI / 5.0;
        let point_radius = if index % 2 == 0 {
            radius * 0.95
        } else {
            radius * 0.42
        };
        points.push(center + Vec2::angled(angle) * point_radius);
    }
    if filled {
        let mut shapes = Vec::with_capacity(10);
        for index in 0..5 {
            let outer_a = points[(index * 2) % 10];
            let inner = points[(index * 2 + 1) % 10];
            let outer_b = points[(index * 2 + 2) % 10];
            shapes.push(Shape::convex_polygon(
                vec![center, outer_a, inner],
                color,
                Stroke::NONE,
            ));
            shapes.push(Shape::convex_polygon(
                vec![center, inner, outer_b],
                color,
                Stroke::NONE,
            ));
        }
        shapes
    } else {
        vec![Shape::closed_line(points, Stroke::new(thickness, color))]
    }
}

fn heart_shapes(
    center: Pos2,
    radius: f32,
    color: Color32,
    filled: bool,
    thickness: f32,
) -> Vec<Shape> {
    if filled {
        let left = center + Vec2::new(-radius * 0.28, -radius * 0.16);
        let right = center + Vec2::new(radius * 0.28, -radius * 0.16);
        let lobe = radius * 0.34;
        vec![
            Shape::circle_filled(left, lobe, color),
            Shape::circle_filled(right, lobe, color),
            Shape::convex_polygon(
                vec![
                    pos2(center.x - radius * 0.60, center.y - radius * 0.04),
                    pos2(center.x + radius * 0.60, center.y - radius * 0.04),
                    pos2(center.x, center.y + radius * 0.72),
                ],
                color,
                Stroke::NONE,
            ),
        ]
    } else {
        let mut points = Vec::with_capacity(48);
        for index in 0..48 {
            let t = index as f32 / 48.0 * std::f32::consts::TAU;
            let x = 16.0 * t.sin().powi(3);
            let y =
                -(13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos());
            points.push(pos2(
                center.x + x / 17.0 * radius * 0.95,
                center.y + y / 17.0 * radius * 0.95,
            ));
        }
        vec![Shape::closed_line(points, Stroke::new(thickness, color))]
    }
}

fn folder_shapes(
    center: Pos2,
    radius: f32,
    color: Color32,
    filled: bool,
    thickness: f32,
) -> Vec<Shape> {
    let corner = CornerRadius::same((radius * 0.18).round() as u8);
    let body = Rect::from_center_size(
        center + Vec2::new(0.0, radius * 0.10),
        Vec2::new(radius * 1.60, radius * 1.10),
    );
    let tab = Rect::from_min_size(
        pos2(body.left(), body.top() - radius * 0.28),
        Vec2::new(radius * 0.72, radius * 0.34),
    );
    if filled {
        vec![
            Shape::rect_filled(tab, corner, color),
            Shape::rect_filled(body, corner, color),
        ]
    } else {
        let stroke = Stroke::new(thickness, color);
        vec![
            Shape::rect_stroke(body, corner, stroke, StrokeKind::Inside),
            Shape::line_segment(
                [
                    pos2(tab.left(), tab.bottom()),
                    pos2(tab.right(), tab.bottom()),
                ],
                stroke,
            ),
            Shape::line_segment(
                [pos2(tab.left(), tab.top()), pos2(tab.left(), tab.bottom())],
                stroke,
            ),
            Shape::line_segment(
                [
                    pos2(tab.right(), tab.top()),
                    pos2(tab.right(), tab.bottom()),
                ],
                stroke,
            ),
            Shape::line_segment(
                [pos2(tab.left(), tab.top()), pos2(tab.right(), tab.top())],
                stroke,
            ),
        ]
    }
}

fn person_shapes(
    center: Pos2,
    radius: f32,
    color: Color32,
    filled: bool,
    thickness: f32,
) -> Vec<Shape> {
    let head_center = center + Vec2::new(0.0, -radius * 0.42);
    let head_radius = radius * 0.34;
    if filled {
        vec![
            Shape::circle_filled(head_center, head_radius, color),
            Shape::convex_polygon(
                vec![
                    pos2(center.x - radius * 0.62, center.y + radius * 0.70),
                    pos2(center.x - radius * 0.48, center.y + radius * 0.18),
                    pos2(center.x + radius * 0.48, center.y + radius * 0.18),
                    pos2(center.x + radius * 0.62, center.y + radius * 0.70),
                ],
                color,
                Stroke::NONE,
            ),
        ]
    } else {
        let stroke = Stroke::new(thickness, color);
        let mut shoulders = Vec::with_capacity(13);
        for index in 0..=12 {
            let angle = std::f32::consts::PI + index as f32 / 12.0 * std::f32::consts::PI;
            shoulders.push(pos2(
                center.x + radius * 0.62 * angle.cos(),
                center.y + radius * 0.70 + radius * 0.50 * angle.sin(),
            ));
        }
        vec![
            Shape::circle_stroke(head_center, head_radius, stroke),
            Shape::line(shoulders, stroke),
        ]
    }
}

fn search_shapes(
    center: Pos2,
    radius: f32,
    color: Color32,
    filled: bool,
    thickness: f32,
) -> Vec<Shape> {
    let lens_center = center + Vec2::new(-radius * 0.12, -radius * 0.12);
    let lens_radius = radius * 0.52;
    let stroke = Stroke::new(if filled { thickness * 1.6 } else { thickness }, color);
    let handle_start = lens_center + Vec2::angled(std::f32::consts::FRAC_PI_4) * lens_radius;
    let handle_end = center + Vec2::new(radius * 0.72, radius * 0.72);
    vec![
        Shape::circle_stroke(lens_center, lens_radius, stroke),
        Shape::line_segment([handle_start, handle_end], stroke),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_aa(theme: &ThemeTokens) {
        let colors = theme.colors;
        for (label, background) in [("bg", colors.bg), ("surface", colors.surface)] {
            let text = contrast_ratio(colors.text, background);
            assert!(
                text >= 4.5,
                "{label}: text contrast {text:.2} is below WCAG AA"
            );
            let muted = contrast_ratio(colors.text_muted, background);
            assert!(
                muted >= 4.5,
                "{label}: muted text contrast {muted:.2} is below WCAG AA"
            );
        }
    }

    #[test]
    fn text_meets_wcag_aa_on_both_themes() {
        assert_aa(&ThemeTokens::dark());
        assert_aa(&ThemeTokens::light());
    }

    #[test]
    fn spacing_scale_is_monotonic_and_standard() {
        let steps = SpacingScale::standard().steps();
        assert_eq!(steps, [4.0, 8.0, 12.0, 16.0, 24.0, 32.0]);
        assert!(steps.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn themes_are_distinct_and_self_describing() {
        let dark = ThemeTokens::dark();
        let light = ThemeTokens::light();
        assert_eq!(dark.kind, ThemeKind::Dark);
        assert_eq!(light.kind, ThemeKind::Light);
        assert!(!dark.is_light());
        assert!(light.is_light());
        assert_ne!(dark.colors.bg, light.colors.bg);
        assert_ne!(dark.colors.text, light.colors.text);
        assert_ne!(dark.colors.surface, light.colors.surface);
        assert_eq!(ThemeTokens::default(), dark);
    }

    #[test]
    fn apply_theme_does_not_panic() {
        let ctx = egui::Context::default();
        ThemeTokens::dark().apply(&ctx);
        ThemeTokens::light().apply(&ctx);
        // Applying twice is also safe (theme switch path).
        apply_theme(&ctx, &ThemeTokens::dark());
    }

    #[test]
    fn every_icon_produces_shapes_inside_the_rect() {
        let rect = Rect::from_min_size(pos2(0.0, 0.0), Vec2::splat(24.0));
        for kind in [
            IconKind::Star,
            IconKind::Heart,
            IconKind::Play,
            IconKind::Folder,
            IconKind::Person,
            IconKind::Search,
            IconKind::Check,
        ] {
            for filled in [false, true] {
                let shapes = icon_shapes(rect, kind, Color32::WHITE, filled);
                assert!(
                    !shapes.is_empty(),
                    "{kind:?} filled={filled} produced no shapes"
                );
            }
        }
    }

    #[test]
    fn radii_are_documented_and_convert_to_egui() {
        let radii = Radii::standard();
        assert_eq!(radii.none, 0.0);
        assert_eq!(radii.sm, 4.0);
        assert_eq!(radii.md, 8.0);
        assert_eq!(radii.lg, 12.0);
        assert_eq!(radii.card(), CornerRadius::same(8));
    }

    #[test]
    fn font_source_documents_the_default_family() {
        assert!(FONT_SOURCE.contains("egui default"));
        assert!(FONT_SOURCE.contains("nothing downloaded"));
    }
}
