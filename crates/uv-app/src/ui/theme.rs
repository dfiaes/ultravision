//! Theme tokens and global visuals for the desktop UI.

use super::*;

pub(super) fn ultravision_dark_visuals() -> egui::Visuals {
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
