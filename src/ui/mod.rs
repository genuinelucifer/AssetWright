//! User interface panels, viewport widgets, and settings window.

use eframe::egui;

pub mod animation_player;
pub mod art_director_panel;
pub mod export_panel;
pub mod project_panel;
pub mod scene_composer;
pub mod settings;
pub mod viewports;

/// Renders a compact collapsible section toggle button with a crisp vector-painted arrow
/// (downward when expanded, rightward when collapsed) so it never renders as a missing-glyph box.
pub fn disclosure_toggle_button(
    ui: &mut egui::Ui,
    open: &mut bool,
    label: impl AsRef<str>,
) -> egui::Response {
    let font_id = egui::TextStyle::Button.resolve(ui.style());
    let galley = ui.painter().layout_no_wrap(
        label.as_ref().to_string(),
        font_id,
        ui.visuals().text_color(),
    );

    let pad = egui::vec2(7.0, 3.5);
    let icon_w = 11.0;
    let gap = 5.0;
    let desired_size = egui::vec2(
        pad.x * 2.0 + icon_w + gap + galley.size().x,
        (galley.size().y.max(13.0) + pad.y * 2.0).max(20.0),
    );

    let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::click());
    if response.clicked() {
        *open = !*open;
    }

    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact(&response);
        let painter = ui.painter();

        painter.rect(
            rect,
            visuals.corner_radius,
            visuals.weak_bg_fill,
            visuals.bg_stroke,
            egui::StrokeKind::Inside,
        );

        let cx = rect.left() + pad.x + icon_w * 0.5;
        let cy = rect.center().y;
        let r = 3.8;
        let pts = if *open {
            // Downward arrow
            vec![
                egui::pos2(cx - r, cy - r * 0.55),
                egui::pos2(cx + r, cy - r * 0.55),
                egui::pos2(cx, cy + r * 0.75),
            ]
        } else {
            // Rightward arrow
            vec![
                egui::pos2(cx - r * 0.55, cy - r),
                egui::pos2(cx + r * 0.75, cy),
                egui::pos2(cx - r * 0.55, cy + r),
            ]
        };
        painter.add(egui::Shape::convex_polygon(
            pts,
            visuals.fg_stroke.color,
            egui::Stroke::NONE,
        ));

        let text_pos = egui::pos2(
            rect.left() + pad.x + icon_w + gap,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, visuals.text_color());
    }

    response
}
