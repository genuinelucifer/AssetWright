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

/// Crisp vector-painted status icons that never depend on font glyph coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusIconKind {
    /// Sharp anti-aliased tick / check mark.
    Check,
    /// Sharp anti-aliased cross / X mark.
    Cross,
    /// Warning triangle with exclamation mark.
    Warn,
    /// Filled circular status dot.
    Dot,
    /// Hollow circular status ring.
    EmptyDot,
}

/// Paints a crisp 14x14 vector status icon in `color`, avoiding missing-glyph boxes (`□`).
pub fn paint_status_icon(
    ui: &mut egui::Ui,
    kind: StatusIconKind,
    color: egui::Color32,
) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let c = rect.center();
        match kind {
            StatusIconKind::Check => {
                let stroke = egui::Stroke::new(1.85, color);
                let p0 = egui::pos2(c.x - 4.4, c.y + 0.3);
                let p1 = egui::pos2(c.x - 1.2, c.y + 3.6);
                let p2 = egui::pos2(c.x + 4.8, c.y - 3.6);
                painter.line_segment([p0, p1], stroke);
                painter.line_segment([p1, p2], stroke);
            }
            StatusIconKind::Cross => {
                let stroke = egui::Stroke::new(1.85, color);
                let r = 3.7;
                painter.line_segment(
                    [egui::pos2(c.x - r, c.y - r), egui::pos2(c.x + r, c.y + r)],
                    stroke,
                );
                painter.line_segment(
                    [egui::pos2(c.x - r, c.y + r), egui::pos2(c.x + r, c.y - r)],
                    stroke,
                );
            }
            StatusIconKind::Warn => {
                let stroke = egui::Stroke::new(1.45, color);
                let top = egui::pos2(c.x, c.y - 5.2);
                let br = egui::pos2(c.x + 5.4, c.y + 4.4);
                let bl = egui::pos2(c.x - 5.4, c.y + 4.4);
                painter.add(egui::Shape::closed_line(vec![top, br, bl], stroke));
                painter.line_segment(
                    [egui::pos2(c.x, c.y - 1.9), egui::pos2(c.x, c.y + 1.2)],
                    egui::Stroke::new(1.5, color),
                );
                painter.circle_filled(egui::pos2(c.x, c.y + 2.9), 0.95, color);
            }
            StatusIconKind::Dot => {
                painter.circle_filled(c, 4.0, color);
            }
            StatusIconKind::EmptyDot => {
                painter.circle_stroke(c, 4.0, egui::Stroke::new(1.5, color));
            }
        }
    }
    response
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use super::*;

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    /// Regression guard: verifies that every non-ASCII symbol used in UI code across `src/**/*.rs`
    /// is actually present in egui's bundled default font so missing-glyph squares (`□`) can never
    /// reappear in the app.
    #[test]
    fn test_all_ui_strings_have_egui_glyphs() {
        let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        collect_rs_files(&src_dir, &mut files);
        files.sort();
        assert!(!files.is_empty(), "expected Rust source files under src/");

        let ctx = egui::Context::default();
        let mut missing: BTreeMap<char, Vec<String>> = BTreeMap::new();

        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            let prop_font = egui::FontId::proportional(14.0);
            ui.fonts_mut(|fonts| {
                for path in &files {
                    // `src/progress.rs` contains terminal tqdm bar fixtures (`█`/`▌`) parsed from
                    // Python stderr, not rendered in egui widgets.
                    if path.file_name().and_then(|n| n.to_str()) == Some("progress.rs") {
                        continue;
                    }
                    let rel = path
                        .strip_prefix(&src_dir)
                        .unwrap_or(path)
                        .display()
                        .to_string();
                    let content = std::fs::read_to_string(path).unwrap_or_default();
                    for (idx, line) in content.lines().enumerate() {
                        let trimmed = line.trim_start();
                        if trimmed.starts_with("//") {
                            continue;
                        }
                        let code = line.split("//").next().unwrap_or(line);
                        for ch in code.chars() {
                            if ch.is_ascii() {
                                continue;
                            }
                            if !fonts.has_glyph(&prop_font, ch) {
                                missing
                                    .entry(ch)
                                    .or_default()
                                    .push(format!("src/{rel}:{}", idx + 1));
                            }
                        }
                    }
                }
            });
        });

        assert!(
            missing.is_empty(),
            "Found non-ASCII UI glyphs unsupported by egui bundled fonts:\n{}",
            missing
                .iter()
                .map(|(ch, locs)| format!(
                    "  U+{:04X} '{}' -> {}",
                    *ch as u32,
                    ch,
                    locs.join(", ")
                ))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}
