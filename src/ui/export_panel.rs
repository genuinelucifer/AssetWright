//! UI modal window for Phase 6.1 Multi-Engine Export Bundles (`Godot 4`, `Bevy`, `Aseprite`,
//! `Tiled`, `TexturePacker`, and `Unity`).

use std::path::PathBuf;

use eframe::egui;

use crate::exporters::ExportFormat;

/// Actions emitted by the `📦 Export Engine Bundle` window.
#[derive(Debug, Default)]
pub struct ExportUiAction {
    pub export_active_asset: Option<(Vec<ExportFormat>, PathBuf, f32)>,
    pub export_entire_project: Option<(Vec<ExportFormat>, PathBuf, f32)>,
}

/// Persistent UI state for the `📦 Export Engine Bundle` modal.
#[derive(Debug, Clone)]
pub struct ExportDialogState {
    pub open: bool,
    pub selected_formats: [bool; 6],
    pub target_dir: String,
    pub default_fps: f32,
    pub last_status: Option<String>,
}

impl Default for ExportDialogState {
    fn default() -> Self {
        Self {
            open: false,
            selected_formats: [true, true, true, false, false, false],
            target_dir: "exported_bundles".to_string(),
            default_fps: 10.0,
            last_status: None,
        }
    }
}

impl ExportDialogState {
    pub fn active_formats(&self) -> Vec<ExportFormat> {
        ExportFormat::ALL
            .into_iter()
            .enumerate()
            .filter_map(|(i, fmt)| self.selected_formats.get(i).copied().unwrap_or(false).then_some(fmt))
            .collect()
    }
}

/// Renders the `📦 Export to Game Engine` modal window.
pub fn show_export_window(
    ctx: &egui::Context,
    state: &mut ExportDialogState,
    has_active_spritesheet: bool,
    has_open_project: bool,
    action: &mut ExportUiAction,
) {
    if !state.open {
        return;
    }

    let mut keep_open = state.open;

    egui::Window::new("🗄 Export Ready-to-Use Engine Bundles")
        .open(&mut keep_open)
        .resizable(true)
        .default_width(510.0)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
            ui.weak(
                "Slices animation rows, normal maps, 9-slice margins, and 2D bone sockets into engine-native asset files.",
            );

            ui.strong("1. Target Engines & Tools");
            for (idx, fmt) in ExportFormat::ALL.into_iter().enumerate() {
                ui.checkbox(&mut state.selected_formats[idx], fmt.label());
            }

            ui.separator();
            ui.strong("2. Output Folder & Animation Playback");
            ui.horizontal(|ui| {
                ui.label("Export Folder:");
                ui.add(
                    egui::TextEdit::singleline(&mut state.target_dir)
                        .desired_width(275.0)
                        .hint_text("exported_bundles"),
                );
                if ui.button("🗀").on_hover_text("Browse export destination").clicked()
                    && let Some(folder) = rfd::FileDialog::new()
                        .set_title("Choose Engine Export Folder")
                        .pick_folder()
                {
                    state.target_dir = folder.to_string_lossy().into_owned();
                }
            });

            ui.horizontal(|ui| {
                ui.label("Default Clip FPS:");
                ui.add(
                    egui::Slider::new(&mut state.default_fps, 2.0..=30.0)
                        .step_by(1.0)
                        .suffix(" fps"),
                );
            });

            let chosen = state.active_formats();
            let dest = PathBuf::from(state.target_dir.trim());
            let valid_req = !chosen.is_empty() && !state.target_dir.trim().is_empty();

            ui.separator();
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        valid_req && has_active_spritesheet,
                        egui::Button::new("⮪ Export Current Asset"),
                    )
                    .clicked()
                {
                    action.export_active_asset =
                        Some((chosen.clone(), dest.clone(), state.default_fps));
                }

                if has_open_project
                    && ui
                        .add_enabled(
                            valid_req,
                            egui::Button::new(
                                egui::RichText::new("🗄 Export Entire Project Pack").strong(),
                            ),
                        )
                        .clicked()
                {
                    action.export_entire_project = Some((chosen, dest, state.default_fps));
                }
            });

            if let Some(ref msg) = state.last_status {
                ui.weak(msg);
            }
        });

    state.open = keep_open;
}
