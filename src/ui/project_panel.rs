//! UI widgets for creating, opening, and managing multi-asset Project Workspaces (`assetwright.json`).

use std::path::PathBuf;

use eframe::egui;

use crate::project::ProjectWorkspace;

/// Actions emitted by the New Project modal and sidebar Project Assets card.
#[derive(Debug, Default)]
pub struct ProjectUiAction {
    pub create_project: Option<(PathBuf, String)>,
    pub open_project_path: Option<PathBuf>,
    pub close_project: bool,
    pub select_asset_id: Option<String>,
    pub add_new_asset: Option<String>,
    pub duplicate_active_asset: bool,
    pub delete_asset_id: Option<String>,
    pub import_v01_run_dir: Option<PathBuf>,
    pub project_metadata_changed: bool,
}

/// Ephemeral UI state for the "New Project" modal and inline new-asset input.
#[derive(Debug, Clone)]
pub struct ProjectDialogState {
    pub new_project_modal_open: bool,
    pub new_project_name: String,
    pub new_project_parent_dir: String,
    pub new_asset_name_draft: String,
    pub notes_expanded: bool,
}

impl Default for ProjectDialogState {
    fn default() -> Self {
        Self {
            new_project_modal_open: false,
            new_project_name: "My 2D Game".to_string(),
            new_project_parent_dir: "projects".to_string(),
            new_asset_name_draft: String::new(),
            notes_expanded: false,
        }
    }
}

/// Renders the `➕ Create New Project` modal window when open.
pub fn show_new_project_modal(
    ctx: &egui::Context,
    dialog: &mut ProjectDialogState,
    action: &mut ProjectUiAction,
) {
    if !dialog.new_project_modal_open {
        return;
    }

    let mut keep_open = dialog.new_project_modal_open;
    let mut should_close = false;

    egui::Window::new("➕ Create New AssetWright Project")
        .open(&mut keep_open)
        .collapsible(false)
        .resizable(false)
        .default_width(440.0)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
            ui.weak("Creates 1 self-contained project folder with 1 portable assetwright.json config file.");

            egui::Grid::new("new_project_modal_grid")
                .num_columns(2)
                .spacing([10.0, 8.0])
                .show(ui, |ui| {
                    ui.label("Project Name:");
                    ui.add(
                        egui::TextEdit::singleline(&mut dialog.new_project_name)
                            .hint_text("e.g. Sky Citadel Platformer")
                            .desired_width(290.0),
                    );
                    ui.end_row();

                    ui.label("Parent Folder:");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut dialog.new_project_parent_dir)
                                .hint_text("projects")
                                .desired_width(248.0),
                        );
                        if ui
                            .button("📁")
                            .on_hover_text("Choose parent directory for the new project folder")
                            .clicked()
                            && let Some(dir) = rfd::FileDialog::new()
                                .set_title("Choose Parent Directory for Project")
                                .pick_folder()
                        {
                            dialog.new_project_parent_dir = dir.to_string_lossy().into_owned();
                        }
                    });
                    ui.end_row();
                });

            ui.separator();
            ui.horizontal(|ui| {
                let can_create = !dialog.new_project_name.trim().is_empty()
                    && !dialog.new_project_parent_dir.trim().is_empty();
                if ui
                    .add_enabled(
                        can_create,
                        egui::Button::new(egui::RichText::new("✨ Create Project").strong()),
                    )
                    .clicked()
                {
                    let parent = crate::config::expand_tilde(&dialog.new_project_parent_dir);
                    action.create_project =
                        Some((parent, dialog.new_project_name.trim().to_string()));
                    should_close = true;
                }
                if ui.button("Cancel").clicked() {
                    should_close = true;
                }
            });
        });

    dialog.new_project_modal_open = keep_open && !should_close;
}

/// Renders the Project Workspace & Multi-Asset Switcher card at the top of the left sidebar.
pub fn show_project_sidebar_card(
    ui: &mut egui::Ui,
    project: Option<&mut ProjectWorkspace>,
    dialog: &mut ProjectDialogState,
    is_busy: bool,
    action: &mut ProjectUiAction,
) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::same(8))
        .corner_radius(6.0)
        .show(ui, |ui| {
            let Some(ws) = project else {
                ui.horizontal(|ui| {
                    ui.strong("📁 Project Workspace");
                    ui.weak("(Scratch Mode)");
                });
                ui.weak("Open or create a project folder (1 folder + assetwright.json) to organize multiple game assets and continue anytime.");
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(!is_busy, egui::Button::new("➕ New Project..."))
                        .clicked()
                    {
                        dialog.new_project_modal_open = true;
                    }
                    if ui
                        .add_enabled(!is_busy, egui::Button::new("📂 Open Project..."))
                        .on_hover_text("Select a project directory or assetwright.json file")
                        .clicked()
                        && let Some(picked) = pick_project_folder_or_file()
                    {
                        action.open_project_path = Some(picked);
                    }
                });
                return;
            };

            let active_id_owned = ws.active_asset_id().map(ToString::to_string);
            let total_assets = ws.assets().len();

            ui.horizontal(|ui| {
                ui.strong(format!("📁 {}", ws.config().project_name));
                ui.weak(format!("({total_assets})"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(!is_busy, egui::Button::new("✕").small())
                        .on_hover_text("Close project and return to Scratch Mode")
                        .clicked()
                    {
                        action.close_project = true;
                    }
                    if ui
                        .small_button("📂")
                        .on_hover_text(format!(
                            "Open project folder: {}",
                            ws.root_dir().display()
                        ))
                        .clicked()
                    {
                        let _ = crate::pipeline::open_directory_in_file_manager(ws.root_dir());
                    }
                });
            });

            // Collapsible Project Concept / Notes
            let notes_toggle_label = if dialog.notes_expanded {
                "▾ Project Notes & Concept"
            } else {
                "▸ Project Notes & Concept"
            };
            if ui.small_button(notes_toggle_label).clicked() {
                dialog.notes_expanded = !dialog.notes_expanded;
            }
            if dialog.notes_expanded {
                let cfg_mut = ws.config_mut();
                if ui
                    .add(
                        egui::TextEdit::multiline(&mut cfg_mut.notes)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text("Game notes, art style reminders, or world lore..."),
                    )
                    .changed()
                {
                    action.project_metadata_changed = true;
                }
            }

            ui.add_space(4.0);

            // Asset list inside project
            egui::ScrollArea::vertical()
                .id_salt("project_assets_list_scroll")
                .max_height(128.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    let entries: Vec<(String, String, &'static str)> = ws
                        .assets()
                        .iter()
                        .map(|a| (a.id.clone(), a.name.clone(), a.status_badge()))
                        .collect();

                    for (id, name, badge) in entries {
                        let is_selected = active_id_owned.as_deref() == Some(id.as_str());
                        ui.horizontal(|ui| {
                            let label = format!("{name}  [{badge}]");
                            if ui
                                .add_enabled(
                                    !is_busy,
                                    egui::Button::selectable(is_selected, label),
                                )
                                .clicked()
                                && !is_selected
                            {
                                action.select_asset_id = Some(id.clone());
                            }
                        });
                    }
                });

            // Active asset rename + quick actions
            if let Some(active_entry) = ws.active_asset_mut() {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Asset:");
                    let avail = (ui.available_width() - 8.0).max(80.0);
                    if ui
                        .add_enabled(
                            !is_busy,
                            egui::TextEdit::singleline(&mut active_entry.name)
                                .desired_width(avail),
                        )
                        .changed()
                    {
                        action.project_metadata_changed = true;
                    }
                });
            }

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let new_w = (ui.available_width() - 155.0).max(90.0);
                ui.add_enabled(
                    !is_busy,
                    egui::TextEdit::singleline(&mut dialog.new_asset_name_draft)
                        .hint_text("New asset name...")
                        .desired_width(new_w),
                );
                if ui
                    .add_enabled(!is_busy, egui::Button::new("+ Add"))
                    .on_hover_text("Create a new asset inside this project")
                    .clicked()
                {
                    let requested = dialog.new_asset_name_draft.trim().to_string();
                    dialog.new_asset_name_draft.clear();
                    action.add_new_asset = Some(requested);
                }
                if ui
                    .add_enabled(!is_busy && active_id_owned.is_some(), egui::Button::new("⎘"))
                    .on_hover_text("Duplicate active asset as a new variant")
                    .clicked()
                {
                    action.duplicate_active_asset = true;
                }
                if ui
                    .add_enabled(
                        !is_busy && total_assets > 1 && active_id_owned.is_some(),
                        egui::Button::new("🗑"),
                    )
                    .on_hover_text("Remove active asset from project")
                    .clicked()
                {
                    action.delete_asset_id = active_id_owned.clone();
                }
                if ui
                    .add_enabled(!is_busy, egui::Button::new("📥"))
                    .on_hover_text("Import an existing v0.1 run folder into this project")
                    .clicked()
                    && let Some(folder) = rfd::FileDialog::new()
                        .set_title("Import v0.1 Asset Run Folder")
                        .pick_folder()
                {
                    action.import_v01_run_dir = Some(folder);
                }
            });
        });
}

/// Opens a native folder picker for selecting a project folder (which contains `assetwright.json`).
pub fn pick_project_folder_or_file() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title("Open AssetWright Project Folder")
        .pick_folder()
}
