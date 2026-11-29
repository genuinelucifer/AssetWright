//! UI modal window for Phase 5 "Game Idea to Asset Pack" (AI Art Director, Style Bible,
//! Editable Asset Bill of Materials, and Unattended Batch Queue launcher).

use eframe::egui;

use crate::art_director::{
    AestheticPreset, AssetPackPlan, GamePitchRequest, PackScope, PlannedAssetRow,
    generate_offline_pack_plan,
};
use crate::assets::AssetKind;
use crate::config::CameraMode;
use crate::postprocess::parse_hex_color;

/// Actions emitted by the AI Art Director window.
#[derive(Debug, Default)]
pub struct ArtDirectorUiAction {
    pub request_llm_plan: Option<GamePitchRequest>,
    pub apply_plan_to_project: Option<(AssetPackPlan, bool)>,
}

/// Persistent UI state for the `🎬 Game Idea -> Asset Pack` planner window.
#[derive(Debug, Clone, Default)]
pub struct ArtDirectorDialogState {
    pub open: bool,
    pub planning_busy: bool,
    pub request: GamePitchRequest,
    pub current_plan: Option<AssetPackPlan>,
    pub new_hex_draft: String,
}

/// Renders the `🎬 AI Art Director — Game Idea to Asset Pack` modal window.
pub fn show_art_director_window(
    ctx: &egui::Context,
    state: &mut ArtDirectorDialogState,
    pipeline_busy: bool,
    batch_remaining: usize,
    action: &mut ArtDirectorUiAction,
) {
    if !state.open {
        return;
    }

    let mut keep_open = state.open;
    let mut close_now = false;

    egui::Window::new("🎞 AI Art Director — Game Idea to Asset Pack")
        .open(&mut keep_open)
        .resizable(true)
        .default_width(720.0)
        .default_height(620.0)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                    ui.weak(
                        "Describe your 2D game idea -> generate a shared Visual Style Bible + complete Asset Bill of Materials -> batch-generate a cohesive game kit.",
                    );

                    // 1. Pitch Intake
                    ui.strong("1. Game Concept / Pitch");
                    ui.add(
                        egui::TextEdit::multiline(&mut state.request.pitch)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text(
                                "e.g. A fast-paced side-scrolling action platformer set in a clockwork sky-citadel where a nimble brass automaton fights mechanical owls and collects aether gears...",
                            ),
                    );

                    ui.horizontal_wrapped(|ui| {
                        ui.label("Perspective:");
                        egui::ComboBox::from_id_salt("ad_cam_combo")
                            .selected_text(state.request.camera_mode.label())
                            .width(165.0)
                            .show_ui(ui, |ui| {
                                for cm in [
                                    CameraMode::Side,
                                    CameraMode::TopDown4,
                                    CameraMode::Iso4,
                                    CameraMode::Iso8,
                                ] {
                                    ui.selectable_value(
                                        &mut state.request.camera_mode,
                                        cm,
                                        cm.label(),
                                    );
                                }
                            });

                        ui.label("Aesthetic:");
                        egui::ComboBox::from_id_salt("ad_aes_combo")
                            .selected_text(state.request.aesthetic.label())
                            .width(175.0)
                            .show_ui(ui, |ui| {
                                for aes in [
                                    AestheticPreset::CrispPixelArt64,
                                    AestheticPreset::HandPaintedHD,
                                    AestheticPreset::CelShadedToon,
                                    AestheticPreset::DarkGritty,
                                ] {
                                    ui.selectable_value(
                                        &mut state.request.aesthetic,
                                        aes,
                                        aes.label(),
                                    );
                                }
                            });

                        ui.label("Scope:");
                        egui::ComboBox::from_id_salt("ad_scope_combo")
                            .selected_text(state.request.scope.label())
                            .width(185.0)
                            .show_ui(ui, |ui| {
                                for sc in [PackScope::GameJamStarter, PackScope::VerticalSlice] {
                                    ui.selectable_value(&mut state.request.scope, sc, sc.label());
                                }
                            });
                    });

                    ui.horizontal(|ui| {
                        let can_plan =
                            !state.planning_busy && !state.request.pitch.trim().is_empty();
                        if ui
                            .add_enabled(
                                can_plan,
                                egui::Button::new(
                                    egui::RichText::new("★ Plan Pack (Local LLM)").strong(),
                                ),
                            )
                            .clicked()
                        {
                            action.request_llm_plan = Some(state.request.clone());
                        }
                        if ui
                            .add_enabled(
                                !state.planning_busy,
                                egui::Button::new("✪ Instant Template Plan"),
                            )
                            .on_hover_text("Generate a structured starter plan immediately offline")
                            .clicked()
                        {
                            state.current_plan = Some(generate_offline_pack_plan(&state.request));
                        }
                        if state.planning_busy {
                            ui.add(egui::Spinner::new().size(15.0));
                            ui.weak("AI Art Director is designing Style Bible & Asset List...");
                        }
                        if batch_remaining > 0 {
                            ui.weak(format!("🗄 Batch Queue Active: {batch_remaining} remaining"));
                        }
                    });

                    let Some(ref mut plan) = state.current_plan else {
                        return;
                    };

                    ui.separator();

                    // 2. Editable Shared Visual Style Bible
                    ui.horizontal(|ui| {
                        ui.strong("2. Shared Visual Style Bible");
                        ui.label("Project Title:");
                        ui.add(
                            egui::TextEdit::singleline(&mut plan.project_title)
                                .desired_width(220.0),
                        );
                        ui.checkbox(
                            &mut plan.style_bible.lock_palette_postprocess,
                            "Lock Oklab Palette",
                        );
                    });

                    // Live Master Color Palette Swatches
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Master Palette:");
                        let mut remove_idx: Option<usize> = None;
                        for (idx, hex) in plan.style_bible.palette_hex.iter().enumerate() {
                            if let Some([r, g, b]) = parse_hex_color(hex) {
                                let col = egui::Color32::from_rgb(r, g, b);
                                let (rect, resp) = ui
                                    .allocate_exact_size(egui::vec2(22.0, 20.0), egui::Sense::click());
                                ui.painter().rect_filled(rect, 3.0, col);
                                ui.painter().rect_stroke(
                                    rect,
                                    3.0,
                                    egui::Stroke::new(1.0, egui::Color32::GRAY),
                                    egui::StrokeKind::Inside,
                                );
                                if resp
                                    .on_hover_text(format!("{hex} (Click to remove)"))
                                    .clicked()
                                    && plan.style_bible.palette_hex.len() > 2
                                {
                                    remove_idx = Some(idx);
                                }
                            }
                        }
                        if let Some(i) = remove_idx {
                            plan.style_bible.palette_hex.remove(i);
                        }
                        ui.add(
                            egui::TextEdit::singleline(&mut state.new_hex_draft)
                                .hint_text("#RRGGBB")
                                .desired_width(72.0),
                        );
                        if ui.small_button("+ Hex").clicked()
                            && parse_hex_color(&state.new_hex_draft).is_some()
                        {
                            let clean = state
                                .new_hex_draft
                                .trim()
                                .trim_start_matches('#')
                                .to_ascii_lowercase();
                            plan.style_bible.palette_hex.push(format!("#{clean}"));
                            state.new_hex_draft.clear();
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Style Tokens:");
                        ui.add(
                            egui::TextEdit::singleline(&mut plan.style_bible.art_direction_tokens)
                                .desired_width(ui.available_width().max(120.0)),
                        );
                    });

                    ui.separator();

                    // 3. Editable Asset Bill of Materials
                    ui.horizontal(|ui| {
                        ui.strong(format!(
                            "3. Editable Asset Manifest ({} assets)",
                            plan.assets.len()
                        ));
                        if ui.small_button("+ Add Asset Row").clicked() {
                            plan.assets.push(PlannedAssetRow {
                                queued: true,
                                name: format!("Asset {}", plan.assets.len() + 1),
                                asset_kind: AssetKind::ItemIcon2D,
                                prompt: String::new(),
                                frame_size: 64,
                            });
                        }
                    });

                    let mut delete_row: Option<usize> = None;
                    egui::Grid::new("art_director_manifest_grid")
                        .num_columns(6)
                        .striped(true)
                        .spacing([8.0, 6.0])
                        .show(ui, |ui| {
                            ui.strong("Queue");
                            ui.strong("Name");
                            ui.strong("Pipeline");
                            ui.strong("Prompt");
                            ui.strong("Size");
                            ui.strong("");
                            ui.end_row();

                            for (idx, row) in plan.assets.iter_mut().enumerate() {
                                ui.checkbox(&mut row.queued, "");
                                ui.add(
                                    egui::TextEdit::singleline(&mut row.name).desired_width(115.0),
                                );
                                egui::ComboBox::from_id_salt(("ad_row_kind", idx))
                                    .selected_text(row.asset_kind.label())
                                    .width(150.0)
                                    .show_ui(ui, |ui| {
                                        for cand in AssetKind::ALL_CATEGORIES {
                                            let is_s = row.asset_kind.same_top_category(cand);
                                            if ui.selectable_label(is_s, cand.label()).clicked() {
                                                row.asset_kind = cand;
                                            }
                                        }
                                    });
                                ui.add(
                                    egui::TextEdit::singleline(&mut row.prompt)
                                        .desired_width(240.0),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut row.frame_size)
                                        .speed(8)
                                        .range(16..=512)
                                        .suffix("px"),
                                );
                                if ui.small_button("🗑").clicked() {
                                    delete_row = Some(idx);
                                }
                                ui.end_row();
                            }
                        });
                    if let Some(di) = delete_row {
                        plan.assets.remove(di);
                    }

                    ui.separator();

                    // 4. Populate Project / Launch Unattended Batch Queue
                    let queued_count = plan.assets.iter().filter(|r| r.queued).count();
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .add_enabled(
                                !pipeline_busy && !plan.assets.is_empty(),
                                egui::Button::new("⮫ Save Plan to Project (Without Running)"),
                            )
                            .clicked()
                        {
                            action.apply_plan_to_project = Some((plan.clone(), false));
                            close_now = true;
                        }

                        if ui
                            .add_enabled(
                                !pipeline_busy && queued_count > 0,
                                egui::Button::new(
                                    egui::RichText::new(format!(
                                        "☄ Create Project & Batch-Generate {queued_count} Asset(s)"
                                    ))
                                    .strong(),
                                ),
                            )
                            .clicked()
                        {
                            action.apply_plan_to_project = Some((plan.clone(), true));
                            close_now = true;
                        }
                    });
                });
        });

    state.open = keep_open && !close_now;
}
