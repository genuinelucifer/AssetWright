//! Phase 5 "Mockup Scene Composer" verification viewport.
//!
//! Composites a project's generated **Parallax Background + Tileset Ground + Animated Hero +
//! Enemies + Props + UI Frame** onto one interactive 2D game-screen canvas so creators can
//! immediately verify relative pixel scale, silhouette readability, and shared palette contrast.

use std::collections::HashMap;
use std::time::Duration;

use eframe::egui;

use crate::assets::AssetKind;
use crate::project::ProjectWorkspace;
use crate::state::{LoadedImageAsset, SpritesheetMeta};
use crate::ui::viewports::{fit_aspect_rect, paint_checkerboard};

/// Cached GPU texture + metadata for one project asset loaded inside the Scene Composer.
pub struct SceneSpriteEntry {
    pub asset_id: String,
    pub name: String,
    pub kind: AssetKind,
    pub sheet: LoadedImageAsset,
    pub meta: SpritesheetMeta,
}

/// Interactive state for the `🕹 Scene Composer` workspace tab.
#[derive(Debug, Clone)]
pub struct SceneComposerState {
    pub playing: bool,
    pub scroll_parallax: bool,
    pub pixel_zoom: f32,
    pub fps: f32,
    /// Normalized `(x, y)` (`0..1`) placement overrides for draggable actors/props by `asset_id`.
    pub actor_positions: HashMap<String, egui::Pos2>,
}

impl Default for SceneComposerState {
    fn default() -> Self {
        Self {
            playing: true,
            scroll_parallax: true,
            pixel_zoom: 2.0,
            fps: 8.0,
            actor_positions: HashMap::new(),
        }
    }
}

/// Renders the `🕹 Mockup Scene Composer` central panel for an open [`ProjectWorkspace`].
pub fn show_scene_composer(
    ui: &mut egui::Ui,
    project: Option<&ProjectWorkspace>,
    entries: &[SceneSpriteEntry],
    state: &mut SceneComposerState,
) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::same(8))
        .corner_radius(8.0)
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong("🕹 Mockup Scene Composer");
                    if let Some(ws) = project {
                        ui.weak(format!(
                            "• {} ({} rendered asset(s) on stage)",
                            ws.config().project_name,
                            entries.len()
                        ));
                    }
                    ui.separator();
                    let anim_btn_label = if state.playing { "⏸ Pause" } else { "⏵ Play" };
                    if ui
                        .small_button(anim_btn_label)
                        .on_hover_text("Play or pause sprite animations on the stage")
                        .clicked()
                    {
                        state.playing = !state.playing;
                    }
                    ui.checkbox(&mut state.scroll_parallax, "🖼 Scroll Parallax");
                    ui.add(
                        egui::Slider::new(&mut state.pixel_zoom, 1.0..=4.0)
                            .text("Scale")
                            .step_by(0.5),
                    );
                    if ui
                        .small_button("↺ Reset Layout")
                        .on_hover_text("Reset dragged actor & prop positions")
                        .clicked()
                    {
                        state.actor_positions.clear();
                    }
                });

                ui.add_space(4.0);

                let avail = ui.available_size().max(egui::vec2(120.0, 120.0));
                let (outer_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                let painter = ui.painter_at(outer_rect);
                painter.rect_filled(outer_rect, 6.0, ui.visuals().extreme_bg_color);

                let stage_rect = fit_aspect_rect(outer_rect.shrink(6.0), 16.0, 9.0);
                let clipped = painter.with_clip_rect(stage_rect);

                if entries.is_empty() {
                    paint_checkerboard(&clipped, stage_rect, ui.visuals().dark_mode);
                    let msg = "Generate or open a Project Pack to preview Parallax + Tiles + Animated Hero + Enemies + Props together! (Drag any sprite to reposition)";
                    let galley = clipped.layout(
                        msg.to_string(),
                        egui::FontId::proportional(13.5),
                        ui.visuals().weak_text_color(),
                        (stage_rect.width() - 32.0).max(60.0),
                    );
                    clipped.galley(
                        stage_rect.center() - galley.size() * 0.5,
                        galley,
                        ui.visuals().weak_text_color(),
                    );
                    painter.rect_stroke(
                        outer_rect,
                        6.0,
                        ui.visuals().widgets.noninteractive.bg_stroke,
                        egui::StrokeKind::Inside,
                    );
                    return;
                }

                let now = ui.input(|i| i.time);
                if state.playing || state.scroll_parallax {
                    ui.ctx().request_repaint_after(Duration::from_millis(45));
                }

                // 1. Background Layer (`ParallaxBackground` if present, else checkerboard)
                if let Some(bg) = entries
                    .iter()
                    .find(|e| matches!(e.kind, AssetKind::ParallaxBackground))
                {
                    let rows = bg.meta.rows.len().max(1);
                    let speeds = [0.04f64, 0.12, 0.26, 0.48];
                    for r in 0..rows {
                        let v0 = r as f32 / rows as f32;
                        let v1 = (r + 1) as f32 / rows as f32;
                        let off = if state.scroll_parallax {
                            ((now * speeds.get(r).copied().unwrap_or(0.3)) % 1.0) as f32
                        } else {
                            0.0
                        };
                        let split_x = stage_rect.left() + (1.0 - off) * stage_rect.width();
                        let l_rect = egui::Rect::from_min_max(
                            stage_rect.min,
                            egui::pos2(split_x, stage_rect.bottom()),
                        );
                        let r_rect = egui::Rect::from_min_max(
                            egui::pos2(split_x, stage_rect.top()),
                            stage_rect.max,
                        );
                        if l_rect.width() > 0.5 {
                            clipped.image(
                                bg.sheet.texture.id(),
                                l_rect,
                                egui::Rect::from_min_max(egui::pos2(off, v0), egui::pos2(1.0, v1)),
                                egui::Color32::WHITE,
                            );
                        }
                        if r_rect.width() > 0.5 {
                            clipped.image(
                                bg.sheet.texture.id(),
                                r_rect,
                                egui::Rect::from_min_max(egui::pos2(0.0, v0), egui::pos2(off, v1)),
                                egui::Color32::WHITE,
                            );
                        }
                    }
                } else {
                    paint_checkerboard(&clipped, stage_rect, ui.visuals().dark_mode);
                }

                // 2. Ground Platform Strip (`SeamlessTileset` if present)
                let ground_top_y = stage_rect.bottom() - (48.0 * state.pixel_zoom).min(stage_rect.height() * 0.28);
                if let Some(tile) = entries
                    .iter()
                    .find(|e| matches!(e.kind, AssetKind::SeamlessTileset))
                {
                    let tile_draw = (36.0 * state.pixel_zoom).clamp(24.0, 96.0);
                    // Tile 13 (`1+4+8` = N absent, E+S+W connected = top surface ground tile!) or tile 15
                    // In 4x4 grid (`mask = r*4 + c`): mask 14 (`E+S+W` = `2+4+8=14` -> row 3, col 2) has exposed top lip!
                    let top_uv = if tile.meta.columns >= 4 && tile.meta.rows.len() >= 4 {
                        egui::Rect::from_min_max(egui::pos2(0.50, 0.75), egui::pos2(0.75, 1.0))
                    } else {
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0))
                    };
                    let fill_uv = if tile.meta.columns >= 4 && tile.meta.rows.len() >= 4 {
                        egui::Rect::from_min_max(egui::pos2(0.75, 0.75), egui::pos2(1.0, 1.0))
                    } else {
                        top_uv
                    };

                    let num_cols = (stage_rect.width() / tile_draw).ceil() as usize;
                    for c in 0..num_cols {
                        let x0 = stage_rect.left() + c as f32 * tile_draw;
                        let top_cell = egui::Rect::from_min_size(
                            egui::pos2(x0, ground_top_y),
                            egui::vec2(tile_draw, tile_draw),
                        );
                        clipped.image(
                            tile.sheet.texture.id(),
                            top_cell,
                            top_uv,
                            egui::Color32::WHITE,
                        );
                        let sub_cell = egui::Rect::from_min_size(
                            egui::pos2(x0, ground_top_y + tile_draw),
                            egui::vec2(tile_draw, tile_draw),
                        );
                        if sub_cell.top() < stage_rect.bottom() {
                            clipped.image(
                                tile.sheet.texture.id(),
                                sub_cell,
                                fill_uv,
                                egui::Color32::WHITE,
                            );
                        }
                    }
                }

                // 3. Draggable Actors, Enemies, Props, VFX & HUD Icons
                let actors: Vec<&SceneSpriteEntry> = entries
                    .iter()
                    .filter(|e| {
                        !matches!(
                            e.kind,
                            AssetKind::ParallaxBackground | AssetKind::SeamlessTileset
                        )
                    })
                    .collect();

                let total_actors = actors.len().max(1);
                for (idx, actor) in actors.into_iter().enumerate() {
                    let default_norm = default_actor_slot(actor.kind, idx, total_actors);
                    let norm_pos = *state
                        .actor_positions
                        .entry(actor.asset_id.clone())
                        .or_insert(default_norm);

                    let base_px = (actor.meta.frame_height.clamp(24, 160) as f32) * 0.55 * state.pixel_zoom;
                    let aspect = (actor.meta.frame_width.max(1) as f32)
                        / (actor.meta.frame_height.max(1) as f32);
                    let size = egui::vec2(base_px * aspect, base_px);

                    let center = egui::pos2(
                        stage_rect.left() + norm_pos.x.clamp(0.05, 0.95) * stage_rect.width(),
                        if matches!(actor.kind, AssetKind::ItemIcon2D | AssetKind::UiNineSlice) {
                            stage_rect.top() + norm_pos.y.clamp(0.08, 0.90) * stage_rect.height()
                        } else {
                            // Default feet resting near `ground_top_y` unless dragged vertically
                            stage_rect.top() + norm_pos.y.clamp(0.10, 0.92) * stage_rect.height()
                        },
                    );
                    let sprite_rect = egui::Rect::from_center_size(center, size);

                    let drag_id = ui.id().with(("scene_actor_drag", &actor.asset_id));
                    let resp = ui.interact(sprite_rect, drag_id, egui::Sense::drag());
                    if resp.dragged() {
                        let delta = resp.drag_delta();
                        if let Some(pos) = state.actor_positions.get_mut(&actor.asset_id) {
                            pos.x = (pos.x + delta.x / stage_rect.width().max(1.0)).clamp(0.04, 0.96);
                            pos.y = (pos.y + delta.y / stage_rect.height().max(1.0)).clamp(0.06, 0.94);
                        }
                    }
                    resp.on_hover_text(format!("{} ({}) — Drag to move", actor.name, actor.kind.label()));

                    // Compute frame UV from row 0 (static 2D icons/UI stay on their crispest frame)
                    let cols = actor.meta.columns.max(1) as usize;
                    let rows = actor.meta.rows.len().max(1) as f32;
                    let frame_count = actor
                        .meta
                        .rows
                        .first()
                        .map(|r| r.frame_count.max(1) as usize)
                        .unwrap_or(1);
                    let is_static_ui = matches!(
                        actor.kind,
                        AssetKind::ItemIcon2D | AssetKind::UiNineSlice
                    );
                    let frame_idx = if is_static_ui {
                        if actor.meta.camera_mode == "icon_pack" {
                            frame_count.saturating_sub(1)
                        } else {
                            0
                        }
                    } else if state.playing && frame_count > 1 {
                        ((now * state.fps.max(1.0) as f64) as usize) % frame_count
                    } else {
                        0
                    };
                    let u0 = (frame_idx % cols) as f32 / (cols as f32);
                    let u1 = ((frame_idx % cols) + 1) as f32 / (cols as f32);
                    let flip_enemy = matches!(actor.kind, AssetKind::CreatureMonster(_));
                    let uv = if flip_enemy {
                        egui::Rect::from_min_max(egui::pos2(u1, 0.0), egui::pos2(u0, 1.0 / rows))
                    } else {
                        egui::Rect::from_min_max(egui::pos2(u0, 0.0), egui::pos2(u1, 1.0 / rows))
                    };

                    clipped.image(
                        actor.sheet.texture.id(),
                        sprite_rect,
                        uv,
                        egui::Color32::WHITE,
                    );
                }

                painter.rect_stroke(
                    stage_rect,
                    4.0,
                    ui.visuals().widgets.noninteractive.bg_stroke,
                    egui::StrokeKind::Inside,
                );
                painter.rect_stroke(
                    outer_rect,
                    6.0,
                    ui.visuals().widgets.noninteractive.bg_stroke,
                    egui::StrokeKind::Inside,
                );
            });
        });
}

fn default_actor_slot(kind: AssetKind, idx: usize, total: usize) -> egui::Pos2 {
    match kind {
        AssetKind::HumanoidCharacter => egui::pos2(0.24, 0.72),
        AssetKind::CreatureMonster(_) => egui::pos2(0.74, 0.68),
        AssetKind::Prop3D(_) => egui::pos2(0.50, 0.74),
        AssetKind::VfxFlipbook(_) => egui::pos2(0.38, 0.68),
        AssetKind::ItemIcon2D | AssetKind::UiNineSlice => {
            let x = 0.08 + (idx as f32 * 0.09) % 0.45;
            egui::pos2(x, 0.12)
        }
        _ => {
            let frac = (idx as f32 + 1.0) / (total as f32 + 1.0);
            egui::pos2(frac, 0.72)
        }
    }
}
