//! Interactive 2D Sprite Animation Player widget (`egui_spritesheet_viewer` prototype).
//!
//! Slices UV regions directly from a loaded spritesheet [`egui::TextureHandle`] using
//! [`SpritesheetMeta`] row/frame layouts, supporting play/pause, FPS control (`2–24 FPS`),
//! frame-by-frame stepping, loop vs. one-shot playback, horizontal flip (`Flip X`),
//! onion-skinning, and ground/pivot + frame bounding-box inspection overlays.

use std::time::Duration;

use eframe::egui;

use crate::state::{LoadedImageAsset, SpritesheetMeta};
use crate::ui::viewports::{fit_aspect_rect, paint_checkerboard};

/// Layout mode inside Viewport 3 (Spritesheet & Animation Preview).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpritesheetViewportLayout {
    /// Side-by-side: full spritesheet atlas on the left + live animation player on the right.
    #[default]
    SplitSheetAndPlayer,
    /// Full-width spritesheet grid inspector only.
    SheetOnly,
    /// Full-width live animation player only.
    PlayerOnly,
    /// `3×3` seamless tile repeat preview for `SeamlessTileset` inspection.
    TiledRepeat3x3,
    /// Multi-layer live horizontal scrolling preview for `ParallaxBackground` inspection.
    ParallaxScroll,
}

/// Stateful playback controller and game-feel overlay toggles for the 2D Sprite Animation Player.
#[derive(Debug, Clone)]
pub struct SpriteAnimationPlayer {
    pub playing: bool,
    pub loop_clip: bool,
    pub fps: f32,
    pub selected_row: usize,
    pub current_frame: usize,
    pub flip_x: bool,
    pub onion_skin: bool,
    pub show_pivot: bool,
    pub show_bounds: bool,
    pub show_sockets: bool,
    last_tick_time: Option<f64>,
    accum_secs: f64,
}

impl Default for SpriteAnimationPlayer {
    fn default() -> Self {
        Self {
            playing: true,
            loop_clip: true,
            fps: 8.0,
            selected_row: 0,
            current_frame: 0,
            flip_x: false,
            onion_skin: false,
            show_pivot: true,
            show_bounds: false,
            show_sockets: false,
            last_tick_time: None,
            accum_secs: 0.0,
        }
    }
}

impl SpriteAnimationPlayer {
    /// Clamps `selected_row` and `current_frame` to stay valid whenever `meta` changes.
    pub fn clamp_to_meta(&mut self, meta: &SpritesheetMeta) {
        if meta.rows.is_empty() {
            self.selected_row = 0;
            self.current_frame = 0;
            return;
        }
        if self.selected_row >= meta.rows.len() {
            self.selected_row = 0;
        }
        let count = meta.rows[self.selected_row].frame_count.max(1) as usize;
        if self.current_frame >= count {
            self.current_frame = 0;
        }
    }

    /// Selects an animation row by index and resets playback to frame `0`.
    pub fn select_row(&mut self, row_idx: usize, meta: &SpritesheetMeta) {
        self.selected_row = row_idx;
        self.current_frame = 0;
        self.accum_secs = 0.0;
        self.last_tick_time = None;
        self.clamp_to_meta(meta);
    }

    /// Steps backward by 1 frame (wrapping around the active clip) and pauses auto-advance.
    pub fn step_prev(&mut self, meta: &SpritesheetMeta) {
        self.clamp_to_meta(meta);
        self.playing = false;
        let count = self.active_frame_count(meta);
        if count > 0 {
            self.current_frame = (self.current_frame + count - 1) % count;
        }
    }

    /// Steps forward by 1 frame (wrapping around the active clip) and pauses auto-advance.
    pub fn step_next(&mut self, meta: &SpritesheetMeta) {
        self.clamp_to_meta(meta);
        self.playing = false;
        let count = self.active_frame_count(meta);
        if count > 0 {
            self.current_frame = (self.current_frame + 1) % count;
        }
    }

    /// Advances the active frame based on `now_secs` (`egui::InputState::time`), returning
    /// the recommended `request_repaint_after` interval when `playing` is `true`.
    pub fn advance_clock(&mut self, now_secs: f64, meta: &SpritesheetMeta) -> Option<Duration> {
        self.clamp_to_meta(meta);
        let frame_count = self.active_frame_count(meta);
        if !self.playing || frame_count <= 1 {
            self.last_tick_time = None;
            return None;
        }

        let fps = self.fps.clamp(1.0, 60.0) as f64;
        let frame_interval = 1.0 / fps;

        if let Some(prev) = self.last_tick_time {
            let dt = (now_secs - prev).clamp(0.0, 0.5);
            self.accum_secs += dt;
            while self.accum_secs >= frame_interval {
                self.accum_secs -= frame_interval;
                if self.current_frame + 1 < frame_count {
                    self.current_frame += 1;
                } else if self.loop_clip {
                    self.current_frame = 0;
                } else {
                    self.playing = false;
                    self.last_tick_time = None;
                    return None;
                }
            }
        }
        self.last_tick_time = Some(now_secs);

        let rem = (frame_interval - self.accum_secs).clamp(0.008, frame_interval);
        Some(Duration::from_secs_f64(rem))
    }

    /// Computes normalized UV coordinates (`[0..1, 0..1]`) inside the packed spritesheet texture
    /// for `(row_idx, col_idx)`, respecting `self.flip_x`.
    pub fn frame_uv_rect(
        &self,
        meta: &SpritesheetMeta,
        row_idx: usize,
        col_idx: usize,
    ) -> egui::Rect {
        let cols = meta.columns.max(1) as f32;
        let rows = meta.rows.len().max(1) as f32;
        let u0 = (col_idx as f32) / cols;
        let u1 = ((col_idx + 1) as f32) / cols;
        let v0 = (row_idx as f32) / rows;
        let v1 = ((row_idx + 1) as f32) / rows;

        if self.flip_x {
            egui::Rect::from_min_max(egui::pos2(u1, v0), egui::pos2(u0, v1))
        } else {
            egui::Rect::from_min_max(egui::pos2(u0, v0), egui::pos2(u1, v1))
        }
    }

    pub fn active_frame_count(&self, meta: &SpritesheetMeta) -> usize {
        meta.rows
            .get(self.selected_row)
            .map(|r| r.frame_count.max(1) as usize)
            .unwrap_or(1)
    }

    pub fn active_frame_name<'a>(&self, meta: &'a SpritesheetMeta) -> &'a str {
        meta.rows
            .get(self.selected_row)
            .and_then(|r| r.frames.get(self.current_frame).map(String::as_str))
            .or_else(|| meta.rows.get(self.selected_row).map(|r| r.name.as_str()))
            .unwrap_or("frame_00")
    }

    /// Renders the interactive 2D Animation Preview panel inside `ui`.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        asset: &LoadedImageAsset,
        meta: &SpritesheetMeta,
        checkerboard: bool,
    ) {
        let now = ui.input(|i| i.time);
        if let Some(delay) = self.advance_clock(now, meta) {
            ui.ctx().request_repaint_after(delay);
        }

        ui.vertical(|ui| {
            // 1. Clip / Row selector tabs
            ui.horizontal_wrapped(|ui| {
                for (idx, row) in meta.rows.iter().enumerate() {
                    let is_sel = self.selected_row == idx;
                    let tab = format!("{} ({})", row.name, row.frame_count);
                    if ui.selectable_label(is_sel, tab).clicked() && !is_sel {
                        self.select_row(idx, meta);
                    }
                }
            });

            // 2. Transport controls + FPS slider
            let frame_count = self.active_frame_count(meta);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("⏮")
                    .on_hover_text("Previous frame")
                    .clicked()
                {
                    self.step_prev(meta);
                }
                let play_label = if self.playing { "⏸ Pause" } else { "⏵ Play" };
                if ui.small_button(play_label).clicked() {
                    self.playing = !self.playing;
                    if self.playing && !self.loop_clip && self.current_frame + 1 >= frame_count {
                        self.current_frame = 0;
                    }
                    self.last_tick_time = None;
                }
                if ui.small_button("⏭").on_hover_text("Next frame").clicked() {
                    self.step_next(meta);
                }

                ui.add(
                    egui::Slider::new(&mut self.fps, 2.0..=24.0)
                        .text("FPS")
                        .step_by(1.0)
                        .fixed_decimals(0),
                );
            });

            // 3. Inspection toggles + current frame readout
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.loop_clip, "Loop");
                ui.checkbox(&mut self.flip_x, "Flip X");
                ui.checkbox(&mut self.onion_skin, "Onion")
                    .on_hover_text("Ghost the previous animation frame to inspect motion arcs");
                ui.checkbox(&mut self.show_pivot, "Pivot")
                    .on_hover_text("Show ground baseline and character foot pivot crosshair");
                ui.checkbox(&mut self.show_bounds, "Box");
                let has_sockets = meta
                    .rows
                    .get(self.selected_row)
                    .is_some_and(|r| !r.sockets.is_empty());
                if has_sockets {
                    ui.checkbox(&mut self.show_sockets, "Sockets")
                        .on_hover_text("Show projected 2D attachment sockets (hand_r, hand_l, head, back)");
                }
                ui.weak(format!(
                    "[{}/{}] {}",
                    self.current_frame + 1,
                    frame_count,
                    self.active_frame_name(meta)
                ));
            });

            ui.add_space(2.0);

            // 4. Sprite Canvas
            let avail = ui.available_size().max(egui::vec2(64.0, 64.0));
            let (canvas_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
            let painter = ui.painter_at(canvas_rect);
            painter.rect_filled(canvas_rect, 6.0, ui.visuals().extreme_bg_color);

            let inner = canvas_rect.shrink(6.0);
            let fw = meta.frame_width.max(1) as f32;
            let fh = meta.frame_height.max(1) as f32;
            let draw_rect = fit_aspect_rect(inner, fw, fh);
            let clipped = painter.with_clip_rect(inner);

            if checkerboard {
                paint_checkerboard(&clipped, draw_rect, ui.visuals().dark_mode);
            }

            // Optional onion-skinning: render previous frame tinted behind active frame
            if self.onion_skin && frame_count > 1 {
                let prev_idx = (self.current_frame + frame_count - 1) % frame_count;
                let prev_uv = self.frame_uv_rect(meta, self.selected_row, prev_idx);
                clipped.image(
                    asset.texture.id(),
                    draw_rect,
                    prev_uv,
                    egui::Color32::from_rgba_unmultiplied(120, 200, 255, 72),
                );
            }

            // Active frame slice
            let active_uv = self.frame_uv_rect(meta, self.selected_row, self.current_frame);
            clipped.image(
                asset.texture.id(),
                draw_rect,
                active_uv,
                egui::Color32::WHITE,
            );

            if self.show_bounds {
                clipped.rect_stroke(
                    draw_rect,
                    0.0,
                    egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(110, 210, 140, 160),
                    ),
                    egui::StrokeKind::Inside,
                );
            }

            if self.show_pivot {
                // Ground line at ~87% frame height (matching Blender 1.35x ortho padding around centered bounds)
                let ground_y = draw_rect.top() + draw_rect.height() * 0.87;
                let cx = draw_rect.center().x;
                let guide_stroke = egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgba_unmultiplied(255, 195, 80, 140),
                );
                clipped.line_segment(
                    [
                        egui::pos2(draw_rect.left() + 8.0, ground_y),
                        egui::pos2(draw_rect.right() - 8.0, ground_y),
                    ],
                    guide_stroke,
                );
                clipped.line_segment(
                    [
                        egui::pos2(cx, ground_y - 6.0),
                        egui::pos2(cx, ground_y + 6.0),
                    ],
                    guide_stroke,
                );
            }

            if self.show_sockets
                && let Some(row) = meta.rows.get(self.selected_row)
                && let Some(sock_map) = row.sockets.get(self.current_frame)
            {
                for (sname, &[raw_u, v]) in sock_map {
                    let u = if self.flip_x { 1.0 - raw_u } else { raw_u };
                    let pos = egui::pos2(
                        draw_rect.left() + u.clamp(0.0, 1.0) * draw_rect.width(),
                        draw_rect.top() + v.clamp(0.0, 1.0) * draw_rect.height(),
                    );
                    let col = match sname.as_str() {
                        "hand_r" => egui::Color32::from_rgb(255, 95, 95),
                        "hand_l" => egui::Color32::from_rgb(80, 215, 255),
                        "head" => egui::Color32::from_rgb(255, 215, 80),
                        _ => egui::Color32::from_rgb(195, 145, 255),
                    };
                    clipped.circle_stroke(pos, 4.0, egui::Stroke::new(1.5, col));
                }
            }

            painter.rect_stroke(
                canvas_rect,
                6.0,
                ui.visuals().widgets.noninteractive.bg_stroke,
                egui::StrokeKind::Inside,
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_player_uv_slicing_flip_and_clock_advance() {
        let meta = SpritesheetMeta::default(); // 6 cols, 3 rows (walk=6, idle=4, action=2)
        let mut player = SpriteAnimationPlayer::default();
        player.fps = 10.0; // 0.1s per frame

        let uv0 = player.frame_uv_rect(&meta, 0, 0);
        assert!((uv0.min.x - 0.0).abs() < 1e-5);
        assert!((uv0.max.x - (1.0 / 6.0)).abs() < 1e-5);
        assert!((uv0.min.y - 0.0).abs() < 1e-5);
        assert!((uv0.max.y - (1.0 / 3.0)).abs() < 1e-5);

        player.flip_x = true;
        let uv_flipped = player.frame_uv_rect(&meta, 0, 0);
        assert!((uv_flipped.min.x - (1.0 / 6.0)).abs() < 1e-5);
        assert!((uv_flipped.max.x - 0.0).abs() < 1e-5);

        // Advance clock by 0.25s at 10 FPS -> 2 frames advanced (0 -> 2)
        let _ = player.advance_clock(1.0, &meta);
        let delay = player.advance_clock(1.25, &meta);
        assert!(delay.is_some());
        assert_eq!(player.current_frame, 2);

        // Step prev pauses auto-play and decrements frame
        player.step_prev(&meta);
        assert!(!player.playing);
        assert_eq!(player.current_frame, 1);
    }
}
