//! Central workspace viewports: 2D Concept Image, 3D Model (`egui_model_viewer`), and 2D Spritesheet.

use std::path::PathBuf;

use eframe::egui;
use egui_model_viewer::{ModelViewer, ModelViewerResponse};

use crate::assets::{AssetKind, CreatureArchetype};
use crate::config::{CameraMode, ViewSide};
use crate::state::{LoadedImageAsset, PipelineStage, SpritesheetMeta};
use crate::ui::animation_player::{SpriteAnimationPlayer, SpritesheetViewportLayout};

/// Live left-panel pipeline selection passed to all 3 viewports so headers, summaries, and
/// empty-state guidance adapt immediately as the user changes asset type, clips, or style options.
#[derive(Debug, Clone, Copy)]
pub struct ViewportContext<'a> {
    pub asset_kind: AssetKind,
    pub view_side: ViewSide,
    pub camera_mode: CameraMode,
    pub animations_csv: &'a str,
    pub cel_shade: bool,
    pub emit_normal_map: bool,
    pub pixel_art_enabled: bool,
}

impl Default for ViewportContext<'static> {
    fn default() -> Self {
        Self {
            asset_kind: AssetKind::HumanoidCharacter,
            view_side: ViewSide::Left,
            camera_mode: CameraMode::Side,
            animations_csv: "walk,idle,action",
            cel_shade: false,
            emit_normal_map: false,
            pixel_art_enabled: false,
        }
    }
}

impl<'a> ViewportContext<'a> {
    fn formatted_clips(&self) -> String {
        let raw = if self.animations_csv.trim().is_empty() {
            self.asset_kind.default_clips_csv()
        } else {
            self.animations_csv.trim()
        };
        raw.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn concept_header(&self) -> &'static str {
        match self.asset_kind {
            AssetKind::HumanoidCharacter => "1. 2D Character Concept (RGBA)",
            AssetKind::CreatureMonster(_) => "1. 2D Creature Concept (RGBA)",
            AssetKind::Prop3D(_) => "1. 2D Prop Concept (RGBA)",
            AssetKind::ItemIcon2D => "1. 2D Item / Icon (RGBA)",
            AssetKind::SeamlessTileset => "1. Seamless Base Tile (2D)",
            AssetKind::ParallaxBackground => "1. Parallax Master Layer (2D)",
            AssetKind::UiNineSlice => "1. UI Frame / Panel (2D)",
            AssetKind::VfxFlipbook(_) => "1. 2D Concept — Not Required",
        }
    }

    pub fn concept_busy_text(&self) -> &'static str {
        match self.asset_kind {
            AssetKind::HumanoidCharacter => "Generating A-pose 2D character & RGBA mask...",
            AssetKind::CreatureMonster(_) => "Generating 2D creature concept & RGBA mask...",
            AssetKind::Prop3D(_) => "Generating 2D prop concept & RGBA mask...",
            AssetKind::ItemIcon2D => "Generating isolated 2D icon / item art...",
            AssetKind::SeamlessTileset => "Generating seamless tileable terrain texture...",
            AssetKind::ParallaxBackground => "Generating horizontal-looping parallax background...",
            AssetKind::UiNineSlice => "Generating 2D UI frame / panel artwork...",
            AssetKind::VfxFlipbook(_) => "Skipping Stage 1 (procedural VFX)...",
        }
    }

    pub fn concept_placeholder(&self) -> String {
        match self.asset_kind {
            AssetKind::HumanoidCharacter => {
                "2D A-pose RGBA character concept\nwill appear here after Stage 1".to_string()
            }
            AssetKind::CreatureMonster(arch) => format!(
                "2D creature concept ({})\nwill appear here after Stage 1",
                arch.label()
            ),
            AssetKind::Prop3D(style) => format!(
                "2D isolated prop concept ({})\nwill appear here after Stage 1",
                style.label()
            ),
            AssetKind::ItemIcon2D => {
                "Isolated 2D item / icon artwork\nwill appear here after Stage 1".to_string()
            }
            AssetKind::SeamlessTileset => {
                "Seamless tileable base terrain texture\nwill appear here after Stage 1".to_string()
            }
            AssetKind::ParallaxBackground => {
                "Horizontal-looping master parallax image\nwill appear here after Stage 1"
                    .to_string()
            }
            AssetKind::UiNineSlice => {
                "2D UI frame / dialog panel artwork\nwill appear here after Stage 1".to_string()
            }
            AssetKind::VfxFlipbook(preset) => format!(
                "Nothing required for Procedural VFX ({})\nStage 1 is skipped — rendered directly in Blender",
                preset.label()
            ),
        }
    }

    pub fn model_3d_header(&self) -> &'static str {
        match self.asset_kind {
            AssetKind::HumanoidCharacter => "2. 3D Character (.glb)",
            AssetKind::CreatureMonster(_) => "2. 3D Creature (.glb)",
            AssetKind::Prop3D(_) => "2. 3D Prop (.glb)",
            _ => "2. 3D Model — Not Required",
        }
    }

    pub fn model_3d_placeholder(&self) -> String {
        match self.asset_kind {
            AssetKind::HumanoidCharacter => {
                "3D textured character (.glb) will appear here\nLeft-drag: Orbit • Right-drag: Pan • Scroll: Zoom".to_string()
            }
            AssetKind::CreatureMonster(arch) => format!(
                "3D textured creature ({}) will appear here\nLeft-drag: Orbit • Right-drag: Pan • Scroll: Zoom",
                arch.label()
            ),
            AssetKind::Prop3D(_) => {
                "3D textured prop (.glb) will appear here\nLeft-drag: Orbit • Right-drag: Pan • Scroll: Zoom".to_string()
            }
            other => format!(
                "Nothing required for {}\nThis pipeline skips 3D mesh reconstruction",
                other.label()
            ),
        }
    }

    pub fn output_header(&self) -> &'static str {
        match self.asset_kind {
            AssetKind::HumanoidCharacter => "3. Character Spritesheet",
            AssetKind::CreatureMonster(_) => "3. Creature Spritesheet",
            AssetKind::Prop3D(_) => "3. 3D Prop Spritesheet",
            AssetKind::VfxFlipbook(_) => "3. VFX Flipbook Sheet",
            AssetKind::SeamlessTileset => "3. 16-Tile Autotile Sheet",
            AssetKind::ParallaxBackground => "3. Parallax Depth Layers (4×)",
            AssetKind::UiNineSlice => "3. 9-Slice UI Panel",
            AssetKind::ItemIcon2D => "3. Multi-Size Icon Pack",
        }
    }

    pub fn output_config_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        match self.asset_kind {
            AssetKind::HumanoidCharacter => {
                parts.push(self.view_side.as_cli_str().to_string());
                if self.camera_mode != CameraMode::Side {
                    parts.push(self.camera_mode.as_cli_str().to_string());
                }
                let clips = self.formatted_clips();
                if !clips.is_empty() {
                    parts.push(clips);
                }
            }
            AssetKind::CreatureMonster(arch) => {
                let short = match arch {
                    CreatureArchetype::Quadruped => "Quadruped",
                    CreatureArchetype::WingedFlyer => "Winged",
                    CreatureArchetype::SlimeBlob => "Blob",
                };
                parts.push(short.to_string());
                parts.push(self.view_side.as_cli_str().to_string());
                if self.camera_mode != CameraMode::Side {
                    parts.push(self.camera_mode.as_cli_str().to_string());
                }
                let clips = self.formatted_clips();
                if !clips.is_empty() {
                    parts.push(clips);
                }
            }
            AssetKind::Prop3D(style) => {
                parts.push(style.as_cli_str().to_string());
                parts.push(self.view_side.as_cli_str().to_string());
                if self.camera_mode != CameraMode::Side {
                    parts.push(self.camera_mode.as_cli_str().to_string());
                }
            }
            AssetKind::VfxFlipbook(preset) => {
                parts.push(preset.as_cli_str().to_string());
                parts.push(self.view_side.as_cli_str().to_string());
            }
            AssetKind::SeamlessTileset => parts.push("4×4 Autotile".to_string()),
            AssetKind::ParallaxBackground => parts.push("4 Layers".to_string()),
            AssetKind::UiNineSlice => parts.push("9-Slice".to_string()),
            AssetKind::ItemIcon2D => parts.push("32–256px Icons".to_string()),
        }
        if self.asset_kind.uses_stage2_3d() {
            if self.cel_shade {
                parts.push("Cel".to_string());
            }
            if self.emit_normal_map {
                parts.push("Normals".to_string());
            }
        }
        if self.pixel_art_enabled {
            parts.push("Pixel-Art".to_string());
        }
        parts.join(" • ")
    }

    pub fn output_placeholder(&self) -> String {
        match self.asset_kind {
            AssetKind::HumanoidCharacter => format!(
                "Character spritesheet & live animation player will appear here after Stage 3\nPlanned: {}",
                self.output_config_summary()
            ),
            AssetKind::CreatureMonster(_) => format!(
                "Creature spritesheet & live animation player will appear here after Stage 3\nPlanned: {}",
                self.output_config_summary()
            ),
            AssetKind::Prop3D(style) => format!(
                "3D Prop spritesheet ({}) will appear here after Stage 3\nPlanned: {}",
                style.label(),
                self.output_config_summary()
            ),
            AssetKind::VfxFlipbook(preset) => format!(
                "Procedural VFX flipbook ({}) will appear here after Stage 3",
                preset.label()
            ),
            AssetKind::SeamlessTileset => {
                "16-tile 4×4 autotile sheet & 3×3 seamless repeat preview\nwill appear here after generation".to_string()
            }
            AssetKind::ParallaxBackground => {
                "4 horizontal-looping parallax depth layers (Sky -> Foreground)\nwill appear here after generation".to_string()
            }
            AssetKind::UiNineSlice => {
                "9-slice UI frame with detected stretch margins\nwill appear here after generation".to_string()
            }
            AssetKind::ItemIcon2D => {
                "Multi-size 2D icon pack (32px • 64px • 128px • 256px)\nwill appear here after Stage 1".to_string()
            }
        }
    }
}

/// Interactive zoom & pan transform for a 2D asset canvas (Viewport 1 or Viewport 3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Canvas2dTransform {
    pub zoom: f32,
    pub pan: egui::Vec2,
}

impl Default for Canvas2dTransform {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
        }
    }
}

impl Canvas2dTransform {
    pub fn is_default(&self) -> bool {
        (self.zoom - 1.0).abs() < 1e-3 && self.pan.length_sq() < 0.5
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Applies zoom around `fitted.center()` followed by `self.pan`.
    pub fn apply(&self, fitted: egui::Rect) -> egui::Rect {
        let size = fitted.size() * self.zoom;
        egui::Rect::from_center_size(fitted.center() + self.pan, size)
    }
}

/// Persistent UI toggles and 2D camera state for the three viewports.
#[derive(Debug, Clone)]
pub struct ViewportSettings {
    pub concept_checkerboard: bool,
    pub concept_transform: Canvas2dTransform,
    pub spritesheet_checkerboard: bool,
    pub spritesheet_show_grid: bool,
    pub spritesheet_pixel_crisp: bool,
    pub spritesheet_transform: Canvas2dTransform,
    pub spritesheet_layout: SpritesheetViewportLayout,
    pub show_normal_map: bool,
    pub anim_player: SpriteAnimationPlayer,
}

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            concept_checkerboard: true,
            concept_transform: Canvas2dTransform::default(),
            spritesheet_checkerboard: true,
            spritesheet_show_grid: true,
            spritesheet_pixel_crisp: false,
            spritesheet_transform: Canvas2dTransform::default(),
            spritesheet_layout: SpritesheetViewportLayout::default(),
            show_normal_map: false,
            anim_player: SpriteAnimationPlayer::default(),
        }
    }
}

/// Events emitted by user interactions inside the 3 viewports.
#[derive(Debug, Default)]
pub struct ViewportActions {
    pub load_concept_png: Option<PathBuf>,
    pub clear_concept: bool,
    pub load_glb_path: Option<PathBuf>,
    pub clear_glb: bool,
    pub load_spritesheet_png: Option<PathBuf>,
    pub clear_spritesheet: bool,
    pub spritesheet_filter_toggled: bool,
    pub open_run_folder: bool,
    pub model_viewer_loaded: bool,
    pub model_viewer_error: Option<String>,
}

/// Computes the largest centered rectangle inside `bounds` that preserves `aspect = width / height`.
pub fn fit_aspect_rect(bounds: egui::Rect, width: f32, height: f32) -> egui::Rect {
    if width <= 0.0 || height <= 0.0 || bounds.width() <= 1.0 || bounds.height() <= 1.0 {
        return bounds;
    }
    let aspect = width / height;
    let avail_w = bounds.width();
    let avail_h = bounds.height();

    let (draw_w, draw_h) = if avail_w / avail_h > aspect {
        (avail_h * aspect, avail_h)
    } else {
        (avail_w, avail_w / aspect)
    };

    egui::Rect::from_center_size(bounds.center(), egui::vec2(draw_w, draw_h))
}

/// Paints a clean alpha checkerboard behind transparent RGBA game assets, adapting to Dark/Light mode.
pub fn paint_checkerboard(painter: &egui::Painter, rect: egui::Rect, dark_mode: bool) {
    let clipped = painter.with_clip_rect(rect);
    let (base, alt) = if dark_mode {
        (
            egui::Color32::from_rgb(34, 36, 40),
            egui::Color32::from_rgb(50, 53, 59),
        )
    } else {
        (
            egui::Color32::from_rgb(246, 247, 249),
            egui::Color32::from_rgb(220, 224, 230),
        )
    };
    clipped.rect_filled(rect, 0.0, base);

    // Choose a tile size that caps draw calls on very large screens.
    let min_tile = ((rect.width().max(rect.height())) / 48.0).max(12.0);
    let cols = (rect.width() / min_tile).ceil() as usize;
    let rows = (rect.height() / min_tile).ceil() as usize;

    for r in 0..rows {
        for c in 0..cols {
            if (r + c) % 2 == 1 {
                let min = egui::pos2(
                    rect.left() + (c as f32) * min_tile,
                    rect.top() + (r as f32) * min_tile,
                );
                let max = egui::pos2(
                    (min.x + min_tile).min(rect.right()),
                    (min.y + min_tile).min(rect.bottom()),
                );
                clipped.rect_filled(egui::Rect::from_min_max(min, max), 0.0, alt);
            }
        }
    }
}

/// Renders Viewport 1: Stage 1 2D Concept / Base Texture / Icon preview.
pub fn show_concept_viewport(
    ui: &mut egui::Ui,
    asset: Option<&LoadedImageAsset>,
    stage: &PipelineStage,
    vp_ctx: &ViewportContext<'_>,
    vp_settings: &mut ViewportSettings,
    actions: &mut ViewportActions,
) {
    viewport_card_frame(ui).show(ui, |ui| {
        ui.vertical(|ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.strong(vp_ctx.concept_header());
                if let Some(img) = asset {
                    ui.weak(format!("{}×{}", img.width, img.height));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if asset.is_some()
                        && ui
                            .small_button("×")
                            .on_hover_text("Clear 2D concept viewport")
                            .clicked()
                    {
                        actions.clear_concept = true;
                        vp_settings.concept_transform.reset();
                    }
                    if ui
                        .small_button("🗁 PNG")
                        .on_hover_text("Load an existing PNG image to preview")
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("PNG / JPEG Image", &["png", "jpg", "jpeg"])
                            .pick_file()
                    {
                        actions.load_concept_png = Some(path);
                        vp_settings.concept_transform.reset();
                    }
                    if asset.is_some() {
                        let fit_label = if vp_settings.concept_transform.is_default() {
                            "⟲ Fit".to_string()
                        } else {
                            format!("⟲ {:.0}%", vp_settings.concept_transform.zoom * 100.0)
                        };
                        if ui
                            .small_button(fit_label)
                            .on_hover_text("Reset 2D zoom & pan to fit (or double-click canvas)")
                            .clicked()
                        {
                            vp_settings.concept_transform.reset();
                        }
                    }
                    ui.checkbox(&mut vp_settings.concept_checkerboard, "Checker");
                });
            });

            ui.add_space(4.0);

            let avail = ui.available_size().max(egui::vec2(32.0, 32.0));
            let sense = if asset.is_some() {
                egui::Sense::click_and_drag()
            } else {
                egui::Sense::hover()
            };
            let (canvas_rect, response) = ui.allocate_exact_size(avail, sense);
            let painter = ui.painter_at(canvas_rect);
            painter.rect_filled(canvas_rect, 6.0, ui.visuals().extreme_bg_color);

            let inner = canvas_rect.shrink(6.0);
            if let Some(img) = asset {
                handle_2d_canvas_input(ui, &response, inner, &mut vp_settings.concept_transform);
                let fitted = fit_aspect_rect(inner, img.width as f32, img.height as f32);
                let draw_rect = vp_settings.concept_transform.apply(fitted);
                let clipped = painter.with_clip_rect(inner);
                if vp_settings.concept_checkerboard {
                    paint_checkerboard(&clipped, draw_rect.intersect(inner), ui.visuals().dark_mode);
                }
                clipped.image(
                    img.texture.id(),
                    draw_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
                response.on_hover_text(format!(
                    "{}\nScroll: Zoom • Drag: Pan • Double-click: Fit",
                    img.path.display()
                ));
            } else if *stage == PipelineStage::GeneratingImage {
                paint_centered_busy(ui, inner, vp_ctx.concept_busy_text());
            } else {
                paint_centered_multiline(
                    &painter,
                    inner,
                    &vp_ctx.concept_placeholder(),
                    egui::FontId::proportional(13.0),
                    ui.visuals().weak_text_color(),
                );
            }

            painter.rect_stroke(
                canvas_rect,
                6.0,
                ui.visuals().widgets.noninteractive.bg_stroke,
                egui::StrokeKind::Inside,
            );
        });
    });
}

/// Renders Viewport 2: Interactive 3D GLB Viewer (`egui_model_viewer`).
pub fn show_model_3d_viewport(
    ui: &mut egui::Ui,
    viewer: &mut ModelViewer,
    stage: &PipelineStage,
    vp_ctx: &ViewportContext<'_>,
    actions: &mut ViewportActions,
) {
    viewport_card_frame(ui).show(ui, |ui| {
        ui.vertical(|ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.strong(vp_ctx.model_3d_header());
                if viewer.has_model() {
                    ui.weak("Interactive");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if viewer.has_model()
                        && ui
                            .small_button("×")
                            .on_hover_text("Unload 3D model")
                            .clicked()
                    {
                        actions.clear_glb = true;
                    }
                    if ui
                        .small_button("🗁 GLB")
                        .on_hover_text("Load an existing .glb / .gltf model to preview")
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("glTF Binary / Scene", &["glb", "gltf"])
                            .pick_file()
                    {
                        actions.load_glb_path = Some(path);
                    }
                    if viewer.has_model()
                        && ui
                            .small_button("⟲ Reset")
                            .on_hover_text("Reset orbit camera (or double-click inside viewport)")
                            .clicked()
                    {
                        viewer.reset_camera();
                    }
                });
            });

            ui.add_space(4.0);

            let avail = ui.available_size().max(egui::vec2(32.0, 32.0));
            let (outer_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
            let painter = ui.painter_at(outer_rect);
            painter.rect_filled(outer_rect, 6.0, ui.visuals().extreme_bg_color);

            let inner_rect = outer_rect.shrink(2.0);
            let ModelViewerResponse {
                model_loaded,
                error,
                ..
            } = ui
                .scope_builder(
                    egui::UiBuilder::new()
                        .max_rect(inner_rect)
                        .layout(egui::Layout::top_down(egui::Align::Min)),
                    |ui| {
                        viewer.set_size(Some(inner_rect.size()));
                        viewer.show(ui)
                    },
                )
                .inner;

            ui.painter_at(outer_rect).rect_stroke(
                outer_rect,
                6.0,
                ui.visuals().widgets.noninteractive.bg_stroke,
                egui::StrokeKind::Inside,
            );

            if model_loaded {
                actions.model_viewer_loaded = true;
            }
            if let Some(err) = error {
                actions.model_viewer_error = Some(err.to_string());
            }

            if !viewer.has_model() && !viewer.is_loading() && viewer.last_error().is_none() {
                if *stage == PipelineStage::Generating3D {
                    paint_centered_busy(
                        ui,
                        inner_rect,
                        "Reconstructing 3D mesh & textures (Hunyuan3D-2)...",
                    );
                } else {
                    paint_centered_multiline(
                        &ui.painter_at(inner_rect),
                        inner_rect,
                        &vp_ctx.model_3d_placeholder(),
                        egui::FontId::proportional(13.0),
                        ui.visuals().weak_text_color(),
                    );
                }
            }
        });
    });
}

/// Renders Viewport 3: Packed 2D Spritesheet / Autotile / Parallax / 9-Slice / Icon Pack.
#[allow(clippy::too_many_arguments)]
pub fn show_spritesheet_viewport(
    ui: &mut egui::Ui,
    asset: Option<&LoadedImageAsset>,
    normal_asset: Option<&LoadedImageAsset>,
    meta: &SpritesheetMeta,
    stage: &PipelineStage,
    has_run_dir: bool,
    vp_ctx: &ViewportContext<'_>,
    vp_settings: &mut ViewportSettings,
    actions: &mut ViewportActions,
) {
    let is_tileset =
        meta.camera_mode == "autotile_16" || vp_ctx.asset_kind == AssetKind::SeamlessTileset;
    let is_parallax =
        meta.camera_mode == "parallax_4" || vp_ctx.asset_kind == AssetKind::ParallaxBackground;
    let is_static_2d = meta.camera_mode == "ui_nine_slice"
        || meta.camera_mode == "static"
        || matches!(
            vp_ctx.asset_kind,
            AssetKind::UiNineSlice | AssetKind::ItemIcon2D
        );

    // Clamp stale layout modes when switching between animated sheets, tilesets, parallax, and static 2D
    if is_tileset {
        if matches!(
            vp_settings.spritesheet_layout,
            SpritesheetViewportLayout::PlayerOnly | SpritesheetViewportLayout::ParallaxScroll
        ) {
            vp_settings.spritesheet_layout = SpritesheetViewportLayout::SplitSheetAndPlayer;
        }
    } else if is_parallax {
        if !matches!(
            vp_settings.spritesheet_layout,
            SpritesheetViewportLayout::ParallaxScroll | SpritesheetViewportLayout::SheetOnly
        ) {
            vp_settings.spritesheet_layout = SpritesheetViewportLayout::ParallaxScroll;
        }
    } else if is_static_2d {
        vp_settings.spritesheet_layout = SpritesheetViewportLayout::SheetOnly;
    } else if matches!(
        vp_settings.spritesheet_layout,
        SpritesheetViewportLayout::TiledRepeat3x3 | SpritesheetViewportLayout::ParallaxScroll
    ) {
        vp_settings.spritesheet_layout = SpritesheetViewportLayout::SplitSheetAndPlayer;
    }

    let active_display_asset = if vp_settings.show_normal_map {
        normal_asset.or(asset)
    } else {
        asset
    };
    viewport_card_frame(ui).show(ui, |ui| {
        ui.vertical(|ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.strong(vp_ctx.output_header());
                let cfg_summary = vp_ctx.output_config_summary();
                if let Some(img) = active_display_asset {
                    ui.weak(format!(
                        "{}×{} • {}×{} Grid • {}",
                        img.width,
                        img.height,
                        meta.columns,
                        meta.rows.len(),
                        cfg_summary
                    ));
                } else if !cfg_summary.is_empty() {
                    ui.weak(cfg_summary);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if asset.is_some()
                        && ui
                            .small_button("×")
                            .on_hover_text("Clear spritesheet viewport")
                            .clicked()
                    {
                        actions.clear_spritesheet = true;
                        vp_settings.spritesheet_transform.reset();
                    }
                    if (has_run_dir || asset.is_some())
                        && ui
                            .small_button("🗁 Run Dir")
                            .on_hover_text("Open the current asset run directory in file manager")
                            .clicked()
                    {
                        actions.open_run_folder = true;
                    }
                    if ui
                        .small_button("🗁 Sheet")
                        .on_hover_text("Load an existing spritesheet PNG to preview")
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("Spritesheet PNG", &["png"])
                            .pick_file()
                    {
                        actions.load_spritesheet_png = Some(path);
                        vp_settings.spritesheet_transform.reset();
                    }
                    if asset.is_some() {
                        let fit_label = if vp_settings.spritesheet_transform.is_default() {
                            "⟲ Fit".to_string()
                        } else {
                            format!("⟲ {:.0}%", vp_settings.spritesheet_transform.zoom * 100.0)
                        };
                        if ui
                            .small_button(fit_label)
                            .on_hover_text("Reset spritesheet zoom & pan to fit (or double-click)")
                            .clicked()
                        {
                            vp_settings.spritesheet_transform.reset();
                        }
                    }
                    if ui
                        .checkbox(&mut vp_settings.spritesheet_pixel_crisp, "Crisp")
                        .on_hover_text("Toggle Nearest-Neighbor vs Smooth Linear texture filtering")
                        .changed()
                    {
                        actions.spritesheet_filter_toggled = true;
                    }
                    ui.checkbox(&mut vp_settings.spritesheet_show_grid, "Grid");
                    ui.checkbox(&mut vp_settings.spritesheet_checkerboard, "Checker");
                    if normal_asset.is_some() {
                        ui.checkbox(&mut vp_settings.show_normal_map, "🗺 Normal")
                            .on_hover_text("Preview baked 2D camera-space normal map spritesheet");
                    }
                    if active_display_asset.is_some() && !is_static_2d {
                        ui.separator();
                        if is_tileset {
                            for (mode, label, tip) in [
                                (
                                    SpritesheetViewportLayout::TiledRepeat3x3,
                                    "⟳ 3×3 Tile",
                                    "Inspect seamless center tile repeated 3×3 with zero borders",
                                ),
                                (
                                    SpritesheetViewportLayout::SheetOnly,
                                    "⊞ 4×4 Sheet",
                                    "Show full-width 16-tile autotile sheet only",
                                ),
                                (
                                    SpritesheetViewportLayout::SplitSheetAndPlayer,
                                    "▣ Sheet + 3×3",
                                    "Show 4×4 autotile sheet alongside live 3×3 seamless tile preview",
                                ),
                            ] {
                                if ui
                                    .selectable_label(vp_settings.spritesheet_layout == mode, label)
                                    .on_hover_text(tip)
                                    .clicked()
                                {
                                    vp_settings.spritesheet_layout = mode;
                                }
                            }
                        } else if is_parallax {
                            for (mode, label, tip) in [
                                (
                                    SpritesheetViewportLayout::SheetOnly,
                                    "⊞ Layers",
                                    "Show stacked parallax layer sheet",
                                ),
                                (
                                    SpritesheetViewportLayout::ParallaxScroll,
                                    "🖼 Parallax",
                                    "Live multi-speed scrolling parallax layer preview",
                                ),
                            ] {
                                if ui
                                    .selectable_label(vp_settings.spritesheet_layout == mode, label)
                                    .on_hover_text(tip)
                                    .clicked()
                                {
                                    vp_settings.spritesheet_layout = mode;
                                }
                            }
                        } else {
                            for (mode, label, tip) in [
                                (
                                    SpritesheetViewportLayout::PlayerOnly,
                                    "🎞 Anim",
                                    "Show full-width live 2D animation previewer",
                                ),
                                (
                                    SpritesheetViewportLayout::SheetOnly,
                                    "⊞ Sheet",
                                    "Show full-width spritesheet grid only",
                                ),
                                (
                                    SpritesheetViewportLayout::SplitSheetAndPlayer,
                                    "▣ Split",
                                    "Show spritesheet grid alongside live 2D animation player",
                                ),
                            ] {
                                if ui
                                    .selectable_label(vp_settings.spritesheet_layout == mode, label)
                                    .on_hover_text(tip)
                                    .clicked()
                                {
                                    vp_settings.spritesheet_layout = mode;
                                }
                            }
                        }
                    }
                });
            });

            ui.add_space(4.0);

            let avail = ui.available_size().max(egui::vec2(32.0, 32.0));
            if let Some(img) = active_display_asset {
                vp_settings.anim_player.clamp_to_meta(meta);
                match vp_settings.spritesheet_layout {
                    SpritesheetViewportLayout::SplitSheetAndPlayer => {
                        let gap = 8.0;
                        let sheet_w = ((avail.x - gap) * 0.60).max(96.0);
                        let (full_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                        let left_rect = egui::Rect::from_min_size(
                            full_rect.min,
                            egui::vec2(sheet_w, avail.y),
                        );
                        let right_rect = egui::Rect::from_min_max(
                            egui::pos2(left_rect.right() + gap, full_rect.top()),
                            full_rect.max,
                        );
                        ui.scope_builder(
                            egui::UiBuilder::new()
                                .max_rect(left_rect)
                                .layout(egui::Layout::top_down(egui::Align::Min)),
                            |ui| {
                                render_spritesheet_sheet_canvas(ui, img, meta, vp_settings);
                            },
                        );
                        ui.scope_builder(
                            egui::UiBuilder::new()
                                .max_rect(right_rect)
                                .layout(egui::Layout::top_down(egui::Align::Min)),
                            |ui| {
                                if is_tileset {
                                    render_tiled_repeat_preview(ui, img, meta);
                                } else {
                                    vp_settings.anim_player.show(
                                        ui,
                                        img,
                                        meta,
                                        vp_settings.spritesheet_checkerboard,
                                    );
                                }
                            },
                        );
                    }
                    SpritesheetViewportLayout::SheetOnly => {
                        render_spritesheet_sheet_canvas(ui, img, meta, vp_settings);
                    }
                    SpritesheetViewportLayout::PlayerOnly => {
                        vp_settings.anim_player.show(
                            ui,
                            img,
                            meta,
                            vp_settings.spritesheet_checkerboard,
                        );
                    }
                    SpritesheetViewportLayout::TiledRepeat3x3 => {
                        render_tiled_repeat_preview(ui, img, meta);
                    }
                    SpritesheetViewportLayout::ParallaxScroll => {
                        render_parallax_scroll_preview(ui, img, meta);
                    }
                }
            } else {
                let (canvas_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
                let painter = ui.painter_at(canvas_rect);
                painter.rect_filled(canvas_rect, 6.0, ui.visuals().extreme_bg_color);
                let inner = canvas_rect.shrink(6.0);

                if *stage == PipelineStage::GeneratingSpritesheet {
                    paint_centered_busy(
                        ui,
                        inner,
                        "Auto-rigging & baking spritesheet frames in headless Blender...",
                    );
                } else {
                    paint_centered_multiline(
                        &painter,
                        inner,
                        &vp_ctx.output_placeholder(),
                        egui::FontId::proportional(13.0),
                        ui.visuals().weak_text_color(),
                    );
                }

                painter.rect_stroke(
                    canvas_rect,
                    6.0,
                    ui.visuals().widgets.noninteractive.bg_stroke,
                    egui::StrokeKind::Inside,
                );
            }
        });
    });
}

fn render_spritesheet_sheet_canvas(
    ui: &mut egui::Ui,
    img: &LoadedImageAsset,
    meta: &SpritesheetMeta,
    vp_settings: &mut ViewportSettings,
) {
    let avail = ui.available_size().max(egui::vec2(32.0, 32.0));
    let (canvas_rect, response) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
    let painter = ui.painter_at(canvas_rect);
    painter.rect_filled(canvas_rect, 6.0, ui.visuals().extreme_bg_color);

    let inner = canvas_rect.shrink(6.0);
    handle_2d_canvas_input(
        ui,
        &response,
        inner,
        &mut vp_settings.spritesheet_transform,
    );
    let fitted = fit_aspect_rect(inner, img.width as f32, img.height as f32);
    let draw_rect = vp_settings.spritesheet_transform.apply(fitted);
    let clipped = painter.with_clip_rect(inner);
    if vp_settings.spritesheet_checkerboard {
        paint_checkerboard(&clipped, draw_rect.intersect(inner), ui.visuals().dark_mode);
    }
    clipped.image(
        img.texture.id(),
        draw_rect,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        egui::Color32::WHITE,
    );

    if vp_settings.spritesheet_show_grid {
        paint_spritesheet_grid(&clipped, draw_rect, meta);
    }
    if let Some([ml, mr, mt, mb]) = meta.nine_slice_margins {
        paint_nine_slice_guides(&clipped, draw_rect, meta.frame_width, meta.frame_height, [ml, mr, mt, mb]);
    }
    response.on_hover_text(format!(
        "{}\nScroll: Zoom • Drag: Pan • Double-click: Fit",
        img.path.display()
    ));

    painter.rect_stroke(
        canvas_rect,
        6.0,
        ui.visuals().widgets.noninteractive.bg_stroke,
        egui::StrokeKind::Inside,
    );
}

fn paint_nine_slice_guides(
    painter: &egui::Painter,
    rect: egui::Rect,
    fw: u32,
    fh: u32,
    [ml, mr, mt, mb]: [u32; 4],
) {
    let fw = fw.max(1) as f32;
    let fh = fh.max(1) as f32;
    let lx = rect.left() + (ml as f32 / fw) * rect.width();
    let rx = rect.right() - (mr as f32 / fw) * rect.width();
    let ty = rect.top() + (mt as f32 / fh) * rect.height();
    let by = rect.bottom() - (mb as f32 / fh) * rect.height();

    let stroke = egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(255, 195, 65, 210));
    painter.line_segment([egui::pos2(lx, rect.top()), egui::pos2(lx, rect.bottom())], stroke);
    painter.line_segment([egui::pos2(rx, rect.top()), egui::pos2(rx, rect.bottom())], stroke);
    painter.line_segment([egui::pos2(rect.left(), ty), egui::pos2(rect.right(), ty)], stroke);
    painter.line_segment([egui::pos2(rect.left(), by), egui::pos2(rect.right(), by)], stroke);

    let badge = format!("9-Slice L:{ml} R:{mr} T:{mt} B:{mb}");
    let galley = painter.layout_no_wrap(
        badge,
        egui::FontId::proportional(11.0),
        egui::Color32::from_rgb(255, 225, 130),
    );
    let pos = egui::pos2(rect.left() + 6.0, rect.bottom() - galley.size().y - 8.0);
    painter.rect_filled(
        egui::Rect::from_min_size(pos, galley.size() + egui::vec2(8.0, 4.0)),
        3.0,
        egui::Color32::from_rgba_unmultiplied(20, 18, 14, 200),
    );
    painter.galley(pos + egui::vec2(4.0, 2.0), galley, egui::Color32::WHITE);
}

fn render_tiled_repeat_preview(
    ui: &mut egui::Ui,
    img: &LoadedImageAsset,
    meta: &SpritesheetMeta,
) {
    let avail = ui.available_size().max(egui::vec2(32.0, 32.0));
    let (canvas_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let painter = ui.painter_at(canvas_rect);
    painter.rect_filled(canvas_rect, 6.0, ui.visuals().extreme_bg_color);

    let inner = canvas_rect.shrink(8.0);
    let board = fit_aspect_rect(inner, 1.0, 1.0);
    let clipped = painter.with_clip_rect(inner);

    // For a 4x4 16-tile autotile sheet, tile 15 (bottom-right: col 3, row 3) is the solid seamless tile
    let uv = if meta.columns >= 4 && meta.rows.len() >= 4 {
        egui::Rect::from_min_max(egui::pos2(0.75, 0.75), egui::pos2(1.0, 1.0))
    } else {
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0))
    };

    let cell_w = board.width() / 3.0;
    let cell_h = board.height() / 3.0;
    for r in 0..3 {
        for c in 0..3 {
            let dst = egui::Rect::from_min_size(
                egui::pos2(board.left() + c as f32 * cell_w, board.top() + r as f32 * cell_h),
                egui::vec2(cell_w, cell_h),
            );
            clipped.image(img.texture.id(), dst, uv, egui::Color32::WHITE);
        }
    }
    painter.rect_stroke(
        canvas_rect,
        6.0,
        ui.visuals().widgets.noninteractive.bg_stroke,
        egui::StrokeKind::Inside,
    );
}

fn render_parallax_scroll_preview(
    ui: &mut egui::Ui,
    img: &LoadedImageAsset,
    meta: &SpritesheetMeta,
) {
    let now = ui.input(|i| i.time);
    ui.ctx()
        .request_repaint_after(std::time::Duration::from_millis(33));

    let avail = ui.available_size().max(egui::vec2(32.0, 32.0));
    let (canvas_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let painter = ui.painter_at(canvas_rect);
    painter.rect_filled(canvas_rect, 6.0, ui.visuals().extreme_bg_color);

    let inner = canvas_rect.shrink(6.0);
    let view_rect = fit_aspect_rect(inner, meta.frame_width as f32, meta.frame_height as f32);
    let clipped = painter.with_clip_rect(view_rect);

    let num_layers = meta.rows.len().max(1);
    let speeds = [0.06f64, 0.16, 0.34, 0.62];
    for idx in 0..num_layers {
        let v0 = idx as f32 / num_layers as f32;
        let v1 = (idx + 1) as f32 / num_layers as f32;
        let spd = speeds.get(idx).copied().unwrap_or(0.5);
        let offset = ((now * spd) % 1.0) as f32;
        let split_x = view_rect.left() + (1.0 - offset) * view_rect.width();

        let left_part = egui::Rect::from_min_max(view_rect.min, egui::pos2(split_x, view_rect.bottom()));
        let right_part = egui::Rect::from_min_max(egui::pos2(split_x, view_rect.top()), view_rect.max);

        if left_part.width() > 0.5 {
            clipped.image(
                img.texture.id(),
                left_part,
                egui::Rect::from_min_max(egui::pos2(offset, v0), egui::pos2(1.0, v1)),
                egui::Color32::WHITE,
            );
        }
        if right_part.width() > 0.5 {
            clipped.image(
                img.texture.id(),
                right_part,
                egui::Rect::from_min_max(egui::pos2(0.0, v0), egui::pos2(offset, v1)),
                egui::Color32::WHITE,
            );
        }
    }

    painter.rect_stroke(
        canvas_rect,
        6.0,
        ui.visuals().widgets.noninteractive.bg_stroke,
        egui::StrokeKind::Inside,
    );
}

fn handle_2d_canvas_input(
    ui: &egui::Ui,
    response: &egui::Response,
    canvas_inner: egui::Rect,
    transform: &mut Canvas2dTransform,
) {
    if response.double_clicked() {
        transform.reset();
        return;
    }
    if response.dragged() {
        transform.pan += response.drag_delta();
    }
    if response.hovered() {
        let (scroll_y, pinch_zoom, pointer_pos) = ui.input(|i| {
            (
                i.smooth_scroll_delta.y,
                i.zoom_delta(),
                i.pointer.hover_pos(),
            )
        });
        let factor = if (pinch_zoom - 1.0).abs() > 1e-3 {
            pinch_zoom
        } else if scroll_y.abs() > 0.1 {
            (scroll_y * 0.0025).exp()
        } else {
            1.0
        };

        if (factor - 1.0).abs() > 1e-3 {
            let old_zoom = transform.zoom;
            let new_zoom = (old_zoom * factor).clamp(0.25, 12.0);
            let actual_ratio = new_zoom / old_zoom;
            if let Some(cursor) = pointer_pos {
                let rel = cursor - (canvas_inner.center() + transform.pan);
                transform.pan -= rel * (actual_ratio - 1.0);
            }
            transform.zoom = new_zoom;
        }
    }
}

/// Paints centered, word-wrapped multiline text cleanly clipped inside `rect`.
fn paint_centered_multiline(
    painter: &egui::Painter,
    rect: egui::Rect,
    text: &str,
    font_id: egui::FontId,
    color: egui::Color32,
) {
    if rect.width() < 8.0 || rect.height() < 8.0 {
        return;
    }
    let clipped = painter.with_clip_rect(rect);
    let max_width = (rect.width() - 24.0).max(24.0);
    let mut job = egui::text::LayoutJob::single_section(
        text.to_string(),
        egui::TextFormat {
            font_id,
            color,
            ..Default::default()
        },
    );
    job.halign = egui::Align::Center;
    job.wrap.max_width = max_width;

    let galley = clipped.layout_job(job);
    let anchor_pos = rect.center() - egui::Vec2::Y * (galley.size().y * 0.5);
    clipped.galley(anchor_pos, galley, color);
}

fn paint_spritesheet_grid(painter: &egui::Painter, rect: egui::Rect, meta: &SpritesheetMeta) {
    let cols = meta.columns.max(1) as usize;
    let rows = meta.rows.len().max(1);
    let cell_w = rect.width() / (cols as f32);
    let cell_h = rect.height() / (rows as f32);
    let grid_stroke =
        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(110, 175, 255, 95));

    for c in 1..cols {
        let x = rect.left() + (c as f32) * cell_w;
        painter.line_segment(
            [egui::pos2(x, rect.top()), egui::pos2(x, rect.bottom())],
            grid_stroke,
        );
    }
    for r in 1..rows {
        let y = rect.top() + (r as f32) * cell_h;
        painter.line_segment(
            [egui::pos2(rect.left(), y), egui::pos2(rect.right(), y)],
            grid_stroke,
        );
    }
    painter.rect_stroke(rect, 0.0, grid_stroke, egui::StrokeKind::Inside);

    for (r_idx, row) in meta.rows.iter().enumerate() {
        let tag_pos = egui::pos2(rect.left() + 5.0, rect.top() + (r_idx as f32) * cell_h + 4.0);
        let label = format!("{} ({})", row.name, row.frame_count);
        let galley = painter.layout_no_wrap(
            label,
            egui::FontId::proportional(11.0),
            egui::Color32::from_rgb(220, 235, 255),
        );
        let bg_rect = egui::Rect::from_min_size(tag_pos, galley.size() + egui::vec2(8.0, 4.0));
        painter.rect_filled(
            bg_rect,
            3.0,
            egui::Color32::from_rgba_unmultiplied(15, 22, 34, 185),
        );
        painter.galley(tag_pos + egui::vec2(4.0, 2.0), galley, egui::Color32::WHITE);
    }
}

fn paint_centered_busy(ui: &mut egui::Ui, rect: egui::Rect, message: &str) {
    let spinner_center = rect.center() - egui::vec2(0.0, 16.0);
    let spinner_rect = egui::Rect::from_center_size(spinner_center, egui::vec2(24.0, 24.0));
    egui::Spinner::new().paint_at(ui, spinner_rect);

    let text_rect = egui::Rect::from_min_max(
        egui::pos2(rect.left(), rect.center().y + 2.0),
        rect.max,
    );
    paint_centered_multiline(
        &ui.painter_at(rect),
        text_rect,
        message,
        egui::FontId::proportional(13.0),
        ui.visuals().text_color(),
    );
}

fn viewport_card_frame(ui: &egui::Ui) -> egui::Frame {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::same(8))
        .corner_radius(8.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fit_aspect_rect_preserves_ratio() {
        let bounds = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 300.0));
        // 2:1 wide spritesheet inside 800x300 fits height=300, width=600
        let fitted = fit_aspect_rect(bounds, 1536.0, 768.0);
        assert!((fitted.width() - 600.0).abs() < 1e-3);
        assert!((fitted.height() - 300.0).abs() < 1e-3);
        assert!((fitted.center().x - 400.0).abs() < 1e-3);
    }

    #[test]
    fn test_viewports_remain_within_allocated_bounds() {
        let ctx = egui::Context::default();
        let mut viewer = ModelViewer::default();
        let mut settings = ViewportSettings::default();
        let mut actions = ViewportActions::default();
        let meta = SpritesheetMeta::default();

        let target = egui::Rect::from_min_size(egui::pos2(50.0, 40.0), egui::vec2(420.0, 320.0));
        let vp_ctx = ViewportContext::default();
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = ui.scope_builder(
                egui::UiBuilder::new()
                    .max_rect(target)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
                |ui| {
                    show_model_3d_viewport(
                        ui,
                        &mut viewer,
                        &PipelineStage::Idle,
                        &vp_ctx,
                        &mut actions,
                    );
                },
            );
            assert!(
                resp.response.rect.right() <= target.right() + 1.0,
                "Viewport overflowed right bound: {:?} vs {:?}",
                resp.response.rect,
                target
            );

            let resp_sheet = ui.scope_builder(
                egui::UiBuilder::new()
                    .max_rect(target)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
                |ui| {
                    show_spritesheet_viewport(
                        ui,
                        None,
                        None,
                        &meta,
                        &PipelineStage::Idle,
                        false,
                        &vp_ctx,
                        &mut settings,
                        &mut actions,
                    );
                },
            );
            assert!(resp_sheet.response.rect.right() <= target.right() + 1.0);
        });
    }

    #[test]
    fn test_canvas_2d_transform_zoom_pan_and_reset() {
        let base = egui::Rect::from_center_size(egui::pos2(200.0, 150.0), egui::vec2(100.0, 50.0));
        let mut xf = Canvas2dTransform::default();
        assert!(xf.is_default());

        xf.zoom = 2.0;
        xf.pan = egui::vec2(15.0, -10.0);
        assert!(!xf.is_default());
        let transformed = xf.apply(base);
        assert!((transformed.width() - 200.0).abs() < 1e-3);
        assert!((transformed.height() - 100.0).abs() < 1e-3);
        assert!((transformed.center().x - 215.0).abs() < 1e-3);
        assert!((transformed.center().y - 140.0).abs() < 1e-3);

        xf.reset();
        assert!(xf.is_default());
    }

    #[test]
    fn test_viewport_context_adapts_labels_for_tiles_creatures_and_vfx() {
        let tiles_ctx = ViewportContext {
            asset_kind: AssetKind::SeamlessTileset,
            ..ViewportContext::default()
        };
        assert!(tiles_ctx.concept_header().contains("Tile"));
        assert!(tiles_ctx.model_3d_header().contains("Not Required"));
        assert!(tiles_ctx.model_3d_placeholder().contains("Nothing required"));
        assert!(tiles_ctx.output_header().contains("Autotile"));

        let flyer_ctx = ViewportContext {
            asset_kind: AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer),
            view_side: ViewSide::Right,
            animations_csv: "fly,idle,dive_lunge",
            cel_shade: true,
            ..ViewportContext::default()
        };
        assert!(flyer_ctx.output_header().contains("Creature"));
        let summary = flyer_ctx.output_config_summary();
        assert!(summary.contains("Winged"));
        assert!(summary.contains("RIGHT"));
        assert!(summary.contains("dive_lunge"));
        assert!(summary.contains("Cel"));
        assert!(flyer_ctx.output_placeholder().contains("dive_lunge"));
    }
}
