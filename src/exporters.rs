//! Phase 6.1 Multi-Engine Export Bundles (`sprite_pack_export` blueprint).
//!
//! Converts generated spritesheets, `SpritesheetMeta` (named animation rows, 2D attachment sockets,
//! 9-slice margins), and companion `_normal.png` normal maps into ready-to-drop-in files for:
//! - **Godot 4** (`.tres` `SpriteFrames` / `CanvasTexture` / `TileSet` / `StyleBoxTexture`)
//! - **Bevy (Rust)** (`.atlas.ron` + ready-to-compile `<slug>_bevy_loader.rs`)
//! - **Aseprite** (spec-compliant binary `.aseprite` with `0xA5E0` header, layer, raw RGBA cels & `0x2018` Frame Tags)
//! - **Tiled** (`.tsx` XML tileset with per-row tile animations)
//! - **TexturePacker** (`.json` Hash atlas for Phaser 3 / PixiJS / Defold / MonoGame)
//! - **Unity** (`.png.meta` `TextureImporter` YAML with bottom-left pre-sliced `SpriteSheet` rects)

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use image::{GenericImageView, RgbaImage};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assets::AssetKind;
use crate::pipeline::slugify_prompt;
use crate::project::{ProjectAssetEntry, ProjectWorkspace};
use crate::state::SpritesheetMeta;

/// Target game engine / 2D tool export format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ExportFormat {
    #[default]
    Godot4,
    Bevy,
    Aseprite,
    Tiled,
    TexturePacker,
    Unity,
}

impl ExportFormat {
    pub const ALL: [ExportFormat; 6] = [
        Self::Godot4,
        Self::Bevy,
        Self::Aseprite,
        Self::Tiled,
        Self::TexturePacker,
        Self::Unity,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Godot4 => "Godot 4 (.tres SpriteFrames / TileSet)",
            Self::Bevy => "Bevy Rust (.atlas.ron + loader .rs)",
            Self::Aseprite => "Aseprite Binary (.aseprite + Frame Tags)",
            Self::Tiled => "Tiled Map Editor (.tsx XML)",
            Self::TexturePacker => "TexturePacker JSON Hash (Phaser / PixiJS)",
            Self::Unity => "Unity Pre-Sliced (.png.meta YAML)",
        }
    }

    pub fn subfolder_name(self) -> &'static str {
        match self {
            Self::Godot4 => "godot4",
            Self::Bevy => "bevy",
            Self::Aseprite => "aseprite",
            Self::Tiled => "tiled",
            Self::TexturePacker => "texturepacker",
            Self::Unity => "unity",
        }
    }
}

/// Errors returned while exporting engine bundles.
#[derive(Debug, Error)]
pub enum ExportError {
    #[error("I/O error writing export bundle: {0}")]
    Io(#[from] std::io::Error),
    #[error("Image error reading spritesheet '{path}': {message}")]
    Image { path: PathBuf, message: String },
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("No generated spritesheet available to export: {0}")]
    MissingSpritesheet(String),
}

/// Input descriptor for exporting a single asset to one or more engine formats.
#[derive(Debug, Clone)]
pub struct SingleAssetExportInput<'a> {
    pub slug: String,
    pub display_name: String,
    pub kind: AssetKind,
    pub spritesheet_png: &'a Path,
    pub normal_png: Option<&'a Path>,
    pub meta: &'a SpritesheetMeta,
    pub default_fps: f32,
}

/// Summary of files written by an export operation.
#[derive(Debug, Clone, Default)]
pub struct ExportSummary {
    pub output_root: PathBuf,
    pub written_files: Vec<PathBuf>,
}

/// Parsed summary of a binary `.aseprite` file used for round-trip verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsepriteHeaderSummary {
    pub file_size: u32,
    pub magic: u16,
    pub frame_count: u16,
    pub width: u16,
    pub height: u16,
    pub color_depth: u16,
    pub tag_names: Vec<(String, u16, u16)>,
}

/// Exports a single asset into `<dest_dir>` in the specified `format`.
pub fn export_single_asset(
    input: &SingleAssetExportInput<'_>,
    format: ExportFormat,
    dest_dir: &Path,
) -> Result<ExportSummary, ExportError> {
    if !input.spritesheet_png.is_file() {
        return Err(ExportError::MissingSpritesheet(
            input.spritesheet_png.display().to_string(),
        ));
    }
    fs::create_dir_all(dest_dir)?;

    let slug = sanitize_export_slug(&input.slug);
    let mut written = Vec::new();

    match format {
        ExportFormat::Godot4 => {
            let sheet_name = format!("{slug}_spritesheet.png");
            let dst_sheet = dest_dir.join(&sheet_name);
            fs::copy(input.spritesheet_png, &dst_sheet)?;
            written.push(dst_sheet);

            let norm_name = if let Some(norm_src) = input.normal_png.filter(|p| p.is_file()) {
                let nn = format!("{slug}_normal.png");
                let dst_norm = dest_dir.join(&nn);
                fs::copy(norm_src, &dst_norm)?;
                written.push(dst_norm);
                Some(nn)
            } else {
                None
            };

            if matches!(input.kind, AssetKind::SeamlessTileset) {
                let tres_path = dest_dir.join(format!("{slug}_tileset.tres"));
                let tres = build_godot4_tileset_tres(&sheet_name, input.meta);
                fs::write(&tres_path, tres)?;
                written.push(tres_path);
            } else {
                let tres_path = dest_dir.join(format!("{slug}_frames.tres"));
                let tres = build_godot4_spriteframes_tres(
                    &sheet_name,
                    norm_name.as_deref(),
                    input.meta,
                    input.default_fps,
                );
                fs::write(&tres_path, tres)?;
                written.push(tres_path);
            }

            if let Some(margins) = input.meta.nine_slice_margins {
                let sb_path = dest_dir.join(format!("{slug}_stylebox.tres"));
                let sb = build_godot4_nine_slice_tres(&sheet_name, input.meta, margins);
                fs::write(&sb_path, sb)?;
                written.push(sb_path);
            }
        }
        ExportFormat::Bevy => {
            let sheet_name = format!("{slug}_spritesheet.png");
            let dst_sheet = dest_dir.join(&sheet_name);
            fs::copy(input.spritesheet_png, &dst_sheet)?;
            written.push(dst_sheet);

            let norm_name = if let Some(norm_src) = input.normal_png.filter(|p| p.is_file()) {
                let nn = format!("{slug}_normal.png");
                let dst_norm = dest_dir.join(&nn);
                fs::copy(norm_src, &dst_norm)?;
                written.push(dst_norm);
                Some(nn)
            } else {
                None
            };

            let ron_path = dest_dir.join(format!("{slug}.atlas.ron"));
            fs::write(
                &ron_path,
                build_bevy_atlas_ron(&slug, &sheet_name, norm_name.as_deref(), input.meta, input.default_fps),
            )?;
            written.push(ron_path);

            let rs_path = dest_dir.join(format!("{slug}_bevy_loader.rs"));
            fs::write(&rs_path, build_bevy_loader_rs(&slug, &sheet_name, input.meta))?;
            written.push(rs_path);
        }
        ExportFormat::Aseprite => {
            let img = image::open(input.spritesheet_png)
                .map_err(|e| ExportError::Image {
                    path: input.spritesheet_png.to_path_buf(),
                    message: e.to_string(),
                })?
                .to_rgba8();
            let ase_path = dest_dir.join(format!("{slug}.aseprite"));
            let bytes = encode_aseprite_binary(&img, input.meta, input.default_fps);
            fs::write(&ase_path, bytes)?;
            written.push(ase_path);
        }
        ExportFormat::Tiled => {
            let sheet_name = format!("{slug}_spritesheet.png");
            let dst_sheet = dest_dir.join(&sheet_name);
            let img = image::open(input.spritesheet_png)
                .map_err(|e| ExportError::Image {
                    path: input.spritesheet_png.to_path_buf(),
                    message: e.to_string(),
                })?
                .to_rgba8();
            fs::copy(input.spritesheet_png, &dst_sheet)?;
            written.push(dst_sheet);

            let tsx_path = dest_dir.join(format!("{slug}.tsx"));
            let xml = build_tiled_tsx_xml(
                &input.display_name,
                &sheet_name,
                img.width(),
                img.height(),
                input.meta,
                input.default_fps,
            );
            fs::write(&tsx_path, xml)?;
            written.push(tsx_path);
        }
        ExportFormat::TexturePacker => {
            let sheet_name = format!("{slug}_spritesheet.png");
            let dst_sheet = dest_dir.join(&sheet_name);
            let img = image::open(input.spritesheet_png)
                .map_err(|e| ExportError::Image {
                    path: input.spritesheet_png.to_path_buf(),
                    message: e.to_string(),
                })?
                .to_rgba8();
            fs::copy(input.spritesheet_png, &dst_sheet)?;
            written.push(dst_sheet);

            let tp_path = dest_dir.join(format!("{slug}_tp.json"));
            let json_val =
                build_texture_packer_json(&sheet_name, img.width(), img.height(), input.meta);
            fs::write(&tp_path, serde_json::to_string_pretty(&json_val)?)?;
            written.push(tp_path);
        }
        ExportFormat::Unity => {
            let sheet_name = format!("{slug}_spritesheet.png");
            let dst_sheet = dest_dir.join(&sheet_name);
            let img = image::open(input.spritesheet_png)
                .map_err(|e| ExportError::Image {
                    path: input.spritesheet_png.to_path_buf(),
                    message: e.to_string(),
                })?
                .to_rgba8();
            fs::copy(input.spritesheet_png, &dst_sheet)?;
            written.push(dst_sheet);

            let meta_path = dest_dir.join(format!("{sheet_name}.meta"));
            let yaml = build_unity_png_meta(&slug, img.height(), input.meta);
            fs::write(&meta_path, yaml)?;
            written.push(meta_path);
        }
    }

    Ok(ExportSummary {
        output_root: dest_dir.to_path_buf(),
        written_files: written,
    })
}

/// Exports every completed asset inside `workspace` into `<export_root>/<format_subfolder>/`.
pub fn export_project_bundle(
    workspace: &ProjectWorkspace,
    formats: &[ExportFormat],
    export_root: &Path,
    default_fps: f32,
) -> Result<ExportSummary, ExportError> {
    fs::create_dir_all(export_root)?;
    let mut all_written = Vec::new();

    for entry in workspace.assets() {
        let Some(input_owned) = build_input_from_project_entry(workspace, entry, default_fps) else {
            continue;
        };
        let input = SingleAssetExportInput {
            slug: input_owned.slug,
            display_name: input_owned.display_name,
            kind: input_owned.kind,
            spritesheet_png: &input_owned.sheet_path,
            normal_png: input_owned.normal_path.as_deref(),
            meta: &input_owned.meta,
            default_fps,
        };
        for &fmt in formats {
            let fmt_dir = export_root.join(fmt.subfolder_name());
            let summary = export_single_asset(&input, fmt, &fmt_dir)?;
            all_written.extend(summary.written_files);
        }
    }

    if all_written.is_empty() {
        return Err(ExportError::MissingSpritesheet(
            "No completed assets with generated spritesheets in project.".to_string(),
        ));
    }

    Ok(ExportSummary {
        output_root: export_root.to_path_buf(),
        written_files: all_written,
    })
}

struct OwnedProjectExportAsset {
    slug: String,
    display_name: String,
    kind: AssetKind,
    sheet_path: PathBuf,
    normal_path: Option<PathBuf>,
    meta: SpritesheetMeta,
}

fn build_input_from_project_entry(
    ws: &ProjectWorkspace,
    entry: &ProjectAssetEntry,
    _fps: f32,
) -> Option<OwnedProjectExportAsset> {
    let rel_sheet = entry.spritesheet_png.as_deref()?;
    let sheet_path = ws.resolve_rel_path(rel_sheet);
    if !sheet_path.is_file() {
        return None;
    }
    let normal_path = entry
        .normal_spritesheet_png
        .as_deref()
        .map(|r| ws.resolve_rel_path(r))
        .filter(|p| p.is_file());
    let meta = entry.spritesheet_meta.clone().unwrap_or_default();
    Some(OwnedProjectExportAsset {
        slug: entry.id.clone(),
        display_name: entry.name.clone(),
        kind: entry.asset_kind,
        sheet_path,
        normal_path,
        meta,
    })
}

fn sanitize_export_slug(raw: &str) -> String {
    let s = slugify_prompt(raw, 40);
    if s.is_empty() {
        "sprite".to_string()
    } else {
        s
    }
}

fn is_clip_looping(clip_name: &str) -> bool {
    let lower = clip_name.to_ascii_lowercase();
    !["slash", "shoot", "cast", "hurt", "death", "explosion", "burst", "action"]
        .iter()
        .any(|oneshot| lower.contains(oneshot))
}

/// Generates a Godot 4.x `[gd_resource type="SpriteFrames" format=3]` `.tres` text resource.
pub fn build_godot4_spriteframes_tres(
    sheet_filename: &str,
    normal_filename: Option<&str>,
    meta: &SpritesheetMeta,
    fps: f32,
) -> String {
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    let total_frames: usize = meta
        .rows
        .iter()
        .map(|r| r.frame_count.max(1) as usize)
        .sum::<usize>()
        .max(1);

    let has_normal = normal_filename.is_some();
    let ext_count = if has_normal { 2 } else { 1 };
    let sub_count = total_frames + usize::from(has_normal);
    let load_steps = 1 + ext_count + sub_count;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "[gd_resource type=\"SpriteFrames\" load_steps={load_steps} format=3]\n"
    );
    let _ = writeln!(
        out,
        "[ext_resource type=\"Texture2D\" path=\"res://{sheet_filename}\" id=\"1_diffuse\"]"
    );
    if let Some(norm) = normal_filename {
        let _ = writeln!(
            out,
            "[ext_resource type=\"Texture2D\" path=\"res://{norm}\" id=\"2_normal\"]"
        );
    }
    out.push('\n');

    let atlas_tex_ref = if has_normal {
        let _ = writeln!(out, "[sub_resource type=\"CanvasTexture\" id=\"CanvasTex_lit\"]");
        let _ = writeln!(out, "diffuse_texture = ExtResource(\"1_diffuse\")");
        let _ = writeln!(out, "normal_texture = ExtResource(\"2_normal\")\n");
        "SubResource(\"CanvasTex_lit\")"
    } else {
        "ExtResource(\"1_diffuse\")"
    };

    let mut anim_blocks = Vec::new();
    let rows_to_emit = if meta.rows.is_empty() {
        vec![crate::state::SpritesheetRowMeta {
            name: "default".to_string(),
            frame_count: 1,
            frames: vec!["default_00".to_string()],
            sockets: Vec::new(),
        }]
    } else {
        meta.rows.clone()
    };

    for (r_idx, row) in rows_to_emit.iter().enumerate() {
        let count = row.frame_count.max(1);
        let mut frame_refs = Vec::new();
        for c_idx in 0..count {
            let sub_id = format!("Atlas_{r_idx}_{c_idx}");
            let x = c_idx * fw;
            let y = (r_idx as u32) * fh;
            let _ = writeln!(out, "[sub_resource type=\"AtlasTexture\" id=\"{sub_id}\"]");
            let _ = writeln!(out, "atlas = {atlas_tex_ref}");
            let _ = writeln!(out, "region = Rect2({x}, {y}, {fw}, {fh})\n");
            frame_refs.push(format!(
                "{{\n\"duration\": 1.0,\n\"texture\": SubResource(\"{sub_id}\")\n}}"
            ));
        }

        let looping = is_clip_looping(&row.name);
        let anim_entry = format!(
            "{{\n\"frames\": [{}],\n\"loop\": {looping},\n\"name\": &\"{}\",\n\"speed\": {:.1}\n}}",
            frame_refs.join(", "),
            row.name,
            fps.clamp(1.0, 60.0)
        );
        anim_blocks.push(anim_entry);
    }

    let _ = writeln!(out, "[resource]");
    let _ = writeln!(out, "animations = [{}]", anim_blocks.join(", "));
    out
}

/// Generates a Godot 4.x `TileSet` `.tres` resource for `SeamlessTileset` assets.
pub fn build_godot4_tileset_tres(sheet_filename: &str, meta: &SpritesheetMeta) -> String {
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    let cols = meta.columns.max(1);
    let rows = (meta.rows.len() as u32).max(1);

    let mut out = String::new();
    let _ = writeln!(
        out,
        "[gd_resource type=\"TileSet\" load_steps=3 format=3]\n"
    );
    let _ = writeln!(
        out,
        "[ext_resource type=\"Texture2D\" path=\"res://{sheet_filename}\" id=\"1_tiles\"]\n"
    );
    let _ = writeln!(
        out,
        "[sub_resource type=\"TileSetAtlasSource\" id=\"TileSetAtlasSource_1\"]"
    );
    let _ = writeln!(out, "texture = ExtResource(\"1_tiles\")");
    let _ = writeln!(out, "texture_region_size = Vector2i({fw}, {fh})");
    for r in 0..rows {
        for c in 0..cols {
            let _ = writeln!(out, "{c}:{r}/0 = 0");
        }
    }
    let _ = writeln!(out, "\n[resource]");
    let _ = writeln!(out, "tile_size = Vector2i({fw}, {fh})");
    let _ = writeln!(out, "sources/0 = SubResource(\"TileSetAtlasSource_1\")");
    out
}

fn build_godot4_nine_slice_tres(
    sheet_filename: &str,
    meta: &SpritesheetMeta,
    margins: [u32; 4],
) -> String {
    let [left, right, top, bottom] = margins;
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    format!(
        "[gd_resource type=\"StyleBoxTexture\" load_steps=2 format=3]\n\n\
         [ext_resource type=\"Texture2D\" path=\"res://{sheet_filename}\" id=\"1_ui\"]\n\n\
         [resource]\n\
         texture = ExtResource(\"1_ui\")\n\
         region_rect = Rect2(0, 0, {fw}, {fh})\n\
         texture_margin_left = {left}.0\n\
         texture_margin_right = {right}.0\n\
         texture_margin_top = {top}.0\n\
         texture_margin_bottom = {bottom}.0\n"
    )
}

/// Generates a Bevy `.atlas.ron` descriptor with grid dimensions, clip index spans, and 2D sockets.
pub fn build_bevy_atlas_ron(
    slug: &str,
    sheet_filename: &str,
    normal_filename: Option<&str>,
    meta: &SpritesheetMeta,
    fps: f32,
) -> String {
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    let cols = meta.columns.max(1);
    let rows = (meta.rows.len() as u32).max(1);

    let mut out = String::new();
    let _ = writeln!(out, "(");
    let _ = writeln!(out, "    name: {slug:?},");
    let _ = writeln!(out, "    texture: {sheet_filename:?},");
    let _ = writeln!(
        out,
        "    normal_texture: {},",
        match normal_filename {
            Some(n) => format!("Some({n:?})"),
            None => "None".to_string(),
        }
    );
    let _ = writeln!(out, "    tile_size: ({fw}, {fh}),");
    let _ = writeln!(out, "    columns: {cols},");
    let _ = writeln!(out, "    rows: {rows},");
    let _ = writeln!(out, "    fps: {:.1},", fps.clamp(1.0, 60.0));
    let _ = writeln!(
        out,
        "    nine_slice_margins: {:?},",
        meta.nine_slice_margins
    );
    let _ = writeln!(out, "    clips: [");
    for (r_idx, row) in meta.rows.iter().enumerate() {
        let first = (r_idx as u32) * cols;
        let last = first + row.frame_count.max(1) - 1;
        let looping = is_clip_looping(&row.name);
        let _ = writeln!(
            out,
            "        (name: {:?}, first: {first}, last: {last}, looping: {looping}),",
            row.name
        );
    }
    let _ = writeln!(out, "    ],");
    let _ = writeln!(out, ")");
    out
}

fn build_bevy_loader_rs(slug: &str, sheet_filename: &str, meta: &SpritesheetMeta) -> String {
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    let cols = meta.columns.max(1);
    let rows = (meta.rows.len() as u32).max(1);
    let upper = slug.to_ascii_uppercase();

    let mut out = String::new();
    let _ = writeln!(
        out,
        "//! Auto-generated Bevy 0.15+ TextureAtlasLayout & clip indices for `{slug}`.\n\
         use bevy::prelude::*;\n\n\
         pub const {upper}_TEXTURE_PATH: &str = {sheet_filename:?};\n\
         pub const {upper}_TILE_SIZE: UVec2 = UVec2::new({fw}, {fh});\n\
         pub const {upper}_COLUMNS: u32 = {cols};\n\
         pub const {upper}_ROWS: u32 = {rows};\n"
    );
    let _ = writeln!(
        out,
        "pub fn build_{slug}_atlas_layout() -> TextureAtlasLayout {{\n\
         \x20   TextureAtlasLayout::from_grid({upper}_TILE_SIZE, {upper}_COLUMNS, {upper}_ROWS, None, None)\n\
         }}\n"
    );
    for (r_idx, row) in meta.rows.iter().enumerate() {
        let const_name = slugify_prompt(&row.name, 24).to_ascii_uppercase();
        let first = ((r_idx as u32) * cols) as usize;
        let last = first + (row.frame_count.max(1) as usize) - 1;
        let _ = writeln!(
            out,
            "pub const CLIP_{const_name}: (usize, usize) = ({first}, {last});"
        );
    }
    out
}

/// Encodes `sheet` + `meta` into a spec-compliant binary `.aseprite` file (`0xA5E0` header,
/// `0x2007` sRGB profile, `0x2004` layer, `0x2018` Frame Tags, and `0x2005` raw RGBA cel chunks).
pub fn encode_aseprite_binary(sheet: &RgbaImage, meta: &SpritesheetMeta, fps: f32) -> Vec<u8> {
    let fw = meta.frame_width.max(1).min(sheet.width().max(1));
    let fh = meta.frame_height.max(1).min(sheet.height().max(1));
    let frame_duration_ms = (1000.0 / fps.clamp(1.0, 60.0)).round() as u16;

    // Collect `(row_idx, col_idx)` for each sequential animation frame + `(name, from, to, looping)` tags
    let mut frame_coords: Vec<(u32, u32)> = Vec::new();
    let mut tags: Vec<(String, u16, u16, bool)> = Vec::new();

    if meta.rows.is_empty() {
        frame_coords.push((0, 0));
    } else {
        for (r_idx, row) in meta.rows.iter().enumerate() {
            let from = frame_coords.len() as u16;
            let count = row.frame_count.max(1);
            for c_idx in 0..count {
                frame_coords.push((r_idx as u32, c_idx));
            }
            let to = (frame_coords.len().saturating_sub(1)) as u16;
            tags.push((row.name.clone(), from, to, is_clip_looping(&row.name)));
        }
    }

    let mut frame_blobs: Vec<Vec<u8>> = Vec::with_capacity(frame_coords.len());

    for (frame_idx, &(r_idx, c_idx)) in frame_coords.iter().enumerate() {
        let mut chunks: Vec<Vec<u8>> = Vec::new();

        if frame_idx == 0 {
            // 1. sRGB Color Profile Chunk (`0x2007`)
            let mut cp = Vec::new();
            cp.extend_from_slice(&1u16.to_le_bytes()); // type = 1 (sRGB)
            cp.extend_from_slice(&0u16.to_le_bytes()); // flags = 0
            cp.extend_from_slice(&0u32.to_le_bytes()); // fixed gamma = 0
            cp.extend_from_slice(&[0u8; 8]); // reserved
            chunks.push(wrap_ase_chunk(0x2007, &cp));

            // 2. Layer Chunk (`0x2004`)
            let mut layer = Vec::new();
            layer.extend_from_slice(&3u16.to_le_bytes()); // flags = Visible(1) | Editable(2)
            layer.extend_from_slice(&0u16.to_le_bytes()); // layer_type = 0 (Normal image layer)
            layer.extend_from_slice(&0u16.to_le_bytes()); // child_level = 0
            layer.extend_from_slice(&(fw as u16).to_le_bytes());
            layer.extend_from_slice(&(fh as u16).to_le_bytes());
            layer.extend_from_slice(&0u16.to_le_bytes()); // blend_mode = Normal
            layer.push(255u8); // opacity
            layer.extend_from_slice(&[0u8; 3]); // reserved
            push_ase_string(&mut layer, "Sprite");
            chunks.push(wrap_ase_chunk(0x2004, &layer));

            // 3. Frame Tags Chunk (`0x2018`)
            if !tags.is_empty() {
                let mut tc = Vec::new();
                tc.extend_from_slice(&(tags.len() as u16).to_le_bytes());
                tc.extend_from_slice(&[0u8; 8]); // reserved
                for (t_idx, (name, from, to, looping)) in tags.iter().enumerate() {
                    tc.extend_from_slice(&from.to_le_bytes());
                    tc.extend_from_slice(&to.to_le_bytes());
                    tc.push(0u8); // loop animation direction = Forward
                    let repeat: u16 = if *looping { 0 } else { 1 };
                    tc.extend_from_slice(&repeat.to_le_bytes());
                    tc.extend_from_slice(&[0u8; 6]); // reserved
                    let tag_rgb: [u8; 3] = match t_idx % 4 {
                        0 => [92, 184, 255],
                        1 => [110, 222, 138],
                        2 => [255, 184, 92],
                        _ => [235, 108, 150],
                    };
                    tc.extend_from_slice(&tag_rgb);
                    tc.push(0u8); // extra byte
                    push_ase_string(&mut tc, name);
                }
                chunks.push(wrap_ase_chunk(0x2018, &tc));
            }
        }

        // Raw Image Cel Chunk (`0x2005`, cel_type = 0 uncompressed RGBA)
        let src_x = (c_idx * fw).min(sheet.width().saturating_sub(fw));
        let src_y = (r_idx * fh).min(sheet.height().saturating_sub(fh));
        let sub = sheet.view(src_x, src_y, fw, fh).to_image();

        let mut cel = Vec::with_capacity(20 + (fw * fh * 4) as usize);
        cel.extend_from_slice(&0u16.to_le_bytes()); // layer_index = 0
        cel.extend_from_slice(&0i16.to_le_bytes()); // x = 0
        cel.extend_from_slice(&0i16.to_le_bytes()); // y = 0
        cel.push(255u8); // opacity
        cel.extend_from_slice(&0u16.to_le_bytes()); // cel_type = 0 (Raw Image Data)
        cel.extend_from_slice(&0i16.to_le_bytes()); // z_index = 0
        cel.extend_from_slice(&[0u8; 5]); // reserved
        cel.extend_from_slice(&(fw as u16).to_le_bytes());
        cel.extend_from_slice(&(fh as u16).to_le_bytes());
        cel.extend_from_slice(sub.as_raw());
        chunks.push(wrap_ase_chunk(0x2005, &cel));

        // Assemble 16-byte Frame Header (`0xF1FA`) + chunks
        let chunks_bytes_len: usize = chunks.iter().map(Vec::len).sum();
        let frame_bytes_len = (16 + chunks_bytes_len) as u32;
        let num_chunks = chunks.len();
        let mut fbuf = Vec::with_capacity(frame_bytes_len as usize);
        fbuf.extend_from_slice(&frame_bytes_len.to_le_bytes());
        fbuf.extend_from_slice(&0xF1FAu16.to_le_bytes());
        fbuf.extend_from_slice(&(num_chunks.min(0xFFFE) as u16).to_le_bytes());
        fbuf.extend_from_slice(&frame_duration_ms.to_le_bytes());
        fbuf.extend_from_slice(&[0u8; 2]); // reserved
        fbuf.extend_from_slice(&(num_chunks as u32).to_le_bytes());
        for ch in chunks {
            fbuf.extend_from_slice(&ch);
        }
        frame_blobs.push(fbuf);
    }

    let body_len: usize = frame_blobs.iter().map(Vec::len).sum();
    let total_file_size = (128 + body_len) as u32;
    let mut file_bytes = Vec::with_capacity(total_file_size as usize);

    // 128-byte Aseprite File Header (`0xA5E0`)
    file_bytes.extend_from_slice(&total_file_size.to_le_bytes());
    file_bytes.extend_from_slice(&0xA5E0u16.to_le_bytes());
    file_bytes.extend_from_slice(&(frame_blobs.len() as u16).to_le_bytes());
    file_bytes.extend_from_slice(&(fw as u16).to_le_bytes());
    file_bytes.extend_from_slice(&(fh as u16).to_le_bytes());
    file_bytes.extend_from_slice(&32u16.to_le_bytes()); // 32 bpp RGBA
    file_bytes.extend_from_slice(&1u32.to_le_bytes()); // flags = 1 (layer opacity valid)
    file_bytes.extend_from_slice(&frame_duration_ms.to_le_bytes());
    file_bytes.extend_from_slice(&0u32.to_le_bytes());
    file_bytes.extend_from_slice(&0u32.to_le_bytes());
    file_bytes.push(0u8); // palette transparent index
    file_bytes.extend_from_slice(&[0u8; 3]); // ignore
    file_bytes.extend_from_slice(&0u16.to_le_bytes()); // num_colors
    file_bytes.push(1u8); // pixel_width = 1
    file_bytes.push(1u8); // pixel_height = 1
    file_bytes.extend_from_slice(&0i16.to_le_bytes()); // grid_x
    file_bytes.extend_from_slice(&0i16.to_le_bytes()); // grid_y
    file_bytes.extend_from_slice(&(fw as u16).to_le_bytes()); // grid_width
    file_bytes.extend_from_slice(&(fh as u16).to_le_bytes()); // grid_height
    file_bytes.extend_from_slice(&[0u8; 84]); // future reserved
    debug_assert_eq!(file_bytes.len(), 128);

    for fb in frame_blobs {
        file_bytes.extend_from_slice(&fb);
    }
    file_bytes
}

fn wrap_ase_chunk(chunk_type: u16, payload: &[u8]) -> Vec<u8> {
    let chunk_size = (6 + payload.len()) as u32;
    let mut out = Vec::with_capacity(chunk_size as usize);
    out.extend_from_slice(&chunk_size.to_le_bytes());
    out.extend_from_slice(&chunk_type.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn push_ase_string(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    buf.extend_from_slice(bytes);
}

/// Parses and validates the 128-byte header, `0xF1FA` frames, and `0x2018` Frame Tags of a `.aseprite` file.
pub fn inspect_aseprite_header_and_tags(bytes: &[u8]) -> Result<AsepriteHeaderSummary, String> {
    if bytes.len() < 128 {
        return Err("Buffer shorter than 128-byte Aseprite header".to_string());
    }
    let file_size = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let magic = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if magic != 0xA5E0 {
        return Err(format!("Invalid Aseprite magic: {magic:#06x}"));
    }
    let frame_count = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
    let width = u16::from_le_bytes(bytes[8..10].try_into().unwrap());
    let height = u16::from_le_bytes(bytes[10..12].try_into().unwrap());
    let color_depth = u16::from_le_bytes(bytes[12..14].try_into().unwrap());

    let mut tag_names = Vec::new();
    let mut cursor = 128usize;
    for _ in 0..frame_count {
        if cursor + 16 > bytes.len() {
            return Err("Truncated Aseprite frame header".to_string());
        }
        let frame_len = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap()) as usize;
        let f_magic = u16::from_le_bytes(bytes[cursor + 4..cursor + 6].try_into().unwrap());
        if f_magic != 0xF1FA {
            return Err(format!("Invalid frame magic: {f_magic:#06x}"));
        }
        let old_chunks = u16::from_le_bytes(bytes[cursor + 6..cursor + 8].try_into().unwrap());
        let new_chunks = u32::from_le_bytes(bytes[cursor + 12..cursor + 16].try_into().unwrap());
        let chunk_count = if new_chunks != 0 {
            new_chunks as usize
        } else {
            old_chunks as usize
        };

        let mut c_cur = cursor + 16;
        for _ in 0..chunk_count {
            if c_cur + 6 > bytes.len() {
                return Err("Truncated chunk header".to_string());
            }
            let c_size = u32::from_le_bytes(bytes[c_cur..c_cur + 4].try_into().unwrap()) as usize;
            let c_type = u16::from_le_bytes(bytes[c_cur + 4..c_cur + 6].try_into().unwrap());
            if c_type == 0x2018 && c_size >= 16 {
                let payload = &bytes[c_cur + 6..c_cur + c_size];
                let num_tags = u16::from_le_bytes(payload[0..2].try_into().unwrap()) as usize;
                let mut t_cur = 10usize;
                for _ in 0..num_tags {
                    if t_cur + 19 > payload.len() {
                        break;
                    }
                    let from = u16::from_le_bytes(payload[t_cur..t_cur + 2].try_into().unwrap());
                    let to = u16::from_le_bytes(payload[t_cur + 2..t_cur + 4].try_into().unwrap());
                    let str_len =
                        u16::from_le_bytes(payload[t_cur + 17..t_cur + 19].try_into().unwrap())
                            as usize;
                    let name =
                        String::from_utf8_lossy(&payload[t_cur + 19..t_cur + 19 + str_len])
                            .into_owned();
                    tag_names.push((name, from, to));
                    t_cur += 19 + str_len;
                }
            }
            c_cur += c_size;
        }
        cursor += frame_len;
    }

    Ok(AsepriteHeaderSummary {
        file_size,
        magic,
        frame_count,
        width,
        height,
        color_depth,
        tag_names,
    })
}

/// Generates a Tiled `1.10` `.tsx` XML tileset file with `<animation>` tags per animation row.
pub fn build_tiled_tsx_xml(
    name: &str,
    sheet_filename: &str,
    img_w: u32,
    img_h: u32,
    meta: &SpritesheetMeta,
    fps: f32,
) -> String {
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    let cols = meta.columns.max(1);
    let rows = (meta.rows.len() as u32).max(1);
    let tilecount = cols * rows;
    let duration_ms = (1000.0 / fps.clamp(1.0, 60.0)).round() as u32;
    let safe_name = name.replace('"', "&quot;").replace('&', "&amp;");

    let mut out = String::new();
    let _ = writeln!(out, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
    let _ = writeln!(
        out,
        "<tileset version=\"1.10\" tiledversion=\"1.10.2\" name=\"{safe_name}\" tilewidth=\"{fw}\" tileheight=\"{fh}\" tilecount=\"{tilecount}\" columns=\"{cols}\">"
    );
    let _ = writeln!(
        out,
        " <image source=\"{sheet_filename}\" width=\"{img_w}\" height=\"{img_h}\"/>"
    );
    for (r_idx, row) in meta.rows.iter().enumerate() {
        if row.frame_count > 1 {
            let base_id = (r_idx as u32) * cols;
            let _ = writeln!(out, " <tile id=\"{base_id}\" type=\"{}\">", row.name);
            let _ = writeln!(out, "  <animation>");
            for c in 0..row.frame_count {
                let tid = base_id + c;
                let _ = writeln!(
                    out,
                    "   <frame tileid=\"{tid}\" duration=\"{duration_ms}\"/>"
                );
            }
            let _ = writeln!(out, "  </animation>");
            let _ = writeln!(out, " </tile>");
        }
    }
    let _ = writeln!(out, "</tileset>");
    out
}

/// Builds a TexturePacker JSON-Hash descriptor (`frames` + `animations` + `meta`).
pub fn build_texture_packer_json(
    sheet_filename: &str,
    img_w: u32,
    img_h: u32,
    meta: &SpritesheetMeta,
) -> serde_json::Value {
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    let mut frames_map = serde_json::Map::new();
    let mut anims_map = serde_json::Map::new();

    for (r_idx, row) in meta.rows.iter().enumerate() {
        let mut clip_keys = Vec::new();
        for c_idx in 0..row.frame_count.max(1) {
            let key = row
                .frames
                .get(c_idx as usize)
                .cloned()
                .unwrap_or_else(|| format!("{}_{c_idx:02}", row.name));
            let x = c_idx * fw;
            let y = (r_idx as u32) * fh;
            let sockets = row.sockets.get(c_idx as usize).cloned().unwrap_or_default();
            frames_map.insert(
                key.clone(),
                serde_json::json!({
                    "frame": { "x": x, "y": y, "w": fw, "h": fh },
                    "rotated": false,
                    "trimmed": false,
                    "spriteSourceSize": { "x": 0, "y": 0, "w": fw, "h": fh },
                    "sourceSize": { "w": fw, "h": fh },
                    "pivot": { "x": 0.5, "y": 1.0 },
                    "sockets": sockets,
                }),
            );
            clip_keys.push(serde_json::Value::String(key));
        }
        anims_map.insert(row.name.clone(), serde_json::Value::Array(clip_keys));
    }

    serde_json::json!({
        "frames": frames_map,
        "animations": anims_map,
        "meta": {
            "app": "https://github.com/assetwright",
            "version": "0.2.0",
            "image": sheet_filename,
            "format": "RGBA8888",
            "size": { "w": img_w, "h": img_h },
            "scale": "1",
            "nine_slice_margins": meta.nine_slice_margins,
        }
    })
}

/// Generates a Unity `TextureImporter` `.png.meta` YAML with pre-sliced bottom-left `SpriteSheet` rects.
pub fn build_unity_png_meta(slug: &str, img_h: u32, meta: &SpritesheetMeta) -> String {
    let fw = meta.frame_width.max(1);
    let fh = meta.frame_height.max(1);
    let guid_hex = deterministic_hex_guid(slug);

    let mut out = String::new();
    let _ = writeln!(out, "fileFormatVersion: 2");
    let _ = writeln!(out, "guid: {guid_hex}");
    let _ = writeln!(out, "TextureImporter:");
    let _ = writeln!(out, "  spriteMode: 2");
    let _ = writeln!(out, "  spritePixelsToUnits: {fh}");
    let _ = writeln!(out, "  filterMode: 0");
    let _ = writeln!(out, "  alphaIsTransparency: 1");
    let _ = writeln!(out, "  spriteSheet:");
    let _ = writeln!(out, "    serializedVersion: 2");
    let _ = writeln!(out, "    sprites:");

    for (r_idx, row) in meta.rows.iter().enumerate() {
        for c_idx in 0..row.frame_count.max(1) {
            let s_name = format!("{slug}_{}_{c_idx:02}", row.name);
            let x = c_idx * fw;
            let top_y = (r_idx as u32) * fh;
            // Unity SpriteSheet rect uses bottom-left Y origin!
            let unity_y = img_h.saturating_sub(top_y + fh);
            let _ = writeln!(out, "    - serializedVersion: 2");
            let _ = writeln!(out, "      name: {s_name}");
            let _ = writeln!(out, "      rect:");
            let _ = writeln!(out, "        serializedVersion: 2");
            let _ = writeln!(out, "        x: {x}");
            let _ = writeln!(out, "        y: {unity_y}");
            let _ = writeln!(out, "        width: {fw}");
            let _ = writeln!(out, "        height: {fh}");
            let _ = writeln!(out, "      alignment: 7");
            let _ = writeln!(out, "      pivot: {{x: 0.5, y: 0}}");
        }
    }
    out
}

fn deterministic_hex_guid(seed_str: &str) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for b in seed_str.bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= u64::from(b.rotate_left(3));
        h2 = h2.wrapping_mul(0x100000001b3);
    }
    format!("{h1:016x}{h2:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::SpritesheetRowMeta;

    #[test]
    fn test_aseprite_binary_roundtrip_header_and_frame_tags() {
        let mut img = RgbaImage::new(32 * 4, 32 * 2);
        img.put_pixel(5, 5, image::Rgba([255, 80, 40, 255]));
        let meta = SpritesheetMeta {
            frame_width: 32,
            frame_height: 32,
            columns: 4,
            camera_mode: "side".to_string(),
            nine_slice_margins: None,
            rows: vec![
                SpritesheetRowMeta {
                    name: "walk".to_string(),
                    frame_count: 4,
                    frames: Vec::new(),
                    sockets: Vec::new(),
                },
                SpritesheetRowMeta {
                    name: "slash".to_string(),
                    frame_count: 3,
                    frames: Vec::new(),
                    sockets: Vec::new(),
                },
            ],
        };

        let bytes = encode_aseprite_binary(&img, &meta, 10.0);
        let summary = inspect_aseprite_header_and_tags(&bytes).expect("valid .aseprite binary");
        assert_eq!(summary.magic, 0xA5E0);
        assert_eq!(summary.file_size as usize, bytes.len());
        assert_eq!(summary.frame_count, 7);
        assert_eq!(summary.width, 32);
        assert_eq!(summary.height, 32);
        assert_eq!(summary.color_depth, 32);
        assert_eq!(
            summary.tag_names,
            vec![("walk".to_string(), 0, 3), ("slash".to_string(), 4, 6)]
        );
    }
}
