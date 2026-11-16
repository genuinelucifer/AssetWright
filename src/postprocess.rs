//! Pure-Rust 2D sprite post-processing (`sprite_isolate` / `pixel_art_fx` prototype):
//! - Perceptual **Oklab** color conversion, K-means palette extraction, and palette snapping
//!   (*Endesga 32*, *Sweetie 16*, *PICO-8*, *GameBoy 4*, custom `#RRGGBB` hex lists).
//! - Grid-aware pixel-art downsampling, hard alpha thresholding, halo decontamination,
//!   and `1px` silhouette outline generation (`Dark1px` / `AdaptiveDark1px`).
//! - Alpha bounding-box isolation & centered square RGBA framing.

use std::fs;
use std::path::Path;

use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::state::{SpritesheetMeta, SpritesheetRowMeta};

/// Outline style applied around opaque sprite silhouettes per grid cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OutlineMode {
    #[default]
    None,
    /// Crisp `#141218` dark `1px` 4-connected pixel outline.
    Dark1px,
    /// Darkened (`35%` luminance) neighbor-tinted `1px` outline.
    AdaptiveDark1px,
}

impl OutlineMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "No Outline",
            Self::Dark1px => "1px Dark Outline",
            Self::AdaptiveDark1px => "1px Adaptive Outline",
        }
    }
}

/// Built-in and dynamic color palette quantization modes in perceptual Oklab space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PalettePreset {
    #[default]
    FullColor,
    Endesga32,
    Sweetie16,
    Pico8,
    GameBoy4,
    /// Adaptive 16-color palette fitted via deterministic K-means in Oklab space.
    OklabAuto16,
    /// Adaptive 32-color palette fitted via deterministic K-means in Oklab space.
    OklabAuto32,
    /// Explicit list of `#RRGGBB` hex colors (also used by Phase 5 AI Art Director Style Bibles).
    CustomHex(Vec<String>),
}

impl PalettePreset {
    pub fn label(&self) -> &'static str {
        match self {
            Self::FullColor => "Full Color (RGBA)",
            Self::Endesga32 => "Endesga 32",
            Self::Sweetie16 => "Sweetie 16",
            Self::Pico8 => "PICO-8 (16)",
            Self::GameBoy4 => "Retro DMG (4)",
            Self::OklabAuto16 => "Auto Oklab (16)",
            Self::OklabAuto32 => "Auto Oklab (32)",
            Self::CustomHex(_) => "Project Style Palette",
        }
    }
}

/// Configurable post-processing settings for crisp 2D pixel art & stylized sprites.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PixelArtConfig {
    pub enabled: bool,
    /// Target per-frame pixel resolution (`0` keeps Blender's rendered `frame_size`).
    pub target_frame_px: u32,
    /// Alpha cutoff (`1..=254`) turning soft anti-aliased edges into crisp `0` or `255` alpha.
    pub alpha_threshold: u8,
    pub palette: PalettePreset,
    pub outline: OutlineMode,
}

impl Default for PixelArtConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            target_frame_px: 64,
            alpha_threshold: 112,
            palette: PalettePreset::FullColor,
            outline: OutlineMode::None,
        }
    }
}

/// Applies cell-aware pixel-art post-processing across a packed `cols × rows` spritesheet
/// (or a `1 × 1` single sprite/icon), returning the transformed [`RgbaImage`] and updated cell dimensions.
pub fn apply_pixel_art_to_sheet(
    sheet: &RgbaImage,
    cols: u32,
    rows: u32,
    cfg: &PixelArtConfig,
) -> (RgbaImage, u32, u32) {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let src_cell_w = (sheet.width() / cols).max(1);
    let src_cell_h = (sheet.height() / rows).max(1);

    if !cfg.enabled {
        return (sheet.clone(), src_cell_w, src_cell_h);
    }

    let dst_cell_w = if cfg.target_frame_px >= 8 {
        cfg.target_frame_px
    } else {
        src_cell_w
    };
    let dst_cell_h = if cfg.target_frame_px >= 8 {
        ((src_cell_h as f32 / src_cell_w as f32) * dst_cell_w as f32)
            .round()
            .max(8.0) as u32
    } else {
        src_cell_h
    };

    // Step 1: Resample each cell independently so neighboring cells never bleed into each other
    let mut out = if (dst_cell_w, dst_cell_h) != (src_cell_w, src_cell_h) {
        let mut packed = RgbaImage::new(dst_cell_w * cols, dst_cell_h * rows);
        for r in 0..rows {
            for c in 0..cols {
                let sub = imageops::crop_imm(
                    sheet,
                    c * src_cell_w,
                    r * src_cell_h,
                    src_cell_w,
                    src_cell_h,
                )
                .to_image();
                let clean_sub = decontaminate_alpha_halo(&sub);
                let resized = imageops::resize(
                    &clean_sub,
                    dst_cell_w,
                    dst_cell_h,
                    imageops::FilterType::Triangle,
                );
                imageops::replace(
                    &mut packed,
                    &resized,
                    (c * dst_cell_w) as i64,
                    (r * dst_cell_h) as i64,
                );
            }
        }
        packed
    } else {
        decontaminate_alpha_halo(sheet)
    };

    // Step 2: Hard alpha threshold for crisp pixel silhouettes
    let cutoff = cfg.alpha_threshold.max(1);
    for px in out.pixels_mut() {
        if px[3] < cutoff {
            *px = Rgba([0, 0, 0, 0]);
        } else {
            px[3] = 255;
        }
    }

    // Step 3: Perceptual Oklab palette quantization across opaque pixels
    if let Some(rgb_palette) = resolve_palette(&cfg.palette, &out)
        && !rgb_palette.is_empty()
    {
        let lab_palette: Vec<[f32; 3]> = rgb_palette.iter().map(|&rgb| srgb_to_oklab(rgb)).collect();
        for px in out.pixels_mut() {
            if px[3] > 0 {
                let target_lab = srgb_to_oklab([px[0], px[1], px[2]]);
                let best_idx = nearest_oklab_index(target_lab, &lab_palette);
                let [r, g, b] = rgb_palette[best_idx];
                *px = Rgba([r, g, b, 255]);
            }
        }
    }

    // Step 4: Cell-bounded 1px pixel outline
    if cfg.outline != OutlineMode::None {
        apply_cell_bounded_outline(&mut out, cols, rows, dst_cell_w, dst_cell_h, cfg.outline);
    }

    (out, dst_cell_w, dst_cell_h)
}

/// Crops `img` to its non-transparent bounding box (`alpha > min_alpha`), adds `padding`
/// transparent pixels around it, and centers it onto a square RGBA canvas.
pub fn isolate_alpha_bbox_and_square(img: &RgbaImage, min_alpha: u8, padding: u32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;

    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y)[3] > min_alpha {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }

    if !found {
        let side = w.max(h).max(1);
        return RgbaImage::new(side, side);
    }

    let crop_w = max_x - min_x + 1;
    let crop_h = max_y - min_y + 1;
    let cropped = imageops::crop_imm(img, min_x, min_y, crop_w, crop_h).to_image();

    let side = (crop_w.max(crop_h) + padding.saturating_mul(2)).max(1);
    let mut square = RgbaImage::new(side, side);
    let ox = ((side - crop_w) / 2) as i64;
    let oy = ((side - crop_h) / 2) as i64;
    imageops::replace(&mut square, &cropped, ox, oy);
    square
}

/// Propagates nearest opaque RGB colors into semi-transparent border pixels so bilinear/triangle
/// downsampling never blends `#D3D3D3` or black background halos into sprite edges.
pub fn decontaminate_alpha_halo(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = img.clone();
    for y in 0..h {
        for x in 0..w {
            let p = *img.get_pixel(x, y);
            if p[3] > 0 && p[3] < 235 {
                let mut sum_r = 0u32;
                let mut sum_g = 0u32;
                let mut sum_b = 0u32;
                let mut count = 0u32;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(h.saturating_sub(1));
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w.saturating_sub(1));
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let np = *img.get_pixel(nx, ny);
                        if np[3] >= 235 {
                            sum_r += np[0] as u32;
                            sum_g += np[1] as u32;
                            sum_b += np[2] as u32;
                            count += 1;
                        }
                    }
                }
                if count > 0 {
                    out.put_pixel(
                        x,
                        y,
                        Rgba([
                            (sum_r / count) as u8,
                            (sum_g / count) as u8,
                            (sum_b / count) as u8,
                            p[3],
                        ]),
                    );
                }
            }
        }
    }
    out
}

fn apply_cell_bounded_outline(
    sheet: &mut RgbaImage,
    cols: u32,
    rows: u32,
    cell_w: u32,
    cell_h: u32,
    mode: OutlineMode,
) {
    let snapshot = sheet.clone();
    for r in 0..rows {
        let cy0 = r * cell_h;
        let cy1 = cy0 + cell_h;
        for c in 0..cols {
            let cx0 = c * cell_w;
            let cx1 = cx0 + cell_w;

            for y in cy0..cy1 {
                for x in cx0..cx1 {
                    if snapshot.get_pixel(x, y)[3] > 0 {
                        continue;
                    }
                    let mut neighbor_rgb: Option<[u8; 3]> = None;
                    for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= cx0 as i32
                            && nx < cx1 as i32
                            && ny >= cy0 as i32
                            && ny < cy1 as i32
                        {
                            let np = *snapshot.get_pixel(nx as u32, ny as u32);
                            if np[3] > 0 {
                                neighbor_rgb = Some([np[0], np[1], np[2]]);
                                break;
                            }
                        }
                    }

                    if let Some([nr, ng, nb]) = neighbor_rgb {
                        let outline_px = match mode {
                            OutlineMode::None => continue,
                            OutlineMode::Dark1px => Rgba([20, 18, 24, 255]),
                            OutlineMode::AdaptiveDark1px => Rgba([
                                ((nr as u16 * 35) / 100) as u8,
                                ((ng as u16 * 35) / 100) as u8,
                                ((nb as u16 * 40) / 100) as u8,
                                255,
                            ]),
                        };
                        sheet.put_pixel(x, y, outline_px);
                    }
                }
            }
        }
    }
}

/// Parses `#RRGGBB` or `RRGGBB` strings into `[r, g, b]`.
pub fn parse_hex_color(hex: &str) -> Option<[u8; 3]> {
    let s = hex.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r, g, b])
}

fn resolve_palette(preset: &PalettePreset, img: &RgbaImage) -> Option<Vec<[u8; 3]>> {
    let hex_slice: &[&str] = match preset {
        PalettePreset::FullColor => return None,
        PalettePreset::Endesga32 => &[
            "be4a2f", "d77643", "ead4aa", "e4a672", "b86f50", "733e39", "3e2731", "a22633",
            "e43b44", "f77622", "feae34", "fee761", "63c74d", "3e8948", "265c42", "193c3e",
            "124e89", "0099db", "2ce8f5", "ffffff", "c0cbdc", "8b9bb4", "5a6988", "3a4466",
            "262b44", "181425", "ff0044", "68386c", "b55088", "f6757a", "e8b796", "c28569",
        ],
        PalettePreset::Sweetie16 => &[
            "1a1c2c", "5d275d", "b13e53", "ef7d57", "ffcd75", "a7f070", "38b764", "257179",
            "29366f", "3b5dc9", "41a6f6", "73eff7", "f4f4f4", "94b0c2", "566c86", "333c57",
        ],
        PalettePreset::Pico8 => &[
            "000000", "1d2b53", "7e2553", "008751", "ab5236", "5f574f", "c2c3c7", "fff1e8",
            "ff004d", "ffa300", "ffec27", "00e436", "29adff", "83769c", "ff77a8", "ffccaa",
        ],
        PalettePreset::GameBoy4 => &["0f380f", "306230", "8bac0f", "9bbc0f"],
        PalettePreset::OklabAuto16 => return Some(extract_oklab_kmeans_palette(img, 16)),
        PalettePreset::OklabAuto32 => return Some(extract_oklab_kmeans_palette(img, 32)),
        PalettePreset::CustomHex(list) => {
            let parsed: Vec<[u8; 3]> = list.iter().filter_map(|h| parse_hex_color(h)).collect();
            return (!parsed.is_empty()).then_some(parsed);
        }
    };

    Some(
        hex_slice
            .iter()
            .filter_map(|h| parse_hex_color(h))
            .collect(),
    )
}

/// Deterministic K-means palette extraction in perceptual Oklab space over opaque pixels.
pub fn extract_oklab_kmeans_palette(img: &RgbaImage, k: usize) -> Vec<[u8; 3]> {
    let mut samples: Vec<[f32; 3]> = Vec::new();
    let step = ((img.width() as usize * img.height() as usize) / 4096).max(1);
    for (idx, px) in img.pixels().enumerate() {
        if idx % step == 0 && px[3] > 0 {
            samples.push(srgb_to_oklab([px[0], px[1], px[2]]));
        }
    }
    if samples.is_empty() {
        return vec![[255, 255, 255]];
    }

    let k = k.max(1).min(samples.len());
    let mut centroids: Vec<[f32; 3]> = (0..k)
        .map(|i| samples[(i * samples.len()) / k])
        .collect();

    for _iter in 0..8 {
        let mut sums = vec![[0.0f32; 3]; k];
        let mut counts = vec![0usize; k];
        for &lab in &samples {
            let best = nearest_oklab_index(lab, &centroids);
            sums[best][0] += lab[0];
            sums[best][1] += lab[1];
            sums[best][2] += lab[2];
            counts[best] += 1;
        }
        for ci in 0..k {
            if counts[ci] > 0 {
                let inv = 1.0 / (counts[ci] as f32);
                centroids[ci] = [sums[ci][0] * inv, sums[ci][1] * inv, sums[ci][2] * inv];
            }
        }
    }

    centroids.into_iter().map(oklab_to_srgb).collect()
}

fn nearest_oklab_index(target: [f32; 3], palette: &[[f32; 3]]) -> usize {
    let mut best_idx = 0usize;
    let mut best_d2 = f32::MAX;
    for (idx, c) in palette.iter().enumerate() {
        let dl = target[0] - c[0];
        let da = target[1] - c[1];
        let db = target[2] - c[2];
        let d2 = dl * dl + da * da + db * db;
        if d2 < best_d2 {
            best_d2 = d2;
            best_idx = idx;
        }
    }
    best_idx
}

fn srgb_to_linear(c: u8) -> f32 {
    let x = (c as f32) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Converts sRGB `[r, g, b]` (`0..=255`) into Björn Ottosson's perceptual Oklab `[L, a, b]`.
pub fn srgb_to_oklab([r, g, b]: [u8; 3]) -> [f32; 3] {
    let lr = srgb_to_linear(r);
    let lg = srgb_to_linear(g);
    let lb = srgb_to_linear(b);

    let l = (0.41222146 * lr + 0.53633255 * lg + 0.051445995 * lb).cbrt();
    let m = (0.2119035 * lr + 0.6806995 * lg + 0.10739696 * lb).cbrt();
    let s = (0.08830246 * lr + 0.28171885 * lg + 0.6299787 * lb).cbrt();

    [
        0.21045426 * l + 0.7936178 * m - 0.004072047 * s,
        1.9779985 * l - 2.4285922 * m + 0.4505937 * s,
        0.025904037 * l + 0.78277177 * m - 0.80867577 * s,
    ]
}

/// Converts Oklab `[L, a, b]` back into clamped sRGB `[r, g, b]`.
pub fn oklab_to_srgb([l_ok, a_ok, b_ok]: [f32; 3]) -> [u8; 3] {
    let l_ = l_ok + 0.39633778 * a_ok + 0.21580376 * b_ok;
    let m_ = l_ok - 0.105561346 * a_ok - 0.06385417 * b_ok;
    let s_ = l_ok - 0.08948418 * a_ok - 1.2914855 * b_ok;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let lr = 4.0767417 * l - 3.3077116 * m + 0.23096994 * s;
    let lg = -1.268438 * l + 2.6097574 * m - 0.34131938 * s;
    let lb = -0.0041960863 * l - 0.7034186 * m + 1.7076147 * s;

    [linear_to_srgb(lr), linear_to_srgb(lg), linear_to_srgb(lb)]
}

/// Exports `icon_256.png`, `icon_128.png`, `icon_64.png`, and `icon_32.png` inside `out_dir/icons/`
/// and packs a `4×1` showcase sheet (`256px` cells) for side-by-side multi-resolution UI inspection.
pub fn build_icon_size_strip(
    isolated_rgba: &RgbaImage,
    out_dir: &Path,
) -> Result<(RgbaImage, SpritesheetMeta), String> {
    let icons_dir = out_dir.join("icons");
    fs::create_dir_all(&icons_dir)
        .map_err(|e| format!("Failed creating icons dir '{}': {e}", icons_dir.display()))?;

    let clean = decontaminate_alpha_halo(&isolate_alpha_bbox_and_square(isolated_rgba, 8, 12));
    let sizes = [256u32, 128, 64, 32];
    let cell = 256u32;
    let mut strip = RgbaImage::new(cell * (sizes.len() as u32), cell);
    let mut names = Vec::with_capacity(sizes.len());

    for (idx, &sz) in sizes.iter().enumerate() {
        let resized = imageops::resize(&clean, sz, sz, imageops::FilterType::Lanczos3);
        let out_file = icons_dir.join(format!("icon_{sz}.png"));
        resized
            .save(&out_file)
            .map_err(|e| format!("Failed saving '{}': {e}", out_file.display()))?;

        // Preview each icon upscaled with Nearest inside its `256x256` cell so pixel readability is obvious
        let preview = imageops::resize(&resized, cell, cell, imageops::FilterType::Nearest);
        imageops::replace(&mut strip, &preview, (idx as u32 * cell) as i64, 0);
        names.push(format!("icon_{sz}"));
    }

    let meta = SpritesheetMeta {
        frame_width: cell,
        frame_height: cell,
        columns: sizes.len() as u32,
        camera_mode: "icon_pack".to_string(),
        nine_slice_margins: None,
        rows: vec![SpritesheetRowMeta {
            name: "icons".to_string(),
            frame_count: sizes.len() as u32,
            frames: names,
            sockets: Vec::new(),
        }],
    };
    Ok((strip, meta))
}

/// Synthesizes a `4×4` **16-Tile Corner/Edge Autotile Sheet** (`tile_00`..`tile_15`) from a seamless
/// base texture (`base_tile`), carving organic noisy transitions along unconnected NSEW edges
/// (bitmask: `bit0=N, bit1=E, bit2=S, bit3=W`, where `15` = solid interior center tile).
pub fn build_16_tile_autotile_sheet(
    base_tile: &RgbaImage,
    tile_px: u32,
) -> (RgbaImage, SpritesheetMeta) {
    let tp = tile_px.clamp(16, 512);
    let base = imageops::resize(base_tile, tp, tp, imageops::FilterType::Lanczos3);
    let cols = 4u32;
    let rows = 4u32;
    let mut atlas = RgbaImage::new(tp * cols, tp * rows);
    let border_band = (tp as f32 * 0.22).max(3.0);

    let mut row_metas = Vec::with_capacity(rows as usize);
    for r in 0..rows {
        let mut frame_names = Vec::with_capacity(cols as usize);
        for c in 0..cols {
            let mask = r * cols + c; // 0..16 NSEW connectivity bitmask
            let has_n = (mask & 1) != 0;
            let has_e = (mask & 2) != 0;
            let has_s = (mask & 4) != 0;
            let has_w = (mask & 8) != 0;

            let mut cell_img = base.clone();
            for y in 0..tp {
                for x in 0..tp {
                    let mut min_edge_dist = f32::MAX;
                    if !has_n {
                        min_edge_dist = min_edge_dist.min(y as f32);
                    }
                    if !has_s {
                        min_edge_dist = min_edge_dist.min((tp - 1 - y) as f32);
                    }
                    if !has_w {
                        min_edge_dist = min_edge_dist.min(x as f32);
                    }
                    if !has_e {
                        min_edge_dist = min_edge_dist.min((tp - 1 - x) as f32);
                    }

                    if min_edge_dist < border_band {
                        let jitter = tile_edge_noise(x, y, tp) * (border_band * 0.45);
                        let effective = min_edge_dist - jitter;
                        if effective < border_band * 0.35 {
                            cell_img.put_pixel(x, y, Rgba([0, 0, 0, 0]));
                        } else if effective < border_band * 0.62 {
                            // Subtle darkened rim along exposed terrain edge
                            let orig = *cell_img.get_pixel(x, y);
                            cell_img.put_pixel(
                                x,
                                y,
                                Rgba([
                                    ((orig[0] as u16 * 58) / 100) as u8,
                                    ((orig[1] as u16 * 58) / 100) as u8,
                                    ((orig[2] as u16 * 62) / 100) as u8,
                                    255,
                                ]),
                            );
                        }
                    }
                }
            }

            imageops::replace(&mut atlas, &cell_img, (c * tp) as i64, (r * tp) as i64);
            frame_names.push(format!("tile_{mask:02}"));
        }
        row_metas.push(SpritesheetRowMeta {
            name: format!("autotile_r{r}"),
            frame_count: cols,
            frames: frame_names,
            sockets: Vec::new(),
        });
    }

    let meta = SpritesheetMeta {
        frame_width: tp,
        frame_height: tp,
        columns: cols,
        camera_mode: "autotile_16".to_string(),
        nine_slice_margins: None,
        rows: row_metas,
    };
    (atlas, meta)
}

fn tile_edge_noise(x: u32, y: u32, period: u32) -> f32 {
    let wx = x % period.max(1);
    let wy = y % period.max(1);
    let h = wx
        .wrapping_mul(374761393)
        .wrapping_add(wy.wrapping_mul(668265263));
    let h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0 - 0.35
}

/// Decomposes/builds 4 horizontal-loopable depth layers (`0_sky`, `1_far`, `2_mid`, `3_near`)
/// inside `out_dir/layers/` and packs a `1×4` stacked sheet for live parallax scroll previewing.
pub fn build_parallax_layers_from_vista(
    vista: &RgbaImage,
    out_dir: &Path,
) -> Result<(RgbaImage, SpritesheetMeta), String> {
    let layers_dir = out_dir.join("layers");
    fs::create_dir_all(&layers_dir)
        .map_err(|e| format!("Failed creating '{}': {e}", layers_dir.display()))?;

    let lw = 512u32;
    let lh = 256u32;
    let base = make_horizontal_seamless(&imageops::resize(
        vista,
        lw,
        lh,
        imageops::FilterType::Lanczos3,
    ));

    let layer_names = ["0_sky", "1_far_vista", "2_midground", "3_foreground"];
    let mut stacked = RgbaImage::new(lw, lh * 4);
    let mut rows_meta = Vec::with_capacity(4);

    for (idx, lname) in layer_names.iter().enumerate() {
        let mut layer = RgbaImage::new(lw, lh);
        for y in 0..lh {
            let yn = y as f32 / lh as f32;
            for x in 0..lw {
                let xn = x as f32 / lw as f32;
                let src = *base.get_pixel(x, y);
                let px = match idx {
                    0 => {
                        // Opaque atmospheric sky gradient blended with upper vista palette
                        let top = *base.get_pixel(x, (y / 2).min(lh - 1));
                        Rgba([
                            ((top[0] as f32 * 0.85 + 38.0).min(255.0)) as u8,
                            ((top[1] as f32 * 0.88 + 42.0).min(255.0)) as u8,
                            ((top[2] as f32 * 0.92 + 56.0).min(255.0)) as u8,
                            255,
                        ])
                    }
                    1 => {
                        // Far horizon ridge (`yn > 0.36 + ridge_wave`) with atmospheric haze
                        let ridge = 0.38
                            + 0.08 * (xn * std::f32::consts::TAU * 2.0).sin()
                            + 0.04 * (xn * std::f32::consts::TAU * 5.0).cos();
                        if yn >= ridge {
                            Rgba([
                                ((src[0] as u16 * 70 + 70 * 30) / 100) as u8,
                                ((src[1] as u16 * 72 + 82 * 28) / 100) as u8,
                                ((src[2] as u16 * 78 + 110 * 22) / 100) as u8,
                                255,
                            ])
                        } else {
                            Rgba([0, 0, 0, 0])
                        }
                    }
                    2 => {
                        // Midground structures (`yn >= 0.54 + wave`)
                        let silhouette = 0.56
                            + 0.09 * (xn * std::f32::consts::TAU * 3.0 + 1.1).sin()
                            + 0.04 * (xn * std::f32::consts::TAU * 7.0).sin();
                        if yn >= silhouette {
                            Rgba([src[0], src[1], src[2], 255])
                        } else {
                            Rgba([0, 0, 0, 0])
                        }
                    }
                    _ => {
                        // Near foreground silhouette (`yn >= 0.76 + detail`) darkened for contrast
                        let fg = 0.77
                            + 0.06 * (xn * std::f32::consts::TAU * 4.0 + 2.2).cos()
                            + 0.03 * (xn * std::f32::consts::TAU * 9.0).sin();
                        if yn >= fg {
                            Rgba([
                                ((src[0] as u16 * 52) / 100) as u8,
                                ((src[1] as u16 * 52) / 100) as u8,
                                ((src[2] as u16 * 58) / 100) as u8,
                                255,
                            ])
                        } else {
                            Rgba([0, 0, 0, 0])
                        }
                    }
                };
                layer.put_pixel(x, y, px);
            }
        }

        let file_path = layers_dir.join(format!("{lname}.png"));
        layer
            .save(&file_path)
            .map_err(|e| format!("Failed saving parallax layer '{}': {e}", file_path.display()))?;
        imageops::replace(&mut stacked, &layer, 0, (idx as u32 * lh) as i64);
        rows_meta.push(SpritesheetRowMeta {
            name: (*lname).to_string(),
            frame_count: 1,
            frames: vec![(*lname).to_string()],
            sockets: Vec::new(),
        });
    }

    let meta = SpritesheetMeta {
        frame_width: lw,
        frame_height: lh,
        columns: 1,
        camera_mode: "parallax_4".to_string(),
        nine_slice_margins: None,
        rows: rows_meta,
    };
    Ok((stacked, meta))
}

fn make_horizontal_seamless(img: &RgbaImage) -> RgbaImage {
    let (w, h) = img.dimensions();
    let blend_w = (w / 8).max(2);
    let mut out = img.clone();
    for y in 0..h {
        for bx in 0..blend_w {
            let t = bx as f32 / blend_w as f32;
            let left = *img.get_pixel(bx, y);
            let right = *img.get_pixel(w - blend_w + bx, y);
            let mixed = Rgba([
                (left[0] as f32 * t + right[0] as f32 * (1.0 - t)).round() as u8,
                (left[1] as f32 * t + right[1] as f32 * (1.0 - t)).round() as u8,
                (left[2] as f32 * t + right[2] as f32 * (1.0 - t)).round() as u8,
                left[3].max(right[3]),
            ]);
            out.put_pixel(bx, y, mixed);
        }
    }
    out
}

/// Automatically detects 9-slice (`[left, right, top, bottom]`) pixel margins on an isolated
/// rectangular UI panel/frame by measuring column-to-column and row-to-row L1 stability around
/// the center stretch band.
pub fn detect_nine_slice_margins(ui_img: &RgbaImage) -> [u32; 4] {
    let (w, h) = ui_img.dimensions();
    if w < 12 || h < 12 {
        let m = (w.min(h) / 4).max(1);
        return [m, m, m, m];
    }

    let mid_x = w / 2;
    let mid_y = h / 2;

    let col_diff = |x_a: u32, x_b: u32| -> f32 {
        let mut total = 0u64;
        for y in 0..h {
            let pa = ui_img.get_pixel(x_a, y);
            let pb = ui_img.get_pixel(x_b, y);
            for ch in 0..4 {
                total += (pa[ch] as i32 - pb[ch] as i32).unsigned_abs() as u64;
            }
        }
        total as f32 / (h as f32 * 4.0)
    };

    let row_diff = |y_a: u32, y_b: u32| -> f32 {
        let mut total = 0u64;
        for x in 0..w {
            let pa = ui_img.get_pixel(x, y_a);
            let pb = ui_img.get_pixel(x, y_b);
            for ch in 0..4 {
                total += (pa[ch] as i32 - pb[ch] as i32).unsigned_abs() as u64;
            }
        }
        total as f32 / (w as f32 * 4.0)
    };

    let tol = 6.0f32;
    let mut left_stretch = mid_x;
    while left_stretch > 2 && col_diff(left_stretch - 1, mid_x) <= tol {
        left_stretch -= 1;
    }
    let mut right_stretch = mid_x;
    while right_stretch + 2 < w && col_diff(right_stretch + 1, mid_x) <= tol {
        right_stretch += 1;
    }

    let mut top_stretch = mid_y;
    while top_stretch > 2 && row_diff(top_stretch - 1, mid_y) <= tol {
        top_stretch -= 1;
    }
    let mut bottom_stretch = mid_y;
    while bottom_stretch + 2 < h && row_diff(bottom_stretch + 1, mid_y) <= tol {
        bottom_stretch += 1;
    }

    let left = left_stretch.clamp(w / 12, (w * 2) / 5);
    let right = (w - 1 - right_stretch).clamp(w / 12, (w * 2) / 5);
    let top = top_stretch.clamp(h / 12, (h * 2) / 5);
    let bottom = (h - 1 - bottom_stretch).clamp(h / 12, (h * 2) / 5);
    [left, right, top, bottom]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oklab_roundtrip_and_sweetie16_quantization_with_outline() {
        let sample = [235u8, 125, 64];
        let round = oklab_to_srgb(srgb_to_oklab(sample));
        assert!((round[0] as i16 - sample[0] as i16).abs() <= 1);
        assert!((round[1] as i16 - sample[1] as i16).abs() <= 1);
        assert!((round[2] as i16 - sample[2] as i16).abs() <= 1);

        // Build a 2x1 sheet (128x64 -> two 64x64 cells) with an interior sprite square
        let mut sheet = RgbaImage::new(128, 64);
        for y in 16..48 {
            for x in 16..48 {
                sheet.put_pixel(x, y, Rgba([240, 128, 85, 255]));
            }
        }

        let cfg = PixelArtConfig {
            enabled: true,
            target_frame_px: 32,
            alpha_threshold: 120,
            palette: PalettePreset::Sweetie16,
            outline: OutlineMode::Dark1px,
        };

        let (processed, cw, ch) = apply_pixel_art_to_sheet(&sheet, 2, 1, &cfg);
        assert_eq!((cw, ch), (32, 32));
        assert_eq!(processed.dimensions(), (64, 32));

        // Center of cell 0 is opaque & snapped to Sweetie16; 1px outside `[8..24]` has dark outline `[20,18,24,255]`
        assert_eq!(processed.get_pixel(16, 16)[3], 255);
        assert_eq!(*processed.get_pixel(7, 16), Rgba([20, 18, 24, 255]));
        // Empty cell 1 remains completely transparent (zero bleed across cell boundary)
        assert_eq!(processed.get_pixel(48, 16)[3], 0);
    }

    #[test]
    fn test_isolate_alpha_bbox_and_square_centers_cleanly() {
        let mut raw = RgbaImage::new(100, 60);
        for y in 10..30 {
            for x in 20..30 {
                raw.put_pixel(x, y, Rgba([100, 200, 80, 255]));
            }
        }
        let sq = isolate_alpha_bbox_and_square(&raw, 10, 4);
        // bbox is 10x20 -> max_side 20 + 2*4 = 28x28
        assert_eq!(sq.dimensions(), (28, 28));
        assert_eq!(sq.get_pixel(14, 14)[3], 255);
        assert_eq!(sq.get_pixel(0, 0)[3], 0);
    }

    #[test]
    fn test_autotile_16_and_nine_slice_margin_detection() {
        let base = RgbaImage::from_pixel(64, 64, Rgba([95, 165, 75, 255]));
        let (sheet, meta) = build_16_tile_autotile_sheet(&base, 32);
        assert_eq!(sheet.dimensions(), (128, 128));
        assert_eq!(meta.columns, 4);
        assert_eq!(meta.rows.len(), 4);
        // Tile 15 (row 3, col 3 = all NSEW neighbors present) stays 100% solid in center & edges
        assert_eq!(sheet.get_pixel(3 * 32 + 16, 3 * 32 + 1), &Rgba([95, 165, 75, 255]));
        // Tile 0 (row 0, col 0 = isolated island) has transparent outer edge
        assert_eq!(sheet.get_pixel(0, 0)[3], 0);

        // Synthetic 64x48 UI frame with 10px ornate golden corners and uniform straight borders
        let mut ui_frame = RgbaImage::from_pixel(64, 48, Rgba([30, 34, 46, 255]));
        for y in 0..48 {
            for x in 0..64 {
                let in_corner = (x < 10 || x >= 54) && (y < 10 || y >= 38);
                if in_corner {
                    ui_frame.put_pixel(x, y, Rgba([245, 195, 70, 255]));
                }
            }
        }
        let margins = detect_nine_slice_margins(&ui_frame);
        assert_eq!(margins, [10, 10, 10, 10]);
    }
}
