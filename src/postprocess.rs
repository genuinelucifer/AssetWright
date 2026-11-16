//! Pure-Rust 2D sprite post-processing (`sprite_isolate` / `pixel_art_fx` prototype):
//! - Perceptual **Oklab** color conversion, K-means palette extraction, and palette snapping
//!   (*Endesga 32*, *Sweetie 16*, *PICO-8*, *GameBoy 4*, custom `#RRGGBB` hex lists).
//! - Grid-aware pixel-art downsampling, hard alpha thresholding, halo decontamination,
//!   and `1px` silhouette outline generation (`Dark1px` / `AdaptiveDark1px`).
//! - Alpha bounding-box isolation & centered square RGBA framing.

use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};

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
}
