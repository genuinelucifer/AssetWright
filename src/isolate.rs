//! Phase 6.3 Progressive Native Rust Foreground Isolation (`src/isolate.rs`).
//!
//! Provides:
//! 1. [`IsolationBackend`] (`PythonBiRefNet` neural segmentation vs. `NativeRustCornerFlood`
//!    zero-Python Oklab perimeter flood-fill + anti-aliased edge defringing).
//! 2. [`StudioBackdropRustIsolator`]: Isolates subjects rendered on `#D3D3D3` (or any uniform
//!    studio backdrop) in `<5 ms` pure Rust without loading ~1 GB of Python segmentation weights,
//!    preserving interior gray/silver armor details via 8-connected perimeter reachability.
//! 3. [`prepare_birefnet_nchw_tensor`] & [`apply_segmentation_logits_to_rgba`]: Pure-Rust tensor
//!    pre/post-processing helpers (`[1, 3, H, W]` ImageNet normalization + sigmoid mask resize)
//!    ready for an optional `ort` (`BiRefNet` / `RMBG-2.0` ONNX Runtime) inference session.

use std::collections::VecDeque;
use std::path::Path;

use image::{Rgba, RgbaImage, imageops};
use serde::{Deserialize, Serialize};

use crate::postprocess::{decontaminate_alpha_halo, isolate_alpha_bbox_and_square, srgb_to_oklab};

/// Configurable Stage 1 foreground isolation backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum IsolationBackend {
    /// Neural `BiRefNet` segmentation inside Python (`scripts/image_creator.py` / `worker_daemon.py`).
    #[default]
    PythonBiRefNet,
    /// Zero-Python pure-Rust Oklab perimeter flood-fill + halo decontamination (`<5 ms`, `0 MB` VRAM).
    NativeRustStudioFlood,
}

impl IsolationBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::PythonBiRefNet => "Python BiRefNet (Neural Hair/Edge Mask)",
            Self::NativeRustStudioFlood => "Pure-Rust Studio Backdrop Flood (0 VRAM, <5ms)",
        }
    }
}

/// Pluggable trait for foreground silhouette extraction backends (pure-Rust flood, `ort` ONNX, etc.).
pub trait ForegroundIsolator {
    fn isolate_rgba(&self, raw_studio_img: &RgbaImage) -> Result<RgbaImage, String>;
}

/// Pure-Rust studio backdrop isolator operating in perceptual Oklab color space.
///
/// Uses an 8-connected perimeter flood-fill so interior gray/white/silver features on the
/// character or prop that happen to match the `#D3D3D3` backdrop color are **never** erased.
#[derive(Debug, Clone)]
pub struct StudioBackdropRustIsolator {
    /// Oklab distance below which reachable perimeter pixels become 100% transparent (`alpha = 0`).
    pub inner_tolerance: f32,
    /// Oklab distance up to which boundary pixels feather smoothly (`0..255`) before stopping flood.
    pub outer_tolerance: f32,
    /// Fractional border padding around the centered foreground bounding box (`0.08` = `8%` margin).
    pub pad_pct: u32,
}

impl Default for StudioBackdropRustIsolator {
    fn default() -> Self {
        Self {
            inner_tolerance: 0.055,
            outer_tolerance: 0.105,
            pad_pct: 8,
        }
    }
}

impl ForegroundIsolator for StudioBackdropRustIsolator {
    fn isolate_rgba(&self, raw: &RgbaImage) -> Result<RgbaImage, String> {
        let (w, h) = raw.dimensions();
        if w == 0 || h == 0 {
            return Err("Cannot isolate empty 0x0 image".to_string());
        }

        // 1. Estimate studio backdrop Oklab color via median of perimeter border pixels
        let bg_lab = estimate_perimeter_median_oklab(raw);

        // 2. Precompute per-pixel Oklab distance to `bg_lab`
        let total = (w * h) as usize;
        let mut dists = vec![0.0f32; total];
        for y in 0..h {
            for x in 0..w {
                let p = raw.get_pixel(x, y).0;
                if p[3] == 0 {
                    dists[(y * w + x) as usize] = 0.0;
                } else {
                    let lab = srgb_to_oklab([p[0], p[1], p[2]]);
                    let dl = lab[0] - bg_lab[0];
                    let da = lab[1] - bg_lab[1];
                    let db = lab[2] - bg_lab[2];
                    dists[(y * w + x) as usize] = (dl * dl + da * da + db * db).sqrt();
                }
            }
        }

        // 3. 8-connected BFS flood-fill from image borders through pixels within `outer_tolerance`
        let mut visited = vec![false; total];
        let mut bg_mask = vec![false; total];
        let mut queue: VecDeque<(u32, u32)> = VecDeque::new();

        let try_seed = |x: u32,
                        y: u32,
                        visited: &mut [bool],
                        bg_mask: &mut [bool],
                        q: &mut VecDeque<(u32, u32)>| {
            let idx = (y * w + x) as usize;
            if !visited[idx] && dists[idx] <= self.outer_tolerance {
                visited[idx] = true;
                bg_mask[idx] = true;
                q.push_back((x, y));
            }
        };

        for x in 0..w {
            try_seed(x, 0, &mut visited, &mut bg_mask, &mut queue);
            try_seed(x, h - 1, &mut visited, &mut bg_mask, &mut queue);
        }
        for y in 0..h {
            try_seed(0, y, &mut visited, &mut bg_mask, &mut queue);
            try_seed(w - 1, y, &mut visited, &mut bg_mask, &mut queue);
        }

        while let Some((cx, cy)) = queue.pop_front() {
            let cur_d = dists[(cy * w + cx) as usize];
            // Only continue flooding outward from confident backdrop pixels (`<= outer_tolerance * 0.85`)
            if cur_d > self.outer_tolerance * 0.85 {
                continue;
            }
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as i32 + dx;
                    let ny = cy as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let (ux, uy) = (nx as u32, ny as u32);
                    let nidx = (uy * w + ux) as usize;
                    if !visited[nidx] && dists[nidx] <= self.outer_tolerance {
                        visited[nidx] = true;
                        bg_mask[nidx] = true;
                        queue.push_back((ux, uy));
                    }
                }
            }
        }

        // 4. Build feathered RGBA output + 1px soft silhouette anti-aliasing at flood boundary
        let mut isolated = raw.clone();
        let span = (self.outer_tolerance - self.inner_tolerance).max(1e-4);
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let mut px = *isolated.get_pixel(x, y);
                if bg_mask[idx] {
                    let d = dists[idx];
                    if d <= self.inner_tolerance {
                        px[3] = 0;
                    } else {
                        let t = ((d - self.inner_tolerance) / span).clamp(0.0, 1.0);
                        let smooth = t * t * (3.0 - 2.0 * t);
                        px[3] = ((px[3] as f32) * smooth).round() as u8;
                    }
                    isolated.put_pixel(x, y, px);
                }
            }
        }

        // 5. Decontaminate `#D3D3D3` backdrop fringe on semi-transparent edge pixels & square-frame
        let defringed = decontaminate_alpha_halo(&isolated);
        let target_side = w.max(h);
        let squared = isolate_alpha_bbox_and_square(&defringed, 12, self.pad_pct);
        if squared.width() != target_side || squared.height() != target_side {
            Ok(imageops::resize(
                &squared,
                target_side,
                target_side,
                imageops::FilterType::Lanczos3,
            ))
        } else {
            Ok(squared)
        }
    }
}

/// Convenience helper loading `input_png`, isolating via [`StudioBackdropRustIsolator`], and saving `output_png`.
pub fn isolate_file_native_rust(input_png: &Path, output_png: &Path) -> Result<(), String> {
    let raw = image::open(input_png)
        .map_err(|e| format!("Failed opening '{}' for isolation: {e}", input_png.display()))?
        .to_rgba8();
    let isolator = StudioBackdropRustIsolator::default();
    let out = isolator.isolate_rgba(&raw)?;
    out.save(output_png)
        .map_err(|e| format!("Failed saving isolated PNG '{}': {e}", output_png.display()))
}

fn estimate_perimeter_median_oklab(img: &RgbaImage) -> [f32; 3] {
    let (w, h) = img.dimensions();
    let mut ls = Vec::new();
    let mut as_ = Vec::new();
    let mut bs = Vec::new();

    let mut push_px = |p: &Rgba<u8>| {
        if p.0[3] > 0 {
            let [l, a, b] = srgb_to_oklab([p.0[0], p.0[1], p.0[2]]);
            ls.push(l);
            as_.push(a);
            bs.push(b);
        }
    };

    for x in 0..w {
        push_px(img.get_pixel(x, 0));
        push_px(img.get_pixel(x, h - 1));
    }
    for y in 1..h.saturating_sub(1) {
        push_px(img.get_pixel(0, y));
        push_px(img.get_pixel(w - 1, y));
    }

    if ls.is_empty() {
        return srgb_to_oklab([0xD3, 0xD3, 0xD3]);
    }
    ls.sort_by(|a, b| a.total_cmp(b));
    as_.sort_by(|a, b| a.total_cmp(b));
    bs.sort_by(|a, b| a.total_cmp(b));
    let mid = ls.len() / 2;
    [ls[mid], as_[mid], bs[mid]]
}

/// Converts an [`RgbaImage`] into an ImageNet-normalized `[1, 3, target_h, target_w]` `f32` NCHW
/// tensor ready to feed directly into an ONNX Runtime (`ort`) `BiRefNet` or `RMBG-2.0` session.
pub fn prepare_birefnet_nchw_tensor(img: &RgbaImage, target_w: u32, target_h: u32) -> Vec<f32> {
    let resized = imageops::resize(img, target_w, target_h, imageops::FilterType::Triangle);
    let plane = (target_w * target_h) as usize;
    let mut nchw = vec![0.0f32; 3 * plane];
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    for y in 0..target_h {
        for x in 0..target_w {
            let p = resized.get_pixel(x, y).0;
            let idx = (y * target_w + x) as usize;
            for c in 0..3 {
                let norm = (f32::from(p[c]) / 255.0 - MEAN[c]) / STD[c];
                nchw[c * plane + idx] = norm;
            }
        }
    }
    nchw
}

/// Applies raw `[mask_h * mask_w]` logits from an ONNX segmentation model (`BiRefNet` / `RMBG-2.0`)
/// via sigmoid activation + bilinear resize onto `orig`, returning a clean defringed [`RgbaImage`].
pub fn apply_segmentation_logits_to_rgba(
    orig: &RgbaImage,
    logits: &[f32],
    mask_w: u32,
    mask_h: u32,
) -> Result<RgbaImage, String> {
    if logits.len() != (mask_w * mask_h) as usize {
        return Err(format!(
            "Mask logit count {} does not match {mask_w}x{mask_h}",
            logits.len()
        ));
    }
    let mut mask_img = image::GrayImage::new(mask_w, mask_h);
    for y in 0..mask_h {
        for x in 0..mask_w {
            let z = logits[(y * mask_w + x) as usize];
            let prob = 1.0 / (1.0 + (-z).exp());
            mask_img.put_pixel(x, y, image::Luma([(prob * 255.0).round() as u8]));
        }
    }
    let resized_mask = imageops::resize(
        &mask_img,
        orig.width(),
        orig.height(),
        imageops::FilterType::Triangle,
    );
    let mut out = orig.clone();
    for y in 0..orig.height() {
        for x in 0..orig.width() {
            let mut p = *out.get_pixel(x, y);
            p[3] = resized_mask.get_pixel(x, y).0[0];
            out.put_pixel(x, y, p);
        }
    }
    Ok(decontaminate_alpha_halo(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_native_rust_studio_flood_preserves_interior_gray_armor() {
        // 64x64 `#D3D3D3` backdrop, crimson silhouette ring (`16..48`), and `#D3D3D3` silver chest core (`26..38`)!
        let mut raw = RgbaImage::from_pixel(64, 64, Rgba([0xD3, 0xD3, 0xD3, 255]));
        for y in 16..48 {
            for x in 16..48 {
                if (26..38).contains(&x) && (26..38).contains(&y) {
                    // Exact same `#D3D3D3` gray inside the armor — naive chroma key would punch a hole!
                    raw.put_pixel(x, y, Rgba([0xD3, 0xD3, 0xD3, 255]));
                } else {
                    raw.put_pixel(x, y, Rgba([210, 55, 65, 255]));
                }
            }
        }

        let isolator = StudioBackdropRustIsolator::default();
        let out = isolator.isolate_rgba(&raw).expect("isolate studio backdrop");
        assert_eq!(out.dimensions(), (64, 64));
        // Outer corners are 100% transparent
        assert_eq!(out.get_pixel(0, 0).0[3], 0);
        assert_eq!(out.get_pixel(63, 63).0[3], 0);
        // Center pixel (`32, 32`) was interior `#D3D3D3` silver armor — must remain 100% opaque!
        assert_eq!(out.get_pixel(32, 32).0[3], 255);
    }

    #[test]
    fn test_ort_birefnet_tensor_and_logits_helpers() {
        let raw = RgbaImage::from_pixel(16, 16, Rgba([200, 100, 50, 255]));
        let nchw = prepare_birefnet_nchw_tensor(&raw, 8, 8);
        assert_eq!(nchw.len(), 3 * 8 * 8);

        let mut logits = vec![-6.0f32; 8 * 8];
        for y in 2..6 {
            for x in 2..6 {
                logits[y * 8 + x] = 6.0;
            }
        }
        let masked = apply_segmentation_logits_to_rgba(&raw, &logits, 8, 8).unwrap();
        assert!(masked.get_pixel(0, 0).0[3] < 5);
        assert!(masked.get_pixel(8, 8).0[3] > 250);
    }
}
