#!/usr/bin/env python3
"""Stage 1: 2D A-pose master character generation (FLUX.2) + RGBA alpha isolation (BiRefNet)."""

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from memory_utils import (  # noqa: E402
    configure_direct_vram_env,
    configure_worker_oom_score,
    direct_vram_load_context,
    host_mem_available_gib,
    host_rss_mib,
    trim_host_ram,
)

configure_direct_vram_env()

DEFAULT_MODEL_ID = "diffusers/FLUX.2-dev-bnb-4bit"
DEFAULT_STEPS = 28
DEFAULT_GUIDANCE_SCALE = 4.0
DEFAULT_SEED = 42
DEFAULT_PADDING = 40

# 1. Prefix: Strict A-pose, planar alignment, streamlined flush leg contours, albedo unlit shading
PREFIX_PROMPT = (
    "master 2D character reference sheet for 3D reconstruction and automated rigging, "
    "neutral symmetrical A-pose standing upright, arms angled down at exactly 45 degrees away from the torso, "
    "open relaxed hands with fingers spread and palms facing slightly inward, "
    "wide unobstructed negative gap between hands and outer thighs, "
    "straight legs spaced shoulder-width apart with a wide clear negative gap between inner thighs, "
    "sleek streamlined form-fitting hip, thigh, knee, and shin silhouettes with smooth flush surfaces, "
    "feet flat and pointing forward, chin level, zero head tilt, empty open hands without any held weapons or items, "
    "strict front orthographic eye-level camera view, zero perspective distortion, 0-degree pitch and yaw, perfectly centered full body, "
    "flat diffuse albedo texture illumination, unlit, no cast shadows, no ambient occlusion gradients, "
    "clean silhouette boundaries with high contrast against the backdrop, "
)

# 2. Suffix: Silhouette clarity, protrusion-free legs, and isolated solid background
SUFFIX_PROMPT = (
    "clean 2D game asset concept art, readable bold silhouette, distinct separation between limbs and torso, "
    "smooth flush leg contours free of protruding thigh holsters, side pouches, scabbards, tassets, or knee spikes, "
    "visible joint articulations at shoulders, elbows, wrists, hips, knees, and ankles, "
    "solid flat plain light gray #D3D3D3 background, seamless studio backdrop, no floor shadow, no pedestal"
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate an isolated square RGBA 2D game character concept using FLUX.2 and BiRefNet."
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="Character visual description prompt.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination path for isolated square RGBA PNG.",
    )
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=None,
        help="Optional destination path to save the unsegmented raw 1024x1024 PNG.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Diffusers FLUX.2 model identifier (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Number of denoising inference steps (default: {DEFAULT_STEPS}).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=DEFAULT_GUIDANCE_SCALE,
        help=f"Guidance scale (default: {DEFAULT_GUIDANCE_SCALE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=DEFAULT_PADDING,
        help=f"Transparent pixel border around isolated character bbox (default: {DEFAULT_PADDING}).",
    )
    parser.add_argument(
        "--no-pose-wrapper",
        action="store_true",
        help="Use --prompt verbatim without prepending A-pose PREFIX_PROMPT or appending SUFFIX_PROMPT.",
    )
    parser.add_argument(
        "--seamless",
        choices=["none", "x", "y", "xy"],
        default="none",
        help="Enable circular Conv2d tiling for seamless textures (xy) or horizontal parallax loops (x).",
    )
    parser.add_argument(
        "--skip-isolation",
        action="store_true",
        help="Save full-bleed synthesized image without running BiRefNet foreground alpha segmentation.",
    )
    return parser.parse_args(argv)


def configure_seamless_conv2d(module, mode: str):
    """Patches `nn.Conv2d` layers for seamless 2D (`xy`) circular wraparound.

    Note: PyTorch `padding_mode="circular"` wraps BOTH X and Y axes, so we intentionally skip it
    for horizontal-only (`x`) parallax vistas (where wrapping dark ground into bright sky inside a
    tiled FLUX.2 VAE decoder causes rainbow top-tile corruption; Rust `make_horizontal_seamless()`
    handles horizontal parallax looping cleanly instead).
    """
    if mode != "xy" or module is None:
        return
    import torch.nn as nn

    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            sub.padding_mode = "circular"


def sanitize_rgba_image(image, alpha_cutoff: int = 32, min_border_ratio: float = 0.14):
    """Strips residual low-alpha studio backdrop noise (`alpha < alpha_cutoff -> (0,0,0,0)`),
    crops to the true foreground silhouette (`alpha >= 64`), and centers onto a clean square
    transparent RGBA canvas with `min_border_ratio` margin so 3D reconstruction (`Hunyuan3D-2`)
    never mistakes corner alpha noise for a full-frame background wall.
    """
    import numpy as np
    from PIL import Image

    rgba = image.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8, copy=True)

    # Zero both RGB and Alpha on faint background sigmoid haze (e.g. alpha 1..31 at studio corners)
    low_mask = arr[:, :, 3] < alpha_cutoff
    arr[low_mask] = 0

    # Find tight bounding box of solid foreground pixels
    fg_ys, fg_xs = np.where(arr[:, :, 3] >= max(alpha_cutoff, 64))
    if fg_ys.size == 0:
        fg_ys, fg_xs = np.where(arr[:, :, 3] >= alpha_cutoff)

    if fg_ys.size > 0:
        top, bottom = int(fg_ys.min()), int(fg_ys.max()) + 1
        left, right = int(fg_xs.min()), int(fg_xs.max()) + 1
        cropped = arr[top:bottom, left:right]
        ch, cw = cropped.shape[:2]
        obj_span = max(cw, ch)
        pad_px = max(16, int(round(obj_span * min_border_ratio)))
        side = max(obj_span + 2 * pad_px, 64)

        canvas_arr = np.zeros((side, side, 4), dtype=np.uint8)
        ox = (side - cw) // 2
        oy = (side - ch) // 2
        canvas_arr[oy : oy + ch, ox : ox + cw] = cropped
        out = Image.fromarray(canvas_arr, mode="RGBA")
        if image.size[0] == image.size[1] and image.size[0] >= 256:
            out = out.resize(image.size, Image.Resampling.LANCZOS)
            # Re-zero any sub-threshold Lanczos ringing in transparent margin
            out_arr = np.array(out, dtype=np.uint8, copy=True)
            out_arr[out_arr[:, :, 3] < (alpha_cutoff // 2)] = 0
            out = Image.fromarray(out_arr, mode="RGBA")
        return out

    return Image.fromarray(arr, mode="RGBA")


def isolate_and_square(image, segmenter, device: str, dtype, padding: int = 40):
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = transform(image).unsqueeze(0).to(device=device, dtype=dtype)

    with torch.inference_mode():
        pred = segmenter(tensor)[-1].sigmoid().cpu()[0].squeeze().float()

    mask = transforms.ToPILImage()(pred).resize(image.size, Image.Resampling.BILINEAR)
    rgba = image.convert("RGBA")
    rgba.putalpha(mask)

    # Strip faint BiRefNet background sigmoid haze before computing bbox so studio corners never leak
    arr = np.array(rgba, dtype=np.uint8, copy=True)
    arr[arr[:, :, 3] < 32] = 0
    clean_rgba = Image.fromarray(arr, mode="RGBA")

    bbox = clean_rgba.getbbox()
    if bbox:
        left = max(0, bbox[0] - padding)
        top = max(0, bbox[1] - padding)
        right = min(clean_rgba.width, bbox[2] + padding)
        bottom = min(clean_rgba.height, bbox[3] + padding)
        clean_rgba = clean_rgba.crop((left, top, right, bottom))

    max_side = max(clean_rgba.width, clean_rgba.height, 64)
    # Guarantee enough breathing margin around round/full-bleed props for 3D marching-cubes bounds
    min_padded_side = int(round(max(clean_rgba.width, clean_rgba.height) * 1.18))
    max_side = max(max_side, min_padded_side)
    canvas = Image.new("RGBA", (max_side, max_side), (0, 0, 0, 0))
    offset_x = (max_side - clean_rgba.width) // 2
    offset_y = (max_side - clean_rgba.height) // 2
    canvas.paste(clean_rgba, (offset_x, offset_y), clean_rgba)
    return canvas


def load_flux2_pipeline(model_id: str, device: str, compute_dtype):
    """Loads `Flux2Pipeline` directly into GPU VRAM (`device_map='cuda'`) to avoid a ~20 GB CPU RAM spike."""
    from diffusers import Flux2Pipeline

    trim_host_ram(empty_vram_cache=False)
    if device == "cuda":
        with direct_vram_load_context(stream_diffusers_shards_to_gpu=True):
            pipe = Flux2Pipeline.from_pretrained(
                model_id,
                torch_dtype=compute_dtype,
                device_map="cuda",
                low_cpu_mem_usage=True,
            )
    else:
        pipe = Flux2Pipeline.from_pretrained(
            model_id,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
        ).to(device)

    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    trim_host_ram(empty_vram_cache=False)
    return pipe


def load_birefnet_segmenter(device: str, seg_dtype):
    """Loads `BiRefNet` onto `device` while trimming temporary CPU staging buffers afterward."""
    from transformers import AutoModelForImageSegmentation

    with direct_vram_load_context():
        try:
            segmenter = (
                AutoModelForImageSegmentation.from_pretrained(
                    "ZhengPeng7/BiRefNet",
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    dtype=seg_dtype,
                )
                .to(device=device, dtype=seg_dtype)
                .eval()
            )
        except Exception:
            segmenter = (
                AutoModelForImageSegmentation.from_pretrained(
                    "ZhengPeng7/BiRefNet",
                    trust_remote_code=True,
                )
                .to(device=device, dtype=seg_dtype)
                .eval()
            )
    trim_host_ram(empty_vram_cache=False)
    return segmenter


def run_generation(args) -> Path:
    import warnings
    import torch
    from diffusers.utils import logging as diffusers_logging

    configure_worker_oom_score(500)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    diffusers_logging.set_verbosity_error()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.raw_output is not None:
        args.raw_output.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    seg_dtype = torch.float16 if device == "cuda" else torch.float32

    print(
        f"[STAGE] Loading FLUX.2 pipeline ({args.model_id}) directly onto {device}...",
        flush=True,
    )
    pipe = load_flux2_pipeline(args.model_id, device, compute_dtype)
    print(
        f"[INFO] FLUX.2 ready (worker CPU RSS: {host_rss_mib():.0f} MiB, free host RAM: {host_mem_available_gib():.1f} GiB)",
        flush=True,
    )

    if args.seamless == "xy":
        if hasattr(pipe, "transformer"):
            configure_seamless_conv2d(pipe.transformer, "xy")
        configure_seamless_conv2d(pipe.vae, "xy")
        if hasattr(pipe.vae, "disable_tiling"):
            pipe.vae.disable_tiling()

    segmenter = None
    if not args.skip_isolation:
        print("[STAGE] Loading BiRefNet background segmentation model...", flush=True)
        segmenter = load_birefnet_segmenter(device, seg_dtype)

    char_prompt = args.prompt.strip()
    if args.no_pose_wrapper:
        full_prompt = char_prompt
    else:
        full_prompt = f"{PREFIX_PROMPT}{char_prompt}, {SUFFIX_PROMPT}"

    print(
        f"[STAGE] Synthesizing 1024x1024 concept image (steps={args.steps}, seed={args.seed})...",
        flush=True,
    )

    def step_progress_callback(_pipe, step_idx, _timestep, callback_kwargs):
        cur = int(step_idx) + 1
        print(
            "[PROGRESS] "
            + json.dumps({"label": "FLUX.2 Denoising", "current": cur, "total": int(args.steps)}),
            flush=True,
        )
        return callback_kwargs

    with torch.inference_mode():
        generator = torch.Generator(device=device).manual_seed(args.seed)
        raw_image = pipe(
            prompt=full_prompt,
            width=1024,
            height=1024,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            max_sequence_length=512,
            generator=generator,
            callback_on_step_end=step_progress_callback,
        ).images[0]

        if args.raw_output is not None:
            raw_image.save(args.raw_output, format="PNG")
            print(f"[INFO] Saved raw unsegmented image -> {args.raw_output.resolve()}", flush=True)

        if args.skip_isolation:
            clean_asset = raw_image.convert("RGBA")
        else:
            print("[STAGE] Isolating character silhouette into square RGBA canvas...", flush=True)
            clean_asset = isolate_and_square(
                image=raw_image,
                segmenter=segmenter,
                device=device,
                dtype=seg_dtype,
                padding=args.padding,
            )

        clean_asset.save(args.output, format="PNG")
        resolved = args.output.resolve()
        print(f"[OUTPUT] {resolved}", flush=True)

    del raw_image, clean_asset
    trim_host_ram(empty_vram_cache=True)
    return resolved


def main():
    args = parse_args()
    if not args.prompt.strip():
        print("Error: --prompt must not be empty.", file=sys.stderr, flush=True)
        sys.exit(1)
    run_generation(args)


if __name__ == "__main__":
    main()
