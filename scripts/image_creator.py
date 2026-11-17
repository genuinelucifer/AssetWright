#!/usr/bin/env python3
"""Stage 1: 2D A-pose master character generation (FLUX.2) + RGBA alpha isolation (BiRefNet)."""

import argparse
import gc
import json
import sys
from pathlib import Path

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
    """Patches `nn.Conv2d` layers for seamless `xy` or axis-specific circular wraparound."""
    if mode == "none" or module is None:
        return
    import torch.nn as nn

    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            if mode == "xy":
                sub.padding_mode = "circular"
            elif mode in ("x", "y"):
                # PyTorch circular padding wraps seamlessly across tile boundaries
                sub.padding_mode = "circular"


def isolate_and_square(image, segmenter, device: str, dtype, padding: int = 40):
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

    bbox = rgba.getbbox()
    if bbox:
        left = max(0, bbox[0] - padding)
        top = max(0, bbox[1] - padding)
        right = min(rgba.width, bbox[2] + padding)
        bottom = min(rgba.height, bbox[3] + padding)
        rgba = rgba.crop((left, top, right, bottom))

    max_side = max(rgba.width, rgba.height)
    canvas = Image.new("RGBA", (max_side, max_side), (0, 0, 0, 0))
    offset_x = (max_side - rgba.width) // 2
    offset_y = (max_side - rgba.height) // 2
    canvas.paste(rgba, (offset_x, offset_y), rgba)
    return canvas


def run_generation(args) -> Path:
    import warnings
    import torch
    from diffusers import Flux2Pipeline
    from diffusers.utils import logging as diffusers_logging
    from transformers import AutoModelForImageSegmentation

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

    print(f"[STAGE] Loading FLUX.2 pipeline ({args.model_id}) on {device}...", flush=True)
    pipe = Flux2Pipeline.from_pretrained(
        args.model_id,
        torch_dtype=compute_dtype,
    ).to(device)

    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    if args.seamless != "none":
        if hasattr(pipe, "transformer"):
            configure_seamless_conv2d(pipe.transformer, args.seamless)
        configure_seamless_conv2d(pipe.vae, args.seamless)

    segmenter = None
    if not args.skip_isolation:
        print("[STAGE] Loading BiRefNet background segmentation model...", flush=True)
        segmenter = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet",
            trust_remote_code=True,
        ).to(device=device, dtype=seg_dtype).eval()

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

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

    return resolved


def main():
    args = parse_args()
    if not args.prompt.strip():
        print("Error: --prompt must not be empty.", file=sys.stderr, flush=True)
        sys.exit(1)
    run_generation(args)


if __name__ == "__main__":
    main()
