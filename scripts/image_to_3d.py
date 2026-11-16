#!/usr/bin/env python3
"""Stage 2: 3D mesh + multiview texture reconstruction from an RGBA image using Hunyuan3D-2."""

import argparse
import json
import sys
from pathlib import Path

DEFAULT_HUNYUAN_MODEL = "tencent/Hunyuan3D-2"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Reconstruct a textured 3D .glb character mesh from an isolated RGBA PNG using Hunyuan3D-2."
    )
    parser.add_argument(
        "positional_input",
        nargs="?",
        type=Path,
        default=None,
        help="Input RGBA PNG path (optional positional form for backward compatibility).",
    )
    parser.add_argument(
        "--input",
        "-i",
        dest="flag_input",
        type=Path,
        default=None,
        help="Input isolated RGBA PNG path.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output .glb path (defaults to <input_stem>.glb).",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_HUNYUAN_MODEL,
        help=f"Hunyuan3D model repo or local directory (default: {DEFAULT_HUNYUAN_MODEL}).",
    )
    args = parser.parse_args(argv)

    input_path = args.flag_input or args.positional_input
    if input_path is None:
        parser.error("An input image path is required (pass --input <path> or positional <path>).")

    output_path = args.output if args.output is not None else input_path.with_suffix(".glb")
    return input_path, output_path, args.model_id


def run_image_to_3d(input_path: Path, output_path: Path, model_id: str) -> Path:
    if not input_path.exists():
        print(f"Error: Input image not found: {input_path}", file=sys.stderr, flush=True)
        sys.exit(1)

    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Input RGBA asset: {input_path.resolve()}", flush=True)
    print(f"[INFO] Target 3D asset:  {output_path.resolve()}", flush=True)

    image = Image.open(input_path).convert("RGBA")

    print(f"[STAGE] Loading Hunyuan3D-2 pipelines ({model_id})...", flush=True)
    print('[PROGRESS] {"label":"Loading Hunyuan3D-2","percent":15.0}', flush=True)
    pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id)
    pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(model_id)

    print("[STAGE] Reconstructing 3D character geometry (DiT Flow Matching)...", flush=True)
    print('[PROGRESS] {"label":"3D Geometry DiT","percent":45.0}', flush=True)
    mesh = pipeline_shapegen(image=image)[0]

    print("[STAGE] Baking multiview texture maps onto 3D mesh...", flush=True)
    print('[PROGRESS] {"label":"Multiview Texture Paint","percent":80.0}', flush=True)
    mesh = pipeline_texgen(mesh, image=image)

    print("[STAGE] Exporting binary glTF (.glb)...", flush=True)
    print('[PROGRESS] {"label":"Exporting GLB","percent":95.0}', flush=True)
    mesh.export(str(output_path))
    resolved = output_path.resolve()
    print(f"[OUTPUT] {resolved}", flush=True)
    return resolved


def main():
    input_path, output_path, model_id = parse_args()
    run_image_to_3d(input_path, output_path, model_id)


if __name__ == "__main__":
    main()
