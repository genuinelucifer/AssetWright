#!/usr/bin/env python3
"""Stage 2: 3D mesh + multiview texture reconstruction from an RGBA image using Hunyuan3D-2."""

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from memory_utils import (  # noqa: E402
    configure_direct_vram_env,
    configure_worker_oom_score,
    direct_vram_load_context,
    trim_host_ram,
)

configure_direct_vram_env()

DEFAULT_HUNYUAN_MODEL = "tencent/Hunyuan3D-2"
DEFAULT_MAX_FACES = 40000


def postprocess_hunyuan_mesh(mesh, max_faces: int = DEFAULT_MAX_FACES):
    """Removes disconnected floaters & degenerate slivers and decimates dense marching-cubes
    geometry (~400k–800k faces) down to `max_faces` (~40k).

    Without this step, `Hunyuan3DPaintPipeline`'s single-threaded CPU `xatlas` UV parameterization
    stalls at 80% for 20+ minutes and shatters dense relief meshes into sub-pixel black UV islands.
    """
    from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover

    before_faces = len(getattr(mesh, "faces", []))
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    if len(getattr(mesh, "faces", [])) > max_faces:
        mesh = FaceReducer()(mesh, max_facenum=max_faces)
    after_faces = len(getattr(mesh, "faces", []))
    print(
        f"[INFO] Optimized 3D mesh topology for UV baking: {before_faces:,} -> {after_faces:,} faces.",
        flush=True,
    )
    return mesh


def _upcast_single_diffusers_vae_fp32(pipe) -> None:
    """Runs `AutoencoderKL` encode/decode in `float32` while preserving `unet.dtype` (`float16`)
    latents, preventing ROCm `float16` VAE activation overflow (`>65504 -> NaN -> solid black texture`).
    """
    import torch

    vae = getattr(pipe, "vae", None)
    if vae is None or getattr(vae, "_assetwright_fp32_safe", False):
        return

    unet = getattr(pipe, "unet", None)
    latent_dtype = getattr(unet, "dtype", torch.float16) if unet is not None else torch.float16

    vae.to(dtype=torch.float32)
    orig_encode = vae.encode
    orig_decode = vae.decode

    def safe_encode(x, *args, **kwargs):
        x32 = torch.nan_to_num(x.to(dtype=torch.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        out = orig_encode(x32, *args, **kwargs)
        if hasattr(out, "latent_dist") and hasattr(out.latent_dist, "parameters"):
            p = torch.nan_to_num(out.latent_dist.parameters, nan=0.0, posinf=16.0, neginf=-16.0)
            out.latent_dist.parameters = p.to(dtype=latent_dtype)
            if hasattr(out.latent_dist, "mean"):
                out.latent_dist.mean = out.latent_dist.mean.to(dtype=latent_dtype)
            if hasattr(out.latent_dist, "logvar"):
                out.latent_dist.logvar = out.latent_dist.logvar.to(dtype=latent_dtype)
            if hasattr(out.latent_dist, "std"):
                out.latent_dist.std = out.latent_dist.std.to(dtype=latent_dtype)
            if hasattr(out.latent_dist, "var"):
                out.latent_dist.var = out.latent_dist.var.to(dtype=latent_dtype)
        return out

    def safe_decode(z, *args, **kwargs):
        z32 = torch.nan_to_num(z.to(dtype=torch.float32), nan=0.0, posinf=16.0, neginf=-16.0)
        out = orig_decode(z32, *args, **kwargs)
        if isinstance(out, tuple):
            first = torch.nan_to_num(out[0], nan=0.0, posinf=1.0, neginf=-1.0)
            return (first, *out[1:])
        if hasattr(out, "sample"):
            out.sample = torch.nan_to_num(out.sample, nan=0.0, posinf=1.0, neginf=-1.0)
        return out

    vae.encode = safe_encode
    vae.decode = safe_decode
    vae._assetwright_fp32_safe = True


def stabilize_texgen_pipelines_fp32_vae(texgen) -> None:
    """Protects both `delight_model` and `multiview_model` inside `Hunyuan3DPaintPipeline` against
    `float16` VAE NaN black-texture corruption on specular/metallic props (gold coins, armor, weapons).
    """
    models = getattr(texgen, "models", {})
    for key in ("delight_model", "multiview_model"):
        wrapper = models.get(key)
        inner_pipe = getattr(wrapper, "pipeline", None)
        if inner_pipe is not None:
            _upcast_single_diffusers_vae_fp32(inner_pipe)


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

    configure_worker_oom_score(500)

    from PIL import Image
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    from image_creator import sanitize_rgba_image

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Input RGBA asset: {input_path.resolve()}", flush=True)
    print(f"[INFO] Target 3D asset:  {output_path.resolve()}", flush=True)

    raw_rgba = Image.open(input_path).convert("RGBA")
    image = sanitize_rgba_image(raw_rgba)
    del raw_rgba

    print(f"[STAGE] Loading Hunyuan3D-2 geometry pipeline ({model_id})...", flush=True)
    print('[PROGRESS] {"label":"Loading Hunyuan3D-2 Shape","percent":15.0}', flush=True)
    with direct_vram_load_context():
        pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id)
    trim_host_ram(empty_vram_cache=False)

    print("[STAGE] Reconstructing 3D character geometry (DiT Flow Matching)...", flush=True)
    print('[PROGRESS] {"label":"3D Geometry DiT","percent":45.0}', flush=True)
    mesh = pipeline_shapegen(image=image)[0]

    # Free shape-DiT weights before mesh cleanup & multiview texture paint to minimize RAM/VRAM peak
    del pipeline_shapegen
    trim_host_ram(empty_vram_cache=True)

    print("[STAGE] Cleaning floaters & decimating 3D mesh for fast UV baking...", flush=True)
    print('[PROGRESS] {"label":"Optimizing 3D Mesh & UVs","percent":58.0}', flush=True)
    mesh = postprocess_hunyuan_mesh(mesh, max_faces=DEFAULT_MAX_FACES)
    trim_host_ram(empty_vram_cache=False)

    print(f"[STAGE] Loading Hunyuan3D-2 paint pipeline ({model_id})...", flush=True)
    print('[PROGRESS] {"label":"Loading Hunyuan3D-2 Paint","percent":68.0}', flush=True)
    with direct_vram_load_context():
        pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(model_id)
    stabilize_texgen_pipelines_fp32_vae(pipeline_texgen)
    trim_host_ram(empty_vram_cache=False)

    print("[STAGE] Baking multiview texture maps onto 3D mesh...", flush=True)
    print('[PROGRESS] {"label":"Multiview Texture Paint","percent":80.0}', flush=True)
    mesh = pipeline_texgen(mesh, image=image)

    print("[STAGE] Exporting binary glTF (.glb)...", flush=True)
    print('[PROGRESS] {"label":"Exporting GLB","percent":95.0}', flush=True)
    mesh.export(str(output_path))
    resolved = output_path.resolve()
    print(f"[OUTPUT] {resolved}", flush=True)

    del pipeline_texgen, mesh, image
    trim_host_ram(empty_vram_cache=True)
    return resolved


def main():
    input_path, output_path, model_id = parse_args()
    run_image_to_3d(input_path, output_path, model_id)


if __name__ == "__main__":
    main()
