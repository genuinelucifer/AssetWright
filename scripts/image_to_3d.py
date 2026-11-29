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
    drop_file_pagecache,
    host_mem_available_gib,
    host_rss_mib,
    load_safetensors_streaming,
    rocm_safe_sdpa_context,
    trim_host_ram,
)

configure_direct_vram_env()

DEFAULT_HUNYUAN_MODEL = "tencent/Hunyuan3D-2"
DEFAULT_MAX_FACES = 40000


def load_hunyuan_shapegen_direct(model_id: str, subfolder: str = "hunyuan3d-dit-v2-0"):
    """Loads `Hunyuan3DDiTFlowMatchingPipeline` directly into GPU VRAM in `float16` without
    `from_single_file`'s default ~11 GB CPU RAM spike (3 GB CPU safetensors dict + 6.5 GB CPU fp32
    module initialization before `.to('cuda', fp16)`).
    """
    import torch
    import yaml
    import safetensors.torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import instantiate_from_config, smart_load_model

    if not torch.cuda.is_available():
        return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id, subfolder=subfolder)

    trim_host_ram(empty_vram_cache=False)
    try:
        dtype = torch.float16
        device = "cuda"
        config_path, ckpt_path = smart_load_model(
            model_id,
            subfolder=subfolder,
            use_safetensors=True,
            variant="fp16",
        )
        ckpt_path = ckpt_path.replace(".ckpt", ".safetensors")
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # 1. Stream fp16 safetensors directly into GPU VRAM via zero-mmap pread
        raw_ckpt = load_safetensors_streaming(ckpt_path, device="cuda:0")

        ckpt = {}
        for key in list(raw_ckpt.keys()):
            val = raw_ckpt.pop(key).to(dtype=dtype)
            sub_name, sub_key = key.split(".", 1)
            ckpt.setdefault(sub_name, {})[sub_key] = val
        del raw_ckpt

        # 2. Instantiate DiT, ShapeVAE, and Conditioner directly on CUDA in fp16
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            with torch.device("cuda"):
                model = instantiate_from_config(config["model"])
                vae = instantiate_from_config(config["vae"])
                conditioner = instantiate_from_config(config["conditioner"])
        finally:
            torch.set_default_dtype(prev_dtype)

        model.load_state_dict(ckpt.pop("model"), assign=True)
        vae.load_state_dict(ckpt.pop("vae"), strict=False, assign=True)
        if "conditioner" in ckpt:
            conditioner.load_state_dict(ckpt.pop("conditioner"), assign=True)
        del ckpt

        image_processor = instantiate_from_config(config["image_processor"])
        scheduler = instantiate_from_config(config["scheduler"])

        pipe = Hunyuan3DDiTFlowMatchingPipeline(
            vae=vae,
            model=model,
            scheduler=scheduler,
            conditioner=conditioner,
            image_processor=image_processor,
            device=device,
            dtype=dtype,
            from_pretrained_kwargs=dict(
                model_path=model_id,
                subfolder=subfolder,
                use_safetensors=True,
                variant="fp16",
                dtype=dtype,
                device=device,
            ),
        )
        trim_host_ram(empty_vram_cache=True)
        return pipe
    except Exception as exc:
        print(
            f"[WARN] Direct VRAM Hunyuan shapegen loader fallback ({exc}); using standard loader.",
            flush=True,
        )
        with direct_vram_load_context():
            pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id, subfolder=subfolder)
        trim_host_ram(empty_vram_cache=True)
        return pipe


def load_hunyuan_texgen_direct(model_id: str):
    """Loads `Hunyuan3DPaintPipeline` directly onto GPU VRAM without `Light_Shadow_Remover`'s
    or `UNet2p5DConditionModel`'s default ~16 GiB CPU `float32` + `.bin` staging spike (~4.7 GiB
    peak / <1 GiB steady-state anon RSS), evicts OS pagecache after each shard, and stabilizes
    VAEs in `float32`.
    """
    import os
    import torch
    from accelerate.hooks import remove_hook_from_module
    import diffusers.pipelines.pipeline_loading_utils as plu
    import diffusers.pipelines.pipeline_utils as pu
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    trim_host_ram(empty_vram_cache=False)
    if not torch.cuda.is_available():
        texgen = Hunyuan3DPaintPipeline.from_pretrained(model_id)
        stabilize_texgen_pipelines_fp32_vae(texgen)
        return texgen

    orig_load_sub_model = plu.load_sub_model
    orig_pu_load_sub_model = getattr(pu, "load_sub_model", None)
    orig_torch_load = torch.load

    def direct_gpu_torch_load(f, *args, **kwargs):
        if isinstance(f, (str, os.PathLike)) and str(f).endswith(".bin"):
            # Streaming directly to GPU with mmap=False avoids faulting multi-GB .bin
            # checkpoints into Linux RSS (VmHWM) while keeping peak CPU RAM minimal.
            kwargs["map_location"] = "cuda:0"
            kwargs["mmap"] = False
            res = orig_torch_load(f, *args, **kwargs)
            drop_file_pagecache(f)
            return res
        return orig_torch_load(f, *args, **kwargs)

    def direct_gpu_load_sub_model(*args, **kwargs):
        sub_name = kwargs.get("name", "")
        class_name = str(kwargs.get("class_name", ""))
        cached_folder = kwargs.get("cached_folder")
        if (
            isinstance(cached_folder, (str, os.PathLike))
            and sub_name
            and os.path.isfile(os.path.join(cached_folder, sub_name, "diffusion_pytorch_model.bin"))
            and not os.path.isfile(
                os.path.join(cached_folder, sub_name, "diffusion_pytorch_model.safetensors")
            )
        ):
            kwargs["use_safetensors"] = False
        prev_torch_load = torch.load
        torch.load = direct_gpu_torch_load
        try:
            if sub_name == "unet" and "2p5D" in class_name:
                prev_dtype = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.float16)
                    with torch.device("cuda"):
                        sub = orig_load_sub_model(*args, **kwargs)
                finally:
                    torch.set_default_dtype(prev_dtype)
            elif sub_name in ("unet", "vae", "text_encoder"):
                kwargs["device_map"] = {"": "cuda:0"}
                sub = orig_load_sub_model(*args, **kwargs)
                if isinstance(sub, torch.nn.Module):
                    # Detach accelerate's dispatch hook so hy3dgen's subsequent `pipeline.to("cuda")`
                    # does not raise a sequential-offload ValueError.
                    remove_hook_from_module(sub, recurse=True)
            else:
                sub = orig_load_sub_model(*args, **kwargs)
        finally:
            torch.load = prev_torch_load
        trim_host_ram(empty_vram_cache=True)
        return sub

    plu.load_sub_model = direct_gpu_load_sub_model
    if orig_pu_load_sub_model is not None:
        pu.load_sub_model = direct_gpu_load_sub_model
    try:
        with direct_vram_load_context(stream_diffusers_shards_to_gpu=True):
            texgen = Hunyuan3DPaintPipeline.from_pretrained(model_id)
    except Exception as exc:
        plu.load_sub_model = orig_load_sub_model
        if orig_pu_load_sub_model is not None:
            pu.load_sub_model = orig_pu_load_sub_model
        torch.load = orig_torch_load
        print(
            f"[WARN] Direct VRAM Hunyuan texgen loader fallback ({exc}); using standard loader.",
            flush=True,
        )
        with direct_vram_load_context(stream_diffusers_shards_to_gpu=False):
            texgen = Hunyuan3DPaintPipeline.from_pretrained(model_id)
    finally:
        plu.load_sub_model = orig_load_sub_model
        if orig_pu_load_sub_model is not None:
            pu.load_sub_model = orig_pu_load_sub_model
        torch.load = orig_torch_load

    stabilize_texgen_pipelines_fp32_vae(texgen)
    trim_host_ram(empty_vram_cache=True)
    return texgen


def reset_texgen_render_cache(texgen) -> None:
    """Releases per-mesh vertex/UV/texture tensors retained on `texgen.render` after painting so
    warm-mode reuse does not leak GPU/CPU buffers or carry stale mesh state across assets.
    """
    render = getattr(texgen, "render", None)
    if render is None:
        return
    for attr in ("mesh_copy", "vtx_pos", "pos_idx", "vtx_uv", "uv_idx", "tex"):
        if hasattr(render, attr):
            setattr(render, attr, None)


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
    from image_creator import sanitize_rgba_image

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Input RGBA asset: {input_path.resolve()}", flush=True)
    print(f"[INFO] Target 3D asset:  {output_path.resolve()}", flush=True)

    raw_rgba = Image.open(input_path).convert("RGBA")
    image = sanitize_rgba_image(raw_rgba)
    del raw_rgba

    print(f"[STAGE] Loading Hunyuan3D-2 geometry pipeline ({model_id}) directly into VRAM...", flush=True)
    print('[PROGRESS] {"label":"Loading Hunyuan3D-2 Shape","percent":15.0}', flush=True)
    pipeline_shapegen = load_hunyuan_shapegen_direct(model_id)
    print(
        f"[INFO] Hunyuan3D-2 Shape ready (worker CPU RSS: {host_rss_mib():.0f} MiB, free host RAM: {host_mem_available_gib():.1f} GiB)",
        flush=True,
    )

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
    pipeline_texgen = load_hunyuan_texgen_direct(model_id)
    print(
        f"[INFO] Hunyuan3D-2 Paint ready (worker CPU RSS: {host_rss_mib():.0f} MiB, free host RAM: {host_mem_available_gib():.1f} GiB)",
        flush=True,
    )

    print("[STAGE] Baking multiview texture maps onto 3D mesh...", flush=True)
    print('[PROGRESS] {"label":"Multiview Texture Paint","percent":80.0}', flush=True)
    try:
        with rocm_safe_sdpa_context():
            mesh = pipeline_texgen(mesh, image=image)
    finally:
        reset_texgen_render_cache(pipeline_texgen)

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
