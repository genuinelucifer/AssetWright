#!/usr/bin/env python3
"""Phase 6.2 Persistent Warm-VRAM Worker Daemon (`stdin` / `stdout` NDJSON RPC).

Keeps `FLUX.2`, `BiRefNet`, and `Hunyuan3D-2` resident in GPU VRAM across back-to-back requests
while streaming weights directly to VRAM (`device_map="cuda"` + `SAFETENSORS_FAST_GPU=1`),
aggressively returning freed CPU heap pages to Linux via `malloc_trim(0)`, and automatically
evicting inactive cross-stage models whenever host RAM or GPU VRAM headroom gets tight.
"""

import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

# Configure direct-to-VRAM env vars BEFORE importing `image_creator`, `torch`, or `diffusers`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from memory_utils import (  # noqa: E402
    configure_direct_vram_env,
    configure_worker_oom_score,
    direct_vram_load_context,
    host_mem_available_gib,
    host_rss_mib,
    rocm_safe_sdpa_context,
    trim_host_ram,
    vram_free_gib,
)

configure_direct_vram_env()

from image_creator import (  # noqa: E402
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_MODEL_ID,
    DEFAULT_PADDING,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    PREFIX_PROMPT,
    SUFFIX_PROMPT,
    isolate_and_square,
    load_birefnet_segmenter,
    load_flux2_pipeline,
    sanitize_rgba_image,
)
from image_to_3d import (  # noqa: E402
    DEFAULT_HUNYUAN_MODEL,
    load_hunyuan_shapegen_direct,
    load_hunyuan_texgen_direct,
    postprocess_hunyuan_mesh,
    reset_texgen_render_cache,
    stabilize_texgen_pipelines_fp32_vae,
)

# Minimum host RAM / GPU VRAM headroom required to keep BOTH Stage 1 and Stage 2 models cached
# simultaneously during a cold load without starving desktop apps (Chrome, IDE, local LLM).
# With zero-mmap direct-to-VRAM streaming, steady-state worker CPU RAM is < 2.5 GiB and cold
# load spikes stay under ~3.5-4.7 GiB, so we only evict when host RAM is genuinely tight or
# free VRAM cannot fit the incoming stage.
MIN_HOST_RAM_GIB_FOR_DUAL_WARM_LOAD = 6.0
MIN_FREE_VRAM_GIB_FOR_FLUX_LOAD = 34.0
MIN_FREE_VRAM_GIB_FOR_HUNYUAN_LOAD = 14.0


def set_conv2d_padding_mode(module, seamless_mode: str):
    if module is None:
        return
    import torch.nn as nn

    # PyTorch `Conv2d(padding_mode="circular")` wraps BOTH X and Y axes. Only apply it for true 2D
    # (`xy`) tilesets — applying it to horizontal-only (`x`) parallax vistas wraps dark ground into
    # bright sky and destabilizes tiled FLUX.2 VAE decoding (causing rainbow top-tile artifacts).
    # Horizontal parallax seamlessness is handled cleanly in Rust via `make_horizontal_seamless()`.
    target = "circular" if seamless_mode == "xy" else "zeros"
    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            sub.padding_mode = target


class WarmModelState:
    def __init__(self):
        self.lock = threading.Lock()
        self.last_used = time.monotonic()
        self.flux_entry = None  # (model_id, pipe, device, compute_dtype)
        self.birefnet_entry = None  # (segmenter, device, seg_dtype)
        self.hunyuan_entry = None  # (model_id, shapegen, texgen)

    def loaded_names(self):
        names = []
        if self.flux_entry is not None:
            names.append(f"flux:{self.flux_entry[0]}")
        if self.birefnet_entry is not None:
            names.append("birefnet")
        if self.hunyuan_entry is not None:
            names.append(f"hunyuan3d:{self.hunyuan_entry[0]}")
        return names

    def unload_stage1_locked(self) -> int:
        dropped = 0
        if self.flux_entry is not None:
            self.flux_entry = None
            dropped += 1
        if self.birefnet_entry is not None:
            self.birefnet_entry = None
            dropped += 1
        if dropped > 0:
            trim_host_ram(empty_vram_cache=True)
        return dropped

    def unload_stage2_locked(self) -> int:
        if self.hunyuan_entry is not None:
            self.hunyuan_entry = None
            trim_host_ram(empty_vram_cache=True)
            return 1
        return 0

    def unload_all_locked(self) -> int:
        dropped = len(self.loaded_names())
        self.flux_entry = None
        self.birefnet_entry = None
        self.hunyuan_entry = None
        trim_host_ram(empty_vram_cache=True)
        if dropped > 0:
            print(
                f"[INFO] Warm daemon unloaded {dropped} cached model(s) "
                f"(worker CPU RSS: {host_rss_mib():.0f} MiB, free host RAM: {host_mem_available_gib():.1f} GiB).",
                flush=True,
            )
        return dropped

    def handle_image_gen(self, req: dict) -> dict:
        import warnings
        import torch
        from diffusers.utils import logging as diffusers_logging

        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        diffusers_logging.set_verbosity_error()

        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Missing 'prompt' in image_gen request")

        output_path = Path(req["output"])
        raw_output = Path(req["raw_output"]) if req.get("raw_output") else None
        model_id = str(req.get("model_id") or DEFAULT_MODEL_ID)
        steps = int(req.get("steps", DEFAULT_STEPS))
        guidance_scale = float(req.get("guidance_scale", DEFAULT_GUIDANCE_SCALE))
        seed = int(req.get("seed", DEFAULT_SEED))
        padding = int(req.get("padding", DEFAULT_PADDING))
        no_pose_wrapper = bool(req.get("no_pose_wrapper", False))
        seamless = str(req.get("seamless", "none"))
        skip_isolation = bool(req.get("skip_isolation", False))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_output is not None:
            raw_output.parent.mkdir(parents=True, exist_ok=True)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        seg_dtype = torch.float16 if device == "cuda" else torch.float32

        warm_hit = self.flux_entry is not None and self.flux_entry[0] == model_id
        if not warm_hit:
            if self.flux_entry is not None:
                self.flux_entry = None
            trim_host_ram(empty_vram_cache=True)

            avail_ram = host_mem_available_gib()
            free_vram = vram_free_gib()
            if self.hunyuan_entry is not None and (
                avail_ram < MIN_HOST_RAM_GIB_FOR_DUAL_WARM_LOAD
                or free_vram < MIN_FREE_VRAM_GIB_FOR_FLUX_LOAD
            ):
                self.unload_stage2_locked()
                print(
                    f"[INFO] Evicted cached Hunyuan3D-2 before loading FLUX.2 "
                    f"(free host RAM: {host_mem_available_gib():.1f} GiB, free VRAM: {vram_free_gib():.1f} GiB).",
                    flush=True,
                )

            print(
                f"[STAGE] Warm Daemon loading FLUX.2 ({model_id}) directly into {device}...",
                flush=True,
            )
            pipe = load_flux2_pipeline(model_id, device, compute_dtype)
            self.flux_entry = (model_id, pipe, device, compute_dtype)
            print(
                f"[INFO] FLUX.2 warm in VRAM (worker CPU RSS: {host_rss_mib():.0f} MiB, "
                f"free host RAM: {host_mem_available_gib():.1f} GiB, free VRAM: {vram_free_gib():.1f} GiB).",
                flush=True,
            )
        else:
            print(f"[STAGE] Reusing warm VRAM FLUX.2 ({model_id})...", flush=True)
            pipe = self.flux_entry[1]

        use_xy_circular = seamless == "xy"
        try:
            if use_xy_circular:
                if hasattr(pipe, "transformer"):
                    set_conv2d_padding_mode(pipe.transformer, "xy")
                set_conv2d_padding_mode(pipe.vae, "xy")
                # Disable VAE tiling during 2D circular decode so circular padding wraps the true
                # 1024x1024 outer tile edges instead of internal 512px tiles.
                if hasattr(pipe.vae, "disable_tiling"):
                    pipe.vae.disable_tiling()

            segmenter = None
            if not skip_isolation:
                if self.birefnet_entry is None:
                    print("[STAGE] Warm Daemon loading BiRefNet segmenter...", flush=True)
                    seg_model = load_birefnet_segmenter(device, seg_dtype)
                    self.birefnet_entry = (seg_model, device, seg_dtype)
                segmenter = self.birefnet_entry[0]

            full_prompt = prompt if no_pose_wrapper else f"{PREFIX_PROMPT}{prompt}, {SUFFIX_PROMPT}"

            def step_cb(_pipe, step_idx, _ts, cb_kwargs):
                cur = int(step_idx) + 1
                print(
                    "[PROGRESS] "
                    + json.dumps({"label": "FLUX.2 Denoising (Warm)", "current": cur, "total": steps}),
                    flush=True,
                )
                return cb_kwargs

            with torch.inference_mode():
                gen = torch.Generator(device=device).manual_seed(seed)
                raw_img = pipe(
                    prompt=full_prompt,
                    width=1024,
                    height=1024,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    max_sequence_length=512,
                    generator=gen,
                    callback_on_step_end=step_cb,
                ).images[0]

                if raw_output is not None:
                    raw_img.save(raw_output, format="PNG")

                if skip_isolation:
                    clean_asset = raw_img.convert("RGBA")
                else:
                    clean_asset = isolate_and_square(
                        image=raw_img,
                        segmenter=segmenter,
                        device=device,
                        dtype=seg_dtype,
                        padding=padding,
                    )

                clean_asset.save(output_path, format="PNG")

            del raw_img, clean_asset
        finally:
            if use_xy_circular:
                if hasattr(pipe, "transformer"):
                    set_conv2d_padding_mode(pipe.transformer, "none")
                set_conv2d_padding_mode(pipe.vae, "none")
                if hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
            trim_host_ram(empty_vram_cache=True)

        resolved = str(output_path.resolve())
        print(f"[OUTPUT] {resolved}", flush=True)
        return {"ok": True, "pid": os.getpid(), "output": resolved, "warm_hit": warm_hit}

    def handle_image_to_3d(self, req: dict) -> dict:
        import torch  # noqa: F401
        from PIL import Image

        input_path = Path(req["input"])
        if not input_path.is_file():
            raise FileNotFoundError(f"Input image not found: {input_path}")
        output_path = Path(req["output"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model_id = str(req.get("model_id") or DEFAULT_HUNYUAN_MODEL)

        warm_hit = self.hunyuan_entry is not None and self.hunyuan_entry[0] == model_id
        if not warm_hit:
            if self.hunyuan_entry is not None:
                self.hunyuan_entry = None
            trim_host_ram(empty_vram_cache=True)

            avail_ram = host_mem_available_gib()
            free_vram = vram_free_gib()
            if (self.flux_entry is not None or self.birefnet_entry is not None) and (
                avail_ram < MIN_HOST_RAM_GIB_FOR_DUAL_WARM_LOAD
                or free_vram < MIN_FREE_VRAM_GIB_FOR_HUNYUAN_LOAD
            ):
                self.unload_stage1_locked()
                print(
                    f"[INFO] Evicted cached Stage 1 models before loading Hunyuan3D-2 "
                    f"(free host RAM: {host_mem_available_gib():.1f} GiB, free VRAM: {vram_free_gib():.1f} GiB).",
                    flush=True,
                )

            print(f"[STAGE] Warm Daemon loading Hunyuan3D-2 ({model_id}) directly into VRAM...", flush=True)
            print('[PROGRESS] {"label":"Loading Hunyuan3D-2","percent":15.0}', flush=True)
            shapegen = load_hunyuan_shapegen_direct(model_id)

            # Re-check host RAM / VRAM headroom before loading Stage 2 Paint so desktop apps stay safe
            if (self.flux_entry is not None or self.birefnet_entry is not None) and (
                host_mem_available_gib() < MIN_HOST_RAM_GIB_FOR_DUAL_WARM_LOAD
                or vram_free_gib() < 10.0
            ):
                self.unload_stage1_locked()
                print(
                    f"[INFO] Evicted cached Stage 1 models before loading Hunyuan3D-2 Paint "
                    f"(free host RAM: {host_mem_available_gib():.1f} GiB, free VRAM: {vram_free_gib():.1f} GiB).",
                    flush=True,
                )

            texgen = load_hunyuan_texgen_direct(model_id)
            self.hunyuan_entry = (model_id, shapegen, texgen)
            print(
                f"[INFO] Hunyuan3D-2 warm in VRAM (worker CPU RSS: {host_rss_mib():.0f} MiB, "
                f"free host RAM: {host_mem_available_gib():.1f} GiB, free VRAM: {vram_free_gib():.1f} GiB).",
                flush=True,
            )
        else:
            print(f"[STAGE] Reusing warm VRAM Hunyuan3D-2 ({model_id})...", flush=True)
            _, shapegen, texgen = self.hunyuan_entry
            stabilize_texgen_pipelines_fp32_vae(texgen)

        raw_rgba = Image.open(input_path).convert("RGBA")
        image = sanitize_rgba_image(raw_rgba)
        del raw_rgba

        try:
            print('[PROGRESS] {"label":"3D Geometry DiT (Warm)","percent":45.0}', flush=True)
            mesh = shapegen(image=image)[0]
            print('[PROGRESS] {"label":"Optimizing 3D Mesh & UVs","percent":62.0}', flush=True)
            mesh = postprocess_hunyuan_mesh(mesh)
            print('[PROGRESS] {"label":"Multiview Texture Paint (Warm)","percent":80.0}', flush=True)
            with rocm_safe_sdpa_context():
                mesh = texgen(mesh, image=image)
            print('[PROGRESS] {"label":"Exporting GLB","percent":95.0}', flush=True)
            mesh.export(str(output_path))
            del mesh
        finally:
            reset_texgen_render_cache(texgen)
            del image
            trim_host_ram(empty_vram_cache=True)

        resolved = str(output_path.resolve())
        print(f"[OUTPUT] {resolved}", flush=True)
        return {"ok": True, "pid": os.getpid(), "output": resolved, "warm_hit": warm_hit}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="AssetWright Persistent Warm-VRAM Worker Daemon.")
    p.add_argument(
        "--idle-timeout",
        type=float,
        default=300.0,
        help="Auto-unload cached VRAM weights after N idle seconds (0 = keep loaded indefinitely).",
    )
    return p.parse_args(argv)


def main():
    args = parse_args()
    configure_worker_oom_score(500)

    # Reserve original stdout strictly for JSON-Lines RPC replies; route all library prints/tqdm to stderr!
    rpc_out = sys.stdout
    sys.stdout = sys.stderr

    state = WarmModelState()
    stop_evt = threading.Event()

    if args.idle_timeout > 0:
        def idle_watchdog():
            while not stop_evt.wait(1.0):
                if state.lock.acquire(blocking=False):
                    try:
                        if (
                            state.loaded_names()
                            and (time.monotonic() - state.last_used) >= args.idle_timeout
                        ):
                            state.unload_all_locked()
                    finally:
                        state.lock.release()

        t = threading.Thread(target=idle_watchdog, daemon=True)
        t.start()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op", "")
            with state.lock:
                state.last_used = time.monotonic()
                if op == "ping":
                    reply = {
                        "ok": True,
                        "pid": os.getpid(),
                        "loaded_models": state.loaded_names(),
                    }
                elif op == "image_gen":
                    reply = state.handle_image_gen(req)
                elif op == "image_to_3d":
                    reply = state.handle_image_to_3d(req)
                elif op == "unload":
                    dropped = state.unload_all_locked()
                    reply = {"ok": True, "pid": os.getpid(), "unloaded": dropped}
                elif op == "shutdown":
                    state.unload_all_locked()
                    reply = {"ok": True, "pid": os.getpid(), "shutdown": True}
                    rpc_out.write(json.dumps(reply) + "\n")
                    rpc_out.flush()
                    break
                else:
                    reply = {"ok": False, "error": f"Unknown op: {op}"}
                state.last_used = time.monotonic()
        except Exception as exc:
            trim_host_ram(empty_vram_cache=True)
            traceback.print_exc(file=sys.stderr)
            reply = {"ok": False, "error": str(exc)}

        rpc_out.write(json.dumps(reply) + "\n")
        rpc_out.flush()

    stop_evt.set()


if __name__ == "__main__":
    main()
