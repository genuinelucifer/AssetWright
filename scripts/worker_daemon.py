#!/usr/bin/env python3
"""Phase 6.2 Persistent Warm-VRAM Worker Daemon (`stdin` / `stdout` NDJSON RPC).

Keeps `FLUX.2`, `BiRefNet`, and `Hunyuan3D-2` resident in GPU/unified memory across back-to-back
requests (eliminating multi-second cold weight loads during multi-asset Game Idea Pack runs),
while streaming `[PROGRESS]` + `tqdm` updates over `stderr` and auto-unloading after `--idle-timeout`.
"""

import argparse
import gc
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

# Import shared prompt wrappers & isolation helper from sibling `image_creator.py`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from image_creator import (  # noqa: E402
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_MODEL_ID,
    DEFAULT_PADDING,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    PREFIX_PROMPT,
    SUFFIX_PROMPT,
    isolate_and_square,
)
from image_to_3d import DEFAULT_HUNYUAN_MODEL  # noqa: E402


def set_conv2d_padding_mode(module, seamless_mode: str):
    if module is None:
        return
    import torch.nn as nn

    target = "circular" if seamless_mode in ("x", "y", "xy") else "zeros"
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

    def unload_all_locked(self) -> int:
        dropped = len(self.loaded_names())
        self.flux_entry = None
        self.birefnet_entry = None
        self.hunyuan_entry = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if dropped > 0:
            print(f"[INFO] Warm daemon unloaded {dropped} cached model(s) from VRAM.", flush=True)
        return dropped

    def handle_image_gen(self, req: dict) -> dict:
        import warnings
        import torch
        from diffusers import Flux2Pipeline
        from diffusers.utils import logging as diffusers_logging
        from transformers import AutoModelForImageSegmentation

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
            print(f"[STAGE] Warm Daemon loading FLUX.2 ({model_id}) on {device}...", flush=True)
            pipe = Flux2Pipeline.from_pretrained(model_id, torch_dtype=compute_dtype).to(device)
            pipe.vae.enable_slicing()
            pipe.vae.enable_tiling()
            self.flux_entry = (model_id, pipe, device, compute_dtype)
        else:
            print(f"[STAGE] Reusing warm VRAM FLUX.2 ({model_id})...", flush=True)
            pipe = self.flux_entry[1]

        if hasattr(pipe, "transformer"):
            set_conv2d_padding_mode(pipe.transformer, seamless)
        set_conv2d_padding_mode(pipe.vae, seamless)

        segmenter = None
        if not skip_isolation:
            if self.birefnet_entry is None:
                print("[STAGE] Warm Daemon loading BiRefNet segmenter...", flush=True)
                seg_model = (
                    AutoModelForImageSegmentation.from_pretrained(
                        "ZhengPeng7/BiRefNet",
                        trust_remote_code=True,
                    )
                    .to(device=device, dtype=seg_dtype)
                    .eval()
                )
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

        resolved = str(output_path.resolve())
        print(f"[OUTPUT] {resolved}", flush=True)
        return {"ok": True, "pid": os.getpid(), "output": resolved, "warm_hit": warm_hit}

    def handle_image_to_3d(self, req: dict) -> dict:
        from PIL import Image
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        input_path = Path(req["input"])
        if not input_path.is_file():
            raise FileNotFoundError(f"Input image not found: {input_path}")
        output_path = Path(req["output"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model_id = str(req.get("model_id") or DEFAULT_HUNYUAN_MODEL)

        warm_hit = self.hunyuan_entry is not None and self.hunyuan_entry[0] == model_id
        if not warm_hit:
            print(f"[STAGE] Warm Daemon loading Hunyuan3D-2 ({model_id})...", flush=True)
            print('[PROGRESS] {"label":"Loading Hunyuan3D-2","percent":15.0}', flush=True)
            shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id)
            texgen = Hunyuan3DPaintPipeline.from_pretrained(model_id)
            self.hunyuan_entry = (model_id, shapegen, texgen)
        else:
            print(f"[STAGE] Reusing warm VRAM Hunyuan3D-2 ({model_id})...", flush=True)
            _, shapegen, texgen = self.hunyuan_entry

        image = Image.open(input_path).convert("RGBA")
        print('[PROGRESS] {"label":"3D Geometry DiT (Warm)","percent":45.0}', flush=True)
        mesh = shapegen(image=image)[0]
        print('[PROGRESS] {"label":"Multiview Texture Paint (Warm)","percent":80.0}', flush=True)
        mesh = texgen(mesh, image=image)
        print('[PROGRESS] {"label":"Exporting GLB","percent":95.0}', flush=True)
        mesh.export(str(output_path))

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
            traceback.print_exc(file=sys.stderr)
            reply = {"ok": False, "error": str(exc)}

        rpc_out.write(json.dumps(reply) + "\n")
        rpc_out.flush()

    stop_evt.set()


if __name__ == "__main__":
    main()
