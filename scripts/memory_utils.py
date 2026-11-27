#!/usr/bin/env python3
"""Host-RAM & Direct-to-VRAM memory management helpers for AssetWright ML workers.

On unified-memory AMD Strix Halo systems configured with a large BIOS VRAM carve-out (e.g.,
96 GB VRAM leaving ~30 GiB Linux System RAM), staging multi-gigabyte diffusion checkpoints in
CPU RAM or retaining freed `glibc` heap arenas (`anon-rss`) can starve desktop apps (Chrome,
IDE, GNOME, local LLM) and trigger the Linux OOM killer. These helpers:
1. Enable `SAFETENSORS_FAST_GPU=1` before importing `torch`/`safetensors` so weights stream
   directly into GPU VRAM instead of staging on CPU heap.
2. Reclaim freed Python/C++ heap pages back to the OS kernel immediately via `libc.malloc_trim(0)`.
3. Raise the disposable ML worker's `oom_score_adj` so the Linux kernel never kills the desktop
   session or the parent `assetwright` GUI process under external memory pressure.
"""

import contextlib
import ctypes
import gc
import os
import sys
from pathlib import Path


def configure_direct_vram_env() -> None:
    """Must be called BEFORE importing `torch`, `safetensors`, `transformers`, or `diffusers`."""
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")


@contextlib.contextmanager
def rocm_safe_sdpa_context():
    """Forces deterministic math SDPA on AMD ROCm (`torch.version.hip`) during `float16`
    diffusion inference.

    On AMD RDNA3.5 (`gfx1151` / Strix Halo), ROCm's fused `flash_sdp` / `mem_efficient_sdp`
    kernels can non-deterministically corrupt `float16` attention activations—especially on
    warm-model reuse runs after `torch.cuda.empty_cache()`—producing solid black `NaN` frames,
    horizontal scanlines, or rainbow stripes in Hunyuan3D-2 Paint (`delight_model` and
    `multiview_model`). Using `math_sdp` produces bit-identical output on every run.
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        try:
            import torch as torch_mod
        except ImportError:
            yield
            return
    if getattr(torch_mod.version, "hip", None) is None or not torch_mod.cuda.is_available():
        yield
        return

    prev_flash = torch_mod.backends.cuda.flash_sdp_enabled()
    prev_mem_eff = torch_mod.backends.cuda.mem_efficient_sdp_enabled()
    prev_math = torch_mod.backends.cuda.math_sdp_enabled()
    torch_mod.backends.cuda.enable_flash_sdp(False)
    torch_mod.backends.cuda.enable_mem_efficient_sdp(False)
    torch_mod.backends.cuda.enable_math_sdp(True)
    try:
        yield
    finally:
        torch_mod.backends.cuda.enable_flash_sdp(prev_flash)
        torch_mod.backends.cuda.enable_mem_efficient_sdp(prev_mem_eff)
        torch_mod.backends.cuda.enable_math_sdp(prev_math)


def drop_file_pagecache(path: str | os.PathLike) -> None:
    """Advises the Linux kernel (`POSIX_FADV_DONTNEED`) to immediately evict clean file-backed
    mmap/read pages for `path` so multi-GB `.safetensors` shards do not accumulate in System RAM.
    """
    if not sys.platform.startswith("linux"):
        return
    fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, fadv_dontneed)
        finally:
            os.close(fd)
    except OSError:
        pass


def configure_worker_oom_score(target_score: int = 500) -> None:
    """Raises `/proc/self/oom_score_adj` on Linux so desktop daemons and the parent GUI stay safe."""
    if not sys.platform.startswith("linux"):
        return
    adj_path = "/proc/self/oom_score_adj"
    try:
        with open(adj_path, "r", encoding="utf-8") as f:
            current = int(f.read().strip())
        if current < target_score:
            with open(adj_path, "w", encoding="utf-8") as f:
                f.write(f"{target_score}\n")
    except OSError:
        pass


def trim_host_ram(empty_vram_cache: bool = True) -> None:
    """Runs Python GC, optionally releases unused PyTorch caching-allocator blocks, and returns
    freed `glibc` CPU heap pages (`anon-rss`) back to the Linux kernel via `malloc_trim(0)`.
    """
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if empty_vram_cache and torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass

    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass


def host_mem_available_gib() -> float:
    """Returns Linux `MemAvailable` in GiB (or `inf` when unavailable on non-Linux hosts)."""
    if not sys.platform.startswith("linux"):
        return float("inf")
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return float("inf")


def host_rss_mib() -> float:
    """Returns current process `VmRSS` in MiB on Linux (`0.0` otherwise)."""
    if not sys.platform.startswith("linux"):
        return 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


def vram_free_gib() -> float:
    """Returns currently free GPU VRAM in GiB (`inf` when CUDA/ROCm is unavailable)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return float("inf")
    try:
        if torch_mod.cuda.is_available():
            free_bytes, _total_bytes = torch_mod.cuda.mem_get_info()
            return free_bytes / (1024.0**3)
    except Exception:
        pass
    return float("inf")


class _PagecacheDroppingSafeOpen:
    """Thin proxy around `safetensors.safe_open` that evicts OS file pagecache on close."""

    def __init__(self, orig_fn, filename, *args, **kwargs):
        self._filename = filename
        self._handle = orig_fn(filename, *args, **kwargs)

    def __enter__(self):
        return self._handle.__enter__()

    def __exit__(self, exc_type, exc_val, exc_tb):
        res = self._handle.__exit__(exc_type, exc_val, exc_tb)
        self._handle = None
        if isinstance(self._filename, (str, os.PathLike)):
            drop_file_pagecache(self._filename)
        return res

    def __getattr__(self, name):
        return getattr(self._handle, name)


def _load_safetensors_direct_to_gpu(orig_safe_open, checkpoint_file: str | os.PathLike) -> dict:
    """Streams all weight tensors in `checkpoint_file` straight into `cuda:0` VRAM while keeping
    tiny `bitsandbytes` `quant_state` JSON metadata tensors (~120 bytes each) on CPU.
    """
    state_dict = {}
    meta_keys = []
    with orig_safe_open(checkpoint_file, framework="pt", device="cuda:0") as f_gpu:
        for key in f_gpu.keys():
            if "quant_state" in key:
                meta_keys.append(key)
            else:
                state_dict[key] = f_gpu.get_tensor(key)

    if meta_keys:
        with orig_safe_open(checkpoint_file, framework="pt", device="cpu") as f_cpu:
            for key in meta_keys:
                state_dict[key] = f_cpu.get_tensor(key)

    drop_file_pagecache(checkpoint_file)
    return state_dict


@contextlib.contextmanager
def direct_vram_load_context(
    stream_diffusers_shards_to_gpu: bool = False,
    min_free_vram_gib: float = 14.0,
):
    """Eliminates multi-GB System RAM spikes during `diffusers`, `transformers`, and `Hunyuan3D-2`
    `.safetensors` loading by:
    1. When `stream_diffusers_shards_to_gpu=True` (for `device_map="cuda"` pipelines like `FLUX.2`),
       streaming `.safetensors` shards directly into `cuda:0` VRAM instead of staging 9.5 GB shard
       dicts on CPU RAM (`map_location="cpu"`).
    2. Wrapping `safetensors.safe_open` AND `safetensors.torch.load_file` so every model shard
       loaded by `FLUX.2`, `BiRefNet`, or `Hunyuan3D-2` immediately evicts its Linux file pagecache
       (`POSIX_FADV_DONTNEED`) and trims `glibc` CPU heap (`malloc_trim(0)`).
    """
    try:
        import torch
        import safetensors
        import safetensors.torch as st_torch
    except ImportError:
        yield
        return

    if not torch.cuda.is_available():
        yield
        return

    orig_safe_open = safetensors.safe_open
    orig_st_load_file = st_torch.load_file
    orig_torch_load = torch.load
    patched_modules = []

    def wrapped_safe_open(filename, *args, **kwargs):
        return _PagecacheDroppingSafeOpen(orig_safe_open, filename, *args, **kwargs)

    def wrapped_st_load_file(filename, *args, **kwargs):
        sd = orig_st_load_file(filename, *args, **kwargs)
        if isinstance(filename, (str, os.PathLike)):
            drop_file_pagecache(filename)
        return sd

    import zipfile

    def wrapped_torch_load(f, *args, **kwargs):
        map_loc = kwargs.get("map_location")
        targets_gpu = (
            (isinstance(map_loc, str) and map_loc.startswith("cuda"))
            or (isinstance(map_loc, torch.device) and map_loc.type == "cuda")
        )
        if isinstance(f, (str, os.PathLike)) and "mmap" not in kwargs and not targets_gpu:
            try:
                if zipfile.is_zipfile(f):
                    kwargs["mmap"] = True
            except OSError:
                pass
        res = orig_torch_load(f, *args, **kwargs)
        if isinstance(f, (str, os.PathLike)):
            drop_file_pagecache(f)
        return res

    safetensors.safe_open = wrapped_safe_open
    st_torch.load_file = wrapped_st_load_file
    torch.load = wrapped_torch_load
    if getattr(st_torch, "safe_open", None) is orig_safe_open:
        st_torch.safe_open = wrapped_safe_open
        patched_modules.append((st_torch, "safe_open", orig_safe_open))

    try:
        import transformers.modeling_utils as tf_mu

        if getattr(tf_mu, "safe_open", None) is orig_safe_open:
            tf_mu.safe_open = wrapped_safe_open
            patched_modules.append((tf_mu, "safe_open", orig_safe_open))
    except ImportError:
        pass

    mlu = None
    orig_load_state_dict = None
    orig_load_shard_file = None
    try:
        import diffusers.models.model_loading_utils as _mlu

        mlu = _mlu
        orig_load_state_dict = mlu.load_state_dict
        orig_load_shard_file = mlu._load_shard_file

        def fast_load_state_dict(
            checkpoint_file,
            dduf_entries=None,
            disable_mmap=False,
            map_location="cpu",
        ):
            is_cpu_map = map_location == "cpu" or map_location == torch.device("cpu")
            if (
                stream_diffusers_shards_to_gpu
                and isinstance(checkpoint_file, (str, os.PathLike))
                and str(checkpoint_file).endswith(".safetensors")
                and not dduf_entries
                and is_cpu_map
                and vram_free_gib() >= min_free_vram_gib
            ):
                return _load_safetensors_direct_to_gpu(orig_safe_open, checkpoint_file)

            sd = orig_load_state_dict(
                checkpoint_file,
                dduf_entries=dduf_entries,
                disable_mmap=disable_mmap,
                map_location=map_location,
            )
            if isinstance(checkpoint_file, (str, os.PathLike)):
                drop_file_pagecache(checkpoint_file)
            return sd

        def fast_load_shard_file(shard_file, *args, **kwargs):
            res = orig_load_shard_file(shard_file, *args, **kwargs)
            if isinstance(shard_file, (str, os.PathLike)):
                drop_file_pagecache(shard_file)
            trim_host_ram(empty_vram_cache=True)
            return res

        mlu.load_state_dict = fast_load_state_dict
        mlu._load_shard_file = fast_load_shard_file
    except ImportError:
        mlu = None

    try:
        yield
    finally:
        safetensors.safe_open = orig_safe_open
        st_torch.load_file = orig_st_load_file
        torch.load = orig_torch_load
        for mod, attr, orig_val in patched_modules:
            setattr(mod, attr, orig_val)
        if mlu is not None:
            if orig_load_state_dict is not None:
                mlu.load_state_dict = orig_load_state_dict
            if orig_load_shard_file is not None:
                mlu._load_shard_file = orig_load_shard_file
        trim_host_ram(empty_vram_cache=False)
