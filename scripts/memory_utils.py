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
import json
import os
import struct
import sys
from pathlib import Path


def configure_direct_vram_env() -> None:
    """Must be called BEFORE importing `torch`, `safetensors`, `transformers`, or `diffusers`."""
    os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")


@contextlib.contextmanager
def rocm_safe_sdpa_context():
    """Forces deterministic, memory-bounded chunked math SDPA on AMD ROCm (`torch.version.hip`)
    during `float16` diffusion inference.

    1. On AMD RDNA3.5 (`gfx1151` / Strix Halo), ROCm's fused `flash_sdp` / `mem_efficient_sdp`
       kernels can non-deterministically corrupt `float16` attention activations—especially on
       warm-model reuse runs after `torch.cuda.empty_cache()`—producing solid black `NaN` frames,
       horizontal scanlines, or rainbow stripes in Hunyuan3D-2 Paint (`delight_model` and
       `multiview_model`). Using `math_sdp` produces bit-identical output on every run.
    2. For large multiview attention sequences (e.g. `24,576 x 24,576` tokens in Hunyuan3D-2
       `UNet2p5D`), unchunked `math_sdp` materializes a `~38 GiB` attention matrix in VRAM.
       Chunking along the query sequence dimension when `q_len * k_len > 16M` keeps the exact
       same math result while capping attention scratch VRAM to `~1-1.5 GiB`.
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

    F = torch_mod.nn.functional
    orig_sdpa = F.scaled_dot_product_attention
    max_qk_elems = 16 * 1024 * 1024  # 4096 x 4096

    def chunked_math_sdpa(
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        q_len = query.shape[-2]
        k_len = key.shape[-2]
        if (
            not is_causal
            and dropout_p == 0.0
            and q_len > 256
            and (q_len * k_len) > max_qk_elems
        ):
            chunk_size = max(256, min(1024, max_qk_elems // max(1, k_len)))
            out = torch_mod.empty(
                (*query.shape[:-1], value.shape[-1]),
                device=query.device,
                dtype=query.dtype,
            )
            extra = {}
            if scale is not None:
                extra["scale"] = scale
            if enable_gqa:
                extra["enable_gqa"] = enable_gqa
            for start in range(0, q_len, chunk_size):
                end = min(start + chunk_size, q_len)
                q_chunk = query[..., start:end, :]
                if attn_mask is not None and attn_mask.ndim >= 2 and attn_mask.shape[-2] == q_len:
                    m_chunk = attn_mask[..., start:end, :]
                else:
                    m_chunk = attn_mask
                out[..., start:end, :] = orig_sdpa(
                    q_chunk,
                    key,
                    value,
                    attn_mask=m_chunk,
                    dropout_p=0.0,
                    is_causal=False,
                    **extra,
                )
            return out

        if enable_gqa:
            return orig_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        return orig_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )

    prev_flash = torch_mod.backends.cuda.flash_sdp_enabled()
    prev_mem_eff = torch_mod.backends.cuda.mem_efficient_sdp_enabled()
    prev_math = torch_mod.backends.cuda.math_sdp_enabled()
    torch_mod.backends.cuda.enable_flash_sdp(False)
    torch_mod.backends.cuda.enable_mem_efficient_sdp(False)
    torch_mod.backends.cuda.enable_math_sdp(True)
    F.scaled_dot_product_attention = chunked_math_sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig_sdpa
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


def _safetensors_dtype_map(torch_mod) -> dict:
    return {
        "BOOL": torch_mod.bool,
        "U8": torch_mod.uint8,
        "I8": torch_mod.int8,
        "I16": torch_mod.int16,
        "U16": getattr(torch_mod, "uint16", None),
        "F16": torch_mod.float16,
        "BF16": torch_mod.bfloat16,
        "I32": torch_mod.int32,
        "U32": getattr(torch_mod, "uint32", None),
        "F32": torch_mod.float32,
        "F64": torch_mod.float64,
        "I64": torch_mod.int64,
        "U64": getattr(torch_mod, "uint64", None),
        "F8_E4M3": getattr(torch_mod, "float8_e4m3fn", None),
        "F8_E5M2": getattr(torch_mod, "float8_e5m2", None),
    }


def _drop_fd_range_pagecache(fd: int, offset: int, length: int) -> None:
    if not sys.platform.startswith("linux") or length <= 0:
        return
    fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)
    try:
        os.posix_fadvise(fd, offset, length, fadv_dontneed)
    except OSError:
        pass


class _StreamingSafeSlice:
    """Minimal `PySafeSlice` stand-in backed by `_StreamingSafeOpen`."""

    def __init__(self, parent, key: str, dtype_str: str, shape: list[int]):
        self._parent = parent
        self._key = key
        self._dtype_str = dtype_str
        self._shape = shape

    def get_shape(self) -> list[int]:
        return list(self._shape)

    def get_dtype(self) -> str:
        return self._dtype_str

    def __getitem__(self, slices):
        tensor = self._parent.get_tensor(self._key)
        if slices is Ellipsis or slices == slice(None):
            return tensor
        return tensor[slices]


class _StreamingSafeOpen:
    """Zero-mmap `safetensors.safe_open` replacement for PyTorch on Linux.

    `safetensors.safe_open` mmaps entire multi-GB shards (e.g. 9.5 GB FLUX.2 transformer /
    13.5 GB Mistral text encoder), causing `RssFile` and Linux `VmHWM` to spike by 10–15 GiB
    before the file closes. Reading one tensor at a time with thread-safe `os.pread` and
    evicting each tensor's byte range immediately via `POSIX_FADV_DONTNEED` keeps peak host
    RAM bounded to the single tensor in flight (~50–200 MB).
    """

    def __init__(self, orig_fn, filename, framework="pt", device="cpu", *args, **kwargs):
        self._orig_fn = orig_fn
        self._filename = filename
        self._fallback_handle = None
        self._fd = None
        self._data_base = 0
        self._tensors = {}
        self._metadata = None

        if isinstance(device, int):
            self._device = f"cuda:{device}"
        else:
            self._device = str(device) if device is not None else "cpu"

        can_stream = (
            sys.platform.startswith("linux")
            and framework == "pt"
            and isinstance(filename, (str, os.PathLike))
            and os.path.isfile(filename)
        )
        if can_stream:
            try:
                import torch

                self._torch = torch
                self._dtype_map = _safetensors_dtype_map(torch)
                fd = os.open(os.fspath(filename), os.O_RDONLY)
                try:
                    raw_len = os.pread(fd, 8, 0)
                    if len(raw_len) != 8:
                        raise ValueError("Truncated safetensors header length")
                    header_len = struct.unpack("<Q", raw_len)[0]
                    raw_hdr = os.pread(fd, header_len, 8)
                    if len(raw_hdr) != header_len:
                        raise ValueError("Truncated safetensors JSON header")
                    header = json.loads(raw_hdr.decode("utf-8"))
                    self._metadata = header.pop("__metadata__", None)
                    for meta in header.values():
                        if self._dtype_map.get(meta["dtype"]) is None:
                            raise ValueError(f"Unsupported safetensors dtype: {meta['dtype']}")
                    self._tensors = header
                    self._data_base = 8 + header_len
                    self._fd = fd
                except Exception:
                    os.close(fd)
                    raise
                return
            except Exception:
                self._fd = None

        self._fallback_handle = orig_fn(filename, framework=framework, device=device, *args, **kwargs)

    def __enter__(self):
        if self._fallback_handle is not None:
            return self._fallback_handle.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fallback_handle is not None:
            res = self._fallback_handle.__exit__(exc_type, exc_val, exc_tb)
            self._fallback_handle = None
            if isinstance(self._filename, (str, os.PathLike)):
                drop_file_pagecache(self._filename)
            return res
        if self._fd is not None:
            _drop_fd_range_pagecache(self._fd, 0, 0)
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        return False

    def keys(self):
        if self._fallback_handle is not None:
            return self._fallback_handle.keys()
        return list(self._tensors.keys())

    def offset_keys(self):
        if self._fallback_handle is not None:
            return self._fallback_handle.offset_keys()
        return sorted(self._tensors.keys(), key=lambda k: self._tensors[k]["data_offsets"][0])

    def metadata(self):
        if self._fallback_handle is not None:
            return self._fallback_handle.metadata()
        return self._metadata

    def get_slice(self, key: str):
        if self._fallback_handle is not None:
            return self._fallback_handle.get_slice(key)
        meta = self._tensors[key]
        return _StreamingSafeSlice(self, key, meta["dtype"], meta["shape"])

    def get_tensor(self, key: str, device: str | None = None):
        if self._fallback_handle is not None:
            return self._fallback_handle.get_tensor(key)

        target_dev = self._device if device is None else device
        meta = self._tensors[key]
        dtype = self._dtype_map[meta["dtype"]]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        nbytes = end - start

        if nbytes == 0:
            return self._torch.empty(shape, dtype=dtype, device=target_dev)

        file_off = self._data_base + start
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        pos = 0
        chunk_bytes = 16 * 1024 * 1024
        while pos < nbytes:
            chunk = os.pread(self._fd, min(chunk_bytes, nbytes - pos), file_off + pos)
            if not chunk:
                mv.release()
                raise EOFError(f"Unexpected EOF reading tensor '{key}' from {self._filename}")
            clen = len(chunk)
            mv[pos : pos + clen] = chunk
            pos += clen
        mv.release()
        _drop_fd_range_pagecache(self._fd, file_off, nbytes)

        cpu_tensor = self._torch.frombuffer(buf, dtype=dtype).reshape(shape)
        if target_dev != "cpu":
            gpu_tensor = cpu_tensor.to(device=target_dev)
            del cpu_tensor, buf
            return gpu_tensor
        return cpu_tensor

    def __getattr__(self, name):
        if self._fallback_handle is not None:
            return getattr(self._fallback_handle, name)
        raise AttributeError(name)


def load_safetensors_streaming(
    checkpoint_file: str | os.PathLike,
    device: str = "cuda:0",
    cpu_key_substrs: tuple[str, ...] = (),
) -> dict:
    """Streams every tensor in a `.safetensors` file via `os.pread` + per-tensor
    `POSIX_FADV_DONTNEED` directly onto `device`, avoiding multi-GB `mmap` RSS spikes.
    """
    import safetensors

    state_dict = {}
    with _StreamingSafeOpen(safetensors.safe_open, checkpoint_file, framework="pt", device=device) as f:
        for key in f.offset_keys():
            if cpu_key_substrs and any(sub in key for sub in cpu_key_substrs):
                state_dict[key] = f.get_tensor(key, device="cpu")
            else:
                state_dict[key] = f.get_tensor(key)
    return state_dict


def _load_safetensors_direct_to_gpu(orig_safe_open, checkpoint_file: str | os.PathLike) -> dict:
    """Streams all weight tensors in `checkpoint_file` straight into `cuda:0` VRAM via zero-mmap
    `pread` while keeping tiny `bitsandbytes` `quant_state` JSON metadata tensors on CPU.
    """
    state_dict = {}
    with _StreamingSafeOpen(orig_safe_open, checkpoint_file, framework="pt", device="cuda:0") as f:
        for key in f.offset_keys():
            if "quant_state" in key:
                state_dict[key] = f.get_tensor(key, device="cpu")
            else:
                state_dict[key] = f.get_tensor(key)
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
        return _StreamingSafeOpen(orig_safe_open, filename, *args, **kwargs)

    def wrapped_st_load_file(filename, device="cpu"):
        if isinstance(filename, (str, os.PathLike)) and os.path.isfile(filename):
            target_dev = f"cuda:{device}" if isinstance(device, int) else str(device)
            state_dict = {}
            with _StreamingSafeOpen(orig_safe_open, filename, framework="pt", device=target_dev) as f:
                for key in f.offset_keys():
                    state_dict[key] = f.get_tensor(key)
            return state_dict
        sd = orig_st_load_file(filename, device=device)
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
