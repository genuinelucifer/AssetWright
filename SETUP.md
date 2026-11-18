# AssetWright — Local Setup & Run Guide

AssetWright runs 100% locally on **AMD Ryzen AI Max ("Strix Halo" / `gfx1151`)** Linux systems with **AMD ROCm 7.2**.

- **GPU Memory (VRAM Carve-Out):** Peak observed GPU memory usage across the asset pipeline is **~42 GB**. Configuring **48 GB or 64 GB** of dedicated UMA/VRAM in BIOS is sufficient for AssetWright itself; **96 GB** (our primary tested configuration) gives comfortable extra headroom if you also keep a local LLM loaded on the GPU alongside Warm-VRAM mode.

---

## 1. Required Binaries & System Dependencies

AssetWright and its setup workflow depend on the following command-line binaries and system tools being available locally:

| Binary / Tool | Required? | Purpose |
| :--- | :---: | :--- |
| **`rustc` & `cargo`** (`>= 1.92`) | **Yes** | Compiles and runs the `assetwright` desktop application (`rustup`). |
| **`git`** | **Yes** | Clones this repository and the `Hunyuan3D-2` source repository. |
| **`uv`** | **Yes** | Creates the Python `3.14` virtual environment and installs ROCm + PyPI wheels. |
| **`python3.14`** + **`g++` / `cmake`** | **Yes** | Runs Stage 1/2 ML workers and compiles native C++ / `pybind11` extensions. |
| **`hipcc`** (AMD ROCm `7.2`) | **Yes** | Compiles `custom_rasterizer`'s HIP GPU kernel and provides the ROCm runtime. |
| **`hf`** / **`huggingface-cli`** | **Yes** | Authenticates your local HuggingFace token (`hf auth login`) so Python scripts can pull gated model weights. Installed automatically inside `.venv/bin/` in Step 2.3. |
| **`blender`** (`>= 4.0`) | **Yes** | Invoked headlessly (`blender -b -P ...`) in Stage 3 to auto-rig 3D meshes and render 2D spritesheets, normal maps, props, and VFX. |
| **`xdg-open`** (`xdg-utils`) | **Yes** | Opens generated asset & export folders from the desktop UI. |
| **Local LLM Server** (`lm-studio` / `llama-server` / `ollama`) | *Optional* | Serves `http://127.0.0.1:1234/v1` for **Refine Prompt**, auto-classification, and **Game Idea Pack** planning (manual prompts and offline pack fallback work without it). |

### Installing System Packages, Rust, `uv` & Headless Blender

1. **System Build & GUI Libraries (Ubuntu / Debian):**
   ```bash
   sudo apt update
   sudo apt install -y \
     git build-essential cmake pkg-config python3.14 python3.14-dev \
     libssl-dev libwayland-dev libxkbcommon-dev libvulkan1 xdg-utils
   ```
   Ensure AMD **ROCm `7.2`** (`/opt/rocm`, including `hipcc`) is installed and your Linux user is in the `render` and `video` groups.

2. **Rust Toolchain (`>= 1.92`):**
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   rustup update stable
   cargo --version
   ```

3. **`uv` (Python Environment & Package Manager):**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   uv --version
   ```

4. **Headless Blender (`>= 4.0`, tested with Blender `4.5.16 LTS`):**
   ```bash
   # Option A: Install Blender LTS via Snap
   sudo snap install blender --classic

   # Verify headless CLI access
   blender --version
   ```
   *(Alternatively, extract a Linux tarball from https://www.blender.org/download/ under `~/apps/blender-*` or onto your `PATH`; you can also set a custom binary path inside AssetWright's `⚙ Settings`.)*

---

## 2. Python Environment Setup (with `uv`)

AssetWright runs its ML generation scripts inside an isolated Python `3.14` virtual environment. The pinned versions below are verified end-to-end on Strix Halo ROCm `7.2`.

### Step 2.1 — Create and Activate the `3.14` Virtual Environment

Create `.venv` inside the repository root (auto-detected by AssetWright on launch) or on any drive with ample free space:

```bash
cd /path/to/game_asset_generator
uv venv .venv --python 3.14
source .venv/bin/activate
```

### Step 2.2 — Install PyTorch & Triton for ROCm 7.2 (Requires Custom Index URL)

> [!IMPORTANT]
> Standard PyPI (`pypi.org`) distributes CUDA/CPU builds of `torch` and **does not** host `+rocm7.2` wheels. You **must** pass `--index-url https://download.pytorch.org/whl/rocm7.2` (and `--extra-index-url` on subsequent installs) so `uv` fetches ROCm-enabled `torch`, `torchvision`, `torchaudio`, and `triton-rocm` wheels.

```bash
uv pip install \
  --index-url https://download.pytorch.org/whl/rocm7.2 \
  "torch==2.13.0+rocm7.2" \
  "torchvision==0.28.0+rocm7.2" \
  "torchaudio==2.11.0+rocm7.2" \
  "triton-rocm==3.7.1"
```

### Step 2.3 — Install Stage 1, Stage 2 & HuggingFace CLI Libraries

Pass `--extra-index-url https://download.pytorch.org/whl/rocm7.2 --index-strategy unsafe-best-match` along with the pinned `+rocm7.2` PyTorch packages so `uv` resolves newer PyPI packages (such as `tqdm==4.70.0` and `huggingface_hub==1.28.0`, which installs the `hf` and `huggingface-cli` binaries into `.venv/bin/`) without overwriting your ROCm `torch` wheels:

```bash
uv pip install \
  --extra-index-url https://download.pytorch.org/whl/rocm7.2 \
  --index-strategy unsafe-best-match \
  "torch==2.13.0+rocm7.2" \
  "torchvision==0.28.0+rocm7.2" \
  "torchaudio==2.11.0+rocm7.2" \
  "triton-rocm==3.7.1" \
  "numpy==2.5.2" \
  "scipy==1.18.0" \
  "pillow==12.3.0" \
  "tqdm==4.70.0" \
  "diffusers==0.39.0" \
  "transformers==5.15.0" \
  "accelerate==1.14.0" \
  "bitsandbytes==0.50.2" \
  "safetensors==0.8.0" \
  "huggingface_hub==1.28.0" \
  "peft==0.20.0" \
  "sentencepiece==0.2.2" \
  "protobuf==7.35.1" \
  "timm==1.0.28" \
  "kornia==0.8.3" \
  "einops==0.8.2" \
  "scikit-image==0.26.0" \
  "ninja==1.13.0" \
  "pybind11==3.1.0" \
  "omegaconf==2.4.0" \
  "opencv-python==5.0.0.93" \
  "trimesh==5.0.0" \
  "pymeshlab==2025.7.post1" \
  "pygltflib==1.16.5" \
  "xatlas==0.0.11" \
  "rembg==2.0.80" \
  "onnxruntime==1.31.0"
```

### Step 2.4 — Install `Hunyuan3D-2` (`hy3dgen==2.0.2`) & Native Extensions

Clone `Hunyuan3D-2`, apply the `trust_remote_code=True` compatibility fix required by `diffusers==0.39.0`, compile both native extensions (`custom_rasterizer` and `differentiable_renderer`), and install `hy3dgen` editably into your active `.venv`:

```bash
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git ~/repos/Hunyuan3D-2
cd ~/repos/Hunyuan3D-2

# 1. Patch multiview_utils.py so diffusers>=0.39 loads custom_pipeline cleanly
sed -i 's/custom_pipeline=custom_pipeline_path,/custom_pipeline=custom_pipeline_path, trust_remote_code=True,/' \
  hy3dgen/texgen/utils/multiview_utils.py

# 2. Build & install the HIP/ROCm custom_rasterizer extension against your active .venv
uv pip install --no-build-isolation ./hy3dgen/texgen/custom_rasterizer

# 3. Build the C++ mesh_processor extension in-place inside differentiable_renderer
cd hy3dgen/texgen/differentiable_renderer
python setup.py build_ext --inplace
cd ../../..

# 4. Install hy3dgen editably without altering existing dependencies
uv pip install --no-build-isolation --no-deps -e .
```

### Step 2.5 — Verify Python, GPU & Native Extensions

Confirm all required modules, native C++/HIP extensions, and your Strix Halo GPU VRAM carve-out are visible:

```bash
python -c '
import torch, diffusers, transformers, PIL, custom_rasterizer, hy3dgen
from hy3dgen.texgen.differentiable_renderer import mesh_processor
print("PyTorch:", torch.__version__, "| GPU:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"Device: {p.name} ({p.total_memory / (1024**3):.1f} GiB VRAM)")
print("mesh_processor:", mesh_processor.__file__)
'
```

---

## 3. HuggingFace Model Access & Local Authentication

AssetWright's Python scripts automatically download and load the models below via `huggingface_hub` (~35–45 GB of disk space on first run). Some repositories are **gated** and require accepting license terms on HuggingFace before downloads will succeed.

### Step 3.1 — Visit All Model Links & Accept License Terms

Sign in to [huggingface.co](https://huggingface.co) in your browser, open **every link below**, and click **Agree / Accept License** on any gated model page so your account has access:

1. **FLUX.2-dev (4-bit Quantized — Default Stage 1 Model):**  
   https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit
2. **FLUX.2-dev (Upstream Base Model — Gated License Agreement):**  
   https://huggingface.co/black-forest-labs/FLUX.2-dev  
   *(Accept the Black Forest Labs license here—required for gated FLUX.2 access and if you switch the FLUX model ID in Settings.)*
3. **BiRefNet (Stage 1 Foreground Silhouette & Alpha Segmentation):**  
   https://huggingface.co/ZhengPeng7/BiRefNet
4. **Hunyuan3D-2 (Stage 2 3D Geometry DiT & Multiview Texture Paint):**  
   https://huggingface.co/tencent/Hunyuan3D-2

### Step 3.2 — Log In Locally Using `hf` So Python Scripts Have Your Token

1. Generate a HuggingFace **User Access Token** (with `Read` access) at https://huggingface.co/settings/tokens.
2. *(Optional)* If you want to store the ~40 GB model cache and token on a larger secondary drive instead of `~/.cache/huggingface`, export `HF_HOME` in your shell profile (`~/.bashrc` / `~/.zshrc`) **before** logging in and launching AssetWright:
   ```bash
   export HF_HOME=/path/to/large_drive/huggingface
   ```
3. With your `.venv` activated (which provides the `hf` and `huggingface-cli` binaries), log in and save your token locally:
   ```bash
   source /path/to/game_asset_generator/.venv/bin/activate
   hf auth login
   ```
4. Verify your saved token is active:
   ```bash
   hf auth whoami
   ```
   Once stored (`~/.cache/huggingface/token` or `$HF_HOME/token`), AssetWright's Stage 1, Stage 2, and Warm-VRAM Python workers automatically pick up this token whenever downloading or verifying models.

---

## 4. Building & Running AssetWright

From the repository root:

```bash
cd /path/to/game_asset_generator
cargo run --release
```

### First-Launch Checklist Inside the App

1. **Python Venv Path (Left Sidebar):**
   - If you created `.venv` inside the repo root, AssetWright selects `.venv/bin/python` automatically (`Found` badge in green).
   - If your venv lives elsewhere (e.g., `/d/assetwright_env/.venv/bin/python`), paste or browse to that path in **Python Venv Path**.
2. **Verify Blender & Environment Health (`⚙ Settings`):**
   - Click **⚙ Settings** in the top-right bar.
   - Check that **Blender Binary** shows `Valid` (e.g., `blender` or `/snap/bin/blender`).
   - *(Optional)* Enable **Keep Models Warm in VRAM** if you have `>= 48 GB` VRAM carved out and want `FLUX.2`, `BiRefNet`, and `Hunyuan3D-2` kept resident across back-to-back runs.
   - Click **🩺 Run Environment Diagnostics** in Settings to verify scripts, Python ML imports, ROCm GPU detection, headless Blender, and your optional local LLM server all pass.
3. **Generate Your First Asset:**
   - Enter a prompt on the left sidebar (optionally click **✨ Refine Prompt** if your local LLM server is online) and click **▶ Generate Asset**.
