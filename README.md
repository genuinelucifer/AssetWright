# AssetWright

![AssetWright Studio](./docs/screenshot.jpg)

**AssetWright** is a local desktop studio for creating ready-to-use 2D and 3D game assets from text prompts or a short game pitch.

> [!IMPORTANT]
> **Hardware Requirement:** This project is targeted at **AMD Strix Halo** unified-memory systems. Peak observed GPU memory usage across the generation pipeline is **~42 GB**, so a **48 GB or 64 GB VRAM carve-out** is sufficient (**96 GB VRAM** tested and recommended if also running a local LLM concurrently).

## What It Does

- **Animated Character & Enemy Spritesheets:** Generates isolated concept art, textured 3D `.glb` models, and multi-clip 2D animation sheets (`walk`, `run`, `idle`, `jump`, `slash`, `shoot`, `cast`, `hurt`, `death`) across side-scroller, top-down, and isometric views.
- **Complete 2D Environment & UI Art:** Creates seamless autotile terrain sheets, scrolling parallax background layers, 3D-rendered world props, multi-size inventory icons, VFX flipbooks, and 9-slice UI panels.
- **Cohesive Multi-Asset Game Packs:** Turns a single-paragraph game idea into a shared color palette and batch asset queue, with a built-in mockup scene stage to preview your hero, enemies, tiles, and backgrounds together.
- **Built-In Sprite Styling & Inspection:** Supports pixel-art downsampling, custom palette locking, `1px` outlines, 2D normal maps, attachment sockets, an interactive 3D model viewer, and a live frame-by-frame animation player.
- **One-Click Game Engine Export:** Exports ready-to-import asset bundles for **Godot 4**, **Bevy**, **Unity**, **Tiled**, **Aseprite**, and **TexturePacker**.

## Setup & Running Locally

See **[SETUP.md](./SETUP.md)** for full instructions on setting up the ROCm Python environment with `uv`, installing headless Blender, and running AssetWright locally.

## License

Dual-licensed under either of **[Apache License, Version 2.0](./LICENSE-APACHE)** or **[MIT License](./LICENSE-MIT)** at your option.  
*(Third-party AI models downloaded separately during setup are governed by their respective licenses on HuggingFace.)*
