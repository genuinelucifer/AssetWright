//! Phase 6 integration tests:
//! 1. Verifies real `scripts/worker_daemon.py` NDJSON RPC lifecycle (`ping`, `unload`, `shutdown`).
//! 2. Verifies persistent Warm-VRAM worker reuse (`keep_models_warm: true`, identical OS PID across
//!    consecutive assets with `warm_hit: true`) combined with zero-Python pure-Rust Oklab studio
//!    backdrop isolation (`IsolationBackend::NativeRustStudioFlood`).
//! 3. Verifies one-click multi-engine project bundle export across all 6 engines (`Godot 4`,
//!    `Bevy`, `Aseprite` binary `0xA5E0` + `0x2018` Frame Tags, `Tiled` `.tsx`, `TexturePacker`,
//!    and `Unity` `.png.meta`), while keeping `<project_dir>/assetwright.json` strictly single-JSON.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use assetwright::app::AssetWrightApp;
use assetwright::assets::AssetKind;
use assetwright::config::AppConfig;
use assetwright::daemon::WarmWorkerManager;
use assetwright::exporters::{ExportFormat, inspect_aseprite_header_and_tags};
use assetwright::isolate::IsolationBackend;
use assetwright::pipeline::{CONCEPT_RGBA_FILENAME, PipelineScripts};
use assetwright::project::PROJECT_FILE_NAME;
use assetwright::state::PipelineStage;
use eframe::egui;

#[test]
fn integration_real_worker_daemon_script_ping_unload_and_shutdown() {
    let daemon = WarmWorkerManager::new();
    let script = Path::new("scripts/worker_daemon.py");
    assert!(script.is_file(), "scripts/worker_daemon.py must exist");

    let rep1 = daemon
        .ping(Path::new("/usr/bin/python3"), script, 60)
        .expect("ping real worker_daemon.py");
    assert!(rep1.ok);
    assert!(rep1.pid > 1);
    assert!(rep1.loaded_models.is_empty());

    let rep2 = daemon
        .ping(Path::new("/usr/bin/python3"), script, 60)
        .expect("second ping reuses same process");
    assert_eq!(rep1.pid, rep2.pid, "Warm daemon PID must persist across requests");

    let unloaded = daemon.unload_vram().expect("unload_vram RPC");
    assert_eq!(unloaded, 0);

    daemon.shutdown();
    assert!(daemon.active_pid().is_none());
}

fn create_phase6_warm_shims(dir: &Path) -> (PathBuf, PipelineScripts) {
    fs::create_dir_all(dir).unwrap();

    // Stub `image_creator.py` & `image_to_3d.py` (present for preflight validation; warm mode uses `worker_daemon.py`)
    let s1 = dir.join("image_creator.py");
    fs::write(&s1, "#!/usr/bin/env python3\n").unwrap();
    let s2 = dir.join("image_to_3d.py");
    fs::write(&s2, "#!/usr/bin/env python3\n").unwrap();

    // Mock `worker_daemon.py` keeping in-memory model cache across NDJSON requests & emitting `[PROGRESS]` on stderr
    let daemon_py = dir.join("worker_daemon.py");
    fs::write(
        &daemon_py,
        r#"#!/usr/bin/env python3
import argparse, json, os, pathlib, struct, sys, zlib

def write_png_fn(path, w, h, fn):
    rows = []
    for y in range(h):
        r = bytearray([0])
        for x in range(w):
            r.extend(fn(x, y, w, h))
        rows.append(bytes(r))
    raw = b''.join(rows)
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))

def write_glb(path):
    pos = struct.pack('<9f', -0.5,0,0, 0.5,0,0, 0,1,0)
    idx = struct.pack('<3H2x', 0, 1, 2)
    blob = pos + idx
    gltf = {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"buffers":[{"byteLength":len(blob)}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},{"buffer":0,"byteOffset":36,"byteLength":6,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.5,0,0],"max":[0.5,1,0]},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}]}
    jb = json.dumps(gltf, separators=(',',':')).encode()
    jb += b' ' * ((4 - len(jb) % 4) % 4)
    hdr = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(blob))
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_bytes(hdr + struct.pack('<II', len(jb), 0x4E4F534A) + jb + struct.pack('<II', len(blob), 0x004E4942) + blob)

p = argparse.ArgumentParser()
p.add_argument("--idle-timeout", type=float, default=300.0)
p.parse_args()

rpc_out = sys.stdout
sys.stdout = sys.stderr
loaded = set()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "ping":
        rep = {"ok": True, "pid": os.getpid(), "loaded_models": sorted(loaded)}
    elif op == "image_gen":
        hit = "flux" in loaded
        loaded.add("flux")
        print('[PROGRESS] {"label":"FLUX.2 Warm","current":4,"total":4}', flush=True)
        prompt = req.get("prompt", "")
        out = req["output"]
        if "nine-slice" in prompt:
            # #D3D3D3 outer margin around a 48x36 UI frame with gold 10px corners
            def ui_px(x, y, w, h):
                if x < 8 or x >= w - 8 or y < 8 or y >= h - 8:
                    return (0xD3, 0xD3, 0xD3, 255)
                if (x < 18 or x >= w - 18) and (y < 18 or y >= h - 18):
                    return (240, 195, 65, 255)
                return (34, 42, 60, 255)
            write_png_fn(out, 64, 64, ui_px)
        elif req.get("seamless", "none") != "none":
            write_png_fn(out, 64, 64, lambda x, y, w, h: (76, 158, 92, 255))
        else:
            # #D3D3D3 studio backdrop + crimson hero silhouette + interior #D3D3D3 silver armor core!
            def hero_px(x, y, w, h):
                if 16 <= x < 48 and 14 <= y < 50:
                    if 26 <= x < 38 and 26 <= y < 38:
                        return (0xD3, 0xD3, 0xD3, 255)
                    return (215, 60, 72, 255)
                return (0xD3, 0xD3, 0xD3, 255)
            write_png_fn(out, 64, 64, hero_px)
        rep = {"ok": True, "pid": os.getpid(), "output": out, "warm_hit": hit}
    elif op == "image_to_3d":
        hit = "hunyuan" in loaded
        loaded.add("hunyuan")
        print('[PROGRESS] {"label":"Hunyuan3D Warm","percent":85.0}', flush=True)
        write_glb(req["output"])
        rep = {"ok": True, "pid": os.getpid(), "output": req["output"], "warm_hit": hit}
    elif op == "unload":
        n = len(loaded)
        loaded.clear()
        rep = {"ok": True, "pid": os.getpid(), "unloaded": n}
    elif op == "shutdown":
        rep = {"ok": True, "pid": os.getpid(), "shutdown": True}
        rpc_out.write(json.dumps(rep) + "\n")
        rpc_out.flush()
        break
    rpc_out.write(json.dumps(rep) + "\n")
    rpc_out.flush()
"#,
    )
    .unwrap();

    let s3 = dir.join("blender_3d_to_spritesheet.py");
    fs::write(
        &s3,
        r#"#!/usr/bin/env python3
import argparse, json, pathlib, struct, sys, zlib
def write_png(path, w, h, rgba):
    raw = b''.join(b'\x00' + bytes(rgba) * w for _ in range(h))
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))

s_args = sys.argv[sys.argv.index("--") + 1:]
p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--output", required=True)
p.add_argument("--frames-dir", required=True)
p.add_argument("--meta", required=True)
p.add_argument("--view-side", default="LEFT")
p.add_argument("--camera-mode", default="side")
p.add_argument("--animations", default="walk,slash")
p.add_argument("--cel-shade", action="store_true")
p.add_argument("--emit-normals", default=None)
p.add_argument("--frame-size", type=int, default=64)
a = p.parse_args(s_args)

write_png(a.output, 4 * a.frame_size, 2 * a.frame_size, (220, 90, 75, 255))
if a.emit_normals:
    write_png(a.emit_normals, 4 * a.frame_size, 2 * a.frame_size, (128, 128, 255, 255))

sockets = [{"hand_r": [0.68, 0.52], "head": [0.50, 0.22]} for _ in range(4)]
pathlib.Path(a.meta).write_text(json.dumps({
    "frame_width": a.frame_size,
    "frame_height": a.frame_size,
    "columns": 4,
    "camera_mode": a.camera_mode,
    "rows": [
        {"name": "walk", "frame_count": 4, "frames": [f"walk_{i:02d}" for i in range(4)], "sockets": sockets},
        {"name": "slash", "frame_count": 3, "frames": [f"slash_{i:02d}" for i in range(3)], "sockets": sockets[:3]}
    ]
}))
"#,
    )
    .unwrap();

    let fake_bl = dir.join("fake_blender");
    fs::write(
        &fake_bl,
        "#!/usr/bin/env python3\nimport subprocess, sys\ni = sys.argv.index('-P')\nsys.exit(subprocess.call([sys.executable, sys.argv[i+1]] + sys.argv[i+2:]))\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&fake_bl).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_bl, perms).unwrap();

    (
        fake_bl,
        PipelineScripts {
            image_creator: s1,
            image_to_3d: s2,
            blender_to_spritesheet: s3,
        },
    )
}

fn pump_until_done(app: &mut AssetWrightApp, ctx: &egui::Context) {
    let deadline = Instant::now() + Duration::from_secs(12);
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_ui(ui);
        });
        if !app.stage().is_busy() {
            return;
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("Timed out in stage {:?}", app.stage());
}

fn collect_json_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_json_files(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("json") {
                out.push(p);
            }
        }
    }
}

#[test]
fn integration_phase6_warm_daemon_native_rust_isolation_and_all_6_engine_exporters() {
    let tmp =
        std::env::temp_dir().join(format!("assetwright_phase6_all_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let (fake_bl, scripts) = create_phase6_warm_shims(&tmp.join("shims"));
    let cfg = AppConfig {
        python_venv_path: "/usr/bin/python3".to_string(),
        blender_bin: fake_bl.to_string_lossy().into_owned(),
        output_dir: tmp.join("scratch").to_string_lossy().into_owned(),
        keep_models_warm: true,
        warm_idle_unload_secs: 120,
        isolation_backend: IsolationBackend::NativeRustStudioFlood,
        emit_normal_map: true,
        frame_size: 64,
        ..AppConfig::default()
    };

    let mut app = AssetWrightApp::new_headless(tmp.join("config.json"), cfg);
    app.set_scripts(scripts);
    let ctx = egui::Context::default();

    let proj_dir = app
        .create_project(tmp.join("projects"), "Phase6 Export Demo")
        .expect("create project");

    // 1. Asset 1 (`main_character`): Humanoid with normal maps + sockets via Warm Daemon + NativeRustStudioFlood!
    app.config_mut().asset_kind = AssetKind::HumanoidCharacter;
    app.config_mut().emit_normal_map = true;
    app.set_raw_prompt("crimson knight with silver chestplate");
    app.spawn_full_generation(ctx.clone());
    pump_until_done(&mut app, &ctx);
    assert_eq!(app.stage(), &PipelineStage::Completed);

    let daemon_pid_1 = app
        .warm_daemon_pid()
        .expect("warm worker daemon must stay alive after Asset 1");

    // Verify Pure-Rust Oklab studio flood stripped outer `#D3D3D3` while preserving interior `#D3D3D3` silver chestplate!
    let hero_concept_png = proj_dir
        .join("assets")
        .join("main_character")
        .join(CONCEPT_RGBA_FILENAME);
    let hero_rgba = image::open(&hero_concept_png).unwrap().to_rgba8();
    assert_eq!(hero_rgba.get_pixel(0, 0).0[3], 0, "Outer studio backdrop must be transparent");
    assert_eq!(
        hero_rgba.get_pixel(32, 32).0[3],
        255,
        "Interior #D3D3D3 silver armor core must stay opaque"
    );

    // 2. Asset 2 (`dungeon_tiles`): SeamlessTileset reusing the EXACT SAME warm daemon PID!
    let _tiles_id = app.add_project_asset("Dungeon Tiles").unwrap();
    app.config_mut().asset_kind = AssetKind::SeamlessTileset;
    app.config_mut().frame_size = 32;
    app.set_raw_prompt("mossy dungeon cobble tileset");
    app.spawn_full_generation(ctx.clone());
    pump_until_done(&mut app, &ctx);
    assert_eq!(app.stage(), &PipelineStage::Completed);
    assert_eq!(
        app.warm_daemon_pid(),
        Some(daemon_pid_1),
        "Asset 2 must reuse the exact same persistent warm daemon OS PID"
    );

    // 3. Asset 3 (`dialogue_box`): UiNineSlice isolated in pure Rust + 9-slice margin detection!
    let _ui_id = app.add_project_asset("Dialogue Box").unwrap();
    app.config_mut().asset_kind = AssetKind::UiNineSlice;
    app.set_raw_prompt("ornate gold 9-slice dialogue box");
    app.spawn_full_generation(ctx.clone());
    pump_until_done(&mut app, &ctx);
    assert_eq!(app.stage(), &PipelineStage::Completed);
    assert_eq!(app.warm_daemon_pid(), Some(daemon_pid_1));

    // 4. Export the entire 3-asset project across ALL 6 game engine formats!
    let export_dir = tmp.join("exported_bundles");
    let export_summary = app
        .export_open_project_bundle(&ExportFormat::ALL, &export_dir, 12.0)
        .expect("export full project bundle across 6 formats");
    assert!(export_summary.written_files.len() >= 20);

    // Verify Godot 4 outputs (`.tres` SpriteFrames with CanvasTexture normal binding, TileSet, and 9-slice StyleBoxTexture)
    let godot_hero = fs::read_to_string(export_dir.join("godot4/main_character_frames.tres"))
        .expect("Godot 4 SpriteFrames .tres");
    assert!(godot_hero.contains("[gd_resource type=\"SpriteFrames\""));
    assert!(godot_hero.contains("[sub_resource type=\"CanvasTexture\""));
    assert!(godot_hero.contains("normal_texture = ExtResource(\"2_normal\")"));
    assert!(godot_hero.contains("\"name\": &\"walk\""));
    assert!(godot_hero.contains("\"loop\": false,\n\"name\": &\"slash\""));

    let godot_tiles = fs::read_to_string(export_dir.join("godot4/dungeon_tiles_tileset.tres"))
        .expect("Godot 4 TileSet .tres");
    assert!(godot_tiles.contains("[gd_resource type=\"TileSet\""));
    assert!(godot_tiles.contains("TileSetAtlasSource"));

    let godot_ui = fs::read_to_string(export_dir.join("godot4/dialogue_box_stylebox.tres"))
        .expect("Godot 4 StyleBoxTexture .tres");
    assert!(godot_ui.contains("[gd_resource type=\"StyleBoxTexture\""));
    assert!(godot_ui.contains("texture_margin_left ="));

    // Verify Bevy outputs (`.atlas.ron` + `_bevy_loader.rs`)
    let bevy_ron =
        fs::read_to_string(export_dir.join("bevy/main_character.atlas.ron")).expect("Bevy RON");
    assert!(bevy_ron.contains("normal_texture: Some(\"main_character_normal.png\")"));
    assert!(bevy_ron.contains("(name: \"slash\", first: 4, last: 6, looping: false)"));
    let bevy_rs = fs::read_to_string(export_dir.join("bevy/main_character_bevy_loader.rs"))
        .expect("Bevy Rust loader");
    assert!(bevy_rs.contains("TextureAtlasLayout::from_grid"));
    assert!(bevy_rs.contains("pub const CLIP_WALK: (usize, usize) = (0, 3);"));
    assert!(bevy_rs.contains("pub const CLIP_SLASH: (usize, usize) = (4, 6);"));

    // Verify Binary Aseprite output (`0xA5E0` header + `0x2018` Frame Tags)
    let ase_bytes =
        fs::read(export_dir.join("aseprite/main_character.aseprite")).expect("Aseprite binary");
    let ase_info = inspect_aseprite_header_and_tags(&ase_bytes).expect("parse Aseprite binary");
    assert_eq!(ase_info.magic, 0xA5E0);
    assert_eq!(ase_info.frame_count, 7);
    assert_eq!(ase_info.width, 64);
    assert_eq!(ase_info.height, 64);
    assert_eq!(
        ase_info.tag_names,
        vec![("walk".to_string(), 0, 3), ("slash".to_string(), 4, 6)]
    );

    // Verify Tiled `.tsx` XML
    let tsx = fs::read_to_string(export_dir.join("tiled/main_character.tsx")).expect("Tiled .tsx");
    assert!(tsx.contains("<tileset version=\"1.10\""));
    assert!(tsx.contains("<animation>"));

    // Verify TexturePacker `.json` Hash (including bone sockets!)
    let tp_raw = fs::read_to_string(export_dir.join("texturepacker/main_character_tp.json"))
        .expect("TexturePacker JSON");
    let tp_val: serde_json::Value = serde_json::from_str(&tp_raw).expect("valid TP JSON");
    assert!(tp_val["frames"]["walk_00"]["sockets"]["hand_r"].is_array());
    assert_eq!(tp_val["animations"]["slash"].as_array().unwrap().len(), 3);

    // Verify Unity `.png.meta` YAML (`spriteMode: 2` + bottom-left `y:` coords)
    let unity_meta =
        fs::read_to_string(export_dir.join("unity/main_character_spritesheet.png.meta"))
            .expect("Unity .png.meta");
    assert!(unity_meta.contains("spriteMode: 2"));
    assert!(unity_meta.contains("name: main_character_walk_00"));
    assert!(unity_meta.contains("y: 64")); // top row in 128px-tall sheet -> bottom-left y = 64!

    // Verify `<project_dir>/assetwright.json` is still strictly the ONLY `.json` file inside `proj_dir`!
    let mut proj_jsons = Vec::new();
    collect_json_files(&proj_dir, &mut proj_jsons);
    assert_eq!(proj_jsons, vec![proj_dir.join(PROJECT_FILE_NAME)]);

    // Verify explicit VRAM unload + clean daemon shutdown
    let unloaded = app.unload_warm_vram();
    assert_eq!(unloaded, 2, "Warm daemon cached both flux and hunyuan");
    app.shutdown_warm_daemon();
    assert!(app.warm_daemon_pid().is_none());

    let _ = fs::remove_dir_all(&tmp);
}
