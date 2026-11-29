//! Phase 4 integration tests:
//! Verifies automatic asset-type classification (`spawn_asset_classification`) and end-to-end
//! execution across all diverse 2D asset pipelines inside a `ProjectWorkspace`:
//! - `ItemIcon2D` (Stage 1 only -> multi-resolution `32/64/128/256` icon pack)
//! - `SeamlessTileset` (`--seamless xy --skip-isolation` -> 16-tile `4×4` Autotile sheet + `TiledRepeat3x3`)
//! - `ParallaxBackground` (`--seamless x --skip-isolation` -> 4 depth layers + live `ParallaxScroll`)
//! - `UiNineSlice` (automatic `[left, right, top, bottom]` 9-slice margin detection + guides)
//! - `CreatureMonster`, `Prop3D`, and `VfxFlipbook` (`blender_multi_asset.py` routing).

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use assetwright::app::AssetWrightApp;
use assetwright::assets::{AssetKind, CreatureArchetype, PropAnimStyle, VfxPreset};
use assetwright::config::AppConfig;
use assetwright::pipeline::PipelineScripts;
use assetwright::state::PipelineStage;
use eframe::egui;

fn create_phase4_shims(dir: &Path) -> (std::path::PathBuf, PipelineScripts) {
    fs::create_dir_all(dir).unwrap();

    let s1 = dir.join("image_creator.py");
    fs::write(
        &s1,
        r#"#!/usr/bin/env python3
import argparse, pathlib, struct, zlib

def write_png_fn(path, w, h, pixel_fn):
    raw_rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend(pixel_fn(x, y, w, h))
        raw_rows.append(bytes(row))
    raw = b''.join(raw_rows)
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))

p = argparse.ArgumentParser()
p.add_argument("--prompt", required=True)
p.add_argument("--output", required=True)
p.add_argument("--raw-output", default=None)
p.add_argument("--model-id", default="")
p.add_argument("--steps", type=int, default=28)
p.add_argument("--guidance-scale", type=float, default=4.0)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--no-pose-wrapper", action="store_true")
p.add_argument("--seamless", default="none")
p.add_argument("--skip-isolation", action="store_true")
a = p.parse_args()

# Record received flags for assertions
pathlib.Path(a.output).parent.mkdir(parents=True, exist_ok=True)
if "nine-slice" in a.prompt:
    # 64x48 UI frame with 10px ornate gold corners
    write_png_fn(a.output, 64, 48, lambda x, y, w, h: (240, 195, 65, 255) if ((x < 10 or x >= w - 10) and (y < 10 or y >= h - 10)) else (32, 38, 54, 255))
elif a.skip_isolation:
    write_png_fn(a.output, 64, 64, lambda x, y, w, h: (85, 165, 95, 255))
else:
    write_png_fn(a.output, 64, 64, lambda x, y, w, h: (235, 80, 95, 255) if (12 <= x < 52 and 10 <= y < 54) else (0, 0, 0, 0))
"#,
    )
    .unwrap();

    let s2 = dir.join("image_to_3d.py");
    fs::write(
        &s2,
        r#"#!/usr/bin/env python3
import argparse, json, pathlib, struct
p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
pos = struct.pack('<9f', -0.5,0,0, 0.5,0,0, 0,1,0)
idx = struct.pack('<3H2x', 0, 1, 2)
blob = pos + idx
gltf = {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"buffers":[{"byteLength":len(blob)}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},{"buffer":0,"byteOffset":36,"byteLength":6,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.5,0,0],"max":[0.5,1,0]},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}]}
jb = json.dumps(gltf, separators=(',',':')).encode()
jb += b' ' * ((4 - len(jb) % 4) % 4)
hdr = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(blob))
pathlib.Path(a.output).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(a.output).write_bytes(hdr + struct.pack('<II', len(jb), 0x4E4F534A) + jb + struct.pack('<II', len(blob), 0x004E4942) + blob)
"#,
    )
    .unwrap();

    let s3_humanoid = dir.join("blender_3d_to_spritesheet.py");
    fs::write(&s3_humanoid, "#!/usr/bin/env python3\n").unwrap();

    // Sibling `blender_multi_asset.py` shim picked up automatically by `multi_asset_blender_script()`
    let s3_multi = dir.join("blender_multi_asset.py");
    fs::write(
        &s3_multi,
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
p.add_argument("--mode", required=True)
p.add_argument("--model", default=None)
p.add_argument("--output", required=True)
p.add_argument("--frames-dir", required=True)
p.add_argument("--meta", required=True)
p.add_argument("--archetype", default="quadruped")
p.add_argument("--prop-style", default="spin")
p.add_argument("--vfx-preset", default="slash")
p.add_argument("--view-side", default="LEFT")
p.add_argument("--camera-mode", default="side")
p.add_argument("--animations", default="")
p.add_argument("--cel-shade", action="store_true")
p.add_argument("--emit-normals", default=None)
p.add_argument("--frame-size", type=int, default=64)
a = p.parse_args(s_args)

row_name = a.vfx_preset if a.mode == "vfx" else (a.archetype if a.mode == "creature" else a.prop_style)
cols = 8 if a.mode == "prop" else 6
write_png(a.output, cols * a.frame_size, a.frame_size, (255, 160, 50, 255))
pathlib.Path(a.meta).write_text(json.dumps({
    "frame_width": a.frame_size,
    "frame_height": a.frame_size,
    "columns": cols,
    "camera_mode": a.mode,
    "rows": [{"name": row_name, "frame_count": cols, "frames": [f"{row_name}_{i:02d}" for i in range(cols)]}]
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
            blender_to_spritesheet: s3_humanoid,
        },
    )
}

fn pump_idle(app: &mut AssetWrightApp, ctx: &egui::Context) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        if !app.stage().is_busy() {
            return;
        }
        thread::sleep(Duration::from_millis(15));
    }
    panic!("Pipeline did not finish in time: {:?}", app.stage());
}

#[test]
fn integration_phase4_all_multi_asset_pipelines_and_auto_classification() {
    let tmp = std::env::temp_dir().join("assetwright_phase4_multi_assets");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let (fake_bl, scripts) = create_phase4_shims(&tmp.join("shims"));
    let mut cfg = AppConfig::default();
    cfg.python_venv_path = "python3".to_string();
    cfg.blender_bin = fake_bl.to_string_lossy().into_owned();
    cfg.llm_base_url = "http://127.0.0.1:9/v1".to_string(); // offline -> instant heuristic fallback
    cfg.frame_size = 32;

    let ctx = egui::Context::default();
    let mut app = AssetWrightApp::new_headless(tmp.join("config.json"), cfg);
    app.set_scripts(scripts);

    let proj_dir = app
        .create_project(tmp.join("projects"), "Multi Asset Kit")
        .unwrap();

    // 1. Auto-classify + generate Pure-2D `ItemIcon2D` (multi-size icon pack, zero Blender needed!)
    app.set_raw_prompt("glowing ruby health potion icon");
    app.spawn_asset_classification(ctx.clone());
    assert_eq!(app.config().asset_kind, AssetKind::ItemIcon2D);
    app.spawn_full_generation(ctx.clone());
    pump_idle(&mut app, &ctx);
    assert_eq!(*app.stage(), PipelineStage::Completed);
    for sz in [32, 64, 128, 256] {
        assert!(
            proj_dir
                .join(format!("assets/main_character/icons/icon_{sz}.png"))
                .is_file(),
            "Missing icon_{sz}.png"
        );
    }

    // 2. `SeamlessTileset` -> 16-tile 4x4 Autotile sheet (`128x128`)
    let tile_id = app.add_project_asset("Mossy Dungeon Floor").unwrap();
    app.set_raw_prompt("mossy cobblestone dungeon floor tileset");
    app.spawn_asset_classification(ctx.clone());
    assert_eq!(app.config().asset_kind, AssetKind::SeamlessTileset);
    app.spawn_full_generation(ctx.clone());
    pump_idle(&mut app, &ctx);
    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert_eq!(app.spritesheet_meta().camera_mode, "autotile_16");
    assert_eq!(app.spritesheet_meta().columns, 4);
    assert_eq!(app.spritesheet_meta().rows.len(), 4);
    assert!(
        proj_dir
            .join(format!("assets/{tile_id}/character_spritesheet.png"))
            .is_file()
    );

    // 3. `ParallaxBackground` -> 4 horizontal-seamless depth layers + live `ParallaxScroll`
    let bg_id = app.add_project_asset("Banyan Dusk Sky").unwrap();
    app.set_raw_prompt("misty banyan forest parallax background");
    app.spawn_asset_classification(ctx.clone());
    assert_eq!(app.config().asset_kind, AssetKind::ParallaxBackground);
    app.spawn_full_generation(ctx.clone());
    pump_idle(&mut app, &ctx);
    assert_eq!(app.spritesheet_meta().camera_mode, "parallax_4");
    assert!(
        proj_dir
            .join(format!("assets/{bg_id}/layers/0_sky.png"))
            .is_file()
    );
    assert!(
        proj_dir
            .join(format!("assets/{bg_id}/layers/3_foreground.png"))
            .is_file()
    );

    // 4. `UiNineSlice` -> automatic 9-slice margin detection
    let _ui_id = app.add_project_asset("Gold Dialog Frame").unwrap();
    app.set_raw_prompt("ornate gold 9-slice dialog box ui frame");
    app.spawn_asset_classification(ctx.clone());
    assert_eq!(app.config().asset_kind, AssetKind::UiNineSlice);
    app.spawn_full_generation(ctx.clone());
    pump_idle(&mut app, &ctx);
    assert_eq!(app.spritesheet_meta().camera_mode, "ui_nine_slice");
    assert!(app.spritesheet_meta().nine_slice_margins.is_some());

    // 5. `Prop3D` + `CreatureMonster` + `VfxFlipbook` (skips Stage 1 & 2!)
    let _prop_id = app.add_project_asset("Aether Coin").unwrap();
    app.config_mut().asset_kind = AssetKind::Prop3D(PropAnimStyle::TurntableSpin);
    app.set_raw_prompt("golden spinning aether coin");
    app.spawn_full_generation(ctx.clone());
    pump_idle(&mut app, &ctx);
    assert_eq!(app.spritesheet_meta().columns, 8);
    assert_eq!(app.spritesheet_meta().rows[0].name, "spin");

    let _creature_id = app.add_project_asset("Owl Sentinel").unwrap();
    app.config_mut().asset_kind = AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer);
    app.set_raw_prompt("mechanical bronze owl");
    app.spawn_full_generation(ctx.clone());
    pump_idle(&mut app, &ctx);
    assert_eq!(app.spritesheet_meta().rows[0].name, "flyer");

    let _vfx_id = app.add_project_asset("Bomb Blast").unwrap();
    app.config_mut().asset_kind = AssetKind::VfxFlipbook(VfxPreset::Explosion);
    app.set_raw_prompt(""); // VFX flipbook works even without a text prompt!
    app.spawn_full_generation(ctx.clone());
    pump_idle(&mut app, &ctx);
    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert_eq!(app.spritesheet_meta().rows[0].name, "explosion");

    // Pump one more UI frame across all active preview modes to verify clean rendering
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));

    let _ = fs::remove_dir_all(&tmp);
}
