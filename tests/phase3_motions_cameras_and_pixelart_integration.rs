//! Phase 3 integration tests:
//! 1. Multi-angle camera projections (`TopDown4`, `Iso4`, `Iso8`), expanded combat animation library
//!    (`walk,slash,hurt`), 2D bone attachment socket coordinates (`hand_r`, `hand_l`, `head`, `back`),
//!    2D normal-map spritesheet baking, and pure-Rust Oklab pixel-art quantization + `1px` outlining.
//! 2. Project persistence (`assetwright.json`) of all Phase 3 style, camera, motion, and normal-map settings.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use assetwright::app::AssetWrightApp;
use assetwright::config::{AppConfig, CameraMode};
use assetwright::pipeline::PipelineScripts;
use assetwright::postprocess::{OutlineMode, PalettePreset, PixelArtConfig};
use assetwright::state::PipelineStage;
use eframe::egui;

fn create_phase3_mock_stage3(dir: &Path) -> (std::path::PathBuf, PipelineScripts) {
    fs::create_dir_all(dir).unwrap();

    let s1 = dir.join("s1.py");
    fs::write(
        &s1,
        r#"#!/usr/bin/env python3
import argparse, pathlib, struct, zlib
def write_png(path, w, h, rgba):
    raw = b''.join(b'\x00' + bytes(rgba) * w for _ in range(h))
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
a = p.parse_args()
write_png(a.output, 64, 64, (230, 120, 60, 255))
"#,
    )
    .unwrap();

    let s2 = dir.join("s2.py");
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

    let s3 = dir.join("s3_phase3.py");
    fs::write(
        &s3,
        r#"#!/usr/bin/env python3
import argparse, json, pathlib, struct, sys, zlib

def write_box_sheet(path, cols, rows, fw, rgba):
    w, h = cols * fw, rows * fw
    raw_rows = []
    for y in range(h):
        cy = y % fw
        row_buf = bytearray([0])
        for x in range(w):
            cx = x % fw
            if fw // 4 <= cx < (3 * fw) // 4 and fw // 4 <= cy < (3 * fw) // 4:
                row_buf.extend(rgba)
            else:
                row_buf.extend((0, 0, 0, 0))
        raw_rows.append(bytes(row_buf))
    raw = b''.join(raw_rows)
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
p.add_argument("--frame-size", type=int, default=64)
p.add_argument("--camera-mode", default="side")
p.add_argument("--animations", default="walk,idle,action")
p.add_argument("--cel-shade", action="store_true")
p.add_argument("--emit-normals", default=None)
a = p.parse_args(s_args)

assert a.cel_shade, "Expected --cel-shade flag"
dirs = ["s", "w", "e", "n"] if a.camera_mode == "topdown4" else [""]
clips = [c.strip() for c in a.animations.split(",") if c.strip()]
rows_meta = []
cols = 5
for clip in clips:
    for d in dirs:
        rname = f"{clip}_{d}" if d else clip
        rows_meta.append({
            "name": rname,
            "frame_count": cols,
            "frames": [f"{rname}_{i:02d}" for i in range(cols)],
            "sockets": [
                {"hand_r": [0.68, 0.52], "hand_l": [0.32, 0.52], "head": [0.50, 0.18]}
                for _ in range(cols)
            ]
        })

write_box_sheet(a.output, cols, len(rows_meta), a.frame_size, (220, 110, 65, 255))
if a.emit_normals:
    write_box_sheet(a.emit_normals, cols, len(rows_meta), a.frame_size, (128, 128, 255, 255))

pathlib.Path(a.meta).write_text(json.dumps({
    "frame_width": a.frame_size,
    "frame_height": a.frame_size,
    "columns": cols,
    "camera_mode": a.camera_mode,
    "rows": rows_meta,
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

#[test]
fn integration_phase3_topdown4_combat_clips_sockets_normals_and_pixelart_project() {
    let tmp = std::env::temp_dir().join("assetwright_phase3_e2e");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let (fake_bl, scripts) = create_phase3_mock_stage3(&tmp.join("shims"));
    let cfg_path = tmp.join("config.json");

    let mut cfg = AppConfig::default();
    cfg.python_venv_path = "python3".to_string();
    cfg.blender_bin = fake_bl.to_string_lossy().into_owned();
    cfg.frame_size = 64;
    cfg.camera_mode = CameraMode::TopDown4;
    cfg.animations_csv = "walk,slash".to_string();
    cfg.cel_shade = true;
    cfg.emit_normal_map = true;
    cfg.pixel_art = PixelArtConfig {
        enabled: true,
        target_frame_px: 32,
        alpha_threshold: 110,
        palette: PalettePreset::Endesga32,
        outline: OutlineMode::AdaptiveDark1px,
    };

    let ctx = egui::Context::default();
    let mut app = AssetWrightApp::new_headless(&cfg_path, cfg);
    app.set_scripts(scripts.clone());

    let proj_dir = app
        .create_project(tmp.join("projects"), "TopDown Dungeon")
        .expect("create project");
    app.set_raw_prompt("iron knight");
    app.spawn_full_generation(ctx.clone());

    let deadline = Instant::now() + Duration::from_secs(12);
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        if !app.stage().is_busy() {
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }

    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert!(app.has_spritesheet_asset());
    assert!(app.has_normal_map_asset());

    // 2 clips * 4 top-down directions = 8 rows, downsampled from 64px -> 32px per cell
    let meta = app.spritesheet_meta().clone();
    assert_eq!(meta.camera_mode, "topdown4");
    assert_eq!(meta.rows.len(), 8);
    assert_eq!(meta.frame_width, 32);
    assert_eq!(meta.frame_height, 32);
    assert_eq!(meta.rows[0].name, "walk_s");
    assert_eq!(meta.rows[4].name, "slash_s");
    assert!(meta.rows[4].sockets[0].contains_key("hand_r"));

    // Verify the saved diffuse & normal sheets on disk match `5 * 32 = 160` by `8 * 32 = 256`
    let saved_sheet =
        image::open(proj_dir.join("assets/main_character/character_spritesheet.png")).unwrap();
    let saved_norm = image::open(
        proj_dir.join("assets/main_character/character_spritesheet_normal.png"),
    )
    .unwrap();
    assert_eq!((saved_sheet.width(), saved_sheet.height()), (160, 256));
    assert_eq!((saved_norm.width(), saved_norm.height()), (160, 256));

    // Reopen project in a fresh app instance and confirm normal map + sockets + camera restore
    drop(app);
    let mut app_reopen =
        AssetWrightApp::new_headless(&cfg_path, AppConfig::load_or_default(&cfg_path));
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app_reopen.render_ui(ui));
    assert_eq!(app_reopen.config().camera_mode, CameraMode::TopDown4);
    assert_eq!(app_reopen.config().animations_csv, "walk,slash");
    assert!(app_reopen.config().pixel_art.enabled);
    assert!(app_reopen.has_normal_map_asset());
    assert_eq!(app_reopen.spritesheet_meta().rows.len(), 8);

    let _ = fs::remove_dir_all(&tmp);
}
