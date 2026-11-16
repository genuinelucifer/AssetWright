//! Phase 1 integration tests: "1 Folder + 1 Config File (`assetwright.json`)" Project Workspaces,
//! multi-asset switching, cross-session & cross-directory resume, auto-reopen on startup,
//! and importing legacy `v0.1` run folders.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use assetwright::app::AssetWrightApp;
use assetwright::config::{AppConfig, ViewSide};
use assetwright::pipeline::{
    CONCEPT_RGBA_FILENAME, MANIFEST_FILENAME, MODEL_GLB_FILENAME, PipelineScripts, RunManifest,
    SPRITESHEET_FILENAME, SPRITESHEET_META_FILENAME,
};
use assetwright::project::PROJECT_FILE_NAME;
use assetwright::state::{PipelineStage, SpritesheetMeta};
use eframe::egui;

fn create_fast_mock_scripts(base: &Path) -> (PathBuf, PipelineScripts) {
    let dir = base.join("shims");
    fs::create_dir_all(&dir).unwrap();

    let s1 = dir.join("image_creator.py");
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
if a.raw_output:
    write_png(a.raw_output, 48, 48, (200, 200, 200, 255))
write_png(a.output, 48, 48, (240, 120, 40, 255))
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
p.add_argument("--frame-size", type=int, default=64)
a = p.parse_args(s_args)
pathlib.Path(a.frames_dir).mkdir(parents=True, exist_ok=True)
write_png(pathlib.Path(a.frames_dir) / "walk_00.png", a.frame_size, a.frame_size, (90, 210, 130, 255))
write_png(a.output, a.frame_size * 6, a.frame_size * 3, (90, 210, 130, 255))
pathlib.Path(a.meta).write_text(json.dumps({
    "frame_width": a.frame_size,
    "frame_height": a.frame_size,
    "columns": 6,
    "rows": [{"name": "walk", "frame_count": 6, "frames": ["walk_00"]}]
}))
"#,
    )
    .unwrap();

    let fake_blender = dir.join("fake_blender");
    fs::write(
        &fake_blender,
        "#!/usr/bin/env python3\nimport subprocess, sys\ni = sys.argv.index('-P')\nsys.exit(subprocess.call([sys.executable, sys.argv[i+1]] + sys.argv[i+2:]))\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&fake_blender).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_blender, perms).unwrap();

    (
        fake_blender,
        PipelineScripts {
            image_creator: s1,
            image_to_3d: s2,
            blender_to_spritesheet: s3,
        },
    )
}

fn pump_until_idle(app: &mut AssetWrightApp, ctx: &egui::Context) {
    let deadline = Instant::now() + Duration::from_secs(12);
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        if !app.stage().is_busy() {
            return;
        }
        thread::sleep(Duration::from_millis(15));
    }
    panic!("Timed out waiting for pipeline idle: {:?}", app.stage());
}

fn collect_json_files_recursively(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_json_files_recursively(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("json") {
            out.push(p);
        }
    }
}

#[test]
fn integration_project_one_folder_one_config_multi_asset_and_relocated_resume() {
    let tmp = std::env::temp_dir().join("assetwright_phase1_projects_e2e");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let (fake_blender, scripts) = create_fast_mock_scripts(&tmp);
    let cfg_path = tmp.join("machine_config.json");

    let mut cfg = AppConfig::default();
    cfg.python_venv_path = "python3".to_string();
    cfg.blender_bin = fake_blender.to_string_lossy().into_owned();
    cfg.frame_size = 64;

    let ctx = egui::Context::default();
    let mut app = AssetWrightApp::new_headless(&cfg_path, cfg);
    app.set_scripts(scripts.clone());

    // 1. Create a new project ("Sky Citadel") -> creates `projects_root/sky_citadel/assetwright.json`
    let projects_root = tmp.join("projects_root");
    let proj_dir = app
        .create_project(&projects_root, "Sky Citadel")
        .expect("create project");
    assert!(proj_dir.join(PROJECT_FILE_NAME).is_file());

    // Set prompts & generate full character for starter asset ("main_character")
    app.set_raw_prompt("brass clockwork hero");
    app.set_refined_prompt("agile brass clockwork hero, ivory plating, empty open hands");
    app.config_mut().seed = 101;
    app.spawn_full_generation(ctx.clone());
    pump_until_idle(&mut app, &ctx);

    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert!(app.has_concept_asset());
    assert!(app.current_glb_path().is_some());
    assert!(app.has_spritesheet_asset());

    // Strict "1 Folder + 1 Config File" check: ONLY `assetwright.json` may exist as `.json` inside `proj_dir`!
    let mut json_files = Vec::new();
    collect_json_files_recursively(&proj_dir, &mut json_files);
    assert_eq!(
        json_files,
        vec![proj_dir.join(PROJECT_FILE_NAME)],
        "Expected strictly 1 JSON config file in project folder, found: {json_files:?}"
    );

    // 2. Add a second asset ("Forest Goblin"), edit draft prompt without running yet, then switch back & forth
    let goblin_id = app.add_project_asset("Forest Goblin").expect("add goblin");
    assert_eq!(goblin_id, "forest_goblin");
    assert!(!app.has_concept_asset());
    app.set_raw_prompt("sneaky moss goblin scout");
    app.config_mut().seed = 202;
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));

    assert!(app.select_project_asset("main_character"));
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
    assert_eq!(app.raw_prompt(), "brass clockwork hero");
    assert_eq!(app.config().seed, 101);
    assert!(app.has_concept_asset());
    assert!(app.has_spritesheet_asset());

    // Duplicate `main_character` and verify files + prompts copy cleanly
    let dup_id = app
        .duplicate_active_project_asset()
        .expect("duplicate main_character");
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
    assert_eq!(app.project().unwrap().assets().len(), 3);
    assert!(app.has_spritesheet_asset());
    app.delete_project_asset(&dup_id, true)
        .expect("delete duplicate");
    assert_eq!(app.project().unwrap().assets().len(), 2);
    // Deleting index 2 selects adjacent asset index 1 (`forest_goblin`)
    assert_eq!(app.raw_prompt(), "sneaky moss goblin scout");

    // Re-select `main_character` before closing the session
    assert!(app.select_project_asset("main_character"));
    assert_eq!(app.raw_prompt(), "brass clockwork hero");

    // 3. Simulate closing AssetWright, moving the project directory elsewhere on disk, and resuming!
    drop(app);

    let relocated_proj_dir = tmp.join("external_drive").join("sky_citadel_moved");
    fs::create_dir_all(relocated_proj_dir.parent().unwrap()).unwrap();
    fs::rename(&proj_dir, &relocated_proj_dir).unwrap();

    // Ensure `assetwright.json` contains zero machine paths
    let raw_proj_json = fs::read_to_string(relocated_proj_dir.join(PROJECT_FILE_NAME)).unwrap();
    assert!(!raw_proj_json.contains(&tmp.to_string_lossy().to_string()));

    let reloaded_machine_cfg = AppConfig::load_or_default(&cfg_path);
    let mut app2 = AssetWrightApp::new_headless(&cfg_path, reloaded_machine_cfg);
    app2.set_scripts(scripts.clone());
    // Previous path was moved, so `app2` gracefully fell back without panicking; now open relocated folder:
    app2.open_project(&relocated_proj_dir)
        .expect("open relocated project");
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app2.render_ui(ui));

    assert_eq!(app2.raw_prompt(), "brass clockwork hero");
    assert!(app2.has_concept_asset());
    assert!(app2.current_glb_path().is_some());
    assert!(app2.has_spritesheet_asset());

    // Continue journey on relocated project: re-bake spritesheet from 3D with Right camera!
    app2.config_mut().view_side = ViewSide::Right;
    app2.spawn_rebake_spritesheet_from_3d(ctx.clone());
    pump_until_idle(&mut app2, &ctx);
    assert_eq!(*app2.stage(), PipelineStage::Completed);

    // 4. Verify startup auto-reopen (`last_opened_project` in `machine_config.json`) + legacy v0.1 run import
    drop(app2);
    let persisted_cfg = AppConfig::load_or_default(&cfg_path);
    assert!(!persisted_cfg.last_opened_project.is_empty());

    let mut app3 = AssetWrightApp::new_headless(&cfg_path, persisted_cfg);
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app3.render_ui(ui));
    assert_eq!(
        app3.project().unwrap().config().project_name,
        "Sky Citadel"
    );
    assert_eq!(app3.config().view_side, ViewSide::Right);

    // Create a mock legacy v0.1 run folder with `manifest.json` + `spritesheet_meta.json` and import it
    let legacy_run = tmp.join("legacy_v01_samurai");
    fs::create_dir_all(&legacy_run).unwrap();
    image::RgbaImage::from_pixel(32, 32, image::Rgba([200, 90, 50, 255]))
        .save(legacy_run.join(CONCEPT_RGBA_FILENAME))
        .unwrap();
    image::RgbaImage::from_pixel(192, 96, image::Rgba([90, 180, 240, 255]))
        .save(legacy_run.join(SPRITESHEET_FILENAME))
        .unwrap();
    fs::write(
        legacy_run.join(MODEL_GLB_FILENAME),
        fs::read(relocated_proj_dir.join("assets/main_character/character.glb")).unwrap(),
    )
    .unwrap();
    fs::write(
        legacy_run.join(SPRITESHEET_META_FILENAME),
        serde_json::to_string_pretty(&SpritesheetMeta::default()).unwrap(),
    )
    .unwrap();
    let mut legacy_manifest = RunManifest::new(
        "20261115_samurai".to_string(),
        "cyber samurai".to_string(),
        "sleek cyber samurai, empty open hands".to_string(),
        app3.config(),
    );
    legacy_manifest.completed = true;
    legacy_manifest.save_to_dir(&legacy_run).unwrap();
    assert!(legacy_run.join(MANIFEST_FILENAME).is_file());

    let imported_id = app3
        .import_v01_run_into_project(&legacy_run)
        .expect("import v0.1 run");
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| app3.render_ui(ui));
    assert_eq!(imported_id, "cyber_samurai");
    assert_eq!(app3.raw_prompt(), "cyber samurai");
    assert!(app3.has_spritesheet_asset());

    // Confirm project folder STILL has strictly 1 JSON file (`assetwright.json`) even after importing!
    let mut json_after_import = Vec::new();
    collect_json_files_recursively(&relocated_proj_dir, &mut json_after_import);
    assert_eq!(
        json_after_import,
        vec![relocated_proj_dir.join(PROJECT_FILE_NAME)]
    );

    let _ = fs::remove_dir_all(&tmp);
}
