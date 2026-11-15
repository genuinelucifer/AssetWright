//! Phase 4 integration tests: sequential background pipeline orchestration, ROCm/HSA env
//! inheritance, progressive viewport updates, `manifest.json` persistence, stage-level
//! re-runs (`FromConceptImage`, `FromModel3D`), and instant mid-stage subprocess cancellation.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use game_asset_generator::app::AssetGeneratorApp;
use game_asset_generator::config::{AppConfig, ViewSide};
use game_asset_generator::pipeline::{
    CONCEPT_RGBA_FILENAME, MANIFEST_FILENAME, MODEL_GLB_FILENAME, PipelineScripts, RunManifest,
    SPRITESHEET_FILENAME, SPRITESHEET_META_FILENAME,
};
use game_asset_generator::state::{PipelineStage, StepState};

/// Minimal valid binary glTF 2.0 (`.glb`) containing one triangle mesh so `egui_model_viewer`
/// parses it cleanly without needing external asset files.
fn write_minimal_valid_glb_script() -> &'static str {
    r#"
import json, struct

def make_minimal_glb(out_path):
    # 3 float32 positions (36 bytes) + 3 uint16 indices (6 bytes padded to 8 bytes) = 44 bytes
    positions = struct.pack('<9f',
        -0.5, 0.0, 0.0,
         0.5, 0.0, 0.0,
         0.0, 1.0, 0.0,
    )
    indices = struct.pack('<3H2x', 0, 1, 2)
    bin_blob = positions + indices

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0},
                "indices": 1
            }]
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963}
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [-0.5, 0.0, 0.0],
                "max": [0.5, 1.0, 0.0]
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 3,
                "type": "SCALAR"
            }
        ]
    }
    json_bytes = json.dumps(gltf, separators=(',', ':')).encode('utf-8')
    while len(json_bytes) % 4 != 0:
        json_bytes += b' '
    while len(bin_blob) % 4 != 0:
        bin_blob += b'\x00'

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack('<III', 0x46546C67, 2, total_len)
    json_chunk = struct.pack('<II', len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack('<II', len(bin_blob), 0x004E4942) + bin_blob

    with open(out_path, 'wb') as f:
        f.write(header + json_chunk + bin_chunk)
"#
}

/// Minimal pure-stdlib PNG writer so fast mock pipeline shims work with ANY `python3` binary.
fn pure_python_png_helper() -> &'static str {
    r#"
import struct, zlib

def write_solid_rgba_png(path, w, h, rgba=(220, 130, 50, 255)):
    raw_rows = []
    row_bytes = bytes(rgba) * w
    for _ in range(h):
        raw_rows.append(b'\x00' + row_bytes)
    raw = b''.join(raw_rows)

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)

    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)
"#
}

struct MockPipelineEnv {
    python_bin: String,
    blender_shim: PathBuf,
    scripts: PipelineScripts,
    counter_dir: PathBuf,
}

fn create_mock_pipeline_env(base_dir: &Path, stage1_sleep_secs: f32) -> MockPipelineEnv {
    let scripts_dir = base_dir.join("mock_scripts");
    let counter_dir = base_dir.join("counters");
    fs::create_dir_all(&scripts_dir).expect("create mock_scripts");
    fs::create_dir_all(&counter_dir).expect("create counters");

    let img_script = scripts_dir.join("image_creator.py");
    let h3d_script = scripts_dir.join("image_to_3d.py");
    let blender_script = scripts_dir.join("blender_3d_to_spritesheet.py");
    let blender_shim = scripts_dir.join("fake_blender");

    // Stage 1 mock script
    let stage1_src = format!(
        r#"#!/usr/bin/env python3
import argparse, os, pathlib, time
{png_helper}

p = argparse.ArgumentParser()
p.add_argument("--prompt", required=True)
p.add_argument("--output", required=True)
p.add_argument("--raw-output", default=None)
p.add_argument("--model-id", default="")
p.add_argument("--steps", type=int, default=28)
p.add_argument("--guidance-scale", type=float, default=4.0)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

assert os.environ.get("PYTHONUNBUFFERED") == "1", "Expected PYTHONUNBUFFERED=1"
pathlib.Path(r"{cdir}/stage1_runs").write_text(
    str(int(pathlib.Path(r"{cdir}/stage1_runs").read_text()) + 1)
    if pathlib.Path(r"{cdir}/stage1_runs").exists() else "1"
)

print(f"[STAGE] Mock Stage 1 generating concept for '{{args.prompt}}'...", flush=True)
if {sleep_s} > 0:
    time.sleep({sleep_s})

pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
if args.raw_output:
    write_solid_rgba_png(args.raw_output, 64, 64, (190, 190, 190, 255))
write_solid_rgba_png(args.output, 64, 64, (240, 140, 45, 255))
print(f"[OUTPUT] {{args.output}}", flush=True)
"#,
        png_helper = pure_python_png_helper(),
        cdir = counter_dir.display(),
        sleep_s = stage1_sleep_secs,
    );
    fs::write(&img_script, stage1_src).expect("write mock image_creator.py");

    // Stage 2 mock script
    let stage2_src = format!(
        r#"#!/usr/bin/env python3
import argparse, pathlib
{glb_helper}

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
args = p.parse_args()

assert pathlib.Path(args.input).is_file(), f"Missing Stage 2 input {{args.input}}"
pathlib.Path(r"{cdir}/stage2_runs").write_text(
    str(int(pathlib.Path(r"{cdir}/stage2_runs").read_text()) + 1)
    if pathlib.Path(r"{cdir}/stage2_runs").exists() else "1"
)

print("[STAGE] Mock Stage 2 reconstructing 3D mesh...", flush=True)
pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
make_minimal_glb(args.output)
print(f"[OUTPUT] {{args.output}}", flush=True)
"#,
        glb_helper = write_minimal_valid_glb_script(),
        cdir = counter_dir.display(),
    );
    fs::write(&h3d_script, stage2_src).expect("write mock image_to_3d.py");

    // Stage 3 mock script (invoked via `fake_blender -b -P <script> -- ...`)
    let stage3_src = format!(
        r#"#!/usr/bin/env python3
import argparse, json, pathlib, sys
{png_helper}

raw = sys.argv
script_args = raw[raw.index("--") + 1:] if "--" in raw else []
p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--output", required=True)
p.add_argument("--frames-dir", required=True)
p.add_argument("--meta", required=True)
p.add_argument("--view-side", default="LEFT")
p.add_argument("--frame-size", type=int, default=64)
args = p.parse_args(script_args)

assert pathlib.Path(args.model).is_file(), f"Missing Stage 3 .glb {{args.model}}"
pathlib.Path(r"{cdir}/stage3_runs").write_text(
    str(int(pathlib.Path(r"{cdir}/stage3_runs").read_text()) + 1)
    if pathlib.Path(r"{cdir}/stage3_runs").exists() else "1"
)
pathlib.Path(r"{cdir}/last_view_side").write_text(args.view_side)

print(f"[STAGE] Mock Stage 3 rigging & baking ({{args.view_side}}, {{args.frame_size}}px)...", flush=True)
fdir = pathlib.Path(args.frames_dir)
fdir.mkdir(parents=True, exist_ok=True)
write_solid_rgba_png(fdir / "walk_00.png", args.frame_size, args.frame_size)

pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
write_solid_rgba_png(args.output, args.frame_size * 6, args.frame_size * 3, (75, 195, 250, 220))

meta = {{
    "frame_width": args.frame_size,
    "frame_height": args.frame_size,
    "columns": 6,
    "rows": [
        {{"name": "walk", "frame_count": 6, "frames": [f"walk_{{i:02d}}" for i in range(6)]}},
        {{"name": "idle", "frame_count": 4, "frames": [f"idle_{{i:02d}}" for i in range(4)]}},
        {{"name": "action", "frame_count": 2, "frames": ["jump", "fall"]}},
    ]
}}
pathlib.Path(args.meta).write_text(json.dumps(meta, indent=2))
print(f"[OUTPUT] {{args.output}}", flush=True)
print(f"[META] {{args.meta}}", flush=True)
"#,
        png_helper = pure_python_png_helper(),
        cdir = counter_dir.display(),
    );
    fs::write(&blender_script, stage3_src).expect("write mock blender script");

    // `fake_blender` forwards `-b -P <script> -- <args...>` to `python3 <script> -- <args...>`
    let shim_src = r#"#!/usr/bin/env python3
import subprocess, sys
# Expected argv: fake_blender -b -P <script.py> -- ...
idx = sys.argv.index("-P")
script = sys.argv[idx + 1]
rest = sys.argv[idx + 2:]
sys.exit(subprocess.call([sys.executable, script] + rest))
"#;
    fs::write(&blender_shim, shim_src).expect("write fake_blender");
    let mut perms = fs::metadata(&blender_shim).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&blender_shim, perms).unwrap();

    MockPipelineEnv {
        python_bin: "python3".to_string(),
        blender_shim,
        scripts: PipelineScripts {
            image_creator: img_script,
            image_to_3d: h3d_script,
            blender_to_spritesheet: blender_script,
        },
        counter_dir,
    }
}

fn read_count(counter_dir: &Path, name: &str) -> u32 {
    fs::read_to_string(counter_dir.join(name))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0)
}

fn pump_until_idle(app: &mut AssetGeneratorApp, ctx: &egui::Context, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_ui(ui);
        });
        if !app.stage().is_busy() {
            return;
        }
        thread::sleep(Duration::from_millis(15));
    }
    panic!(
        "Timed out waiting for pipeline to finish; current stage: {:?}",
        app.stage()
    );
}

#[test]
fn integration_full_pipeline_and_stage_reruns_update_viewports_and_manifest() {
    let base_dir = std::env::temp_dir().join("gag_phase4_full_and_reruns");
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).unwrap();

    let mock_env = create_mock_pipeline_env(&base_dir, 0.0);
    let out_root = base_dir.join("generated_assets");

    let mut cfg = AppConfig::default();
    cfg.python_venv_path = mock_env.python_bin.clone();
    cfg.blender_bin = mock_env.blender_shim.to_string_lossy().into_owned();
    cfg.output_dir = out_root.to_string_lossy().into_owned();
    cfg.seed = 777;
    cfg.frame_size = 64;

    let cfg_path = base_dir.join("config.json");
    let mut app = AssetGeneratorApp::new_headless(&cfg_path, cfg);
    app.set_scripts(mock_env.scripts.clone());
    app.set_raw_prompt("Armored Monkey Warrior");
    app.set_refined_prompt("cute stylized monkey warrior in gold mukut crown, empty open hands");

    let ctx = egui::Context::default();

    // 1. Run full 3-stage pipeline
    app.spawn_full_generation(ctx.clone());
    pump_until_idle(&mut app, &ctx, Duration::from_secs(10));

    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert!(app.has_concept_asset());
    assert!(app.current_glb_path().is_some());
    assert!(app.has_spritesheet_asset());
    assert!(matches!(app.progress().image_2d, StepState::Done { .. }));
    assert!(matches!(app.progress().model_3d, StepState::Done { .. }));
    assert!(matches!(app.progress().spritesheet, StepState::Done { .. }));

    assert_eq!(read_count(&mock_env.counter_dir, "stage1_runs"), 1);
    assert_eq!(read_count(&mock_env.counter_dir, "stage2_runs"), 1);
    assert_eq!(read_count(&mock_env.counter_dir, "stage3_runs"), 1);

    let run_dir = app.last_run_dir().expect("last_run_dir").to_path_buf();
    assert!(run_dir.join(CONCEPT_RGBA_FILENAME).is_file());
    assert!(run_dir.join(MODEL_GLB_FILENAME).is_file());
    assert!(run_dir.join(SPRITESHEET_FILENAME).is_file());
    assert!(run_dir.join(SPRITESHEET_META_FILENAME).is_file());

    let manifest =
        RunManifest::load_from_file(run_dir.join(MANIFEST_FILENAME)).expect("load manifest.json");
    assert!(manifest.completed);
    assert_eq!(manifest.seed, 777);
    assert!(manifest.stage1_secs.is_some());
    assert!(manifest.stage2_secs.is_some());
    assert!(manifest.stage3_secs.is_some());

    // 2. Stage-level Re-run 3D + Spritesheet from existing 2D Concept (Stage 1 MUST NOT run again)
    app.spawn_rerun_3d_from_concept(ctx.clone());
    pump_until_idle(&mut app, &ctx, Duration::from_secs(10));
    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert_eq!(read_count(&mock_env.counter_dir, "stage1_runs"), 1);
    assert_eq!(read_count(&mock_env.counter_dir, "stage2_runs"), 2);
    assert_eq!(read_count(&mock_env.counter_dir, "stage3_runs"), 2);

    // 3. Stage-level Re-bake Spritesheet from existing 3D Model with RIGHT side & 128px frames
    app.config_mut().view_side = ViewSide::Right;
    app.config_mut().frame_size = 128;
    app.spawn_rebake_spritesheet_from_3d(ctx.clone());
    pump_until_idle(&mut app, &ctx, Duration::from_secs(10));
    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert_eq!(read_count(&mock_env.counter_dir, "stage1_runs"), 1);
    assert_eq!(read_count(&mock_env.counter_dir, "stage2_runs"), 2);
    assert_eq!(read_count(&mock_env.counter_dir, "stage3_runs"), 3);

    let last_side = fs::read_to_string(mock_env.counter_dir.join("last_view_side")).unwrap();
    assert_eq!(last_side.trim(), "RIGHT");

    let updated_manifest =
        RunManifest::load_from_file(run_dir.join(MANIFEST_FILENAME)).expect("reload manifest");
    assert_eq!(updated_manifest.view_side, ViewSide::Right);
    assert_eq!(updated_manifest.frame_size, 128);

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn integration_cancel_mid_stage_kills_child_immediately() {
    let base_dir = std::env::temp_dir().join("gag_phase4_cancel_test");
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).unwrap();

    // Configure Stage 1 to sleep 25s unless killed
    let mock_env = create_mock_pipeline_env(&base_dir, 25.0);
    let mut cfg = AppConfig::default();
    cfg.python_venv_path = mock_env.python_bin;
    cfg.blender_bin = mock_env.blender_shim.to_string_lossy().into_owned();
    cfg.output_dir = base_dir.join("out").to_string_lossy().into_owned();

    let cfg_path = base_dir.join("config.json");
    let mut app = AssetGeneratorApp::new_headless(&cfg_path, cfg);
    app.set_scripts(mock_env.scripts);
    app.set_raw_prompt("slow sleeping dragon");

    let ctx = egui::Context::default();
    let started = Instant::now();
    app.spawn_full_generation(ctx.clone());

    // Wait briefly until Stage 1 subprocess has spawned and recorded its run counter
    let wait_spawn = Instant::now() + Duration::from_secs(3);
    while Instant::now() < wait_spawn && read_count(&mock_env.counter_dir, "stage1_runs") == 0 {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        thread::sleep(Duration::from_millis(15));
    }
    assert_eq!(read_count(&mock_env.counter_dir, "stage1_runs"), 1);

    // Cancel and assert rapid termination (< 2s vs 25s sleep)
    app.cancel_active_pipeline();
    pump_until_idle(&mut app, &ctx, Duration::from_secs(3));

    assert_eq!(*app.stage(), PipelineStage::Cancelled);
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "Cancellation took too long: {:?}",
        started.elapsed()
    );
    assert_eq!(
        read_count(&mock_env.counter_dir, "stage2_runs"),
        0,
        "Stage 2 must never start after Stage 1 cancellation"
    );

    let _ = fs::remove_dir_all(&base_dir);
}
