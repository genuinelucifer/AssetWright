//! Phase 5 end-to-end integration tests:
//! 1. Pre-flight environment diagnostics (`src/diagnostics.rs`) + Settings UI integration.
//! 2. Live Strix Halo host verification (`gorch/.venv` PyTorch ROCm GPU + `diffusers` + `hy3dgen` + Blender 5.2 + LM Studio).
//! 3. Complete v0.1 user workflow:
//!    `Raw Prompt -> Local LLM Refine -> User Edit -> Stage 1 (2D RGBA) -> Stage 2 (3D .glb) -> Stage 3 (Headless Blender Spritesheet) -> Recent Runs Discovery & Full State Reload`.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use game_asset_generator::app::AssetGeneratorApp;
use game_asset_generator::config::{AppConfig, BinaryStatus, ViewSide};
use game_asset_generator::diagnostics::{DiagnosticStatus, run_environment_diagnostics};
use game_asset_generator::pipeline::{PipelineScripts, discover_recent_runs};
use game_asset_generator::state::PipelineStage;

fn spawn_single_refine_mock_llm() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock llm");
    let addr = listener.local_addr().unwrap();

    thread::spawn(move || {
        // Expect 2 requests: GET /v1/models + POST /v1/chat/completions
        for _ in 0..2 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut buf = vec![0u8; 8192];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let first = req.lines().next().unwrap_or("");

            let body = if first.starts_with("GET /v1/models") {
                r#"{"object":"list","data":[{"id":"qwen/qwen3.8-27b","object":"model"}]}"#
            } else {
                r#"{"choices":[{"message":{"role":"assistant","content":"cute stylized monkey warrior, ornate gold mukut crown, saffron dhoti with wide gap between legs, empty open hands"}}]}"#
            };
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    format!("http://{addr}/v1")
}

fn create_fake_blender_version_bin(dir: &Path) -> PathBuf {
    let bin = dir.join("fake_blender_ver");
    fs::write(
        &bin,
        "#!/usr/bin/env python3\nimport sys\nif '--version' in sys.argv:\n    print('Blender 5.2.0 (Mock)')\n    sys.exit(0)\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&bin).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&bin, perms).unwrap();
    bin
}

#[test]
fn integration_environment_diagnostics_and_async_ui_reporting() {
    let tmp = std::env::temp_dir().join("gag_phase5_diag_test");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let fake_blender = create_fake_blender_version_bin(&tmp);
    let scripts = PipelineScripts::default();

    let mut valid_cfg = AppConfig::default();
    valid_cfg.python_venv_path = "python3".to_string();
    valid_cfg.blender_bin = fake_blender.to_string_lossy().into_owned();
    valid_cfg.llm_base_url = "http://127.0.0.1:9/v1".to_string(); // unreachable port -> Warn, not Fail

    let report = run_environment_diagnostics(&valid_cfg, &scripts, false);
    assert!(
        report.is_ready_for_generation(),
        "Expected Pass/Warn only, got: {:?}",
        report.items
    );
    assert_eq!(report.fail_count(), 0);
    assert!(report.pass_count() >= 3);

    // Invalid Python path must produce a Fail diagnostic
    let mut bad_cfg = valid_cfg.clone();
    bad_cfg.python_venv_path = "/nonexistent/venv/bin/python".to_string();
    let bad_report = run_environment_diagnostics(&bad_cfg, &scripts, false);
    assert!(!bad_report.is_ready_for_generation());
    assert!(bad_report.fail_count() >= 1);

    // Async UI reporting via `AssetGeneratorApp::spawn_diagnostics`
    let mut app = AssetGeneratorApp::new_headless(tmp.join("config.json"), valid_cfg);
    let ctx = egui::Context::default();
    app.spawn_diagnostics(ctx.clone());

    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_ui(ui);
        });
        if app.diagnostics_report().is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    assert!(app.diagnostics_report().is_some());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn integration_live_host_diagnostics_strix_halo_rocm_and_blender() {
    let default_cfg = AppConfig::default();
    let BinaryStatus::Valid(ref py_bin) = default_cfg.validate_python_path() else {
        eprintln!("Skipping live Strix Halo venv diagnostics check inside isolated sandbox.");
        return;
    };
    let BinaryStatus::Valid(_) = default_cfg.validate_blender_path() else {
        eprintln!("Skipping live Blender diagnostics check inside isolated sandbox.");
        return;
    };
    if !py_bin.to_string_lossy().contains("gorch") {
        eprintln!(
            "Skipping live Strix Halo ML package check (active python is '{}', not gorch/.venv).",
            py_bin.display()
        );
        return;
    }

    let report = run_environment_diagnostics(&default_cfg, &PipelineScripts::default(), true);
    for item in &report.items {
        println!("[DIAG {:?}] {}: {}", item.status, item.name, item.detail);
    }
    assert!(
        report.is_ready_for_generation(),
        "Host Strix Halo environment had unexpected failures: {:?}",
        report.items
    );

    let ml_item = report
        .items
        .iter()
        .find(|i| i.name == "Python ML & GPU")
        .expect("Python ML & GPU diagnostic item");
    assert_eq!(
        ml_item.status,
        DiagnosticStatus::Pass,
        "Expected ROCm GPU + torch/diffusers/transformers/hy3dgen Pass, got: {:?}",
        ml_item
    );
}

#[test]
fn integration_end_to_end_refine_edit_generate_and_recent_runs_reload() {
    let tmp = std::env::temp_dir().join("gag_phase5_e2e_workflow");
    let _ = fs::remove_dir_all(&tmp);
    let shims_dir = tmp.join("shims");
    let out_dir = tmp.join("generated_assets");
    fs::create_dir_all(&shims_dir).unwrap();

    // Stage 1 lightweight RGBA generator shim
    let stage1_py = shims_dir.join("stage1_fast.py");
    fs::write(
        &stage1_py,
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
args = p.parse_args()
print(f"[STAGE] Synthesizing concept for: {args.prompt}", flush=True)
if args.raw_output:
    write_png(args.raw_output, 128, 128, (211, 211, 211, 255))
write_png(args.output, 128, 128, (235, 145, 50, 255))
print(f"[OUTPUT] {args.output}", flush=True)
"#,
    )
    .unwrap();

    // Detect whether real headless Blender is accessible in this environment; if so, use REAL
    // `scripts/blender_3d_to_spritesheet.py` for Stage 3!
    let host_cfg = AppConfig::default();
    let real_blender_opt = match host_cfg.validate_blender_path() {
        BinaryStatus::Valid(b) => Some(b),
        _ => None,
    };

    let stage2_py = shims_dir.join("stage2_fast_humanoid.py");
    let (blender_bin_str, stage3_script_path) = if let Some(ref real_blender) = real_blender_opt {
        // Stage 2 uses Blender to export a genuine multi-limb A-pose humanoid .glb for Stage 3!
        fs::write(
            &stage2_py,
            format!(
                r#"#!/usr/bin/env python3
import argparse, subprocess, sys
p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
args = p.parse_args()
print("[STAGE] Building A-pose humanoid 3D mesh...", flush=True)
expr = f'''
import bpy, math
bpy.ops.wm.read_factory_settings(use_empty=True)
mat = bpy.data.materials.new("HeroMat")
mat.use_nodes = True
def box(n, l, s, r=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=l, rotation=r)
    o = bpy.context.active_object
    o.scale = s
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    o.data.materials.append(mat)
    return o
t = box("Torso", (0,0,1.05), (0.36,0.22,0.56))
box("Head", (0,0,1.52), (0.26,0.26,0.28))
box("LegL", (0.12,0,0.40), (0.13,0.15,0.78))
box("LegR", (-0.12,0,0.40), (0.13,0.15,0.78))
box("ArmL", (0.38,0,0.98), (0.48,0.11,0.11), (0,math.radians(40),0))
box("ArmR", (-0.38,0,0.98), (0.48,0.11,0.11), (0,math.radians(-40),0))
bpy.ops.object.select_all(action="SELECT")
bpy.context.view_layer.objects.active = t
bpy.ops.object.join()
bpy.ops.export_scene.gltf(filepath=r"{{args.output}}", export_format="GLB")
'''
sys.exit(subprocess.call([r"{blender}", "-b", "--python-expr", expr]))
"#,
                blender = real_blender.display()
            ),
        )
        .unwrap();

        (
            real_blender.to_string_lossy().into_owned(),
            PipelineScripts::default().blender_to_spritesheet,
        )
    } else {
        // Sandbox fallback where `/home/lucifer/apps/blender*` is outside sandbox mount
        fs::write(
            &stage2_py,
            r#"#!/usr/bin/env python3
import argparse, json, pathlib, struct
p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
args = p.parse_args()
pos = struct.pack('<9f', -0.5,0,0, 0.5,0,0, 0,1,0)
idx = struct.pack('<3H2x', 0, 1, 2)
blob = pos + idx
gltf = {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"buffers":[{"byteLength":len(blob)}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},{"buffer":0,"byteOffset":36,"byteLength":6,"target":34963}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.5,0,0],"max":[0.5,1,0]},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}]}
jb = json.dumps(gltf, separators=(',',':')).encode()
jb += b' ' * ((4 - len(jb) % 4) % 4)
hdr = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(blob))
pathlib.Path(args.output).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(args.output).write_bytes(hdr + struct.pack('<II', len(jb), 0x4E4F534A) + jb + struct.pack('<II', len(blob), 0x004E4942) + blob)
"#,
        )
        .unwrap();

        let mock_stage3 = shims_dir.join("mock_stage3.py");
        fs::write(
            &mock_stage3,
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
write_png(a.output, a.frame_size * 6, a.frame_size * 3, (90, 200, 140, 255))
pathlib.Path(a.meta).write_text(json.dumps({"frame_width": a.frame_size, "frame_height": a.frame_size, "columns": 6, "rows": [{"name": "walk", "frame_count": 6, "frames": ["walk_00"]}]}))
"#,
        )
        .unwrap();

        let fake_bl = shims_dir.join("fake_blender_e2e");
        fs::write(
            &fake_bl,
            "#!/usr/bin/env python3\nimport subprocess, sys\ni = sys.argv.index('-P')\nsys.exit(subprocess.call([sys.executable, sys.argv[i+1]] + sys.argv[i+2:]))\n",
        )
        .unwrap();
        let mut perms = fs::metadata(&fake_bl).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_bl, perms).unwrap();

        (fake_bl.to_string_lossy().into_owned(), mock_stage3)
    };

    let mock_llm_url = spawn_single_refine_mock_llm();

    let mut cfg = AppConfig::default();
    cfg.python_venv_path = "python3".to_string();
    cfg.blender_bin = blender_bin_str.clone();
    cfg.llm_base_url = mock_llm_url;
    cfg.output_dir = out_dir.to_string_lossy().into_owned();
    cfg.seed = 2026;
    cfg.view_side = ViewSide::Left;
    cfg.frame_size = 64;

    let mut app = AssetGeneratorApp::new_headless(tmp.join("config.json"), cfg.clone());
    app.set_scripts(PipelineScripts {
        image_creator: stage1_py,
        image_to_3d: stage2_py,
        blender_to_spritesheet: stage3_script_path,
    });

    let ctx = egui::Context::default();

    // Step 1: Enter raw character prompt & refine via Local LLM
    app.set_raw_prompt("monkey warrior hanuman");
    app.spawn_prompt_refinement(ctx.clone());
    let refine_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < refine_deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        if !app.stage().is_busy() && !app.refined_prompt().is_empty() {
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }
    assert!(app.refined_prompt().contains("mukut crown"));

    // Step 2: User edits refined prompt before clicking Generate
    let edited_prompt = format!("{}, emerald sash", app.refined_prompt());
    app.set_refined_prompt(edited_prompt.clone());

    // Step 3: Click Generate -> Stage 1 -> Stage 2 -> Stage 3
    app.spawn_full_generation(ctx.clone());
    let gen_deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < gen_deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        if !app.stage().is_busy() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert!(app.has_concept_asset());
    assert!(app.current_glb_path().is_some());
    assert!(app.has_spritesheet_asset());
    assert_eq!(app.recent_runs().len(), 1);

    // Step 4: Verify `discover_recent_runs` and reload into a fresh `AssetGeneratorApp`
    let discovered = discover_recent_runs(&out_dir);
    assert_eq!(discovered.len(), 1);
    assert!(discovered[0].manifest.completed);
    assert_eq!(discovered[0].manifest.refined_prompt, edited_prompt);

    let mut fresh_app = AssetGeneratorApp::new_headless(tmp.join("config2.json"), cfg);
    assert_eq!(fresh_app.recent_runs().len(), 1);
    let reload_dir = fresh_app.recent_runs()[0].run_dir.clone();

    let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
        fresh_app.load_run_folder(ui.ctx(), &reload_dir);
        fresh_app.render_ui(ui);
    });

    assert_eq!(fresh_app.raw_prompt(), "monkey warrior hanuman");
    assert_eq!(fresh_app.refined_prompt(), edited_prompt);
    assert_eq!(fresh_app.config().seed, 2026);
    assert!(fresh_app.has_concept_asset());
    assert!(fresh_app.current_glb_path().is_some());
    assert!(fresh_app.has_spritesheet_asset());
    assert_eq!(*fresh_app.stage(), PipelineStage::Completed);

    let _ = fs::remove_dir_all(&tmp);
}
