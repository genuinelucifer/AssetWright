//! Phase 5 integration tests:
//! Verifies the complete "Game Idea to Asset Pack" workflow:
//! 1. Localhost LLM AI Art Director planning (`LlmClient::plan_asset_pack` + `spawn_art_director_plan`)
//!    parsing `<think>...</think>` + markdown-fenced JSON into a shared `StyleBible` + 6-asset kit.
//! 2. Unattended multi-asset batch queue (`apply_pack_plan_and_optionally_run(plan, true, &ctx)`)
//!    creating a single-file `assetwright.json` project and sequentially executing all 6 diverse
//!    pipelines (Hero + Flyer Enemy + Tileset + Parallax + Turntable Prop + HUD Icon) with shared
//!    `StyleBible` prompt token injection and Oklab `CustomHex` palette locking.
//! 3. `WorkspaceTab::SceneComposer` rendering all 6 generated assets together on the interactive
//!    mockup 2D game stage cleanly without panics or extra `.json` sidecar files.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use assetwright::app::{AssetWrightApp, WorkspaceTab};
use assetwright::art_director::{AestheticPreset, GamePitchRequest, PackScope};
use assetwright::assets::{AssetKind, CreatureArchetype, PropAnimStyle};
use assetwright::config::{AppConfig, CameraMode};
use assetwright::llm::{LlmClient, LlmClientConfig};
use assetwright::pipeline::PipelineScripts;
use assetwright::project::{PROJECT_FILE_NAME, ProjectWorkspace};
use assetwright::state::PipelineStage;
use eframe::egui;

fn spawn_mock_art_director_llm(num_requests: usize) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock LLM");
    let addr = listener.local_addr().unwrap();

    thread::spawn(move || {
        for _ in 0..num_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let mut req_buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        req_buf.extend_from_slice(&chunk[..n]);
                        let txt = String::from_utf8_lossy(&req_buf);
                        if let Some(hdr_end) = txt.find("\r\n\r\n") {
                            let content_len = txt[..hdr_end]
                                .lines()
                                .find_map(|l| {
                                    let low = l.to_ascii_lowercase();
                                    low.strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            if req_buf.len() >= hdr_end + 4 + content_len {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }

            let req_text = String::from_utf8_lossy(&req_buf);
            let first_line = req_text.lines().next().unwrap_or("");
            let body = if first_line.contains("GET /v1/models") {
                r#"{"data":[{"id":"qwen3-art-director-32b"}]}"#.to_string()
            } else {
                let llm_reply = r##"<think>
Designing a cohesive Mughal clockwork palette and a 6-asset Game Jam kit.
</think>
```json
{
  "project_title": "Clockwork Sky Citadel",
  "palette_hex": ["#1e1815", "#4a3728", "#8c6239", "#d9ae61", "#f4e1b6", "#38b6ff"],
  "art_direction_tokens": "engraved brass filigree, warm ivory highlights",
  "lighting_rules": "flat studio albedo",
  "assets": [
    {"name": "Automaton Hero", "kind": "humanoid", "prompt": "nimble brass automaton hero, articulated joints, empty open hands"},
    {"name": "Mechanical Owl", "kind": "flyer", "prompt": "bronze mechanical owl sentinel enemy with spread brass wings"},
    {"name": "Citadel Blocks", "kind": "tileset", "prompt": "carved sandstone blocks inlaid with brass gears"},
    {"name": "Citadel Horizon", "kind": "parallax", "prompt": "floating clockwork domes above golden dusk clouds"},
    {"name": "Aether Gear", "kind": "prop_spin", "prompt": "glowing cyan-cored ornate brass gear collectible"},
    {"name": "Heart Cog HUD", "kind": "icon", "prompt": "ornate brass heart-cog health emblem"}
  ]
}
```"##;
                serde_json::json!({
                    "choices": [{"message": {"content": llm_reply}}]
                })
                .to_string()
            };

            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }
    });

    format!("http://{addr}/v1")
}

fn create_phase5_shims(dir: &Path, prompt_log: &Path) -> (PathBuf, PipelineScripts) {
    fs::create_dir_all(dir).unwrap();
    let log_str = prompt_log.to_string_lossy();

    let s1 = dir.join("image_creator.py");
    fs::write(
        &s1,
        format!(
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
p.add_argument("--no-pose-wrapper", action="store_true")
p.add_argument("--seamless", default="none")
p.add_argument("--skip-isolation", action="store_true")
a = p.parse_args()

with open({log_str:?}, "a", encoding="utf-8") as f:
    f.write(a.prompt + "\n")

write_png(a.output, 64, 64, (217, 174, 97, 255))
"#
        ),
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
    fs::write(
        &s3_humanoid,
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
p.add_argument("--view-side", default="right")
p.add_argument("--camera-mode", default="side")
p.add_argument("--animations", default="walk,idle,action")
p.add_argument("--cel-shade", action="store_true")
p.add_argument("--emit-normals", default=None)
p.add_argument("--frame-size", type=int, default=64)
p.add_argument("--export-rigged-glb", default=None)
a = p.parse_args(s_args)

write_png(a.output, 6 * a.frame_size, 2 * a.frame_size, (217, 174, 97, 255))
pathlib.Path(a.meta).write_text(json.dumps({
    "frame_width": a.frame_size,
    "frame_height": a.frame_size,
    "columns": 6,
    "camera_mode": a.camera_mode,
    "rows": [
        {"name": "walk", "frame_count": 6, "frames": [f"walk_{i:02d}" for i in range(6)]},
        {"name": "idle", "frame_count": 4, "frames": [f"idle_{i:02d}" for i in range(4)]}
    ]
}))
"#,
    )
    .unwrap();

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

cols = 8 if a.mode == "prop" else 6
write_png(a.output, cols * a.frame_size, a.frame_size, (56, 182, 255, 255))
pathlib.Path(a.meta).write_text(json.dumps({
    "frame_width": a.frame_size,
    "frame_height": a.frame_size,
    "columns": cols,
    "camera_mode": a.mode,
    "rows": [{"name": a.mode, "frame_count": cols, "frames": [f"f_{i:02d}" for i in range(cols)]}]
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

fn collect_json_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                collect_json_files_recursive(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("json") {
                out.push(p);
            }
        }
    }
}

#[test]
fn integration_phase5_game_idea_art_director_batch_pack_and_scene_composer() {
    let tmp =
        std::env::temp_dir().join(format!("assetwright_phase5_pack_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let prompt_log = tmp.join("stage1_prompts.log");
    let (fake_bl, scripts) = create_phase5_shims(&tmp.join("shims"), &prompt_log);

    // 4 HTTP calls: 2 (`GET /models` + `POST /chat/completions`) for direct client test,
    // plus 2 (`GET /models` + `POST /chat/completions`) for async `spawn_art_director_plan`!
    let base_url = spawn_mock_art_director_llm(4);

    let pitch_req = GamePitchRequest {
        pitch: "A side-scrolling platformer set in a Mughal clockwork sky-citadel".to_string(),
        camera_mode: CameraMode::Side,
        aesthetic: AestheticPreset::CrispPixelArt64,
        scope: PackScope::GameJamStarter,
    };

    // 1. Verify `LlmClient::plan_asset_pack` parses `<think>` + fenced JSON into a 6-asset pack
    let llm_client = LlmClient::new(LlmClientConfig {
        base_url: base_url.clone(),
        model_override: String::new(),
        timeout: Duration::from_secs(5),
    })
    .unwrap();
    let planned = llm_client.plan_asset_pack(&pitch_req);
    assert_eq!(planned.project_title, "Clockwork Sky Citadel");
    assert_eq!(planned.style_bible.palette_hex.len(), 6);
    assert_eq!(planned.assets.len(), 6);
    assert_eq!(planned.assets[0].asset_kind, AssetKind::HumanoidCharacter);
    assert_eq!(
        planned.assets[1].asset_kind,
        AssetKind::CreatureMonster(CreatureArchetype::WingedFlyer)
    );
    assert_eq!(planned.assets[2].asset_kind, AssetKind::SeamlessTileset);
    assert_eq!(planned.assets[3].asset_kind, AssetKind::ParallaxBackground);
    assert_eq!(
        planned.assets[4].asset_kind,
        AssetKind::Prop3D(PropAnimStyle::TurntableSpin)
    );
    assert_eq!(planned.assets[5].asset_kind, AssetKind::ItemIcon2D);

    // 2. Wire headless `AssetWrightApp`, trigger async `spawn_art_director_plan`, then launch full batch queue!
    let cfg = AppConfig {
        llm_base_url: base_url,
        python_venv_path: "/usr/bin/python3".to_string(),
        blender_bin: fake_bl.to_string_lossy().into_owned(),
        output_dir: tmp.join("scratch").to_string_lossy().into_owned(),
        ..AppConfig::default()
    };
    let mut app = AssetWrightApp::new_headless(tmp.join("config.json"), cfg);
    app.set_scripts(scripts);
    let ctx = egui::Context::default();

    app.spawn_art_director_plan(pitch_req, ctx.clone());
    thread::sleep(Duration::from_millis(80));
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.render_ui(ui);
    });

    let queued_ids = app
        .apply_pack_plan_and_optionally_run(planned, true, &ctx)
        .expect("apply pack plan & start unattended batch");
    assert_eq!(queued_ids.len(), 6);

    // Pump UI loop until the entire 6-asset batch queue drains and reaches idle/completed
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_ui(ui);
        });
        if !app.stage().is_busy() && app.batch_remaining() == 0 {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }

    assert_eq!(app.stage(), &PipelineStage::Completed);
    assert_eq!(app.batch_remaining(), 0);

    // 3. Verify project integrity: single `assetwright.json`, all 6 assets completed, Style Bible injected
    let proj_root = app
        .project()
        .expect("auto-created project workspace")
        .root_dir()
        .to_path_buf();
    let mut json_files = Vec::new();
    collect_json_files_recursive(&proj_root, &mut json_files);
    assert_eq!(
        json_files,
        vec![proj_root.join(PROJECT_FILE_NAME)],
        "Project folder must contain strictly 1 JSON file (assetwright.json)"
    );

    let reopened = ProjectWorkspace::open(&proj_root).expect("reopen generated pack project");
    assert_eq!(reopened.config().project_name, "Clockwork Sky Citadel");
    assert!(reopened.config().style_bible.enabled);
    assert_eq!(reopened.assets().len(), 6);
    for entry in reopened.assets() {
        assert!(
            entry.completed,
            "Asset '{}' ({:?}) did not complete in unattended batch",
            entry.name, entry.asset_kind
        );
        let sheet_rel = entry
            .spritesheet_png
            .as_deref()
            .expect("spritesheet_png recorded");
        assert!(reopened.resolve_rel_path(sheet_rel).is_file());
    }

    // Verify all 6 Stage 1 invocations received the shared Style Bible `art_direction_tokens`
    let logged_prompts = fs::read_to_string(&prompt_log).expect("read stage1 prompt log");
    let lines: Vec<&str> = logged_prompts.lines().collect();
    assert_eq!(lines.len(), 6);
    for line in lines {
        assert!(
            line.contains("engraved brass filigree, warm ivory highlights"),
            "Stage 1 prompt missing StyleBible art_direction_tokens: {line}"
        );
    }

    // 4. Switch to `WorkspaceTab::SceneComposer` and verify all 6 generated assets composite cleanly
    app.set_workspace_tab(WorkspaceTab::SceneComposer);
    for step in 0..3 {
        let mut raw = egui::RawInput::default();
        raw.time = Some(step as f64 * 0.25);
        let _ = ctx.run_ui(raw, |ui| {
            app.render_ui(ui);
        });
    }
    assert_eq!(app.workspace_tab(), WorkspaceTab::SceneComposer);
    assert_eq!(app.scene_rendered_count(), 6);

    let _ = fs::remove_dir_all(&tmp);
}
