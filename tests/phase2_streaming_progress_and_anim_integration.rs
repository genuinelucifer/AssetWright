//! Phase 2 integration tests:
//! 1. SSE token streaming (`stream: true`) with split `<think>...</think>` & prefixless `</think>` handling.
//! 2. Live `\r` `tqdm` + `[PROGRESS]` subprocess progress updates driving `PipelineProgress::active_subprogress`.
//! 3. Unix process-group (`process_group(0)` + negative PGID kill) reaping nested grandchild workers on cancel.
//! 4. Interactive 2D `SpriteAnimationPlayer` inside Viewport 3 (`SplitSheetAndPlayer`, `SheetOnly`, `PlayerOnly`).

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use assetwright::app::AssetWrightApp;
use assetwright::config::AppConfig;
use assetwright::llm::{LlmClient, LlmClientConfig, StreamingThinkAccumulator};
use assetwright::pipeline::PipelineScripts;
use assetwright::state::{AppEvent, PipelineStage, SpritesheetMeta};
use eframe::egui;

#[test]
fn integration_sse_streaming_llm_handles_split_think_and_prefixless_close() {
    // 1. Unit-verify prefixless Qwen3 `</think>` across tiny token boundaries
    let mut acc = StreamingThinkAccumulator::default();
    let u1 = acc.push_delta(Some("Reasoning about limb sep"), None);
    let u2 = acc.push_delta(Some("aration...\n</th"), None);
    let u3 = acc.push_delta(Some("ink>\n\"Output: sleek bronze knight, "), None);
    assert!(u3.thinking_chars >= 20);
    assert_eq!(u3.preview_text, "sleek bronze knight,");
    let _ = (u1, u2);
    let u4 = acc.push_delta(Some("empty open hands\""), None);
    assert_eq!(u4.preview_text, "sleek bronze knight, empty open hands");
    assert_eq!(acc.finish(), "sleek bronze knight, empty open hands");

    // 2. End-to-end HTTP `text/event-stream` SSE server with split `<think>` tags
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    thread::spawn(move || {
        for _ in 0..2 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let mut buf = vec![0u8; 8192];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let first = req.lines().next().unwrap_or("");

            if first.starts_with("GET /v1/models") {
                let body = r#"{"object":"list","data":[{"id":"qwen/qwen3-30b"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
            } else {
                assert!(req.contains("\"stream\":true"));
                let sse_events = [
                    r#"{"choices":[{"delta":{"content":"<thi"}}]}"#,
                    r#"{"choices":[{"delta":{"content":"nk>Check hands are empty.</th"}}]}"#,
                    r#"{"choices":[{"delta":{"content":"ink>\nRefined Prompt: agile "}}]}"#,
                    r#"{"choices":[{"delta":{"content":"clockwork courier, brass armor, empty open hands"}}]}"#,
                ];
                let mut sse_body = String::new();
                for ev in sse_events {
                    sse_body.push_str(&format!("data: {ev}\n\n"));
                }
                sse_body.push_str("data: [DONE]\n\n");

                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    sse_body.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(sse_body.as_bytes());
            }
        }
    });

    let client = LlmClient::new(LlmClientConfig {
        base_url: format!("http://{addr}/v1"),
        model_override: String::new(),
        timeout: Duration::from_secs(5),
    })
    .unwrap();

    let mut updates = Vec::new();
    let final_prompt = client
        .refine_character_prompt_streaming("clockwork courier", |upd| {
            updates.push(upd);
        })
        .expect("stream prompt");

    assert!(updates.len() >= 3);
    assert!(updates.iter().any(|u| u.is_thinking && u.thinking_chars > 0));
    assert_eq!(
        final_prompt,
        "agile clockwork courier, brass armor, empty open hands"
    );
}

#[test]
fn integration_live_cr_tqdm_progress_and_process_group_grandchild_cancellation() {
    let tmp = std::env::temp_dir().join("assetwright_phase2_pgid_and_tqdm");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let grandchild_pid_file = tmp.join("grandchild.pid");
    let stage1_py = tmp.join("stage1_tqdm_and_grandchild.py");
    fs::write(
        &stage1_py,
        format!(
            r#"#!/usr/bin/env python3
import subprocess, sys, time, pathlib

# Spawn a nested grandchild sleeper inside the same process group
gc_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
pathlib.Path(r"{pid_file}").write_text(str(gc_proc.pid))

# Emit a raw `\r` tqdm frame WITHOUT trailing `\n`, then hold open so UI observes 50% progress
sys.stderr.write("\rDownloading shards:  50%|█████     | 7/14 [00:02<00:02, 3.50it/s]")
sys.stderr.flush()
time.sleep(25)
"#,
            pid_file = grandchild_pid_file.display()
        ),
    )
    .unwrap();

    let dummy_s2 = tmp.join("s2.py");
    let dummy_s3 = tmp.join("s3.py");
    fs::write(&dummy_s2, "#!/usr/bin/env python3\n").unwrap();
    fs::write(&dummy_s3, "#!/usr/bin/env python3\n").unwrap();

    let fake_blender = tmp.join("fake_blender");
    fs::write(&fake_blender, "#!/bin/sh\nexit 0\n").unwrap();
    let mut perms = fs::metadata(&fake_blender).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_blender, perms).unwrap();

    let mut cfg = AppConfig::default();
    cfg.python_venv_path = "python3".to_string();
    cfg.blender_bin = fake_blender.to_string_lossy().into_owned();
    cfg.output_dir = tmp.join("out").to_string_lossy().into_owned();

    let mut app = AssetWrightApp::new_headless(tmp.join("config.json"), cfg);
    app.set_scripts(PipelineScripts {
        image_creator: stage1_py,
        image_to_3d: dummy_s2,
        blender_to_spritesheet: dummy_s3,
    });
    app.set_raw_prompt("guardian golem");

    let ctx = egui::Context::default();
    app.spawn_full_generation(ctx.clone());

    // Wait until BOTH `grandchild.pid` exists AND `active_subprogress` captures the `\r` 50% tqdm bar!
    let wait_deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < wait_deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        if grandchild_pid_file.is_file() && app.progress().active_subprogress.is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    let sub = app
        .progress()
        .active_subprogress
        .clone()
        .expect("Expected live `\r` tqdm progress before newline");
    assert_eq!(sub.label, "Downloading shards");
    assert_eq!(sub.current, Some(7));
    assert_eq!(sub.total, Some(14));
    assert!((sub.fraction - 0.5).abs() < 1e-4);

    let gc_pid: u32 = fs::read_to_string(&grandchild_pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();

    // Cancel active pipeline and assert BOTH parent and grandchild processes terminate promptly
    app.cancel_active_pipeline();
    let cancel_deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < cancel_deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| app.render_ui(ui));
        if *app.stage() == PipelineStage::Cancelled {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(*app.stage(), PipelineStage::Cancelled);

    // Wait briefly, then verify grandchild PID is either fully reaped or terminated (`State: Z`)
    thread::sleep(Duration::from_millis(60));
    let proc_status_path = format!("/proc/{gc_pid}/status");
    let still_running = if let Ok(status_txt) = fs::read_to_string(&proc_status_path) {
        status_txt
            .lines()
            .find(|l| l.starts_with("State:"))
            .is_some_and(|state_line| !state_line.contains("Z") && !state_line.contains("X"))
    } else {
        Command::new("kill")
            .args(["-0", &gc_pid.to_string()])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };
    assert!(
        !still_running,
        "Expected grandchild PID {gc_pid} to be terminated by process-group kill!"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn integration_viewport3_split_and_animation_player_renders_cleanly() {
    let tmp = std::env::temp_dir().join("assetwright_phase2_anim_vp");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let sheet_png = tmp.join("character_spritesheet.png");
    image::RgbaImage::from_pixel(384, 192, image::Rgba([95, 195, 250, 255]))
        .save(&sheet_png)
        .unwrap();

    let mut app = AssetWrightApp::new_headless(tmp.join("config.json"), AppConfig::default());
    let tx = app.event_sender();
    tx.send(AppEvent::SpritesheetGenerated {
        path: sheet_png,
        meta: Some(SpritesheetMeta::default()),
        elapsed_secs: 3.1,
    })
    .unwrap();

    let ctx = egui::Context::default();
    for frame_idx in 0..4 {
        let mut raw_in = egui::RawInput::default();
        raw_in.time = Some(frame_idx as f64 * 0.15);
        let _ = ctx.run_ui(raw_in, |ui| {
            app.render_ui(ui);
        });
    }
    assert!(app.has_spritesheet_asset());

    let _ = fs::remove_dir_all(&tmp);
}
