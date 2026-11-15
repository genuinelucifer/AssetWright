//! Phase 2 integration tests: OpenAI-compatible `LlmClient`, embedding-model filtering,
//! reasoning `<think>` sanitization, `AssetGeneratorApp` async refinement flow, and live LM Studio verification.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;
use game_asset_generator::app::AssetGeneratorApp;
use game_asset_generator::config::AppConfig;
use game_asset_generator::llm::{LlmClient, LlmClientConfig};
use game_asset_generator::state::PipelineStage;

/// Spawns a minimal multi-request mock OpenAI-compatible HTTP server on an ephemeral localhost port.
fn spawn_mock_llm_server(expected_requests: usize) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");

    thread::spawn(move || {
        for _ in 0..expected_requests {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();

            let mut buf = vec![0u8; 16_384];
            let mut total = 0usize;
            loop {
                match stream.read(&mut buf[total..]) {
                    Ok(0) => break,
                    Ok(n) => {
                        total += n;
                        let req_str = String::from_utf8_lossy(&buf[..total]);
                        if let Some(hdr_end) = req_str.find("\r\n\r\n") {
                            let content_len = req_str[..hdr_end]
                                .lines()
                                .find_map(|line| {
                                    let lower = line.to_ascii_lowercase();
                                    lower
                                        .strip_prefix("content-length:")
                                        .and_then(|v| v.trim().parse::<usize>().ok())
                                })
                                .unwrap_or(0);
                            if total >= hdr_end + 4 + content_len {
                                break;
                            }
                        }
                    }
                    Err(_) => break,
                }
            }

            let req_text = String::from_utf8_lossy(&buf[..total]);
            let first_line = req_text.lines().next().unwrap_or("");

            let body_json = if first_line.starts_with("GET /v1/models") {
                r#"{
                    "object": "list",
                    "data": [
                        {"id": "text-embedding-nomic-embed-text-v1.5", "object": "model"},
                        {"id": "qwen/qwen3.8-27b", "object": "model"}
                    ]
                }"#
                .to_string()
            } else if first_line.starts_with("POST /v1/chat/completions") {
                assert!(
                    req_text.contains("\"model\":\"qwen/qwen3.8-27b\""),
                    "Expected embedding model to be skipped in favor of qwen/qwen3.8-27b, got: {req_text}"
                );
                r#"{
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "<think>\nChecking bipedal A-pose rules and empty hands...\n</think>\nOutput: \"stylized cybernetic samurai frog, brushed brass chest armor, dark teal undersuit, articulated knee guards, empty open webbed hands\""
                        }
                    }]
                }"#
                .to_string()
            } else {
                r#"{"error": "not found"}"#.to_string()
            };

            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_json.len(),
                body_json
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });

    format!("http://{addr}/v1")
}

#[test]
fn integration_llm_client_filters_embeddings_and_refines_prompt() {
    // 1 request for list_chat_models + 2 requests inside refine_character_prompt (models + chat)
    let base_url = spawn_mock_llm_server(3);
    let client = LlmClient::new(LlmClientConfig {
        base_url,
        model_override: String::new(),
        timeout: Duration::from_secs(10),
    })
    .expect("build client");

    let models = client.list_chat_models().expect("list models");
    assert_eq!(models, vec!["qwen/qwen3.8-27b".to_string()]);

    let refined = client
        .refine_character_prompt("cyber samurai frog")
        .expect("refine prompt");
    assert_eq!(
        refined,
        "stylized cybernetic samurai frog, brushed brass chest armor, dark teal undersuit, articulated knee guards, empty open webbed hands"
    );
}

#[test]
fn integration_app_async_refine_populates_editable_textbox() {
    let base_url = spawn_mock_llm_server(2);
    let cfg_path = std::env::temp_dir().join("gag_phase2_app_cfg.json");
    let mut cfg = AppConfig::default();
    cfg.llm_base_url = base_url;

    let mut app = AssetGeneratorApp::new_headless(&cfg_path, cfg);
    app.set_raw_prompt("cyber samurai frog");

    let ctx = egui::Context::default();
    app.spawn_prompt_refinement(ctx.clone());
    assert_eq!(*app.stage(), PipelineStage::RefiningPrompt);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            app.render_ui(ui);
        });
        if *app.stage() == PipelineStage::Idle && !app.refined_prompt().is_empty() {
            break;
        }
        thread::sleep(Duration::from_millis(15));
    }

    assert_eq!(*app.stage(), PipelineStage::Idle);
    assert!(app.refined_prompt().contains("samurai frog"));
    assert!(!app.refined_prompt().contains("<think>"));
    let _ = std::fs::remove_file(&cfg_path);
}

#[test]
fn integration_live_lm_studio_if_running() {
    let probe = LlmClient::new(LlmClientConfig {
        base_url: "http://127.0.0.1:1234/v1".to_string(),
        model_override: String::new(),
        timeout: Duration::from_secs(90),
    })
    .expect("probe client");

    let Ok(models) = probe.list_chat_models() else {
        eprintln!("Skipping live LM Studio check: http://127.0.0.1:1234/v1 not reachable.");
        return;
    };
    if models.is_empty() {
        return;
    }

    let refined = probe
        .refine_character_prompt("armored steampunk owl knight")
        .expect("live LM Studio prompt refinement should succeed");

    assert!(
        refined.len() >= 30,
        "Expected detailed refined prompt, got: {refined}"
    );
    assert!(
        !refined.to_ascii_lowercase().contains("<think>"),
        "Thinking tags must be stripped: {refined}"
    );
    println!("Live LM Studio refined prompt ({}): {refined}", models[0]);
}
