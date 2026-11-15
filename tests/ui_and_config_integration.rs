//! Integration tests for Phase 1: configuration, venv directory/tilde resolution,
//! and headless `AssetGeneratorApp` UI + progressive viewport event transitions.

use std::fs;
use std::path::PathBuf;

use eframe::egui;
use game_asset_generator::app::AssetGeneratorApp;
use game_asset_generator::config::{AppConfig, BinaryStatus, ViewSide};
use game_asset_generator::state::{
    AppEvent, LlmConnectionState, PipelineStage, SpritesheetMeta, StepState,
};

#[test]
fn integration_config_venv_resolution_and_persistence() {
    let base_dir = std::env::temp_dir().join("gag_phase1_int_cfg");
    let _ = fs::remove_dir_all(&base_dir);
    let venv_bin = base_dir.join("custom_venv").join("bin");
    fs::create_dir_all(&venv_bin).expect("create fake venv");
    let fake_python = venv_bin.join("python");
    fs::write(&fake_python, b"#!/bin/sh\necho Python\n").expect("write fake python");

    let cfg_file = base_dir.join("config.json");
    let mut cfg = AppConfig::default();
    // Pass the venv directory itself (like `~/repos/gorch/.venv`) rather than `.../bin/python`
    cfg.python_venv_path = base_dir.join("custom_venv").to_string_lossy().into_owned();
    cfg.dark_mode = false;
    cfg.seed = 9001;
    cfg.view_side = ViewSide::Right;
    cfg.save(&cfg_file).expect("save config.json");

    let reloaded = AppConfig::load_or_default(&cfg_file);
    assert!(!reloaded.dark_mode);
    assert_eq!(reloaded.seed, 9001);
    assert_eq!(reloaded.view_side, ViewSide::Right);
    assert_eq!(
        reloaded.validate_python_path(),
        BinaryStatus::Valid(fake_python.clone())
    );
    assert_eq!(reloaded.effective_image_python(), fake_python);
    assert_eq!(reloaded.effective_hunyuan_python(), fake_python);

    let _ = fs::remove_dir_all(&base_dir);
}

#[test]
fn integration_headless_app_progressive_events_and_theme_frames() {
    let base_dir = std::env::temp_dir().join("gag_phase1_int_app");
    let _ = fs::remove_dir_all(&base_dir);
    fs::create_dir_all(&base_dir).expect("create temp run dir");

    // Create sample RGBA concept PNG and 6x3 spritesheet PNG
    let concept_png = base_dir.join("character_rgba.png");
    image::RgbaImage::from_pixel(64, 64, image::Rgba([220, 140, 50, 255]))
        .save(&concept_png)
        .expect("save concept png");

    let sheet_png = base_dir.join("character_spritesheet.png");
    image::RgbaImage::from_pixel(192, 96, image::Rgba([80, 180, 240, 200]))
        .save(&sheet_png)
        .expect("save sheet png");

    let cfg_path = base_dir.join("config.json");
    let mut app = AssetGeneratorApp::new_headless(&cfg_path, AppConfig::default());
    let tx = app.event_sender();
    let ctx = egui::Context::default();

    // Frame 1: Initial idle render in Dark Mode
    let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.render_ui(ui);
    });
    assert_eq!(*app.stage(), PipelineStage::Idle);
    assert!(!app.has_concept_asset());
    assert!(!app.has_spritesheet_asset());

    // Simulate LLM health + prompt refinement completion
    tx.send(AppEvent::LlmHealthResult(Ok(vec![
        "qwen/qwen3.8-27b".to_string(),
    ])))
    .unwrap();
    tx.send(AppEvent::PromptRefined(Ok(
        "armored cybernetic samurai frog, brass plating, empty open hands".to_string(),
    )))
    .unwrap();

    let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.render_ui(ui);
    });
    assert_eq!(
        *app.llm_state(),
        LlmConnectionState::Connected {
            models: vec!["qwen/qwen3.8-27b".to_string()]
        }
    );
    assert_eq!(
        app.refined_prompt(),
        "armored cybernetic samurai frog, brass plating, empty open hands"
    );

    // Simulate Stage 1 -> Stage 2 -> Stage 3 progressive viewport updates & switch to Light Mode
    app.config_mut().dark_mode = false;
    ctx.set_visuals(egui::Visuals::light());

    tx.send(AppEvent::StageStarted(PipelineStage::GeneratingImage))
        .unwrap();
    tx.send(AppEvent::ImageGenerated {
        path: concept_png,
        elapsed_secs: 12.4,
    })
    .unwrap();
    tx.send(AppEvent::StageStarted(
        PipelineStage::GeneratingSpritesheet,
    ))
    .unwrap();
    tx.send(AppEvent::SpritesheetGenerated {
        path: sheet_png,
        meta: Some(SpritesheetMeta::default()),
        elapsed_secs: 6.2,
    })
    .unwrap();
    tx.send(AppEvent::PipelineCompleted {
        run_dir: PathBuf::from(&base_dir),
    })
    .unwrap();

    let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
        app.render_ui(ui);
    });

    assert!(app.has_concept_asset());
    assert!(app.has_spritesheet_asset());
    assert_eq!(*app.stage(), PipelineStage::Completed);
    assert!(matches!(
        app.progress().image_2d,
        StepState::Done { elapsed_secs } if (elapsed_secs - 12.4).abs() < 1e-3
    ));
    assert!(matches!(
        app.progress().spritesheet,
        StepState::Done { elapsed_secs } if (elapsed_secs - 6.2).abs() < 1e-3
    ));

    let _ = fs::remove_dir_all(&base_dir);
}
