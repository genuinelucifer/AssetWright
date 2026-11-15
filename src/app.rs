//! Root `eframe::App` implementation orchestrating the sidebar controls and 3 asset viewports.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

use eframe::{CreationContext, egui};
use egui_model_viewer::ModelViewer;

use crate::config::{AppConfig, DEFAULT_CONFIG_FILE, ViewSide, expand_tilde};
use crate::diagnostics::{DiagnosticReport, run_environment_diagnostics};
use crate::llm::{LlmClient, LlmClientConfig};
use crate::pipeline::{
    MANIFEST_FILENAME, PipelineCancelHandle, PipelineExecutionMode, PipelineJob, PipelineScripts,
    RecentRunEntry, RunManifest, discover_recent_runs, open_directory_in_file_manager,
    spawn_pipeline_worker,
};
use crate::state::{
    AppEvent, LlmConnectionState, LoadedImageAsset, LogBuffer, LogLevel, PipelineProgress,
    PipelineStage, SpritesheetMeta, StepState, decode_color_image,
};
use crate::ui::settings::{render_binary_badge, show_settings_window};
use crate::ui::viewports::{
    ViewportActions, ViewportSettings, show_concept_viewport, show_model_3d_viewport,
    show_spritesheet_viewport,
};

/// Main desktop application state.
pub struct AssetGeneratorApp {
    config_path: PathBuf,
    config: AppConfig,
    settings_open: bool,

    raw_prompt: String,
    refined_prompt: String,

    stage: PipelineStage,
    progress: PipelineProgress,
    llm_state: LlmConnectionState,

    logs: LogBuffer,
    console_open: bool,

    concept_asset: Option<LoadedImageAsset>,
    current_glb_path: Option<PathBuf>,
    model_viewer: ModelViewer,
    spritesheet_asset: Option<LoadedImageAsset>,
    spritesheet_meta: SpritesheetMeta,
    viewport_settings: ViewportSettings,

    scripts: PipelineScripts,
    cancel_handle: PipelineCancelHandle,
    last_run_dir: Option<PathBuf>,
    recent_runs: Vec<RecentRunEntry>,

    diagnostics_running: bool,
    diagnostics_report: Option<DiagnosticReport>,

    event_tx: Sender<AppEvent>,
    event_rx: Receiver<AppEvent>,
}

impl AssetGeneratorApp {
    pub fn new(cc: &CreationContext<'_>) -> Self {
        let config_path = PathBuf::from(DEFAULT_CONFIG_FILE);
        let config = AppConfig::load_or_default(&config_path);
        Self::apply_theme(&cc.egui_ctx, config.dark_mode);
        let model_viewer = ModelViewer::new_optional(cc.wgpu_render_state.as_ref());
        let mut app = Self::with_config_and_viewer(config_path, config, model_viewer);
        app.spawn_llm_health_check(cc.egui_ctx.clone());
        app
    }

    /// Creates a headless [`AssetGeneratorApp`] suitable for automated UI & state integration tests.
    pub fn new_headless(config_path: impl Into<PathBuf>, config: AppConfig) -> Self {
        Self::with_config_and_viewer(config_path.into(), config, ModelViewer::headless())
    }

    fn with_config_and_viewer(
        config_path: PathBuf,
        config: AppConfig,
        model_viewer: ModelViewer,
    ) -> Self {
        let (event_tx, event_rx) = mpsc::channel();

        let mut logs = LogBuffer::default();
        logs.push(
            LogLevel::Info,
            "Initialized AI Game Asset Generator v0.1 (Target: Strix Halo >= 96 GB VRAM).",
        );
        logs.push(
            LogLevel::Info,
            format!("Python venv path: {}", config.python_venv_path),
        );

        let recent_runs = discover_recent_runs(expand_tilde(&config.output_dir));

        Self {
            config_path,
            config,
            settings_open: false,
            raw_prompt: String::new(),
            refined_prompt: String::new(),
            stage: PipelineStage::Idle,
            progress: PipelineProgress::default(),
            llm_state: LlmConnectionState::NotChecked,
            logs,
            console_open: true,
            concept_asset: None,
            current_glb_path: None,
            model_viewer,
            spritesheet_asset: None,
            spritesheet_meta: SpritesheetMeta::default(),
            viewport_settings: ViewportSettings::default(),
            scripts: PipelineScripts::default(),
            cancel_handle: PipelineCancelHandle::new(),
            last_run_dir: None,
            recent_runs,
            diagnostics_running: false,
            diagnostics_report: None,
            event_tx,
            event_rx,
        }
    }

    pub fn recent_runs(&self) -> &[RecentRunEntry] {
        &self.recent_runs
    }

    pub fn refresh_recent_runs(&mut self) {
        self.recent_runs = discover_recent_runs(expand_tilde(&self.config.output_dir));
    }

    pub fn diagnostics_report(&self) -> Option<&DiagnosticReport> {
        self.diagnostics_report.as_ref()
    }

    pub fn set_scripts(&mut self, scripts: PipelineScripts) {
        self.scripts = scripts;
    }

    pub fn current_glb_path(&self) -> Option<&Path> {
        self.current_glb_path.as_deref()
    }

    pub fn last_run_dir(&self) -> Option<&Path> {
        self.last_run_dir.as_deref()
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut AppConfig {
        &mut self.config
    }

    pub fn stage(&self) -> &PipelineStage {
        &self.stage
    }

    pub fn progress(&self) -> &PipelineProgress {
        &self.progress
    }

    pub fn llm_state(&self) -> &LlmConnectionState {
        &self.llm_state
    }

    pub fn raw_prompt(&self) -> &str {
        &self.raw_prompt
    }

    pub fn set_raw_prompt(&mut self, prompt: impl Into<String>) {
        self.raw_prompt = prompt.into();
    }

    pub fn refined_prompt(&self) -> &str {
        &self.refined_prompt
    }

    pub fn set_refined_prompt(&mut self, prompt: impl Into<String>) {
        self.refined_prompt = prompt.into();
    }

    pub fn has_concept_asset(&self) -> bool {
        self.concept_asset.is_some()
    }

    pub fn has_spritesheet_asset(&self) -> bool {
        self.spritesheet_asset.is_some()
    }

    pub fn model_viewer(&self) -> &ModelViewer {
        &self.model_viewer
    }

    pub fn event_sender(&self) -> Sender<AppEvent> {
        self.event_tx.clone()
    }

    /// Renders a full UI frame (draining background events, updating windows, sidebar, and viewports).
    pub fn render_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.drain_events(&ctx);

        let settings_action = show_settings_window(
            &ctx,
            &mut self.settings_open,
            &mut self.config,
            &self.llm_state,
            self.diagnostics_running,
            self.diagnostics_report.as_ref(),
        );
        if settings_action.theme_changed {
            Self::apply_theme(&ctx, self.config.dark_mode);
        }
        if settings_action.config_changed {
            self.persist_config();
            self.refresh_recent_runs();
        }
        if settings_action.test_llm_clicked {
            self.spawn_llm_health_check(ctx.clone());
        }
        if settings_action.run_diagnostics_clicked {
            self.spawn_diagnostics(ctx);
        }

        self.render_top_bar(ui);
        self.render_left_sidebar(ui);
        self.render_central_viewports(ui);
    }

    /// Spawns pre-flight environment diagnostics on a background thread.
    pub fn spawn_diagnostics(&mut self, ctx: egui::Context) {
        if self.diagnostics_running {
            return;
        }
        self.diagnostics_running = true;
        let cfg = self.config.clone();
        let scripts = self.scripts.clone();
        let tx = self.event_tx.clone();

        thread::spawn(move || {
            let report = run_environment_diagnostics(&cfg, &scripts, true);
            let _ = tx.send(AppEvent::DiagnosticsCompleted(report));
            ctx.request_repaint();
        });
    }

    /// Spawns a non-blocking check against `GET {llm_base_url}/models`.
    pub fn spawn_llm_health_check(&mut self, ctx: egui::Context) {
        self.llm_state = LlmConnectionState::Checking;
        let llm_cfg = self.build_llm_client_config();
        let tx = self.event_tx.clone();

        thread::spawn(move || {
            let outcome = LlmClient::new(llm_cfg)
                .and_then(|client| client.list_chat_models())
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::LlmHealthResult(outcome));
            ctx.request_repaint();
        });
    }

    /// Spawns a background worker to refine `self.raw_prompt` via the local LLM.
    pub fn spawn_prompt_refinement(&mut self, ctx: egui::Context) {
        let raw = self.raw_prompt.trim().to_string();
        if raw.is_empty() || self.stage.is_busy() {
            return;
        }
        self.stage = PipelineStage::RefiningPrompt;
        self.logs.push(
            LogLevel::Stage,
            format!(
                "Refining character prompt via Local LLM ({})...",
                self.config.llm_base_url
            ),
        );

        let llm_cfg = self.build_llm_client_config();
        let tx = self.event_tx.clone();

        thread::spawn(move || {
            let outcome = LlmClient::new(llm_cfg)
                .and_then(|client| client.refine_character_prompt(&raw))
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::PromptRefined(outcome));
            ctx.request_repaint();
        });
    }

    /// Launches the full 3-stage character generation pipeline (`Stage 1 -> Stage 2 -> Stage 3`).
    pub fn spawn_full_generation(&mut self, ctx: egui::Context) {
        if self.stage.is_busy() {
            return;
        }
        if self.refined_prompt.trim().is_empty() {
            self.refined_prompt = self.raw_prompt.trim().to_string();
        }
        if self.refined_prompt.trim().is_empty() {
            self.logs.push(
                LogLevel::Warn,
                "Enter or refine a character prompt before clicking Generate.",
            );
            return;
        }

        self.progress.reset();
        self.progress.image_2d = StepState::Running;
        self.stage = PipelineStage::GeneratingImage;
        self.logs.push(
            LogLevel::Stage,
            "Starting full 3-stage character pipeline (FLUX.2 -> Hunyuan3D-2 -> Headless Blender)...",
        );

        self.launch_pipeline_mode(ctx, PipelineExecutionMode::Full);
    }

    /// Re-runs Stage 2 (Hunyuan3D-2) + Stage 3 (Blender Spritesheet) from the currently loaded 2D concept image.
    pub fn spawn_rerun_3d_from_concept(&mut self, ctx: egui::Context) {
        if self.stage.is_busy() {
            return;
        }
        let Some(concept_png) = self.concept_asset.as_ref().map(|a| a.path.clone()) else {
            self.logs.push(
                LogLevel::Warn,
                "Load or generate a 2D concept image first before re-running 3D reconstruction.",
            );
            return;
        };

        if !matches!(self.progress.image_2d, StepState::Done { .. }) {
            self.progress.image_2d = StepState::Done { elapsed_secs: 0.0 };
        }
        self.progress.model_3d = StepState::Running;
        self.progress.spritesheet = StepState::Pending;
        self.stage = PipelineStage::Generating3D;
        self.logs.push(
            LogLevel::Stage,
            format!(
                "Re-running Stage 2 & Stage 3 from 2D concept '{}'...",
                concept_png.display()
            ),
        );

        let existing_run_dir = self
            .last_run_dir
            .clone()
            .filter(|dir| concept_png.starts_with(dir));

        self.launch_pipeline_mode(
            ctx,
            PipelineExecutionMode::FromConceptImage {
                concept_png,
                existing_run_dir,
            },
        );
    }

    /// Re-runs Stage 3 (Headless Blender auto-rigging & spritesheet baking) from the current 3D `.glb` mesh.
    pub fn spawn_rebake_spritesheet_from_3d(&mut self, ctx: egui::Context) {
        if self.stage.is_busy() {
            return;
        }
        let Some(model_glb) = self.current_glb_path.clone() else {
            self.logs.push(
                LogLevel::Warn,
                "Load or generate a 3D .glb model first before re-baking the spritesheet.",
            );
            return;
        };

        if !matches!(self.progress.model_3d, StepState::Done { .. }) {
            self.progress.model_3d = StepState::Done { elapsed_secs: 0.0 };
        }
        self.progress.spritesheet = StepState::Running;
        self.stage = PipelineStage::GeneratingSpritesheet;
        self.logs.push(
            LogLevel::Stage,
            format!(
                "Re-baking Stage 3 spritesheet from '{}' (side={}, {}px)...",
                model_glb.display(),
                self.config.view_side.as_cli_str(),
                self.config.frame_size
            ),
        );

        let concept_png = self.concept_asset.as_ref().map(|a| a.path.clone());
        let existing_run_dir = self
            .last_run_dir
            .clone()
            .filter(|dir| model_glb.starts_with(dir));

        self.launch_pipeline_mode(
            ctx,
            PipelineExecutionMode::FromModel3D {
                model_glb,
                concept_png,
                existing_run_dir,
            },
        );
    }

    /// Terminates any currently running Python or Blender subprocess cleanly.
    pub fn cancel_active_pipeline(&mut self) {
        if !self.stage.is_busy() {
            return;
        }
        self.logs.push(
            LogLevel::Warn,
            "Cancelling active pipeline subprocess...",
        );
        self.cancel_handle.cancel();
    }

    fn launch_pipeline_mode(&mut self, ctx: egui::Context, mode: PipelineExecutionMode) {
        self.cancel_handle.cancel();
        let fresh_cancel = PipelineCancelHandle::new();
        self.cancel_handle = fresh_cancel.clone();

        let job = PipelineJob {
            raw_prompt: self.raw_prompt.clone(),
            refined_prompt: self.refined_prompt.clone(),
            config: self.config.clone(),
            scripts: self.scripts.clone(),
            mode,
        };
        let tx = self.event_tx.clone();
        let _ = spawn_pipeline_worker(job, fresh_cancel, tx, move || {
            ctx.request_repaint();
        });
    }

    fn build_llm_client_config(&self) -> LlmClientConfig {
        LlmClientConfig {
            base_url: self.config.llm_base_url.clone(),
            model_override: self.config.llm_model.clone(),
            timeout: Duration::from_secs(self.config.llm_timeout_secs.max(5)),
        }
    }

    fn apply_theme(ctx: &egui::Context, dark_mode: bool) {
        if dark_mode {
            ctx.set_visuals(egui::Visuals::dark());
        } else {
            ctx.set_visuals(egui::Visuals::light());
        }
    }

    fn persist_config(&mut self) {
        if let Err(err) = self.config.save(&self.config_path) {
            self.logs
                .push(LogLevel::Warn, format!("Could not save config.json: {err}"));
        }
    }

    fn load_concept_from_file(&mut self, ctx: &egui::Context, path: PathBuf) {
        match decode_color_image(&path) {
            Ok(color_img) => {
                let [width, height] = color_img.size;
                let texture = ctx.load_texture(
                    "concept_2d_rgba",
                    color_img,
                    egui::TextureOptions::LINEAR,
                );
                self.logs.push(
                    LogLevel::Info,
                    format!(
                        "Loaded 2D concept image: {} ({width}×{height})",
                        path.display()
                    ),
                );
                self.viewport_settings.concept_transform.reset();
                self.concept_asset = Some(LoadedImageAsset {
                    path,
                    texture,
                    width,
                    height,
                });
            }
            Err(err) => {
                self.logs.push(LogLevel::Error, err);
            }
        }
    }

    fn load_spritesheet_from_file(
        &mut self,
        ctx: &egui::Context,
        path: PathBuf,
        meta_override: Option<SpritesheetMeta>,
    ) {
        match decode_color_image(&path) {
            Ok(color_img) => {
                let [width, height] = color_img.size;
                let options = if self.viewport_settings.spritesheet_pixel_crisp {
                    egui::TextureOptions::NEAREST
                } else {
                    egui::TextureOptions::LINEAR
                };
                let texture = ctx.load_texture("spritesheet_rgba", color_img, options);

                if let Some(meta) = meta_override {
                    self.spritesheet_meta = meta;
                } else if let Some(parent) = path.parent() {
                    let meta_candidate = parent.join("spritesheet_meta.json");
                    if let Ok(raw) = fs::read_to_string(&meta_candidate)
                        && let Ok(parsed) = serde_json::from_str::<SpritesheetMeta>(&raw)
                    {
                        self.spritesheet_meta = parsed;
                    }
                }

                self.logs.push(
                    LogLevel::Info,
                    format!(
                        "Loaded spritesheet: {} ({width}×{height})",
                        path.display()
                    ),
                );
                self.viewport_settings.spritesheet_transform.reset();
                self.spritesheet_asset = Some(LoadedImageAsset {
                    path,
                    texture,
                    width,
                    height,
                });
            }
            Err(err) => {
                self.logs.push(LogLevel::Error, err);
            }
        }
    }

    pub fn load_run_folder(&mut self, ctx: &egui::Context, dir: &Path) {
        let Ok(entries) = fs::read_dir(dir) else {
            self.logs.push(
                LogLevel::Error,
                format!("Could not read directory: {}", dir.display()),
            );
            return;
        };

        let manifest_opt = RunManifest::load_from_file(dir.join(MANIFEST_FILENAME)).ok();
        if let Some(ref m) = manifest_opt {
            if !m.raw_prompt.is_empty() {
                self.raw_prompt = m.raw_prompt.clone();
            }
            if !m.refined_prompt.is_empty() {
                self.refined_prompt = m.refined_prompt.clone();
            }
            self.config.seed = m.seed;
            self.config.view_side = m.view_side;
            self.config.frame_size = m.frame_size;
            self.progress.image_2d = m
                .stage1_secs
                .map(|elapsed_secs| StepState::Done { elapsed_secs })
                .unwrap_or(StepState::Pending);
            self.progress.model_3d = m
                .stage2_secs
                .map(|elapsed_secs| StepState::Done { elapsed_secs })
                .unwrap_or(StepState::Pending);
            self.progress.spritesheet = m
                .stage3_secs
                .map(|elapsed_secs| StepState::Done { elapsed_secs })
                .unwrap_or(StepState::Pending);
            if m.completed {
                self.stage = PipelineStage::Completed;
            }
        }

        let mut found_concept: Option<PathBuf> = manifest_opt
            .as_ref()
            .and_then(|m| m.concept_rgba_png.as_ref())
            .map(|rel| dir.join(rel))
            .filter(|p| p.is_file());
        let mut found_glb: Option<PathBuf> = manifest_opt
            .as_ref()
            .and_then(|m| m.model_glb.as_ref())
            .map(|rel| dir.join(rel))
            .filter(|p| p.is_file());
        let mut found_sheet: Option<PathBuf> = manifest_opt
            .as_ref()
            .and_then(|m| m.spritesheet_png.as_ref())
            .map(|rel| dir.join(rel))
            .filter(|p| p.is_file());

        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if found_sheet.is_none()
                && (lower.ends_with("_spritesheet.png") || lower == "character_spritesheet.png")
            {
                found_sheet = Some(p);
            } else if lower == "character_rgba.png" || lower.ends_with("_rgba.png") {
                found_concept = Some(p);
            } else if found_concept.is_none()
                && lower.ends_with(".png")
                && !lower.ends_with("_raw.png")
                && lower != "character_raw.png"
            {
                found_concept = Some(p);
            } else if found_glb.is_none()
                && (lower.ends_with(".glb") || lower.ends_with(".gltf"))
            {
                found_glb = Some(p);
            }
        }

        if let Some(concept) = found_concept {
            self.load_concept_from_file(ctx, concept);
        }
        if let Some(glb) = found_glb {
            self.logs.push(
                LogLevel::Info,
                format!("Loading 3D model into viewport: {}", glb.display()),
            );
            self.current_glb_path = Some(glb.clone());
            self.model_viewer.load_file(glb);
        }
        if let Some(sheet) = found_sheet {
            self.load_spritesheet_from_file(ctx, sheet, None);
        }
        self.last_run_dir = Some(dir.to_path_buf());
    }

    fn drain_events(&mut self, ctx: &egui::Context) {
        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                AppEvent::Log(level, msg) => {
                    self.logs.push(level, msg);
                }
                AppEvent::LlmHealthResult(res) => match res {
                    Ok(models) => {
                        self.logs.push(
                            LogLevel::Info,
                            format!("Connected to Local LLM ({} model(s) available).", models.len()),
                        );
                        self.llm_state = LlmConnectionState::Connected { models };
                    }
                    Err(err) => {
                        self.logs
                            .push(LogLevel::Warn, format!("Local LLM check failed: {err}"));
                        self.llm_state = LlmConnectionState::Offline(err);
                    }
                },
                AppEvent::PromptRefined(res) => match res {
                    Ok(refined) => {
                        self.refined_prompt = refined;
                        self.stage = PipelineStage::Idle;
                        self.logs
                            .push(LogLevel::Stage, "Prompt refined successfully.");
                    }
                    Err(err) => {
                        self.stage = PipelineStage::Failed(err.clone());
                        self.logs
                            .push(LogLevel::Error, format!("Prompt refinement failed: {err}"));
                    }
                },
                AppEvent::StageStarted(next_stage) => {
                    match next_stage {
                        PipelineStage::GeneratingImage => {
                            self.progress.image_2d = StepState::Running;
                        }
                        PipelineStage::Generating3D => {
                            self.progress.model_3d = StepState::Running;
                        }
                        PipelineStage::GeneratingSpritesheet => {
                            self.progress.spritesheet = StepState::Running;
                        }
                        _ => {}
                    }
                    self.stage = next_stage;
                }
                AppEvent::ImageGenerated { path, elapsed_secs } => {
                    self.progress.image_2d = StepState::Done { elapsed_secs };
                    self.load_concept_from_file(ctx, path);
                }
                AppEvent::Model3DGenerated { path, elapsed_secs } => {
                    self.progress.model_3d = StepState::Done { elapsed_secs };
                    self.logs.push(
                        LogLevel::Stage,
                        format!("Loading generated 3D mesh: {}", path.display()),
                    );
                    self.current_glb_path = Some(path.clone());
                    self.model_viewer.load_file(path);
                }
                AppEvent::SpritesheetGenerated {
                    path,
                    meta,
                    elapsed_secs,
                } => {
                    self.progress.spritesheet = StepState::Done { elapsed_secs };
                    self.load_spritesheet_from_file(ctx, path, meta);
                }
                AppEvent::PipelineCompleted { run_dir } => {
                    self.stage = PipelineStage::Completed;
                    self.logs.push(
                        LogLevel::Stage,
                        format!("All character assets saved to {}", run_dir.display()),
                    );
                    self.last_run_dir = Some(run_dir);
                    self.refresh_recent_runs();
                }
                AppEvent::PipelineFailed { stage, error } => {
                    match stage.as_str() {
                        "image" => self.progress.image_2d = StepState::Error(error.clone()),
                        "3d" => self.progress.model_3d = StepState::Error(error.clone()),
                        "spritesheet" => {
                            self.progress.spritesheet = StepState::Error(error.clone())
                        }
                        _ => {}
                    }
                    self.stage = PipelineStage::Failed(error.clone());
                    self.logs
                        .push(LogLevel::Error, format!("Pipeline error ({stage}): {error}"));
                }
                AppEvent::PipelineCancelled => {
                    if matches!(self.progress.image_2d, StepState::Running) {
                        self.progress.image_2d = StepState::Pending;
                    }
                    if matches!(self.progress.model_3d, StepState::Running) {
                        self.progress.model_3d = StepState::Pending;
                    }
                    if matches!(self.progress.spritesheet, StepState::Running) {
                        self.progress.spritesheet = StepState::Pending;
                    }
                    self.stage = PipelineStage::Cancelled;
                    self.logs
                        .push(LogLevel::Warn, "Generation cancelled by user.");
                }
                AppEvent::DiagnosticsCompleted(report) => {
                    self.diagnostics_running = false;
                    self.logs.push(
                        LogLevel::Info,
                        format!(
                            "Environment diagnostics completed: {}/{} passed, {} failed.",
                            report.pass_count(),
                            report.items.len(),
                            report.fail_count()
                        ),
                    );
                    self.diagnostics_report = Some(report);
                }
            }
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top_header_bar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading("🎮 AI Game Asset Generator");
                ui.weak("v0.1 • Main Character Spritesheet");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("⚙ Settings").clicked() {
                        self.settings_open = !self.settings_open;
                    }

                    let (theme_label, theme_tip) = if self.config.dark_mode {
                        ("☀ Light", "Switch to Light Mode")
                    } else {
                        ("🌙 Dark", "Switch to Dark Mode")
                    };
                    if ui.button(theme_label).on_hover_text(theme_tip).clicked() {
                        self.config.dark_mode = !self.config.dark_mode;
                        Self::apply_theme(ui.ctx(), self.config.dark_mode);
                        self.persist_config();
                    }

                    if ui
                        .button("📂 Load Folder")
                        .on_hover_text("Load an existing asset folder (.png, .glb, _spritesheet.png) into all 3 viewports")
                        .clicked()
                        && let Some(folder) = rfd::FileDialog::new()
                            .set_title("Load Asset Folder")
                            .pick_folder()
                    {
                        let ctx = ui.ctx().clone();
                        self.load_run_folder(&ctx, &folder);
                    }

                    if !self.recent_runs.is_empty() {
                        let current_label = self
                            .last_run_dir
                            .as_ref()
                            .and_then(|d| d.file_name().and_then(|s| s.to_str()))
                            .map(|name| format!("🕘 {name}"))
                            .unwrap_or_else(|| format!("🕘 Recent ({})", self.recent_runs.len()));

                        let mut picked_run_dir: Option<PathBuf> = None;
                        egui::ComboBox::from_id_salt("recent_runs_top_combo")
                            .selected_text(current_label)
                            .width(195.0)
                            .show_ui(ui, |ui| {
                                for run in &self.recent_runs {
                                    let is_sel = self.last_run_dir.as_deref()
                                        == Some(run.run_dir.as_path());
                                    if ui.selectable_label(is_sel, &run.label).clicked() {
                                        picked_run_dir = Some(run.run_dir.clone());
                                    }
                                }
                            });
                        if let Some(dir) = picked_run_dir {
                            let ctx = ui.ctx().clone();
                            self.load_run_folder(&ctx, &dir);
                        }
                    }

                    ui.separator();
                    let clicked_pill = self.render_llm_status_pill(ui);
                    if clicked_pill && self.llm_state != LlmConnectionState::Checking {
                        let ctx = ui.ctx().clone();
                        self.spawn_llm_health_check(ctx);
                    }
                });
            });
            ui.add_space(4.0);
        });
    }

    fn render_llm_status_pill(&self, ui: &mut egui::Ui) -> bool {
        let dark = ui.visuals().dark_mode;
        match &self.llm_state {
            LlmConnectionState::NotChecked => ui
                .add(
                    egui::Label::new(
                        egui::RichText::new(format!("● LLM: {}", self.config.llm_base_url)).weak(),
                    )
                    .sense(egui::Sense::click()),
                )
                .on_hover_text("Click to test Local LLM connection")
                .clicked(),
            LlmConnectionState::Checking => {
                let col = if dark {
                    egui::Color32::from_rgb(240, 195, 80)
                } else {
                    egui::Color32::from_rgb(180, 110, 10)
                };
                ui.colored_label(col, "◌ Checking Local LLM...");
                false
            }
            LlmConnectionState::Connected { models } => {
                let active = if !self.config.llm_model.trim().is_empty() {
                    self.config.llm_model.trim()
                } else {
                    models.first().map(|s| s.as_str()).unwrap_or("Connected")
                };
                let col = if dark {
                    egui::Color32::from_rgb(90, 215, 125)
                } else {
                    egui::Color32::from_rgb(25, 135, 60)
                };
                ui.add(
                    egui::Label::new(egui::RichText::new(format!("● LLM: {active}")).color(col))
                        .sense(egui::Sense::click()),
                )
                .on_hover_text("Click to refresh Local LLM models")
                .clicked()
            }
            LlmConnectionState::Offline(reason) => {
                let col = if dark {
                    egui::Color32::from_rgb(240, 100, 95)
                } else {
                    egui::Color32::from_rgb(195, 40, 40)
                };
                ui.add(
                    egui::Label::new(egui::RichText::new("● LLM Offline").color(col))
                        .sense(egui::Sense::click()),
                )
                .on_hover_text(format!("{reason}\n(Click to retry)"))
                .clicked()
            }
        }
    }

    fn render_left_sidebar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("control_sidebar")
            .resizable(true)
            .default_size(390.0)
            .size_range(330.0..=540.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add_space(6.0);
                        let is_busy = self.stage.is_busy();

                        // ---------------------------------------------------------
                        // 0. Inline Python Venv Path (Prominent on Main UI)
                        // ---------------------------------------------------------
                        egui::Frame::group(ui.style())
                            .inner_margin(egui::Margin::same(8))
                            .corner_radius(6.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.strong("🐍 Python Venv Path");
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            render_binary_badge(
                                                ui,
                                                &self.config.validate_python_path(),
                                            );
                                        },
                                    );
                                });
                                ui.horizontal(|ui| {
                                    let avail_w = (ui.available_width() - 36.0).max(120.0);
                                    let resp = ui.add_enabled(
                                        !is_busy,
                                        egui::TextEdit::singleline(
                                            &mut self.config.python_venv_path,
                                        )
                                        .hint_text("/path/to/venv/bin/python")
                                        .desired_width(avail_w),
                                    );
                                    if resp.changed() {
                                        self.persist_config();
                                    }
                                    if ui
                                        .add_enabled(!is_busy, egui::Button::new("📁"))
                                        .on_hover_text("Browse for Python venv interpreter")
                                        .clicked()
                                        && let Some(picked) = rfd::FileDialog::new()
                                            .set_title("Select Python Venv Interpreter")
                                            .pick_file()
                                    {
                                        self.config.python_venv_path =
                                            picked.to_string_lossy().into_owned();
                                        self.persist_config();
                                        self.logs.push(
                                            LogLevel::Info,
                                            format!(
                                                "Updated Python venv path: {}",
                                                self.config.python_venv_path
                                            ),
                                        );
                                    }
                                });
                            });

                        ui.add_space(8.0);

                        // ---------------------------------------------------------
                        // 1. Raw Character Prompt + Refine Button
                        // ---------------------------------------------------------
                        ui.strong("1. Main Character Prompt");
                        ui.add_enabled(
                            !is_busy,
                            egui::TextEdit::multiline(&mut self.raw_prompt)
                                .desired_rows(4)
                                .desired_width(f32::INFINITY)
                                .hint_text(
                                    "Enter your main character idea (e.g., cute stylized monkey warrior in golden mukut crown and saffron dhoti)...",
                                ),
                        );

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let can_refine = !is_busy && !self.raw_prompt.trim().is_empty();
                            if ui
                                .add_enabled(
                                    can_refine,
                                    egui::Button::new("✨ Refine Prompt (Local LLM)"),
                                )
                                .on_hover_text("Send prompt to localhost LLM to optimize for A-pose 3D character reconstruction")
                                .clicked()
                            {
                                let ctx = ui.ctx().clone();
                                self.spawn_prompt_refinement(ctx);
                            }

                            if self.stage == PipelineStage::RefiningPrompt {
                                ui.add(egui::Spinner::new().size(15.0));
                            }

                            if ui
                                .add_enabled(
                                    !is_busy && !self.raw_prompt.trim().is_empty(),
                                    egui::Button::new("⤵ Copy Raw"),
                                )
                                .on_hover_text("Copy raw prompt directly into Refined Prompt box")
                                .clicked()
                            {
                                self.refined_prompt = self.raw_prompt.trim().to_string();
                            }
                        });

                        ui.add_space(10.0);

                        // ---------------------------------------------------------
                        // 2. Editable Refined Prompt
                        // ---------------------------------------------------------
                        ui.horizontal(|ui| {
                            ui.strong("2. Refined Prompt (Editable)");
                            ui.weak("(Used for Generation)");
                        });
                        ui.add_enabled(
                            !is_busy,
                            egui::TextEdit::multiline(&mut self.refined_prompt)
                                .desired_rows(6)
                                .desired_width(f32::INFINITY)
                                .hint_text(
                                    "Refined character description appears here. You can freely edit it before clicking Generate...",
                                ),
                        );

                        ui.add_space(8.0);

                        // ---------------------------------------------------------
                        // 3. Generation Parameters & Primary CTA
                        // ---------------------------------------------------------
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Seed:");
                            if ui
                                .add_enabled(
                                    !is_busy,
                                    egui::DragValue::new(&mut self.config.seed).speed(1),
                                )
                                .changed()
                            {
                                self.persist_config();
                            }

                            ui.label("Steps:");
                            if ui
                                .add_enabled(
                                    !is_busy,
                                    egui::DragValue::new(&mut self.config.inference_steps)
                                        .range(4..=100),
                                )
                                .changed()
                            {
                                self.persist_config();
                            }

                            egui::ComboBox::from_id_salt("view_side_combo")
                                .selected_text(self.config.view_side.as_cli_str())
                                .width(72.0)
                                .show_ui(ui, |ui| {
                                    for side in [ViewSide::Left, ViewSide::Right] {
                                        if ui
                                            .selectable_value(
                                                &mut self.config.view_side,
                                                side,
                                                side.label(),
                                            )
                                            .changed()
                                        {
                                            self.persist_config();
                                        }
                                    }
                                });
                        });

                        ui.add_space(6.0);
                        let active_prompt_nonempty = !self.refined_prompt.trim().is_empty()
                            || !self.raw_prompt.trim().is_empty();
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    !is_busy && active_prompt_nonempty,
                                    egui::Button::new(
                                        egui::RichText::new("🚀 Generate Character").strong(),
                                    )
                                    .min_size(egui::vec2(210.0, 32.0)),
                                )
                                .clicked()
                            {
                                let ctx = ui.ctx().clone();
                                self.spawn_full_generation(ctx);
                            }

                            if ui
                                .add_enabled(
                                    is_busy,
                                    egui::Button::new("⏹ Cancel").min_size(egui::vec2(84.0, 32.0)),
                                )
                                .clicked()
                            {
                                self.cancel_active_pipeline();
                            }
                        });

                        if self.concept_asset.is_some() || self.current_glb_path.is_some() {
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                if ui
                                    .add_enabled(
                                        !is_busy && self.concept_asset.is_some(),
                                        egui::Button::new("↻ Re-run 3D + Sheet"),
                                    )
                                    .on_hover_text(
                                        "Reconstruct 3D mesh (Hunyuan3D-2) and bake spritesheet from the current 2D concept image",
                                    )
                                    .clicked()
                                {
                                    let ctx = ui.ctx().clone();
                                    self.spawn_rerun_3d_from_concept(ctx);
                                }

                                if ui
                                    .add_enabled(
                                        !is_busy && self.current_glb_path.is_some(),
                                        egui::Button::new("↻ Re-bake Sheet"),
                                    )
                                    .on_hover_text(
                                        "Re-rig and re-render the spritesheet in headless Blender from the current 3D .glb model",
                                    )
                                    .clicked()
                                {
                                    let ctx = ui.ctx().clone();
                                    self.spawn_rebake_spritesheet_from_3d(ctx);
                                }
                            });
                        }

                        ui.add_space(10.0);
                        ui.separator();

                        // ---------------------------------------------------------
                        // 4. Pipeline Progress Stepper
                        // ---------------------------------------------------------
                        ui.horizontal(|ui| {
                            ui.strong("Pipeline Status:");
                            ui.weak(self.stage.label());
                        });
                        ui.add_space(4.0);
                        render_step_row(ui, "1. 2D Concept (FLUX.2 + BiRefNet)", &self.progress.image_2d);
                        render_step_row(ui, "2. 3D Character (Hunyuan3D-2)", &self.progress.model_3d);
                        render_step_row(
                            ui,
                            "3. Auto-Rig & Spritesheet (Blender)",
                            &self.progress.spritesheet,
                        );

                        if let PipelineStage::Failed(ref err) = self.stage {
                            ui.add_space(4.0);
                            ui.colored_label(egui::Color32::from_rgb(240, 95, 95), format!("Error: {err}"));
                        }

                        ui.add_space(8.0);
                        ui.separator();

                        // ---------------------------------------------------------
                        // 5. Collapsible Live Console Log
                        // ---------------------------------------------------------
                        ui.horizontal(|ui| {
                            let arrow = if self.console_open { "▼" } else { "▶" };
                            if ui
                                .button(format!("{arrow} Live Console ({})", self.logs.len()))
                                .clicked()
                            {
                                self.console_open = !self.console_open;
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if !self.logs.is_empty() && ui.small_button("Clear").clicked() {
                                    self.logs.clear();
                                }
                            });
                        });

                        if self.console_open {
                            egui::Frame::canvas(ui.style())
                                .fill(ui.visuals().extreme_bg_color)
                                .inner_margin(egui::Margin::same(6))
                                .corner_radius(4.0)
                                .show(ui, |ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt("live_console_scroll")
                                        .max_height(190.0)
                                        .stick_to_bottom(true)
                                        .auto_shrink([false, false])
                                        .show(ui, |ui| {
                                            let dark = ui.visuals().dark_mode;
                                            for entry in self.logs.iter() {
                                                let color = match entry.level {
                                                    LogLevel::Info => ui.visuals().text_color(),
                                                    LogLevel::Stage => {
                                                        if dark {
                                                            egui::Color32::from_rgb(100, 215, 145)
                                                        } else {
                                                            egui::Color32::from_rgb(25, 135, 60)
                                                        }
                                                    }
                                                    LogLevel::Warn => {
                                                        if dark {
                                                            egui::Color32::from_rgb(240, 190, 85)
                                                        } else {
                                                            egui::Color32::from_rgb(180, 110, 10)
                                                        }
                                                    }
                                                    LogLevel::Error => {
                                                        if dark {
                                                            egui::Color32::from_rgb(245, 100, 95)
                                                        } else {
                                                            egui::Color32::from_rgb(195, 40, 40)
                                                        }
                                                    }
                                                };
                                                ui.colored_label(
                                                    color,
                                                    egui::RichText::new(format!(
                                                        "[{}] {}",
                                                        entry.timestamp, entry.message
                                                    ))
                                                    .monospace()
                                                    .size(11.5),
                                                );
                                            }
                                        });
                                });
                        }
                    });
            });
    }

    fn render_central_viewports(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            let mut actions = ViewportActions::default();

            let avail_rect = ui.available_rect_before_wrap();
            let horizontal_gap = 8.0;
            let vertical_gap = 8.0;

            let total_w = avail_rect.width().max(320.0);
            let total_h = avail_rect.height().max(320.0);

            let top_h = ((total_h - vertical_gap) * 0.52).max(150.0);
            let half_w = ((total_w - horizontal_gap) * 0.5).max(150.0);

            let top_left_rect = egui::Rect::from_min_size(
                avail_rect.min,
                egui::vec2(half_w, top_h),
            );
            let top_right_rect = egui::Rect::from_min_max(
                egui::pos2(top_left_rect.right() + horizontal_gap, avail_rect.top()),
                egui::pos2(avail_rect.right(), avail_rect.top() + top_h),
            );
            let bottom_rect = egui::Rect::from_min_max(
                egui::pos2(avail_rect.left(), top_left_rect.bottom() + vertical_gap),
                avail_rect.max,
            );

            ui.scope_builder(
                egui::UiBuilder::new()
                    .max_rect(top_left_rect)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
                |ui| {
                    show_concept_viewport(
                        ui,
                        self.concept_asset.as_ref(),
                        &self.stage,
                        &mut self.viewport_settings,
                        &mut actions,
                    );
                },
            );

            ui.scope_builder(
                egui::UiBuilder::new()
                    .max_rect(top_right_rect)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
                |ui| {
                    show_model_3d_viewport(
                        ui,
                        &mut self.model_viewer,
                        &self.stage,
                        &mut actions,
                    );
                },
            );

            ui.scope_builder(
                egui::UiBuilder::new()
                    .max_rect(bottom_rect)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
                |ui| {
                    show_spritesheet_viewport(
                        ui,
                        self.spritesheet_asset.as_ref(),
                        &self.spritesheet_meta,
                        &self.stage,
                        self.last_run_dir.is_some(),
                        &mut self.viewport_settings,
                        &mut actions,
                    );
                },
            );

            ui.advance_cursor_after_rect(avail_rect);
            self.handle_viewport_actions(ui.ctx(), actions);
        });
    }

    fn handle_viewport_actions(&mut self, ctx: &egui::Context, actions: ViewportActions) {
        if actions.clear_concept {
            self.concept_asset = None;
        }
        if let Some(path) = actions.load_concept_png {
            self.load_concept_from_file(ctx, path);
        }
        if actions.clear_glb {
            self.current_glb_path = None;
            self.model_viewer.clear();
        }
        if let Some(path) = actions.load_glb_path {
            self.logs.push(
                LogLevel::Info,
                format!("Loading 3D model: {}", path.display()),
            );
            self.current_glb_path = Some(path.clone());
            self.model_viewer.load_file(path);
        }
        if actions.model_viewer_loaded {
            self.logs
                .push(LogLevel::Stage, "3D model uploaded to wgpu viewport.");
        }
        if let Some(err) = actions.model_viewer_error {
            self.logs
                .push(LogLevel::Error, format!("3D viewer load error: {err}"));
        }
        if actions.clear_spritesheet {
            self.spritesheet_asset = None;
        }
        if let Some(path) = actions.load_spritesheet_png {
            self.load_spritesheet_from_file(ctx, path, None);
        }
        if actions.spritesheet_filter_toggled
            && let Some(existing) = self.spritesheet_asset.as_ref().map(|a| a.path.clone())
        {
            let keep_s_xf = self.viewport_settings.spritesheet_transform;
            let keep_meta = Some(self.spritesheet_meta.clone());
            self.load_spritesheet_from_file(ctx, existing, keep_meta);
            self.viewport_settings.spritesheet_transform = keep_s_xf;
        }
        if actions.open_run_folder {
            let target_dir = self
                .last_run_dir
                .clone()
                .or_else(|| {
                    self.spritesheet_asset
                        .as_ref()
                        .and_then(|a| a.path.parent().map(Path::to_path_buf))
                })
                .unwrap_or_else(|| expand_tilde(&self.config.output_dir));
            if let Err(err) = open_directory_in_file_manager(&target_dir) {
                self.logs.push(LogLevel::Warn, err);
            }
        }
    }
}

impl eframe::App for AssetGeneratorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_ui(ui);
    }
}

impl Drop for AssetGeneratorApp {
    fn drop(&mut self) {
        self.cancel_handle.cancel();
    }
}

fn render_step_row(ui: &mut egui::Ui, title: &str, state: &StepState) {
    let dark = ui.visuals().dark_mode;
    let ok_col = if dark {
        egui::Color32::from_rgb(90, 215, 125)
    } else {
        egui::Color32::from_rgb(25, 135, 60)
    };
    let err_col = if dark {
        egui::Color32::from_rgb(245, 95, 95)
    } else {
        egui::Color32::from_rgb(195, 40, 40)
    };
    ui.horizontal(|ui| {
        match state {
            StepState::Pending => {
                ui.weak("○");
                ui.weak(title);
            }
            StepState::Running => {
                ui.add(egui::Spinner::new().size(13.0));
                ui.strong(title);
            }
            StepState::Done { elapsed_secs } => {
                ui.colored_label(ok_col, "✓");
                ui.label(title);
                ui.weak(format!("({elapsed_secs:.1}s)"));
            }
            StepState::Error(_) => {
                ui.colored_label(err_col, "✗");
                ui.colored_label(err_col, title);
            }
        }
    });
}
