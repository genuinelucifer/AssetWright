//! Root `eframe::App` implementation orchestrating the sidebar controls and 3 asset viewports.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

use eframe::{CreationContext, egui};
use egui_model_viewer::ModelViewer;

use crate::art_director::{AssetPackPlan, GamePitchRequest};
use crate::assets::{AssetKind, CreatureArchetype, PropAnimStyle, VfxPreset, classify_prompt_heuristic};
use crate::config::{AppConfig, CameraMode, DEFAULT_CONFIG_FILE, ViewSide, expand_tilde};
use crate::daemon::WarmWorkerManager;
use crate::diagnostics::{DiagnosticReport, run_environment_diagnostics};
use crate::exporters::{
    ExportError, ExportFormat, ExportSummary, SingleAssetExportInput, export_project_bundle,
    export_single_asset,
};
use crate::llm::{LlmClient, LlmClientConfig};
use crate::pipeline::{
    CONCEPT_RAW_FILENAME, MANIFEST_FILENAME, NORMAL_SPRITESHEET_FILENAME, PipelineCancelHandle,
    PipelineExecutionMode, PipelineJob, PipelineScripts, RecentRunEntry, RunManifest,
    discover_recent_runs, open_directory_in_file_manager, slugify_prompt, spawn_pipeline_worker,
};
use crate::postprocess::{OutlineMode, PalettePreset};
use crate::progress::ProgressMetrics;
use crate::project::{ProjectError, ProjectWorkspace};
use crate::state::{
    AppEvent, LlmConnectionState, LoadedImageAsset, LogBuffer, LogLevel, PipelineProgress,
    PipelineStage, SpritesheetMeta, StepState, decode_color_image,
};
use crate::ui::animation_player::SpritesheetViewportLayout;
use crate::ui::art_director_panel::{
    ArtDirectorDialogState, ArtDirectorUiAction, show_art_director_window,
};
use crate::ui::export_panel::{ExportDialogState, ExportUiAction, show_export_window};
use crate::ui::project_panel::{
    ProjectDialogState, ProjectUiAction, pick_project_folder_or_file, show_new_project_modal,
    show_project_sidebar_card,
};
use crate::ui::scene_composer::{SceneComposerState, SceneSpriteEntry, show_scene_composer};
use crate::ui::settings::{render_binary_badge, show_settings_window};
use crate::ui::{StatusIconKind, disclosure_toggle_button, paint_status_icon};
use crate::ui::viewports::{
    ViewportActions, ViewportContext, ViewportSettings, show_concept_viewport,
    show_model_3d_viewport, show_spritesheet_viewport,
};

/// Active central workspace tab (`🖼 Studio` 3-pane asset inspector vs. `🕹 Scene` mockup stage).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkspaceTab {
    #[default]
    AssetStudio,
    SceneComposer,
}

/// Main desktop application state.
pub struct AssetWrightApp {
    config_path: PathBuf,
    config: AppConfig,
    settings_open: bool,

    raw_prompt: String,
    refined_prompt: String,
    llm_thinking_chars: usize,

    stage: PipelineStage,
    progress: PipelineProgress,
    llm_state: LlmConnectionState,

    logs: LogBuffer,
    console_open: bool,

    concept_asset: Option<LoadedImageAsset>,
    current_glb_path: Option<PathBuf>,
    model_viewer: ModelViewer,
    spritesheet_asset: Option<LoadedImageAsset>,
    normal_spritesheet_asset: Option<LoadedImageAsset>,
    spritesheet_meta: SpritesheetMeta,
    viewport_settings: ViewportSettings,
    style_options_open: bool,

    scripts: PipelineScripts,
    cancel_handle: PipelineCancelHandle,
    last_run_dir: Option<PathBuf>,
    recent_runs: Vec<RecentRunEntry>,

    project: Option<ProjectWorkspace>,
    project_dialog: ProjectDialogState,
    active_pipeline_asset_id: Option<String>,
    pending_project_texture_sync: bool,

    art_director_dialog: ArtDirectorDialogState,
    export_dialog: ExportDialogState,
    warm_daemon: WarmWorkerManager,
    workspace_tab: WorkspaceTab,
    scene_composer: SceneComposerState,
    scene_entries_cache: Vec<SceneSpriteEntry>,
    scene_cache_dirty: bool,
    batch_queue: VecDeque<String>,
    batch_total: usize,

    diagnostics_running: bool,
    diagnostics_report: Option<DiagnosticReport>,

    event_tx: Sender<AppEvent>,
    event_rx: Receiver<AppEvent>,
}

impl AssetWrightApp {
    pub fn new(cc: &CreationContext<'_>) -> Self {
        let config_path = PathBuf::from(DEFAULT_CONFIG_FILE);
        let config = AppConfig::load_or_default(&config_path);
        Self::apply_theme(&cc.egui_ctx, config.dark_mode);
        let model_viewer = ModelViewer::new_optional(cc.wgpu_render_state.as_ref());
        let mut app = Self::with_config_and_viewer(config_path, config, model_viewer);
        app.logs
            .enable_session_log(PathBuf::from("local").join("session.log"));
        app.spawn_llm_health_check(cc.egui_ctx.clone());
        app
    }

    /// Creates a headless [`AssetWrightApp`] suitable for automated UI & state integration tests.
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
        logs.push(LogLevel::Info, "Initialized AssetWright v0.2.");
        logs.push(
            LogLevel::Info,
            format!("Python venv path: {}", config.python_venv_path),
        );

        let recent_runs = discover_recent_runs(expand_tilde(&config.output_dir));
        let auto_reopen_path = config.last_opened_project.trim().to_string();

        let mut app = Self {
            config_path,
            config,
            settings_open: false,
            raw_prompt: String::new(),
            refined_prompt: String::new(),
            llm_thinking_chars: 0,
            stage: PipelineStage::Idle,
            progress: PipelineProgress::default(),
            llm_state: LlmConnectionState::NotChecked,
            logs,
            console_open: true,
            concept_asset: None,
            current_glb_path: None,
            model_viewer,
            spritesheet_asset: None,
            normal_spritesheet_asset: None,
            spritesheet_meta: SpritesheetMeta::default(),
            viewport_settings: ViewportSettings::default(),
            style_options_open: false,
            scripts: PipelineScripts::default(),
            cancel_handle: PipelineCancelHandle::new(),
            last_run_dir: None,
            recent_runs,
            project: None,
            project_dialog: ProjectDialogState::default(),
            active_pipeline_asset_id: None,
            pending_project_texture_sync: false,
            art_director_dialog: ArtDirectorDialogState::default(),
            export_dialog: ExportDialogState::default(),
            warm_daemon: WarmWorkerManager::new(),
            workspace_tab: WorkspaceTab::AssetStudio,
            scene_composer: SceneComposerState::default(),
            scene_entries_cache: Vec::new(),
            scene_cache_dirty: true,
            batch_queue: VecDeque::new(),
            batch_total: 0,
            diagnostics_running: false,
            diagnostics_report: None,
            event_tx,
            event_rx,
        };

        if !auto_reopen_path.is_empty() {
            let candidate = expand_tilde(&auto_reopen_path);
            if let Err(err) = app.open_project(&candidate) {
                app.logs.push(
                    LogLevel::Warn,
                    format!(
                        "Could not reopen previous project '{}': {err}",
                        candidate.display()
                    ),
                );
                app.config.clear_active_project();
            }
        }

        app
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
        self.sync_ui_to_active_project_asset_and_save();
    }

    pub fn refined_prompt(&self) -> &str {
        &self.refined_prompt
    }

    pub fn set_refined_prompt(&mut self, prompt: impl Into<String>) {
        self.refined_prompt = prompt.into();
        self.sync_ui_to_active_project_asset_and_save();
    }

    pub fn project(&self) -> Option<&ProjectWorkspace> {
        self.project.as_ref()
    }

    pub fn project_mut(&mut self) -> Option<&mut ProjectWorkspace> {
        self.project.as_mut()
    }

    /// Creates a new "1 Folder + 1 Config File (`assetwright.json`)" project under `parent_dir`,
    /// activates its starter asset, and records the project in `config.json`.
    pub fn create_project(
        &mut self,
        parent_dir: impl AsRef<Path>,
        project_name: &str,
    ) -> Result<PathBuf, ProjectError> {
        self.sync_ui_to_active_project_asset_and_save();
        let ws = ProjectWorkspace::create_in_parent(parent_dir, project_name, &self.config)?;
        let root = ws.root_dir().to_path_buf();
        self.activate_project_workspace(ws);
        self.logs.push(
            LogLevel::Stage,
            format!("Created project '{}' at {}", project_name.trim(), root.display()),
        );
        Ok(root)
    }

    /// Opens an existing project folder (or its `assetwright.json` file), restoring session state,
    /// prompts, parameters, and 2D/3D/Spritesheet viewports.
    pub fn open_project(&mut self, path: impl AsRef<Path>) -> Result<PathBuf, ProjectError> {
        self.sync_ui_to_active_project_asset_and_save();
        let ws = ProjectWorkspace::open(path)?;
        let root = ws.root_dir().to_path_buf();
        let name = ws.config().project_name.clone();
        self.activate_project_workspace(ws);
        self.logs.push(
            LogLevel::Stage,
            format!("Opened project '{name}' ({})", root.display()),
        );
        Ok(root)
    }

    /// Closes the active project and returns to standalone Scratch Mode.
    pub fn close_project(&mut self) {
        self.sync_ui_to_active_project_asset_and_save();
        self.project = None;
        self.active_pipeline_asset_id = None;
        self.pending_project_texture_sync = false;
        self.scene_entries_cache.clear();
        self.scene_cache_dirty = false;
        self.batch_queue.clear();
        self.batch_total = 0;
        self.workspace_tab = WorkspaceTab::AssetStudio;
        self.config.clear_active_project();
        self.persist_config();
        self.logs
            .push(LogLevel::Info, "Closed project (switched to Scratch Mode).");
    }

    pub fn workspace_tab(&self) -> WorkspaceTab {
        self.workspace_tab
    }

    pub fn set_workspace_tab(&mut self, tab: WorkspaceTab) {
        self.workspace_tab = tab;
    }

    pub fn scene_rendered_count(&self) -> usize {
        self.scene_entries_cache.len()
    }

    pub fn batch_remaining(&self) -> usize {
        self.batch_queue.len()
    }

    /// Spawns the Phase 5 AI Art Director planner on a background thread (with instant offline fallback).
    pub fn spawn_art_director_plan(&mut self, req: GamePitchRequest, ctx: egui::Context) {
        if self.art_director_dialog.planning_busy {
            return;
        }
        self.art_director_dialog.planning_busy = true;
        self.art_director_dialog.request = req.clone();
        self.logs.push(
            LogLevel::Stage,
            format!(
                "Planning Asset Pack & Style Bible from game pitch ({})...",
                req.scope.label()
            ),
        );

        let llm_cfg = self.build_llm_client_config();
        let tx = self.event_tx.clone();
        thread::spawn(move || {
            let plan = LlmClient::new(llm_cfg)
                .map(|c| c.plan_asset_pack(&req))
                .unwrap_or_else(|_| crate::art_director::generate_offline_pack_plan(&req));
            let _ = tx.send(AppEvent::ArtDirectorPlanReady(plan));
            ctx.request_repaint();
        });
    }

    /// Populates the open project (or creates a new project folder if none is open) with `plan`,
    /// and optionally starts unattended sequential batch generation across all queued rows.
    pub fn apply_pack_plan_and_optionally_run(
        &mut self,
        plan: AssetPackPlan,
        start_batch: bool,
        ctx: &egui::Context,
    ) -> Result<Vec<String>, ProjectError> {
        if self.project.is_none() {
            let parent_dir = if self.project_dialog.new_project_parent_dir.trim() != "projects"
                && !self.project_dialog.new_project_parent_dir.trim().is_empty()
            {
                expand_tilde(&self.project_dialog.new_project_parent_dir)
            } else if self.config.output_dir.trim() != "generated_assets" {
                expand_tilde(&self.config.output_dir).join("projects")
            } else {
                PathBuf::from("projects")
            };
            self.create_project(&parent_dir, &plan.project_title)?;
        }

        let pitch = self.art_director_dialog.request.pitch.clone();
        let base_seed = self.config.seed;
        let queued_ids = {
            let ws = self.project.as_mut().ok_or_else(|| {
                ProjectError::Invalid("Project workspace unavailable.".to_string())
            })?;
            ws.apply_asset_pack_plan(&plan, &pitch, base_seed)?
        };

        self.scene_cache_dirty = true;
        self.restore_state_from_active_project_asset();
        self.sync_pending_project_textures(ctx);

        self.logs.push(
            LogLevel::Stage,
            format!(
                "Applied Style Bible & {} asset(s) to project '{}' ({} queued).",
                plan.assets.len(),
                plan.project_title,
                queued_ids.len()
            ),
        );

        if start_batch && !queued_ids.is_empty() {
            self.batch_total = queued_ids.len();
            self.batch_queue = queued_ids.iter().skip(1).cloned().collect();
            if self.select_project_asset(&queued_ids[0]) {
                self.sync_pending_project_textures(ctx);
            }
            self.spawn_full_generation(ctx.clone());
        } else {
            self.batch_queue.clear();
            self.batch_total = 0;
        }

        Ok(queued_ids)
    }

    /// Returns the OS PID of the persistent warm-VRAM Python daemon if currently running.
    pub fn warm_daemon_pid(&self) -> Option<u32> {
        self.warm_daemon.active_pid()
    }

    /// Explicitly unloads cached models inside the warm daemon (or shuts it down if `keep_models_warm` is false).
    pub fn unload_warm_vram(&mut self) -> usize {
        match self.warm_daemon.unload_vram() {
            Ok(n) => {
                self.logs.push(
                    LogLevel::Info,
                    format!("Unloaded {n} cached model(s) from warm worker VRAM."),
                );
                n
            }
            Err(err) => {
                self.logs
                    .push(LogLevel::Warn, format!("Warm daemon unload warning: {err}"));
                0
            }
        }
    }

    /// Shuts down the persistent warm-VRAM worker process cleanly.
    pub fn shutdown_warm_daemon(&self) {
        self.warm_daemon.shutdown();
    }

    /// Exports the currently loaded spritesheet asset into `<dest_root>/<engine>/` across `formats`.
    pub fn export_active_asset_to_dir(
        &mut self,
        formats: &[ExportFormat],
        dest_root: &Path,
        default_fps: f32,
    ) -> Result<ExportSummary, ExportError> {
        let sheet_path = self
            .spritesheet_asset
            .as_ref()
            .map(|a| a.path.clone())
            .or_else(|| {
                let ws = self.project.as_ref()?;
                let rel = ws.active_asset()?.spritesheet_png.as_deref()?;
                let p = ws.resolve_rel_path(rel);
                p.is_file().then_some(p)
            })
            .ok_or_else(|| {
                ExportError::MissingSpritesheet(
                    "Generate or load a spritesheet before exporting.".to_string(),
                )
            })?;

        let norm_path = self
            .normal_spritesheet_asset
            .as_ref()
            .map(|a| a.path.clone())
            .or_else(|| {
                let ws = self.project.as_ref()?;
                let rel = ws.active_asset()?.normal_spritesheet_png.as_deref()?;
                let p = ws.resolve_rel_path(rel);
                p.is_file().then_some(p)
            });

        let (slug, display_name) = match self.project.as_ref().and_then(|w| w.active_asset()) {
            Some(entry) => (entry.id.clone(), entry.name.clone()),
            None => {
                let s = slugify_prompt(
                    if !self.raw_prompt.trim().is_empty() {
                        &self.raw_prompt
                    } else {
                        "sprite"
                    },
                    32,
                );
                (s.clone(), s)
            }
        };

        let input = SingleAssetExportInput {
            slug,
            display_name,
            kind: self.config.asset_kind,
            spritesheet_png: &sheet_path,
            normal_png: norm_path.as_deref(),
            meta: &self.spritesheet_meta,
            default_fps,
        };

        let mut all_written = Vec::new();
        for &fmt in formats {
            let sub = dest_root.join(fmt.subfolder_name());
            let s = export_single_asset(&input, fmt, &sub)?;
            all_written.extend(s.written_files);
        }

        let summary = ExportSummary {
            output_root: dest_root.to_path_buf(),
            written_files: all_written,
        };
        self.logs.push(
            LogLevel::Stage,
            format!(
                "Exported {} file(s) to {}",
                summary.written_files.len(),
                dest_root.display()
            ),
        );
        Ok(summary)
    }

    /// Exports every completed asset inside the open [`ProjectWorkspace`] into `<dest_root>/<engine>/`.
    pub fn export_open_project_bundle(
        &mut self,
        formats: &[ExportFormat],
        dest_root: &Path,
        default_fps: f32,
    ) -> Result<ExportSummary, ExportError> {
        let Some(ref ws) = self.project else {
            return Err(ExportError::MissingSpritesheet(
                "No project workspace is currently open.".to_string(),
            ));
        };
        let summary = export_project_bundle(ws, formats, dest_root, default_fps)?;
        self.logs.push(
            LogLevel::Stage,
            format!(
                "Exported full project bundle ({} files) to {}",
                summary.written_files.len(),
                dest_root.display()
            ),
        );
        Ok(summary)
    }

    /// Switches the active asset inside the currently open project.
    pub fn select_project_asset(&mut self, asset_id: &str) -> bool {
        self.sync_ui_to_active_project_asset_and_save();
        let switched = if let Some(ref mut ws) = self.project {
            let ok = ws.select_asset(asset_id);
            if ok {
                let _ = ws.save_atomic();
            }
            ok
        } else {
            false
        };
        if switched {
            self.restore_state_from_active_project_asset();
        }
        switched
    }

    /// Adds a new empty asset inside the open project and switches to it.
    pub fn add_project_asset(&mut self, name: &str) -> Result<String, ProjectError> {
        self.sync_ui_to_active_project_asset_and_save();
        let seed = self.config.seed;
        let ws = self.project.as_mut().ok_or_else(|| {
            ProjectError::Invalid("Open or create a project before adding an asset.".to_string())
        })?;
        let created = ws.add_new_asset(name, seed)?;
        let id = created.id.clone();
        self.restore_state_from_active_project_asset();
        self.logs.push(
            LogLevel::Info,
            format!("Added project asset '{}' ({id}).", created.name),
        );
        Ok(id)
    }

    /// Duplicates the currently selected project asset (copying any generated 2D/3D/Sheet files).
    pub fn duplicate_active_project_asset(&mut self) -> Result<String, ProjectError> {
        self.sync_ui_to_active_project_asset_and_save();
        let ws = self.project.as_mut().ok_or_else(|| {
            ProjectError::Invalid("No project is currently open.".to_string())
        })?;
        let active_id = ws
            .active_asset_id()
            .map(ToString::to_string)
            .ok_or_else(|| ProjectError::Invalid("No active asset selected.".to_string()))?;
        let copy = ws.duplicate_asset(&active_id)?;
        let id = copy.id.clone();
        self.scene_cache_dirty = true;
        self.restore_state_from_active_project_asset();
        self.logs.push(
            LogLevel::Info,
            format!("Duplicated asset as '{}' ({id}).", copy.name),
        );
        Ok(id)
    }

    /// Deletes `asset_id` from the open project (removing its `assets/<id>/` folder if `remove_files` is true).
    pub fn delete_project_asset(
        &mut self,
        asset_id: &str,
        remove_files: bool,
    ) -> Result<(), ProjectError> {
        let ws = self.project.as_mut().ok_or_else(|| {
            ProjectError::Invalid("No project is currently open.".to_string())
        })?;
        ws.delete_asset(asset_id, remove_files)?;
        self.scene_cache_dirty = true;
        self.restore_state_from_active_project_asset();
        Ok(())
    }

    /// Imports an existing `v0.1` run directory into the open project's `assets/` folder.
    pub fn import_v01_run_into_project(
        &mut self,
        run_dir: impl AsRef<Path>,
    ) -> Result<String, ProjectError> {
        self.sync_ui_to_active_project_asset_and_save();
        let ws = self.project.as_mut().ok_or_else(|| {
            ProjectError::Invalid("No project is currently open.".to_string())
        })?;
        let imported = ws.import_v01_run_folder(run_dir)?;
        let id = imported.id.clone();
        self.scene_cache_dirty = true;
        self.restore_state_from_active_project_asset();
        self.logs.push(
            LogLevel::Stage,
            format!("Imported run into project as '{}' ({id}).", imported.name),
        );
        Ok(id)
    }

    fn activate_project_workspace(&mut self, ws: ProjectWorkspace) {
        let root = ws.root_dir().to_path_buf();
        ws.config()
            .session
            .apply_to_viewports(&mut self.viewport_settings);
        self.project = Some(ws);
        self.scene_cache_dirty = true;
        self.config.record_recent_project(&root);
        self.persist_config();
        self.restore_state_from_active_project_asset();
    }

    fn sync_ui_to_active_project_asset_and_save(&mut self) {
        let Some(ref mut ws) = self.project else {
            return;
        };
        ws.config_mut()
            .session
            .capture_from_viewports(&self.viewport_settings);
        if let Some(entry) = ws.active_asset_mut() {
            entry.asset_kind = self.config.asset_kind;
            entry.raw_prompt = self.raw_prompt.clone();
            entry.refined_prompt = self.refined_prompt.clone();
            entry.flux_model_id = self.config.flux_model_id.clone();
            entry.seed = self.config.seed;
            entry.inference_steps = self.config.inference_steps;
            entry.guidance_scale = self.config.guidance_scale;
            entry.view_side = self.config.view_side;
            entry.camera_mode = self.config.camera_mode;
            entry.animations_csv = self.config.animations_csv.clone();
            entry.cel_shade = self.config.cel_shade;
            entry.emit_normal_map = self.config.emit_normal_map;
            entry.pixel_art = self.config.pixel_art.clone();
            entry.frame_size = self.config.frame_size;
        }
        let _ = ws.save_atomic();
    }

    fn restore_state_from_active_project_asset(&mut self) {
        self.concept_asset = None;
        self.spritesheet_asset = None;
        self.normal_spritesheet_asset = None;
        self.current_glb_path = None;
        self.model_viewer.clear();
        self.spritesheet_meta = SpritesheetMeta::default();
        self.progress.reset();
        self.stage = PipelineStage::Idle;
        self.viewport_settings.concept_transform.reset();
        self.viewport_settings.spritesheet_transform.reset();
        self.viewport_settings.show_normal_map = false;

        let Some(ref ws) = self.project else {
            return;
        };
        let Some(entry) = ws.active_asset().cloned() else {
            self.raw_prompt.clear();
            self.refined_prompt.clear();
            self.last_run_dir = None;
            return;
        };

        self.config.asset_kind = entry.asset_kind;
        self.raw_prompt = entry.raw_prompt.clone();
        self.refined_prompt = entry.refined_prompt.clone();
        self.config.flux_model_id = entry.flux_model_id.clone();
        self.config.seed = entry.seed;
        self.config.inference_steps = entry.inference_steps;
        self.config.guidance_scale = entry.guidance_scale;
        self.config.view_side = entry.view_side;
        self.config.camera_mode = entry.camera_mode;
        self.config.animations_csv = entry.animations_csv.clone();
        self.config.cel_shade = entry.cel_shade;
        self.config.emit_normal_map = entry.emit_normal_map;
        self.config.pixel_art = entry.pixel_art.clone();
        self.config.frame_size = entry.frame_size;

        self.progress.image_2d = entry
            .stage1_secs
            .map(|elapsed_secs| StepState::Done { elapsed_secs })
            .unwrap_or_else(|| {
                if entry.concept_rgba_png.is_some() {
                    StepState::Done { elapsed_secs: 0.0 }
                } else {
                    StepState::Pending
                }
            });
        self.progress.model_3d = entry
            .stage2_secs
            .map(|elapsed_secs| StepState::Done { elapsed_secs })
            .unwrap_or_else(|| {
                if entry.model_glb.is_some() {
                    StepState::Done { elapsed_secs: 0.0 }
                } else {
                    StepState::Pending
                }
            });
        self.progress.spritesheet = entry
            .stage3_secs
            .map(|elapsed_secs| StepState::Done { elapsed_secs })
            .unwrap_or_else(|| {
                if entry.spritesheet_png.is_some() {
                    StepState::Done { elapsed_secs: 0.0 }
                } else {
                    StepState::Pending
                }
            });

        if entry.completed || entry.spritesheet_png.is_some() {
            self.stage = PipelineStage::Completed;
        }
        if let Some(ref meta) = entry.spritesheet_meta {
            self.spritesheet_meta = meta.clone();
        }
        if let Some(ref rel_glb) = entry.model_glb {
            let abs_glb = ws.resolve_rel_path(rel_glb);
            if abs_glb.is_file() {
                self.current_glb_path = Some(abs_glb.clone());
                self.model_viewer.load_file(abs_glb);
            }
        }

        self.last_run_dir = Some(ws.asset_abs_dir(&entry));
        self.pending_project_texture_sync = true;
    }

    fn sync_pending_project_textures(&mut self, ctx: &egui::Context) {
        if !self.pending_project_texture_sync {
            return;
        }
        self.pending_project_texture_sync = false;

        let (concept_opt, sheet_opt, normal_opt, meta_opt) = match self.project.as_ref() {
            Some(ws) => match ws.active_asset() {
                Some(entry) => (
                    entry
                        .concept_rgba_png
                        .as_deref()
                        .map(|r| ws.resolve_rel_path(r))
                        .filter(|p| p.is_file()),
                    entry
                        .spritesheet_png
                        .as_deref()
                        .map(|r| ws.resolve_rel_path(r))
                        .filter(|p| p.is_file()),
                    entry
                        .normal_spritesheet_png
                        .as_deref()
                        .map(|r| ws.resolve_rel_path(r))
                        .filter(|p| p.is_file()),
                    entry.spritesheet_meta.clone(),
                ),
                None => return,
            },
            None => return,
        };

        if let Some(concept_path) = concept_opt {
            self.load_concept_from_file(ctx, concept_path);
        }
        if let Some(sheet_path) = sheet_opt {
            self.load_spritesheet_from_file(ctx, sheet_path, meta_opt);
        }
        if let Some(norm_path) = normal_opt {
            self.load_normal_spritesheet_from_file(ctx, norm_path);
        }
    }

    pub fn has_normal_map_asset(&self) -> bool {
        self.normal_spritesheet_asset.is_some()
    }

    pub fn spritesheet_meta(&self) -> &SpritesheetMeta {
        &self.spritesheet_meta
    }

    fn active_project_concept_path(&self) -> Option<PathBuf> {
        let ws = self.project.as_ref()?;
        let rel = ws.active_asset()?.concept_rgba_png.as_deref()?;
        let p = ws.resolve_rel_path(rel);
        p.is_file().then_some(p)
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
        self.sync_pending_project_textures(&ctx);
        self.drain_events(&ctx);
        self.sync_scene_composer_cache(&ctx);

        let mut proj_action = ProjectUiAction::default();
        show_new_project_modal(&ctx, &mut self.project_dialog, &mut proj_action);
        self.apply_project_ui_action(&ctx, proj_action);

        let mut ad_action = ArtDirectorUiAction::default();
        show_art_director_window(
            &ctx,
            &mut self.art_director_dialog,
            self.stage.is_busy(),
            self.batch_queue.len(),
            &mut ad_action,
        );
        if let Some(req) = ad_action.request_llm_plan {
            self.spawn_art_director_plan(req, ctx.clone());
        }
        if let Some((plan, start_batch)) = ad_action.apply_plan_to_project
            && let Err(err) = self.apply_pack_plan_and_optionally_run(plan, start_batch, &ctx)
        {
            self.logs.push(LogLevel::Error, err.to_string());
        }

        let mut exp_action = ExportUiAction::default();
        show_export_window(
            &ctx,
            &mut self.export_dialog,
            self.spritesheet_asset.is_some(),
            self.project.is_some(),
            &mut exp_action,
        );
        if let Some((fmts, dest, fps)) = exp_action.export_active_asset {
            let expanded = expand_tilde(&dest.to_string_lossy());
            match self.export_active_asset_to_dir(&fmts, &expanded, fps) {
                Ok(sum) => {
                    self.export_dialog.last_status = Some(format!(
                        "√ Wrote {} file(s) to {}",
                        sum.written_files.len(),
                        expanded.display()
                    ));
                }
                Err(e) => {
                    self.export_dialog.last_status = Some(format!("× {e}"));
                    self.logs.push(LogLevel::Error, e.to_string());
                }
            }
        }
        if let Some((fmts, dest, fps)) = exp_action.export_entire_project {
            let expanded = expand_tilde(&dest.to_string_lossy());
            match self.export_open_project_bundle(&fmts, &expanded, fps) {
                Ok(sum) => {
                    self.export_dialog.last_status = Some(format!(
                        "√ Exported project bundle ({} files) to {}",
                        sum.written_files.len(),
                        expanded.display()
                    ));
                }
                Err(e) => {
                    self.export_dialog.last_status = Some(format!("× {e}"));
                    self.logs.push(LogLevel::Error, e.to_string());
                }
            }
        }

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
            if !self.config.keep_models_warm {
                self.warm_daemon.shutdown();
            }
            self.persist_config();
            self.sync_ui_to_active_project_asset_and_save();
            self.refresh_recent_runs();
        }
        if settings_action.unload_vram_clicked {
            let _ = self.unload_warm_vram();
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

    fn apply_project_ui_action(&mut self, ctx: &egui::Context, action: ProjectUiAction) {
        if let Some((parent, name)) = action.create_project {
            match self.create_project(parent, &name) {
                Ok(_) => self.sync_pending_project_textures(ctx),
                Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
            }
        }
        if let Some(path) = action.open_project_path {
            match self.open_project(path) {
                Ok(_) => self.sync_pending_project_textures(ctx),
                Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
            }
        }
        if action.close_project {
            self.close_project();
        }
        if let Some(asset_id) = action.select_asset_id
            && self.select_project_asset(&asset_id)
        {
            self.sync_pending_project_textures(ctx);
        }
        if let Some(new_name) = action.add_new_asset {
            match self.add_project_asset(&new_name) {
                Ok(_) => self.sync_pending_project_textures(ctx),
                Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
            }
        }
        if action.duplicate_active_asset {
            match self.duplicate_active_project_asset() {
                Ok(_) => self.sync_pending_project_textures(ctx),
                Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
            }
        }
        if let Some(del_id) = action.delete_asset_id {
            match self.delete_project_asset(&del_id, true) {
                Ok(()) => self.sync_pending_project_textures(ctx),
                Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
            }
        }
        if let Some(run_dir) = action.import_v01_run_dir {
            match self.import_v01_run_into_project(run_dir) {
                Ok(_) => self.sync_pending_project_textures(ctx),
                Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
            }
        }
        if action.project_metadata_changed {
            self.sync_ui_to_active_project_asset_and_save();
        }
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

    /// Updates `self.config.asset_kind` and switches `animations_csv` to the new category's
    /// idiomatic default clips when the current list is empty or still a built-in preset.
    fn apply_asset_kind(&mut self, new_kind: AssetKind) {
        self.config.asset_kind = new_kind;
        if AssetKind::is_known_clip_preset(&self.config.animations_csv) {
            self.config.animations_csv = new_kind.default_clips_csv().to_string();
        }
    }

    /// Spawns a background worker to classify `self.raw_prompt` into an [`AssetKind`] via Local LLM
    /// (with instant offline heuristic fallback).
    pub fn spawn_asset_classification(&mut self, ctx: egui::Context) {
        let raw = self.raw_prompt.trim().to_string();
        if raw.is_empty() || self.stage.is_busy() {
            return;
        }
        // Apply fast heuristic immediately so UI responds in <1ms even while LLM verifies
        self.apply_asset_kind(classify_prompt_heuristic(&raw));
        self.sync_ui_to_active_project_asset_and_save();

        let llm_cfg = self.build_llm_client_config();
        let tx = self.event_tx.clone();
        thread::spawn(move || {
            let detected = LlmClient::new(llm_cfg)
                .map(|c| c.classify_asset_prompt(&raw))
                .unwrap_or_else(|_| classify_prompt_heuristic(&raw));
            let _ = tx.send(AppEvent::AssetKindClassified(detected));
            ctx.request_repaint();
        });
    }

    /// Spawns a background worker to refine `self.raw_prompt` via the local LLM (SSE streaming).
    pub fn spawn_prompt_refinement(&mut self, ctx: egui::Context) {
        let raw = self.raw_prompt.trim().to_string();
        if raw.is_empty() || self.stage.is_busy() {
            return;
        }
        let kind = self.config.asset_kind;
        self.stage = PipelineStage::RefiningPrompt;
        self.llm_thinking_chars = 0;
        self.logs.push(
            LogLevel::Stage,
            format!(
                "Refining {} prompt via Local LLM ({})...",
                kind.label(),
                self.config.llm_base_url
            ),
        );

        let llm_cfg = self.build_llm_client_config();
        let tx = self.event_tx.clone();

        thread::spawn(move || {
            let tx_stream = tx.clone();
            let ctx_stream = ctx.clone();
            let outcome = LlmClient::new(llm_cfg)
                .and_then(|client| {
                    client.refine_prompt_for_kind_streaming(&raw, kind, move |upd| {
                        let _ = tx_stream.send(AppEvent::PromptRefineStream(upd));
                        ctx_stream.request_repaint();
                    })
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::PromptRefined(outcome));
            ctx.request_repaint();
        });
    }

    /// Launches the full pipeline appropriate for `self.config.asset_kind`.
    pub fn spawn_full_generation(&mut self, ctx: egui::Context) {
        if self.stage.is_busy() {
            return;
        }
        if self.refined_prompt.trim().is_empty() {
            self.refined_prompt = self.raw_prompt.trim().to_string();
        }
        if self.config.asset_kind.uses_stage1_image() && self.refined_prompt.trim().is_empty() {
            self.logs.push(
                LogLevel::Warn,
                "Enter or refine an asset prompt before clicking Generate.",
            );
            return;
        }

        self.progress.reset();
        if self.config.asset_kind.uses_stage1_image() {
            self.progress.image_2d = StepState::Running;
            self.stage = PipelineStage::GeneratingImage;
        } else {
            self.progress.image_2d = StepState::Done { elapsed_secs: 0.0 };
            self.progress.model_3d = StepState::Done { elapsed_secs: 0.0 };
            self.progress.spritesheet = StepState::Running;
            self.stage = PipelineStage::GeneratingSpritesheet;
        }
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
        let Some(concept_png) = self
            .concept_asset
            .as_ref()
            .map(|a| a.path.clone())
            .or_else(|| self.active_project_concept_path())
        else {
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
        self.batch_queue.clear();
        self.batch_total = 0;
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

        self.sync_ui_to_active_project_asset_and_save();
        let (target_asset_dir, active_id, decorated_refined) = match self.project.as_ref() {
            Some(ws) => {
                let decorated = if ws.config().style_bible.enabled {
                    ws.config().style_bible.decorate_prompt(&self.refined_prompt)
                } else {
                    self.refined_prompt.clone()
                };
                match ws.active_asset() {
                    Some(entry) => (Some(ws.asset_abs_dir(entry)), Some(entry.id.clone()), decorated),
                    None => (None, None, decorated),
                }
            }
            None => (None, None, self.refined_prompt.clone()),
        };
        self.active_pipeline_asset_id = active_id;

        let write_legacy_manifest = target_asset_dir.is_none();
        let job = PipelineJob {
            raw_prompt: self.raw_prompt.clone(),
            refined_prompt: decorated_refined,
            config: self.config.clone(),
            scripts: self.scripts.clone(),
            mode,
            target_asset_dir,
            write_legacy_manifest,
            warm_daemon: Some(self.warm_daemon.clone()),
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
                        "Loaded 2D concept image: {} ({width}x{height})",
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
                        "Loaded spritesheet: {} ({width}x{height})",
                        path.display()
                    ),
                );
                self.viewport_settings.spritesheet_transform.reset();
                if self.config.pixel_art.enabled {
                    self.viewport_settings.spritesheet_pixel_crisp = true;
                }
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

    fn load_normal_spritesheet_from_file(&mut self, ctx: &egui::Context, path: PathBuf) {
        if let Ok(color_img) = decode_color_image(&path) {
            let [width, height] = color_img.size;
            let options = if self.viewport_settings.spritesheet_pixel_crisp {
                egui::TextureOptions::NEAREST
            } else {
                egui::TextureOptions::LINEAR
            };
            let texture = ctx.load_texture("spritesheet_normal_rgba", color_img, options);
            self.normal_spritesheet_asset = Some(LoadedImageAsset {
                path,
                texture,
                width,
                height,
            });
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
        let norm_candidate = dir.join(NORMAL_SPRITESHEET_FILENAME);
        if norm_candidate.is_file() {
            self.load_normal_spritesheet_from_file(ctx, norm_candidate);
        } else {
            self.normal_spritesheet_asset = None;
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
                AppEvent::AssetKindClassified(detected) => {
                    self.apply_asset_kind(detected);
                    self.persist_config();
                    self.sync_ui_to_active_project_asset_and_save();
                    self.logs.push(
                        LogLevel::Stage,
                        format!("Detected asset pipeline: {}", detected.label()),
                    );
                }
                AppEvent::ArtDirectorPlanReady(plan) => {
                    self.art_director_dialog.planning_busy = false;
                    self.logs.push(
                        LogLevel::Stage,
                        format!(
                            "AI Art Director proposed '{}' ({} assets, {} palette colors).",
                            plan.project_title,
                            plan.assets.len(),
                            plan.style_bible.palette_hex.len()
                        ),
                    );
                    self.art_director_dialog.current_plan = Some(plan);
                }
                AppEvent::PromptRefineStream(upd) => {
                    self.llm_thinking_chars = upd.thinking_chars;
                    if !upd.preview_text.is_empty() {
                        self.refined_prompt = upd.preview_text;
                    }
                }
                AppEvent::PromptRefined(res) => match res {
                    Ok(refined) => {
                        self.refined_prompt = refined;
                        self.llm_thinking_chars = 0;
                        self.stage = PipelineStage::Idle;
                        self.sync_ui_to_active_project_asset_and_save();
                        self.logs
                            .push(LogLevel::Stage, "Prompt refined successfully.");
                    }
                    Err(err) => {
                        self.llm_thinking_chars = 0;
                        self.stage = PipelineStage::Failed(err.clone());
                        self.logs
                            .push(LogLevel::Error, format!("Prompt refinement failed: {err}"));
                    }
                },
                AppEvent::StageStarted(next_stage) => {
                    self.progress.active_subprogress = None;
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
                AppEvent::StageProgress(metrics) => {
                    self.progress.active_subprogress = Some(metrics);
                }
                AppEvent::ImageGenerated { path, elapsed_secs } => {
                    self.progress.active_subprogress = None;
                    self.progress.image_2d = StepState::Done { elapsed_secs };
                    self.record_project_stage1_output(&path, elapsed_secs);
                    self.load_concept_from_file(ctx, path);
                }
                AppEvent::Model3DGenerated { path, elapsed_secs } => {
                    self.progress.active_subprogress = None;
                    self.progress.model_3d = StepState::Done { elapsed_secs };
                    self.record_project_stage2_output(&path, elapsed_secs);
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
                    self.progress.active_subprogress = None;
                    if !self.config.asset_kind.uses_stage2_3d()
                        && matches!(self.progress.model_3d, StepState::Pending)
                    {
                        self.progress.model_3d = StepState::Done { elapsed_secs: 0.0 };
                    }
                    if let Some(ref m) = meta {
                        if m.camera_mode == "parallax_4" {
                            self.viewport_settings.spritesheet_layout =
                                SpritesheetViewportLayout::ParallaxScroll;
                        } else if m.camera_mode == "ui_nine_slice" || m.camera_mode == "static" {
                            self.viewport_settings.spritesheet_layout =
                                SpritesheetViewportLayout::SheetOnly;
                        } else {
                            self.viewport_settings.spritesheet_layout =
                                SpritesheetViewportLayout::SplitSheetAndPlayer;
                        }
                    }
                    self.progress.spritesheet = StepState::Done { elapsed_secs };
                    self.record_project_stage3_output(&path, meta.clone(), elapsed_secs);
                    self.load_spritesheet_from_file(ctx, path, meta);
                }
                AppEvent::NormalMapGenerated { path } => {
                    self.record_project_normal_map_output(&path);
                    self.load_normal_spritesheet_from_file(ctx, path);
                }
                AppEvent::PipelineCompleted { run_dir } => {
                    self.stage = PipelineStage::Completed;
                    self.scene_cache_dirty = true;
                    self.logs.push(
                        LogLevel::Stage,
                        format!("All character assets saved to {}", run_dir.display()),
                    );
                    self.last_run_dir = Some(run_dir);
                    self.active_pipeline_asset_id = None;
                    self.refresh_recent_runs();

                    // Unattended Phase 5 Multi-Asset Batch Queue advancement
                    if let Some(next_id) = self.batch_queue.pop_front() {
                        let done_idx = self
                            .batch_total
                            .saturating_sub(self.batch_queue.len());
                        self.logs.push(
                            LogLevel::Stage,
                            format!(
                                "🗄 Batch Queue ({done_idx}/{}): advancing to asset '{next_id}'...",
                                self.batch_total
                            ),
                        );
                        if self.select_project_asset(&next_id) {
                            self.sync_pending_project_textures(ctx);
                            self.spawn_full_generation(ctx.clone());
                        }
                    } else if self.batch_total > 0 {
                        self.logs.push(
                            LogLevel::Stage,
                            format!(
                                "★ Completed full Asset Pack batch ({} assets)! Open 🕹 Scene to preview together.",
                                self.batch_total
                            ),
                        );
                        self.batch_total = 0;
                    }
                }
                AppEvent::PipelineFailed { stage, error } => {
                    self.batch_queue.clear();
                    self.batch_total = 0;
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
                    self.batch_queue.clear();
                    self.batch_total = 0;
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

    fn record_project_stage1_output(&mut self, concept_rgba_path: &Path, elapsed_secs: f32) {
        let Some(ref mut ws) = self.project else {
            return;
        };
        let target_id = self
            .active_pipeline_asset_id
            .clone()
            .or_else(|| ws.active_asset_id().map(ToString::to_string));
        let Some(asset_id) = target_id else {
            return;
        };
        let rel_rgba = ws.to_portable_rel_path(concept_rgba_path);
        let rel_raw = concept_rgba_path
            .parent()
            .map(|p| p.join(CONCEPT_RAW_FILENAME))
            .filter(|p| p.is_file())
            .and_then(|p| ws.to_portable_rel_path(&p));
        if let Some(entry) = ws.asset_by_id_mut(&asset_id) {
            entry.concept_rgba_png = rel_rgba;
            if rel_raw.is_some() {
                entry.concept_raw_png = rel_raw;
            }
            entry.stage1_secs = Some(elapsed_secs);
            entry.updated_at = chrono::Local::now().to_rfc3339();
        }
        let _ = ws.save_atomic();
    }

    fn record_project_stage2_output(&mut self, model_glb_path: &Path, elapsed_secs: f32) {
        let Some(ref mut ws) = self.project else {
            return;
        };
        let target_id = self
            .active_pipeline_asset_id
            .clone()
            .or_else(|| ws.active_asset_id().map(ToString::to_string));
        let Some(asset_id) = target_id else {
            return;
        };
        let rel_glb = ws.to_portable_rel_path(model_glb_path);
        if let Some(entry) = ws.asset_by_id_mut(&asset_id) {
            entry.model_glb = rel_glb;
            entry.stage2_secs = Some(elapsed_secs);
            entry.updated_at = chrono::Local::now().to_rfc3339();
        }
        let _ = ws.save_atomic();
    }

    fn record_project_stage3_output(
        &mut self,
        spritesheet_path: &Path,
        meta: Option<SpritesheetMeta>,
        elapsed_secs: f32,
    ) {
        let Some(ref mut ws) = self.project else {
            return;
        };
        let target_id = self
            .active_pipeline_asset_id
            .clone()
            .or_else(|| ws.active_asset_id().map(ToString::to_string));
        let Some(asset_id) = target_id else {
            return;
        };
        let rel_sheet = ws.to_portable_rel_path(spritesheet_path);
        if let Some(entry) = ws.asset_by_id_mut(&asset_id) {
            entry.spritesheet_png = rel_sheet;
            if meta.is_some() {
                entry.spritesheet_meta = meta;
            }
            entry.stage3_secs = Some(elapsed_secs);
            entry.completed = true;
            entry.updated_at = chrono::Local::now().to_rfc3339();
        }
        let _ = ws.save_atomic();
    }

    fn record_project_normal_map_output(&mut self, normal_path: &Path) {
        let Some(ref mut ws) = self.project else {
            return;
        };
        let target_id = self
            .active_pipeline_asset_id
            .clone()
            .or_else(|| ws.active_asset_id().map(ToString::to_string));
        let Some(asset_id) = target_id else {
            return;
        };
        let rel_norm = ws.to_portable_rel_path(normal_path);
        if let Some(entry) = ws.asset_by_id_mut(&asset_id) {
            entry.normal_spritesheet_png = rel_norm;
        }
        let _ = ws.save_atomic();
    }

    fn sync_scene_composer_cache(&mut self, ctx: &egui::Context) {
        if self.workspace_tab != WorkspaceTab::SceneComposer || !self.scene_cache_dirty {
            return;
        }
        self.scene_cache_dirty = false;
        self.scene_entries_cache.clear();

        let Some(ref ws) = self.project else {
            return;
        };
        let options = if self.viewport_settings.spritesheet_pixel_crisp {
            egui::TextureOptions::NEAREST
        } else {
            egui::TextureOptions::LINEAR
        };

        for asset in ws.assets() {
            let Some(ref rel_sheet) = asset.spritesheet_png else {
                continue;
            };
            let abs_sheet = ws.resolve_rel_path(rel_sheet);
            if !abs_sheet.is_file() {
                continue;
            }
            let Ok(color_img) = decode_color_image(&abs_sheet) else {
                continue;
            };
            let [width, height] = color_img.size;
            let tex = ctx.load_texture(
                format!("scene_sprite_{}", asset.id),
                color_img,
                options,
            );
            let meta = asset.spritesheet_meta.clone().unwrap_or_else(|| SpritesheetMeta {
                frame_width: width as u32,
                frame_height: height as u32,
                columns: 1,
                camera_mode: "static".to_string(),
                nine_slice_margins: None,
                rows: Vec::new(),
            });
            self.scene_entries_cache.push(SceneSpriteEntry {
                asset_id: asset.id.clone(),
                name: asset.name.clone(),
                kind: asset.asset_kind,
                sheet: LoadedImageAsset {
                    path: abs_sheet,
                    texture: tex,
                    width,
                    height,
                },
                meta,
            });
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top_header_bar").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading("🕹 AssetWright");
                if let Some(ref ws) = self.project {
                    ui.strong(format!("• 🗀 {}", ws.config().project_name));
                } else {
                    ui.weak("v0.2 • Scratch Mode");
                }

                ui.separator();
                if ui
                    .selectable_value(
                        &mut self.workspace_tab,
                        WorkspaceTab::AssetStudio,
                        "🖼 Studio",
                    )
                    .on_hover_text("3-pane 2D / 3D / Spritesheet inspection studio")
                    .clicked()
                {}
                if ui
                    .selectable_value(
                        &mut self.workspace_tab,
                        WorkspaceTab::SceneComposer,
                        "🕹 Scene",
                    )
                    .on_hover_text("Composite Parallax + Tileset + Animated Hero & Enemies on one mockup game stage")
                    .clicked()
                {
                    self.scene_cache_dirty = true;
                }

                if ui
                    .button("🎞 Game Idea Pack")
                    .on_hover_text("AI Art Director: turn a 1-paragraph game pitch into a Style Bible + full multi-asset project kit")
                    .clicked()
                {
                    self.art_director_dialog.open = true;
                }

                if ui
                    .button("🗄 Export")
                    .on_hover_text("Export ready-to-use bundles for Godot 4, Bevy, Aseprite, Tiled, TexturePacker, or Unity")
                    .clicked()
                {
                    if let Some(ref ws) = self.project {
                        let parent = ws.root_dir().parent().unwrap_or(Path::new("."));
                        let fname = ws
                            .root_dir()
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("project");
                        self.export_dialog.target_dir = parent
                            .join(format!("{fname}_exports"))
                            .to_string_lossy()
                            .into_owned();
                    }
                    self.export_dialog.open = true;
                }

                if self.batch_total > 0 && (self.stage.is_busy() || !self.batch_queue.is_empty()) {
                    let cur = self.batch_total.saturating_sub(self.batch_queue.len());
                    ui.weak(format!("🗄 Batch {cur}/{}", self.batch_total));
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("⚙ Settings").clicked() {
                        self.settings_open = !self.settings_open;
                    }

                    let (theme_label, theme_tip) = if self.config.dark_mode {
                        ("☉ Light", "Switch to Light Mode")
                    } else {
                        ("☪ Dark", "Switch to Dark Mode")
                    };
                    if ui.button(theme_label).on_hover_text(theme_tip).clicked() {
                        self.config.dark_mode = !self.config.dark_mode;
                        Self::apply_theme(ui.ctx(), self.config.dark_mode);
                        self.persist_config();
                    }

                    let is_busy = self.stage.is_busy();
                    if ui
                        .add_enabled(!is_busy, egui::Button::new("✚ New Project"))
                        .on_hover_text("Create a new self-contained project folder (assetwright.json)")
                        .clicked()
                    {
                        self.project_dialog.new_project_modal_open = true;
                    }

                    if ui
                        .add_enabled(!is_busy, egui::Button::new("🗁 Open Project"))
                        .on_hover_text("Open an existing project folder containing assetwright.json")
                        .clicked()
                        && let Some(picked) = pick_project_folder_or_file()
                    {
                        let ctx = ui.ctx().clone();
                        match self.open_project(picked) {
                            Ok(_) => self.sync_pending_project_textures(&ctx),
                            Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
                        }
                    }

                    let recent_projs = self.config.existing_recent_projects();
                    if !recent_projs.is_empty() {
                        let mut chosen_proj: Option<PathBuf> = None;
                        egui::ComboBox::from_id_salt("recent_projects_top_combo")
                            .selected_text(format!("🗀 Recent ({})", recent_projs.len()))
                            .width(150.0)
                            .show_ui(ui, |ui| {
                                for pdir in &recent_projs {
                                    let is_cur = self
                                        .project
                                        .as_ref()
                                        .is_some_and(|ws| ws.root_dir() == pdir.as_path());
                                    let label = pdir
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .unwrap_or("project");
                                    if ui
                                        .selectable_label(is_cur, label)
                                        .on_hover_text(pdir.display().to_string())
                                        .clicked()
                                        && !is_cur
                                    {
                                        chosen_proj = Some(pdir.clone());
                                    }
                                }
                            });
                        if let Some(dir) = chosen_proj {
                            let ctx = ui.ctx().clone();
                            match self.open_project(dir) {
                                Ok(_) => self.sync_pending_project_textures(&ctx),
                                Err(err) => self.logs.push(LogLevel::Error, err.to_string()),
                            }
                        }
                    }

                    if self.project.is_none() {
                        if ui
                            .button("🗁 Load Folder")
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
                                .map(|name| format!("⏱ {name}"))
                                .unwrap_or_else(|| {
                                    format!("⏱ Recent ({})", self.recent_runs.len())
                                });

                            let mut picked_run_dir: Option<PathBuf> = None;
                            egui::ComboBox::from_id_salt("recent_runs_top_combo")
                                .selected_text(current_label)
                                .width(175.0)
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
                        egui::RichText::new(format!("⏺ LLM: {}", self.config.llm_base_url)).weak(),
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
                ui.colored_label(col, "○ Checking Local LLM...");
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
                    egui::Label::new(egui::RichText::new(format!("⏺ LLM: {active}")).color(col))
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
                    egui::Label::new(egui::RichText::new("⏺ LLM Offline").color(col))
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
                        // Project Workspace & Multi-Asset Switcher ("1 Folder + assetwright.json")
                        // ---------------------------------------------------------
                        let mut sidebar_proj_action = ProjectUiAction::default();
                        show_project_sidebar_card(
                            ui,
                            self.project.as_mut(),
                            &mut self.project_dialog,
                            is_busy,
                            &mut sidebar_proj_action,
                        );
                        let ctx_for_proj = ui.ctx().clone();
                        self.apply_project_ui_action(&ctx_for_proj, sidebar_proj_action);

                        ui.add_space(6.0);

                        // ---------------------------------------------------------
                        // 0. Inline Python Venv Path (Prominent on Main UI)
                        // ---------------------------------------------------------
                        egui::Frame::group(ui.style())
                            .inner_margin(egui::Margin::same(8))
                            .corner_radius(6.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.strong("⌨ Python Venv Path");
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
                                        .add_enabled(!is_busy, egui::Button::new("🗀"))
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
                        // 1. Asset Pipeline Category + Prompt & Refine Button
                        // ---------------------------------------------------------
                        self.render_asset_kind_selector(ui, is_busy);
                        ui.add_space(6.0);

                        ui.strong("1. Asset Prompt");
                        if ui
                            .add_enabled(
                                !is_busy,
                                egui::TextEdit::multiline(&mut self.raw_prompt)
                                    .desired_rows(4)
                                    .desired_width(f32::INFINITY)
                                    .hint_text(
                                        "Describe your character, creature, 3D prop, 2D icon, seamless tileset, parallax background, VFX, or 9-slice UI frame...",
                                    ),
                            )
                            .changed()
                        {
                            self.sync_ui_to_active_project_asset_and_save();
                        }

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            let can_refine = !is_busy && !self.raw_prompt.trim().is_empty();
                            if ui
                                .add_enabled(
                                    can_refine,
                                    egui::Button::new("★ Refine Prompt (Local LLM)"),
                                )
                                .on_hover_text("Send prompt to localhost LLM to optimize for A-pose 3D character reconstruction")
                                .clicked()
                            {
                                let ctx = ui.ctx().clone();
                                self.spawn_prompt_refinement(ctx);
                            }

                            if self.stage == PipelineStage::RefiningPrompt {
                                ui.add(egui::Spinner::new().size(15.0));
                                if self.llm_thinking_chars > 0 {
                                    ui.weak(format!("★ {} chars", self.llm_thinking_chars));
                                }
                            }

                            if ui
                                .add_enabled(
                                    !is_busy && !self.raw_prompt.trim().is_empty(),
                                    egui::Button::new("⮫ Copy Raw"),
                                )
                                .on_hover_text("Copy raw prompt directly into Refined Prompt box")
                                .clicked()
                            {
                                self.refined_prompt = self.raw_prompt.trim().to_string();
                                self.sync_ui_to_active_project_asset_and_save();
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
                        if ui
                            .add_enabled(
                                !is_busy,
                                egui::TextEdit::multiline(&mut self.refined_prompt)
                                    .desired_rows(6)
                                    .desired_width(f32::INFINITY)
                                    .hint_text(
                                        "Refined character description appears here. You can freely edit it before clicking Generate...",
                                    ),
                            )
                            .changed()
                        {
                            self.sync_ui_to_active_project_asset_and_save();
                        }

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
                                self.sync_ui_to_active_project_asset_and_save();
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
                                self.sync_ui_to_active_project_asset_and_save();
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
                                            self.sync_ui_to_active_project_asset_and_save();
                                        }
                                    }
                                });
                        });

                        // Collapsible Camera Projection, Motion Library & Pixel-Art Post-FX
                        ui.add_space(4.0);
                        disclosure_toggle_button(
                            ui,
                            &mut self.style_options_open,
                            "🖊 Camera, Motions & Pixel-Art Style",
                        );
                        if self.style_options_open {
                            self.render_style_and_motion_card(ui, is_busy);
                        }

                        ui.add_space(6.0);
                        let active_prompt_nonempty = !self.refined_prompt.trim().is_empty()
                            || !self.raw_prompt.trim().is_empty()
                            || !self.config.asset_kind.uses_stage1_image();
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    !is_busy && active_prompt_nonempty,
                                    egui::Button::new(
                                        egui::RichText::new("☄ Generate Asset").strong(),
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
                        let sub = self.progress.active_subprogress.as_ref();
                        render_step_row(
                            ui,
                            "1. 2D Concept (FLUX.2 + BiRefNet)",
                            &self.progress.image_2d,
                            sub,
                        );
                        render_step_row(
                            ui,
                            "2. 3D Character (Hunyuan3D-2)",
                            &self.progress.model_3d,
                            sub,
                        );
                        render_step_row(
                            ui,
                            "3. Auto-Rig & Spritesheet (Blender)",
                            &self.progress.spritesheet,
                            sub,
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
                            disclosure_toggle_button(
                                ui,
                                &mut self.console_open,
                                format!("Live Console ({})", self.logs.len()),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if !self.logs.is_empty() && ui.small_button("Clear").clicked() {
                                    self.logs.clear();
                                }
                                if !self.logs.is_empty()
                                    && ui
                                        .small_button("🗐 Copy All")
                                        .on_hover_text(
                                            "Copy all console lines to clipboard (also saved to local/session.log)",
                                        )
                                        .clicked()
                                {
                                    ui.ctx().copy_text(self.logs.format_all());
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
            if self.workspace_tab == WorkspaceTab::SceneComposer {
                show_scene_composer(
                    ui,
                    self.project.as_ref(),
                    &self.scene_entries_cache,
                    &mut self.scene_composer,
                );
                return;
            }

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

            let vp_ctx = ViewportContext {
                asset_kind: self.config.asset_kind,
                view_side: self.config.view_side,
                camera_mode: self.config.camera_mode,
                animations_csv: &self.config.animations_csv,
                cel_shade: self.config.cel_shade,
                emit_normal_map: self.config.emit_normal_map,
                pixel_art_enabled: self.config.pixel_art.enabled,
            };

            ui.scope_builder(
                egui::UiBuilder::new()
                    .max_rect(top_left_rect)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
                |ui| {
                    show_concept_viewport(
                        ui,
                        self.concept_asset.as_ref(),
                        &self.stage,
                        &vp_ctx,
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
                        &vp_ctx,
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
                        self.normal_spritesheet_asset.as_ref(),
                        &self.spritesheet_meta,
                        &self.stage,
                        self.last_run_dir.is_some(),
                        &vp_ctx,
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
            self.normal_spritesheet_asset = None;
        }
        if let Some(path) = actions.load_spritesheet_png {
            self.load_spritesheet_from_file(ctx, path, None);
        }
        if actions.spritesheet_filter_toggled {
            if let Some(existing) = self.spritesheet_asset.as_ref().map(|a| a.path.clone()) {
                let keep_s_xf = self.viewport_settings.spritesheet_transform;
                let keep_meta = Some(self.spritesheet_meta.clone());
                self.load_spritesheet_from_file(ctx, existing, keep_meta);
                self.viewport_settings.spritesheet_transform = keep_s_xf;
            }
            if let Some(norm_existing) = self
                .normal_spritesheet_asset
                .as_ref()
                .map(|a| a.path.clone())
            {
                self.load_normal_spritesheet_from_file(ctx, norm_existing);
            }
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
    fn render_style_and_motion_card(&mut self, ui: &mut egui::Ui, is_busy: bool) {
        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(8))
            .corner_radius(6.0)
            .show(ui, |ui| {
                let mut changed = false;
                let kind = self.config.asset_kind;
                if kind.uses_stage3_blender() {
                    ui.horizontal(|ui| {
                        ui.label("Camera:");
                        egui::ComboBox::from_id_salt("camera_mode_combo")
                            .selected_text(self.config.camera_mode.label())
                            .width(175.0)
                            .show_ui(ui, |ui| {
                                for cm in [
                                    CameraMode::Side,
                                    CameraMode::TopDown4,
                                    CameraMode::Iso4,
                                    CameraMode::Iso8,
                                ] {
                                    if ui
                                        .selectable_value(&mut self.config.camera_mode, cm, cm.label())
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                            });
                    });
                }

                if kind.uses_animation_clips() {
                    ui.horizontal(|ui| {
                        ui.label("Clips:");
                        if ui
                            .add_enabled(
                                !is_busy,
                                egui::TextEdit::singleline(&mut self.config.animations_csv)
                                    .hint_text(kind.default_clips_csv())
                                    .desired_width(ui.available_width().max(80.0)),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        for &(preset_label, csv) in kind.clip_presets() {
                            if ui
                                .small_button(preset_label)
                                .on_hover_text(csv)
                                .clicked()
                            {
                                self.config.animations_csv = csv.to_string();
                                changed = true;
                            }
                        }
                    });
                }

                if kind.uses_stage2_3d() {
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .checkbox(&mut self.config.cel_shade, "Cel-Shade")
                            .changed()
                        {
                            changed = true;
                        }
                        if ui
                            .checkbox(&mut self.config.emit_normal_map, "2D Normal Map")
                            .on_hover_text("Bake matching camera-space normal map sheet for 2D lighting")
                            .changed()
                        {
                            changed = true;
                        }
                    });
                }

                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(&mut self.config.pixel_art.enabled, "Pixel-Art Mode")
                        .changed()
                    {
                        changed = true;
                    }
                    if self.config.pixel_art.enabled {
                        ui.label("Size:");
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.config.pixel_art.target_frame_px)
                                    .speed(8)
                                    .range(16..=256)
                                    .suffix("px"),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });

                if self.config.pixel_art.enabled {
                    ui.horizontal(|ui| {
                        ui.label("Palette:");
                        egui::ComboBox::from_id_salt("pixel_palette_combo")
                            .selected_text(self.config.pixel_art.palette.label())
                            .width(155.0)
                            .show_ui(ui, |ui| {
                                for pal in [
                                    PalettePreset::FullColor,
                                    PalettePreset::Endesga32,
                                    PalettePreset::Sweetie16,
                                    PalettePreset::Pico8,
                                    PalettePreset::GameBoy4,
                                    PalettePreset::OklabAuto16,
                                    PalettePreset::OklabAuto32,
                                ] {
                                    let lbl = pal.label();
                                    if ui
                                        .selectable_value(
                                            &mut self.config.pixel_art.palette,
                                            pal,
                                            lbl,
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label("Outline:");
                        egui::ComboBox::from_id_salt("pixel_outline_combo")
                            .selected_text(self.config.pixel_art.outline.label())
                            .width(155.0)
                            .show_ui(ui, |ui| {
                                for om in [
                                    OutlineMode::None,
                                    OutlineMode::Dark1px,
                                    OutlineMode::AdaptiveDark1px,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut self.config.pixel_art.outline,
                                            om,
                                            om.label(),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                            });
                    });
                }

                if changed {
                    self.persist_config();
                    self.sync_ui_to_active_project_asset_and_save();
                }
            });
    }

    fn render_asset_kind_selector(&mut self, ui: &mut egui::Ui, is_busy: bool) {
        let mut kind_changed = false;
        ui.horizontal(|ui| {
            ui.strong("Asset Type:");
            egui::ComboBox::from_id_salt("asset_kind_top_combo")
                .selected_text(self.config.asset_kind.label())
                .width(195.0)
                .show_ui(ui, |ui| {
                    for candidate in AssetKind::ALL_CATEGORIES {
                        let is_sel = self.config.asset_kind.same_top_category(candidate);
                        if ui.selectable_label(is_sel, candidate.label()).clicked() && !is_sel {
                            self.apply_asset_kind(candidate);
                            kind_changed = true;
                        }
                    }
                });

            if ui
                .add_enabled(!is_busy && !self.raw_prompt.trim().is_empty(), egui::Button::new("⌖ Auto"))
                .on_hover_text("Auto-detect asset pipeline from your prompt using Local LLM + heuristics")
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.spawn_asset_classification(ctx);
            }
        });

        match self.config.asset_kind {
            AssetKind::CreatureMonster(mut arch) => {
                ui.horizontal(|ui| {
                    ui.label("Creature Rig:");
                    egui::ComboBox::from_id_salt("creature_arch_combo")
                        .selected_text(arch.label())
                        .width(210.0)
                        .show_ui(ui, |ui| {
                            for opt in [
                                CreatureArchetype::Quadruped,
                                CreatureArchetype::WingedFlyer,
                                CreatureArchetype::SlimeBlob,
                            ] {
                                if ui
                                    .selectable_value(&mut arch, opt, opt.label())
                                    .changed()
                                {
                                    self.apply_asset_kind(AssetKind::CreatureMonster(arch));
                                    kind_changed = true;
                                }
                            }
                        });
                });
            }
            AssetKind::Prop3D(mut pstyle) => {
                ui.horizontal(|ui| {
                    ui.label("Prop Bake:");
                    egui::ComboBox::from_id_salt("prop_style_combo")
                        .selected_text(pstyle.label())
                        .width(220.0)
                        .show_ui(ui, |ui| {
                            for opt in [
                                PropAnimStyle::TurntableSpin,
                                PropAnimStyle::HoverBob,
                                PropAnimStyle::StateSequence,
                                PropAnimStyle::MultiAngleStatic,
                            ] {
                                if ui
                                    .selectable_value(&mut pstyle, opt, opt.label())
                                    .changed()
                                {
                                    self.config.asset_kind = AssetKind::Prop3D(pstyle);
                                    kind_changed = true;
                                }
                            }
                        });
                });
            }
            AssetKind::VfxFlipbook(mut preset) => {
                ui.horizontal(|ui| {
                    ui.label("VFX Preset:");
                    egui::ComboBox::from_id_salt("vfx_preset_combo")
                        .selected_text(preset.label())
                        .width(210.0)
                        .show_ui(ui, |ui| {
                            for opt in [
                                VfxPreset::SlashArc,
                                VfxPreset::Explosion,
                                VfxPreset::Campfire,
                                VfxPreset::MagicBurst,
                            ] {
                                if ui
                                    .selectable_value(&mut preset, opt, opt.label())
                                    .changed()
                                {
                                    self.config.asset_kind = AssetKind::VfxFlipbook(preset);
                                    kind_changed = true;
                                }
                            }
                        });
                });
            }
            _ => {}
        }

        if kind_changed {
            self.persist_config();
            self.sync_ui_to_active_project_asset_and_save();
        }
    }
}

impl eframe::App for AssetWrightApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_ui(ui);
    }
}

impl Drop for AssetWrightApp {
    fn drop(&mut self) {
        self.cancel_handle.cancel();
        self.warm_daemon.shutdown();
    }
}

fn render_step_row(
    ui: &mut egui::Ui,
    title: &str,
    state: &StepState,
    active_subprogress: Option<&ProgressMetrics>,
) {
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
                paint_status_icon(ui, StatusIconKind::EmptyDot, ui.visuals().weak_text_color());
                ui.weak(title);
            }
            StepState::Running => {
                ui.add(egui::Spinner::new().size(13.0));
                ui.strong(title);
            }
            StepState::Done { elapsed_secs } => {
                paint_status_icon(ui, StatusIconKind::Check, ok_col);
                ui.label(title);
                ui.weak(format!("({elapsed_secs:.1}s)"));
            }
            StepState::Error(_) => {
                paint_status_icon(ui, StatusIconKind::Cross, err_col);
                ui.colored_label(err_col, title);
            }
        }
    });
    if matches!(state, StepState::Running)
        && let Some(metrics) = active_subprogress
    {
        ui.indent(title, |ui| {
            ui.add(
                egui::ProgressBar::new(metrics.fraction.clamp(0.0, 1.0))
                    .text(metrics.compact_badge())
                    .desired_width(ui.available_width().max(80.0)),
            );
        });
    }
}
