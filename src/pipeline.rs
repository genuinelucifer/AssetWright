//! Sequential background pipeline orchestrator (Stage 1: FLUX.2 + BiRefNet ->
//! Stage 2: Hunyuan3D-2 -> Stage 3: Headless Blender auto-rigging & spritesheet baking),
//! with ROCm/HSA environment inheritance, live log streaming, `manifest.json` persistence,
//! stage-level resume/re-run modes, and instant child-process cancellation.

use std::fs;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use chrono::Local;
use serde::{Deserialize, Serialize};

use crate::assets::AssetKind;
use crate::config::{
    AppConfig, BinaryStatus, CameraMode, ViewSide, default_animations_csv, expand_tilde,
    resolve_python_path,
};
use crate::daemon::{DaemonError, WarmImageGenRequest, WarmImageTo3DRequest, WarmWorkerManager};
use crate::isolate::{IsolationBackend, isolate_file_native_rust};
use crate::postprocess::{
    apply_pixel_art_to_sheet, build_16_tile_autotile_sheet, build_icon_size_strip,
    build_parallax_layers_from_vista, detect_nine_slice_margins, isolate_alpha_bbox_and_square,
};
use crate::progress::{StreamSegment, read_progress_and_lines};
use crate::state::{
    AppEvent, LogLevel, PipelineStage, SpritesheetMeta, SpritesheetRowMeta,
};

/// Standard filenames written inside each per-run asset folder.
pub const MANIFEST_FILENAME: &str = "manifest.json";
pub const CONCEPT_RAW_FILENAME: &str = "character_raw.png";
pub const CONCEPT_RGBA_FILENAME: &str = "character_rgba.png";
pub const MODEL_GLB_FILENAME: &str = "character.glb";
pub const SPRITESHEET_FILENAME: &str = "character_spritesheet.png";
pub const NORMAL_SPRITESHEET_FILENAME: &str = "character_spritesheet_normal.png";
pub const SPRITESHEET_META_FILENAME: &str = "spritesheet_meta.json";
pub const FRAMES_DIRNAME: &str = "frames";

/// Locations of the three pipeline scripts on disk.
#[derive(Debug, Clone)]
pub struct PipelineScripts {
    pub image_creator: PathBuf,
    pub image_to_3d: PathBuf,
    pub blender_to_spritesheet: PathBuf,
}

impl Default for PipelineScripts {
    fn default() -> Self {
        let base = detect_scripts_root();
        Self {
            image_creator: base.join("image_creator.py"),
            image_to_3d: base.join("image_to_3d.py"),
            blender_to_spritesheet: base.join("blender_3d_to_spritesheet.py"),
        }
    }
}

impl PipelineScripts {
    /// Resolves `blender_multi_asset.py` alongside `blender_to_spritesheet` or inside `scripts/`.
    pub fn multi_asset_blender_script(&self) -> PathBuf {
        if let Some(parent) = self.blender_to_spritesheet.parent() {
            let sibling = parent.join("blender_multi_asset.py");
            if sibling.is_file() {
                return sibling;
            }
        }
        detect_scripts_root().join("blender_multi_asset.py")
    }

    /// Resolves `worker_daemon.py` alongside `image_creator` or inside `scripts/`.
    pub fn worker_daemon_script(&self) -> PathBuf {
        if let Some(parent) = self.image_creator.parent() {
            let sibling = parent.join("worker_daemon.py");
            if sibling.is_file() {
                return sibling;
            }
        }
        detect_scripts_root().join("worker_daemon.py")
    }
}

fn detect_scripts_root() -> PathBuf {
    let cwd_scripts = PathBuf::from("scripts");
    if cwd_scripts.join("image_creator.py").is_file() {
        return cwd_scripts;
    }
    let manifest_scripts = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts");
    if manifest_scripts.join("image_creator.py").is_file() {
        return manifest_scripts;
    }
    cwd_scripts
}

/// Which stage(s) of the character asset pipeline to execute.
#[derive(Debug, Clone)]
pub enum PipelineExecutionMode {
    /// Execute Stage 1 (2D Image) -> Stage 2 (3D Mesh) -> Stage 3 (Blender Spritesheet).
    Full,
    /// Reuse an existing 2D RGBA concept image and execute Stage 2 (3D Mesh) -> Stage 3 (Spritesheet).
    FromConceptImage {
        concept_png: PathBuf,
        existing_run_dir: Option<PathBuf>,
    },
    /// Reuse an existing 3D `.glb` mesh and execute Stage 3 (Headless Blender Spritesheet) only.
    FromModel3D {
        model_glb: PathBuf,
        concept_png: Option<PathBuf>,
        existing_run_dir: Option<PathBuf>,
    },
}

/// Complete specification for launching a background pipeline worker.
#[derive(Debug, Clone)]
pub struct PipelineJob {
    pub raw_prompt: String,
    pub refined_prompt: String,
    pub config: AppConfig,
    pub scripts: PipelineScripts,
    pub mode: PipelineExecutionMode,
    /// When running inside an open [`crate::project::ProjectWorkspace`], writes directly into
    /// `<project_dir>/assets/<asset_id>/` rather than creating a timestamped scratch folder.
    pub target_asset_dir: Option<PathBuf>,
    /// Whether to write a standalone `manifest.json` inside the run directory (`true` in Scratch
    /// Mode, `false` in Project Mode where `assetwright.json` is the single config file).
    pub write_legacy_manifest: bool,
    /// Optional persistent warm-VRAM Python worker handle (`Phase 6.2`).
    pub warm_daemon: Option<WarmWorkerManager>,
}

/// Persistent JSON manifest stored inside `<output_dir>/<run_id>/manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunManifest {
    pub run_id: String,
    pub created_at: String,
    pub updated_at: String,
    pub raw_prompt: String,
    pub refined_prompt: String,
    pub flux_model_id: String,
    pub seed: u64,
    pub inference_steps: u32,
    pub guidance_scale: f32,
    pub view_side: ViewSide,
    pub frame_size: u32,
    pub concept_raw_png: Option<String>,
    pub concept_rgba_png: Option<String>,
    pub model_glb: Option<String>,
    pub spritesheet_png: Option<String>,
    pub spritesheet_meta_json: Option<String>,
    pub stage1_secs: Option<f32>,
    pub stage2_secs: Option<f32>,
    pub stage3_secs: Option<f32>,
    pub completed: bool,
}

impl RunManifest {
    pub fn new(run_id: String, raw_prompt: String, refined_prompt: String, cfg: &AppConfig) -> Self {
        let now = Local::now().to_rfc3339();
        Self {
            run_id,
            created_at: now.clone(),
            updated_at: now,
            raw_prompt,
            refined_prompt,
            flux_model_id: cfg.flux_model_id.clone(),
            seed: cfg.seed,
            inference_steps: cfg.inference_steps,
            guidance_scale: cfg.guidance_scale,
            view_side: cfg.view_side,
            frame_size: cfg.frame_size,
            concept_raw_png: None,
            concept_rgba_png: None,
            model_glb: None,
            spritesheet_png: None,
            spritesheet_meta_json: None,
            stage1_secs: None,
            stage2_secs: None,
            stage3_secs: None,
            completed: false,
        }
    }

    /// Writes `<run_dir>/manifest.json` atomically-friendly as pretty JSON.
    pub fn save_to_dir(&mut self, run_dir: &Path) -> Result<PathBuf, String> {
        fs::create_dir_all(run_dir)
            .map_err(|e| format!("Failed to create run directory '{}': {e}", run_dir.display()))?;
        self.updated_at = Local::now().to_rfc3339();
        let manifest_path = run_dir.join(MANIFEST_FILENAME);
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize RunManifest: {e}"))?;
        fs::write(&manifest_path, json).map_err(|e| {
            format!(
                "Failed to write manifest '{}': {e}",
                manifest_path.display()
            )
        })?;
        Ok(manifest_path)
    }

    /// Loads a [`RunManifest`] from a `manifest.json` path on disk.
    pub fn load_from_file(manifest_path: impl AsRef<Path>) -> Result<Self, String> {
        let path = manifest_path.as_ref();
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse '{}': {e}", path.display()))
    }
}

/// Summary entry for the "Recent Runs" selector in the UI.
#[derive(Debug, Clone)]
pub struct RecentRunEntry {
    pub run_id: String,
    pub run_dir: PathBuf,
    pub label: String,
    pub manifest: RunManifest,
}

/// Scans `output_root` for subdirectories containing a valid `manifest.json`, sorted newest-first.
pub fn discover_recent_runs(output_root: impl AsRef<Path>) -> Vec<RecentRunEntry> {
    let root = output_root.as_ref();
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };

    let mut runs = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let manifest_path = dir.join(MANIFEST_FILENAME);
        let Ok(manifest) = RunManifest::load_from_file(&manifest_path) else {
            continue;
        };
        let prompt_preview = if !manifest.raw_prompt.trim().is_empty() {
            manifest.raw_prompt.trim()
        } else {
            manifest.refined_prompt.trim()
        };
        let short_prompt: String = prompt_preview.chars().take(36).collect();
        let status_mark = if manifest.completed { "✓" } else { "◐" };
        let label = if short_prompt.is_empty() {
            format!("{status_mark} {}", manifest.run_id)
        } else {
            format!("{status_mark} {} — {}", manifest.run_id, short_prompt)
        };
        runs.push(RecentRunEntry {
            run_id: manifest.run_id.clone(),
            run_dir: dir,
            label,
            manifest,
        });
    }

    runs.sort_by(|a, b| b.run_id.cmp(&a.run_id));
    runs
}

/// Opens `dir` in the platform's native desktop file manager without blocking.
pub fn open_directory_in_file_manager(dir: &Path) -> Result<(), String> {
    if !dir.exists() {
        return Err(format!("Directory does not exist: '{}'", dir.display()));
    }
    #[cfg(target_os = "macos")]
    let launcher = "open";
    #[cfg(target_os = "windows")]
    let launcher = "explorer";
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    let launcher = "xdg-open";

    Command::new(launcher)
        .arg(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Failed to launch '{launcher}' for '{}': {e}", dir.display()))
}

/// Shared thread-safe cancellation token that wakes any waiting stage monitor immediately
/// so active Python / Blender subprocesses are killed without polling delay.
#[derive(Debug, Clone, Default)]
pub struct PipelineCancelHandle {
    inner: Arc<(Mutex<CancelState>, Condvar)>,
}

#[derive(Debug, Default)]
struct CancelState {
    cancelled: bool,
    child_exited_hint: u64,
}

impl PipelineCancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation and wakes any running stage monitor immediately.
    pub fn cancel(&self) {
        let (lock, cvar) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.cancelled = true;
            cvar.notify_all();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        let (lock, _) = &*self.inner;
        lock.lock().map(|g| g.cancelled).unwrap_or(false)
    }

    fn notify_pipe_closed(&self) {
        let (lock, cvar) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.child_exited_hint = guard.child_exited_hint.wrapping_add(1);
            cvar.notify_all();
        }
    }

    fn wait_briefly(&self, timeout: Duration) -> bool {
        let (lock, cvar) = &*self.inner;
        let Ok(guard) = lock.lock() else {
            return false;
        };
        if guard.cancelled {
            return true;
        }
        let prev_hint = guard.child_exited_hint;
        let Ok((guard_after, _)) = cvar.wait_timeout_while(guard, timeout, |st| {
            !st.cancelled && st.child_exited_hint == prev_hint
        }) else {
            return false;
        };
        guard_after.cancelled
    }
}

/// Generates a filesystem-friendly lowercase ASCII slug from a prompt.
pub fn slugify_prompt(prompt: &str, max_len: usize) -> String {
    let mut slug = String::with_capacity(max_len);
    let mut prev_underscore = true;

    for ch in prompt.chars() {
        if slug.len() >= max_len {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !prev_underscore && !slug.is_empty() {
            slug.push('_');
            prev_underscore = true;
        }
    }

    while slug.ends_with('_') {
        slug.pop();
    }

    if slug.is_empty() {
        "character".to_string()
    } else {
        slug
    }
}

/// Spawns a background worker thread executing `job` and emitting [`AppEvent`]s + `repaint`.
pub fn spawn_pipeline_worker<F>(
    job: PipelineJob,
    cancel: PipelineCancelHandle,
    event_tx: Sender<AppEvent>,
    on_event: F,
) -> thread::JoinHandle<()>
where
    F: Fn() + Send + Sync + 'static,
{
    let shared_wake: Arc<dyn Fn() + Send + Sync> = Arc::new(on_event);
    thread::spawn(move || {
        execute_pipeline_blocking(job, &cancel, &event_tx, &shared_wake);
    })
}

enum StageError {
    Cancelled,
    Failed(String),
}

fn emit(tx: &Sender<AppEvent>, on_event: &Arc<dyn Fn() + Send + Sync>, event: AppEvent) {
    let _ = tx.send(event);
    on_event();
}

/// Blocking execution entry point (invoked inside the background worker thread).
pub fn execute_pipeline_blocking(
    job: PipelineJob,
    cancel: &PipelineCancelHandle,
    tx: &Sender<AppEvent>,
    on_event: &Arc<dyn Fn() + Send + Sync>,
) {
    if cancel.is_cancelled() {
        emit(tx, on_event, AppEvent::PipelineCancelled);
        return;
    }

    // 1. Validate required binaries & scripts upfront for the requested stages
    let asset_kind = job.config.asset_kind;
    let needs_stage1 =
        matches!(job.mode, PipelineExecutionMode::Full) && asset_kind.uses_stage1_image();
    let needs_stage2 = matches!(
        job.mode,
        PipelineExecutionMode::Full | PipelineExecutionMode::FromConceptImage { .. }
    ) && asset_kind.uses_stage2_3d();
    let needs_stage3_blender = asset_kind.uses_stage3_blender();

    if let Err((stage_tag, msg)) =
        preflight_validate(&job, needs_stage1, needs_stage2, needs_stage3_blender)
    {
        emit(
            tx,
            on_event,
            AppEvent::PipelineFailed {
                stage: stage_tag,
                error: msg,
            },
        );
        return;
    }

    let prompt_for_gen = if !job.refined_prompt.trim().is_empty() {
        job.refined_prompt.trim().to_string()
    } else {
        job.raw_prompt.trim().to_string()
    };

    if needs_stage1 && prompt_for_gen.is_empty() {
        emit(
            tx,
            on_event,
            AppEvent::PipelineFailed {
                stage: "image".to_string(),
                error: "Prompt must not be empty when generating a 2D character concept."
                    .to_string(),
            },
        );
        return;
    }

    // 2. Prepare run directory & load or initialize `manifest.json`
    let (run_dir, mut manifest) = match prepare_run_directory(&job, &prompt_for_gen) {
        Ok(pair) => pair,
        Err(err) => {
            emit(
                tx,
                on_event,
                AppEvent::PipelineFailed {
                    stage: "setup".to_string(),
                    error: err,
                },
            );
            return;
        }
    };

    emit(
        tx,
        on_event,
        AppEvent::Log(
            LogLevel::Info,
            format!("Output run directory: {}", run_dir.display()),
        ),
    );

    let concept_rgba_path = run_dir.join(CONCEPT_RGBA_FILENAME);
    let concept_raw_path = run_dir.join(CONCEPT_RAW_FILENAME);
    let model_glb_path = run_dir.join(MODEL_GLB_FILENAME);
    let spritesheet_path = run_dir.join(SPRITESHEET_FILENAME);
    let spritesheet_meta_path = run_dir.join(SPRITESHEET_META_FILENAME);
    let frames_dir = run_dir.join(FRAMES_DIRNAME);

    // -------------------------------------------------------------------------
    // Stage 1: 2D Synthesis (`scripts/image_creator.py`)
    // -------------------------------------------------------------------------
    match &job.mode {
        PipelineExecutionMode::Full if needs_stage1 => {
            emit(
                tx,
                on_event,
                AppEvent::StageStarted(PipelineStage::GeneratingImage),
            );

            let stage1_prompt = asset_kind.format_stage1_prompt(&prompt_for_gen);
            let image_py = job.config.effective_image_python();
            let seamless = asset_kind.seamless_mode();
            let full_bleed = matches!(
                asset_kind,
                AssetKind::SeamlessTileset | AssetKind::ParallaxBackground
            );
            let native_rust_iso = !full_bleed
                && job.config.isolation_backend == IsolationBackend::NativeRustStudioFlood;
            let skip_py_isolation = full_bleed || native_rust_iso;

            let t0 = Instant::now();
            let daemon_script = job.scripts.worker_daemon_script();
            let use_warm = job.config.keep_models_warm
                && job.warm_daemon.is_some()
                && daemon_script.is_file();

            if use_warm {
                let daemon = job.warm_daemon.as_ref().unwrap();
                let req = WarmImageGenRequest {
                    op: "image_gen",
                    prompt: &stage1_prompt,
                    output: &concept_rgba_path,
                    raw_output: Some(&concept_raw_path),
                    model_id: job.config.flux_model_id.trim(),
                    steps: job.config.inference_steps,
                    guidance_scale: job.config.guidance_scale,
                    seed: job.config.seed,
                    no_pose_wrapper: asset_kind != AssetKind::HumanoidCharacter,
                    seamless,
                    skip_isolation: skip_py_isolation,
                };
                match daemon.run_image_gen(
                    &image_py,
                    &daemon_script,
                    job.config.warm_idle_unload_secs,
                    &req,
                    cancel,
                    (tx.clone(), Arc::clone(on_event)),
                ) {
                    Ok(rep) => {
                        emit(
                            tx,
                            on_event,
                            AppEvent::Log(
                                LogLevel::Info,
                                format!(
                                    "Warm worker (PID {}, warm_hit={}) completed Stage 1.",
                                    rep.pid, rep.warm_hit
                                ),
                            ),
                        );
                    }
                    Err(DaemonError::Cancelled) => {
                        emit(tx, on_event, AppEvent::PipelineCancelled);
                        return;
                    }
                    Err(err) => {
                        emit(
                            tx,
                            on_event,
                            AppEvent::PipelineFailed {
                                stage: "image".to_string(),
                                error: err.to_string(),
                            },
                        );
                        return;
                    }
                }
            } else {
                let mut cmd = Command::new(&image_py);
                cmd.arg(&job.scripts.image_creator)
                    .arg("--prompt")
                    .arg(&stage1_prompt)
                    .arg("--output")
                    .arg(&concept_rgba_path)
                    .arg("--raw-output")
                    .arg(&concept_raw_path)
                    .arg("--model-id")
                    .arg(job.config.flux_model_id.trim())
                    .arg("--steps")
                    .arg(job.config.inference_steps.to_string())
                    .arg("--guidance-scale")
                    .arg(format!("{:.2}", job.config.guidance_scale))
                    .arg("--seed")
                    .arg(job.config.seed.to_string());

                if asset_kind != AssetKind::HumanoidCharacter {
                    cmd.arg("--no-pose-wrapper");
                }
                if seamless != "none" {
                    cmd.arg("--seamless").arg(seamless);
                }
                if skip_py_isolation {
                    cmd.arg("--skip-isolation");
                }

                match run_streaming_command(cmd, "Stage 1 (FLUX.2 + BiRefNet)", cancel, tx, on_event)
                {
                    Ok(()) => {}
                    Err(StageError::Cancelled) => {
                        emit(tx, on_event, AppEvent::PipelineCancelled);
                        return;
                    }
                    Err(StageError::Failed(err)) => {
                        emit(
                            tx,
                            on_event,
                            AppEvent::PipelineFailed {
                                stage: "image".to_string(),
                                error: err,
                            },
                        );
                        return;
                    }
                }
            }

            if native_rust_iso && concept_rgba_path.is_file() {
                if let Err(err) = isolate_file_native_rust(&concept_rgba_path, &concept_rgba_path) {
                    emit(
                        tx,
                        on_event,
                        AppEvent::PipelineFailed {
                            stage: "image".to_string(),
                            error: err,
                        },
                    );
                    return;
                }
                emit(
                    tx,
                    on_event,
                    AppEvent::Log(
                        LogLevel::Stage,
                        "Pure-Rust Oklab studio backdrop flood isolation completed.".to_string(),
                    ),
                );
            }

            if !concept_rgba_path.is_file() {
                emit(
                    tx,
                    on_event,
                    AppEvent::PipelineFailed {
                        stage: "image".to_string(),
                        error: format!(
                            "Stage 1 exited cleanly, but expected output '{}' was not created.",
                            concept_rgba_path.display()
                        ),
                    },
                );
                return;
            }

            let elapsed = t0.elapsed().as_secs_f32();
            manifest.concept_rgba_png = Some(CONCEPT_RGBA_FILENAME.to_string());
            if concept_raw_path.is_file() {
                manifest.concept_raw_png = Some(CONCEPT_RAW_FILENAME.to_string());
            }
            manifest.stage1_secs = Some(elapsed);
            if job.write_legacy_manifest
                && let Err(err) = manifest.save_to_dir(&run_dir)
            {
                emit(tx, on_event, AppEvent::Log(LogLevel::Warn, err));
            }

            emit(
                tx,
                on_event,
                AppEvent::ImageGenerated {
                    path: concept_rgba_path.clone(),
                    elapsed_secs: elapsed,
                },
            );
        }
        PipelineExecutionMode::Full => {
            // Stage 1 skipped (e.g. procedural 2D VFX flipbook rendered directly in Blender)
        }
        PipelineExecutionMode::FromConceptImage { concept_png, .. } => {
            if let Err(err) = ensure_file_in_run_dir(concept_png, &concept_rgba_path) {
                emit(
                    tx,
                    on_event,
                    AppEvent::PipelineFailed {
                        stage: "image".to_string(),
                        error: err,
                    },
                );
                return;
            }
            manifest.concept_rgba_png = Some(CONCEPT_RGBA_FILENAME.to_string());
            if job.write_legacy_manifest {
                let _ = manifest.save_to_dir(&run_dir);
            }
        }
        PipelineExecutionMode::FromModel3D {
            model_glb,
            concept_png,
            ..
        } => {
            if let Some(c_png) = concept_png
                && c_png.is_file()
                && ensure_file_in_run_dir(c_png, &concept_rgba_path).is_ok()
            {
                manifest.concept_rgba_png = Some(CONCEPT_RGBA_FILENAME.to_string());
            }
            if let Err(err) = ensure_file_in_run_dir(model_glb, &model_glb_path) {
                emit(
                    tx,
                    on_event,
                    AppEvent::PipelineFailed {
                        stage: "3d".to_string(),
                        error: err,
                    },
                );
                return;
            }
            manifest.model_glb = Some(MODEL_GLB_FILENAME.to_string());
            if job.write_legacy_manifest {
                let _ = manifest.save_to_dir(&run_dir);
            }
        }
    }

    if cancel.is_cancelled() {
        emit(tx, on_event, AppEvent::PipelineCancelled);
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 2: 3D Character Reconstruction (`scripts/image_to_3d.py`)
    // -------------------------------------------------------------------------
    if needs_stage2 {
        emit(
            tx,
            on_event,
            AppEvent::StageStarted(PipelineStage::Generating3D),
        );

        let hunyuan_py = job.config.effective_hunyuan_python();
        let daemon_script = job.scripts.worker_daemon_script();
        let use_warm_3d = job.config.keep_models_warm
            && job.warm_daemon.is_some()
            && job.config.hunyuan_python_override.trim().is_empty()
            && daemon_script.is_file();

        let t0 = Instant::now();
        if use_warm_3d {
            let daemon = job.warm_daemon.as_ref().unwrap();
            let req = WarmImageTo3DRequest {
                op: "image_to_3d",
                input: &concept_rgba_path,
                output: &model_glb_path,
            };
            match daemon.run_image_to_3d(
                &hunyuan_py,
                &daemon_script,
                job.config.warm_idle_unload_secs,
                &req,
                cancel,
                (tx.clone(), Arc::clone(on_event)),
            ) {
                Ok(rep) => {
                    emit(
                        tx,
                        on_event,
                        AppEvent::Log(
                            LogLevel::Info,
                            format!(
                                "Warm worker (PID {}, warm_hit={}) completed Stage 2.",
                                rep.pid, rep.warm_hit
                            ),
                        ),
                    );
                }
                Err(DaemonError::Cancelled) => {
                    emit(tx, on_event, AppEvent::PipelineCancelled);
                    return;
                }
                Err(err) => {
                    emit(
                        tx,
                        on_event,
                        AppEvent::PipelineFailed {
                            stage: "3d".to_string(),
                            error: err.to_string(),
                        },
                    );
                    return;
                }
            }
        } else {
            let mut cmd = Command::new(&hunyuan_py);
            cmd.arg(&job.scripts.image_to_3d)
                .arg("--input")
                .arg(&concept_rgba_path)
                .arg("--output")
                .arg(&model_glb_path);

            match run_streaming_command(cmd, "Stage 2 (Hunyuan3D-2)", cancel, tx, on_event) {
                Ok(()) => {}
                Err(StageError::Cancelled) => {
                    emit(tx, on_event, AppEvent::PipelineCancelled);
                    return;
                }
                Err(StageError::Failed(err)) => {
                    emit(
                        tx,
                        on_event,
                        AppEvent::PipelineFailed {
                            stage: "3d".to_string(),
                            error: err,
                        },
                    );
                    return;
                }
            }
        }

        if !model_glb_path.is_file() {
            emit(
                tx,
                on_event,
                AppEvent::PipelineFailed {
                    stage: "3d".to_string(),
                    error: format!(
                        "Stage 2 exited cleanly, but expected 3D mesh '{}' was not created.",
                        model_glb_path.display()
                    ),
                },
            );
            return;
        }

        let elapsed = t0.elapsed().as_secs_f32();
        manifest.model_glb = Some(MODEL_GLB_FILENAME.to_string());
        manifest.stage2_secs = Some(elapsed);
        if job.write_legacy_manifest
            && let Err(err) = manifest.save_to_dir(&run_dir)
        {
            emit(tx, on_event, AppEvent::Log(LogLevel::Warn, err));
        }

        emit(
            tx,
            on_event,
            AppEvent::Model3DGenerated {
                path: model_glb_path.clone(),
                elapsed_secs: elapsed,
            },
        );
    }

    if cancel.is_cancelled() {
        emit(tx, on_event, AppEvent::PipelineCancelled);
        return;
    }

    // -------------------------------------------------------------------------
    // Stage 3: Pure-Rust 2D Asset Packagers OR Headless Blender Baking
    // -------------------------------------------------------------------------
    emit(
        tx,
        on_event,
        AppEvent::StageStarted(PipelineStage::GeneratingSpritesheet),
    );

    let normal_spritesheet_path = run_dir.join(NORMAL_SPRITESHEET_FILENAME);
    let t0 = Instant::now();

    let mut parsed_meta: Option<SpritesheetMeta> = if !needs_stage3_blender {
        let src_rgba = match image::open(&concept_rgba_path) {
            Ok(img) => img.to_rgba8(),
            Err(e) => {
                emit(
                    tx,
                    on_event,
                    AppEvent::PipelineFailed {
                        stage: "spritesheet".to_string(),
                        error: format!(
                            "Failed opening Stage 1 image '{}': {e}",
                            concept_rgba_path.display()
                        ),
                    },
                );
                return;
            }
        };

        let result: Result<(image::RgbaImage, SpritesheetMeta), String> = match asset_kind {
            AssetKind::ItemIcon2D => build_icon_size_strip(&src_rgba, &run_dir),
            AssetKind::SeamlessTileset => {
                Ok(build_16_tile_autotile_sheet(
                    &src_rgba,
                    job.config.frame_size.clamp(16, 256),
                ))
            }
            AssetKind::ParallaxBackground => build_parallax_layers_from_vista(&src_rgba, &run_dir),
            AssetKind::UiNineSlice => {
                let clean_ui = isolate_alpha_bbox_and_square(&src_rgba, 8, 8);
                let margins = detect_nine_slice_margins(&clean_ui);
                let (uw, uh) = clean_ui.dimensions();
                let meta = SpritesheetMeta {
                    frame_width: uw,
                    frame_height: uh,
                    columns: 1,
                    camera_mode: "ui_nine_slice".to_string(),
                    nine_slice_margins: Some(margins),
                    rows: vec![SpritesheetRowMeta {
                        name: "ui_panel".to_string(),
                        frame_count: 1,
                        frames: vec!["ui_panel".to_string()],
                        sockets: Vec::new(),
                    }],
                };
                Ok((clean_ui, meta))
            }
            _ => unreachable!(),
        };

        match result {
            Ok((sheet_img, meta)) => {
                if let Err(e) = sheet_img.save(&spritesheet_path) {
                    emit(
                        tx,
                        on_event,
                        AppEvent::PipelineFailed {
                            stage: "spritesheet".to_string(),
                            error: format!("Failed saving '{}': {e}", spritesheet_path.display()),
                        },
                    );
                    return;
                }
                if job.write_legacy_manifest
                    && let Ok(json_txt) = serde_json::to_string_pretty(&meta)
                {
                    let _ = fs::write(&spritesheet_meta_path, json_txt);
                }
                Some(meta)
            }
            Err(err) => {
                emit(
                    tx,
                    on_event,
                    AppEvent::PipelineFailed {
                        stage: "spritesheet".to_string(),
                        error: err,
                    },
                );
                return;
            }
        }
    } else {
        let blender_bin = job.config.effective_blender_bin();
        let mut cmd = Command::new(&blender_bin);

        match asset_kind {
            AssetKind::HumanoidCharacter => {
                cmd.arg("-b")
                    .arg("--factory-startup")
                    .arg("-P")
                    .arg(&job.scripts.blender_to_spritesheet)
                    .arg("--")
                    .arg(&model_glb_path)
                    .arg("--output")
                    .arg(&spritesheet_path)
                    .arg("--frames-dir")
                    .arg(&frames_dir)
                    .arg("--meta")
                    .arg(&spritesheet_meta_path)
                    .arg("--view-side")
                    .arg(job.config.view_side.as_cli_str())
                    .arg("--frame-size")
                    .arg(job.config.frame_size.to_string());

                if job.config.camera_mode != CameraMode::Side {
                    cmd.arg("--camera-mode")
                        .arg(job.config.camera_mode.as_cli_str());
                }
                let anim_trimmed = job.config.animations_csv.trim();
                if !anim_trimmed.is_empty() && anim_trimmed != default_animations_csv() {
                    cmd.arg("--animations").arg(anim_trimmed);
                }
                if job.config.cel_shade {
                    cmd.arg("--cel-shade");
                }
                if job.config.emit_normal_map {
                    cmd.arg("--emit-normals").arg(&normal_spritesheet_path);
                }
            }
            AssetKind::CreatureMonster(arch) => {
                cmd.arg("-b")
                    .arg("--factory-startup")
                    .arg("-P")
                    .arg(job.scripts.multi_asset_blender_script())
                    .arg("--")
                    .arg("--mode")
                    .arg("creature")
                    .arg("--model")
                    .arg(&model_glb_path)
                    .arg("--archetype")
                    .arg(arch.as_cli_str())
                    .arg("--output")
                    .arg(&spritesheet_path)
                    .arg("--frames-dir")
                    .arg(&frames_dir)
                    .arg("--meta")
                    .arg(&spritesheet_meta_path)
                    .arg("--view-side")
                    .arg(job.config.view_side.as_cli_str())
                    .arg("--frame-size")
                    .arg(job.config.frame_size.to_string());

                if job.config.camera_mode != CameraMode::Side {
                    cmd.arg("--camera-mode")
                        .arg(job.config.camera_mode.as_cli_str());
                }
                let anim_trimmed = job.config.animations_csv.trim();
                if !anim_trimmed.is_empty() {
                    cmd.arg("--animations").arg(anim_trimmed);
                }
                if job.config.cel_shade {
                    cmd.arg("--cel-shade");
                }
                if job.config.emit_normal_map {
                    cmd.arg("--emit-normals").arg(&normal_spritesheet_path);
                }
            }
            AssetKind::Prop3D(prop_style) => {
                cmd.arg("-b")
                    .arg("--factory-startup")
                    .arg("-P")
                    .arg(job.scripts.multi_asset_blender_script())
                    .arg("--")
                    .arg("--mode")
                    .arg("prop")
                    .arg("--model")
                    .arg(&model_glb_path)
                    .arg("--prop-style")
                    .arg(prop_style.as_cli_str())
                    .arg("--output")
                    .arg(&spritesheet_path)
                    .arg("--frames-dir")
                    .arg(&frames_dir)
                    .arg("--meta")
                    .arg(&spritesheet_meta_path)
                    .arg("--view-side")
                    .arg(job.config.view_side.as_cli_str())
                    .arg("--frame-size")
                    .arg(job.config.frame_size.to_string());

                if job.config.camera_mode != CameraMode::Side {
                    cmd.arg("--camera-mode")
                        .arg(job.config.camera_mode.as_cli_str());
                }
                if job.config.cel_shade {
                    cmd.arg("--cel-shade");
                }
                if job.config.emit_normal_map {
                    cmd.arg("--emit-normals").arg(&normal_spritesheet_path);
                }
            }
            AssetKind::VfxFlipbook(preset) => {
                cmd.arg("-b")
                    .arg("--factory-startup")
                    .arg("-P")
                    .arg(job.scripts.multi_asset_blender_script())
                    .arg("--")
                    .arg("--mode")
                    .arg("vfx")
                    .arg("--vfx-preset")
                    .arg(preset.as_cli_str())
                    .arg("--output")
                    .arg(&spritesheet_path)
                    .arg("--frames-dir")
                    .arg(&frames_dir)
                    .arg("--meta")
                    .arg(&spritesheet_meta_path)
                    .arg("--view-side")
                    .arg(job.config.view_side.as_cli_str())
                    .arg("--frame-size")
                    .arg(job.config.frame_size.to_string());

                if job.config.camera_mode != CameraMode::Side {
                    cmd.arg("--camera-mode")
                        .arg(job.config.camera_mode.as_cli_str());
                }
            }
            _ => unreachable!(),
        }

        match run_streaming_command(cmd, "Stage 3 (Headless Blender)", cancel, tx, on_event) {
            Ok(()) => {}
            Err(StageError::Cancelled) => {
                emit(tx, on_event, AppEvent::PipelineCancelled);
                return;
            }
            Err(StageError::Failed(err)) => {
                emit(
                    tx,
                    on_event,
                    AppEvent::PipelineFailed {
                        stage: "spritesheet".to_string(),
                        error: err,
                    },
                );
                return;
            }
        }

        if !spritesheet_path.is_file() {
            emit(
                tx,
                on_event,
                AppEvent::PipelineFailed {
                    stage: "spritesheet".to_string(),
                    error: format!(
                        "Stage 3 exited cleanly, but expected spritesheet '{}' was not created.",
                        spritesheet_path.display()
                    ),
                },
            );
            return;
        }

        fs::read_to_string(&spritesheet_meta_path)
            .ok()
            .and_then(|raw| serde_json::from_str::<SpritesheetMeta>(&raw).ok())
    };

    // Optional pure-Rust Pixel-Art quantization, Oklab palette snap, and 1px outline pass
    if job.config.pixel_art.enabled
        && let Ok(img) = image::open(&spritesheet_path)
    {
        let rgba = img.to_rgba8();
        let (cols, rows) = match parsed_meta.as_ref() {
            Some(m) => (m.columns.max(1), m.rows.len().max(1) as u32),
            None => (6, 3),
        };
        let (processed, cw, ch) =
            apply_pixel_art_to_sheet(&rgba, cols, rows, &job.config.pixel_art);
        if processed.save(&spritesheet_path).is_ok() {
            if let Some(ref mut m) = parsed_meta {
                m.frame_width = cw;
                m.frame_height = ch;
            }
            if job.write_legacy_manifest
                && let Some(ref m) = parsed_meta
                && let Ok(serialized) = serde_json::to_string_pretty(m)
            {
                let _ = fs::write(&spritesheet_meta_path, serialized);
            }
            if normal_spritesheet_path.is_file()
                && let Ok(norm_img) = image::open(&normal_spritesheet_path)
            {
                let target_w = cw * cols;
                let target_h = ch * rows;
                if norm_img.width() != target_w || norm_img.height() != target_h {
                    let resized_norm = image::imageops::resize(
                        &norm_img.to_rgba8(),
                        target_w,
                        target_h,
                        image::imageops::FilterType::Nearest,
                    );
                    let _ = resized_norm.save(&normal_spritesheet_path);
                }
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f32();

    if !job.write_legacy_manifest && spritesheet_meta_path.is_file() {
        // In Project Mode, spritesheet metadata lives directly inside `assetwright.json`
        let _ = fs::remove_file(&spritesheet_meta_path);
    }

    manifest.spritesheet_png = Some(SPRITESHEET_FILENAME.to_string());
    if spritesheet_meta_path.is_file() {
        manifest.spritesheet_meta_json = Some(SPRITESHEET_META_FILENAME.to_string());
    }
    manifest.stage3_secs = Some(elapsed);
    manifest.completed = true;
    manifest.view_side = job.config.view_side;
    manifest.frame_size = job.config.frame_size;
    if job.write_legacy_manifest
        && let Err(err) = manifest.save_to_dir(&run_dir)
    {
        emit(tx, on_event, AppEvent::Log(LogLevel::Warn, err));
    }

    if normal_spritesheet_path.is_file() {
        emit(
            tx,
            on_event,
            AppEvent::NormalMapGenerated {
                path: normal_spritesheet_path,
            },
        );
    }

    emit(
        tx,
        on_event,
        AppEvent::SpritesheetGenerated {
            path: spritesheet_path,
            meta: parsed_meta,
            elapsed_secs: elapsed,
        },
    );
    emit(tx, on_event, AppEvent::PipelineCompleted { run_dir });
}

fn preflight_validate(
    job: &PipelineJob,
    needs_stage1: bool,
    needs_stage2: bool,
    needs_stage3_blender: bool,
) -> Result<(), (String, String)> {
    if needs_stage1 {
        if let BinaryStatus::Empty | BinaryStatus::NotFound(_) = job.config.validate_python_path() {
            return Err((
                "image".to_string(),
                format!(
                    "Python venv interpreter not found at '{}'. Set a valid Python Venv Path on the left sidebar.",
                    job.config.python_venv_path
                ),
            ));
        }
        if !job.scripts.image_creator.is_file() {
            return Err((
                "image".to_string(),
                format!(
                    "Missing Stage 1 script: '{}'",
                    job.scripts.image_creator.display()
                ),
            ));
        }
    }

    if needs_stage2 {
        let h_override = job.config.hunyuan_python_override.trim();
        let h_status = if h_override.is_empty() {
            job.config.validate_python_path()
        } else {
            resolve_python_path(h_override)
        };
        if !h_status.is_valid() {
            return Err((
                "3d".to_string(),
                format!(
                    "Hunyuan3D Python interpreter not found ('{}'). Check Python Venv Path or Settings.",
                    if h_override.is_empty() {
                        &job.config.python_venv_path
                    } else {
                        h_override
                    }
                ),
            ));
        }
        if !job.scripts.image_to_3d.is_file() {
            return Err((
                "3d".to_string(),
                format!(
                    "Missing Stage 2 script: '{}'",
                    job.scripts.image_to_3d.display()
                ),
            ));
        }
    }

    if needs_stage3_blender {
        if !job.config.validate_blender_path().is_valid() {
            return Err((
                "spritesheet".to_string(),
                format!(
                    "Blender executable not found at '{}'. Configure Blender Binary in ⚙ Settings.",
                    job.config.blender_bin
                ),
            ));
        }
        let target_blender_script = if job.config.asset_kind == AssetKind::HumanoidCharacter {
            job.scripts.blender_to_spritesheet.clone()
        } else {
            job.scripts.multi_asset_blender_script()
        };
        if !target_blender_script.is_file() {
            return Err((
                "spritesheet".to_string(),
                format!(
                    "Missing Stage 3 Blender script: '{}'",
                    target_blender_script.display()
                ),
            ));
        }
    }

    Ok(())
}

fn prepare_run_directory(
    job: &PipelineJob,
    prompt_for_slug: &str,
) -> Result<(PathBuf, RunManifest), String> {
    if let Some(ref project_asset_dir) = job.target_asset_dir {
        fs::create_dir_all(project_asset_dir).map_err(|e| {
            format!(
                "Failed to create project asset directory '{}': {e}",
                project_asset_dir.display()
            )
        })?;
        let run_id = project_asset_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("asset")
            .to_string();
        let mut manifest = RunManifest::new(
            run_id,
            job.raw_prompt.clone(),
            job.refined_prompt.clone(),
            &job.config,
        );
        if job.write_legacy_manifest {
            manifest.save_to_dir(project_asset_dir)?;
        }
        return Ok((project_asset_dir.clone(), manifest));
    }

    // Reuse existing run directory when re-running Stage 2/3 inside an established run folder
    let reuse_candidate = match &job.mode {
        PipelineExecutionMode::Full => None,
        PipelineExecutionMode::FromConceptImage {
            existing_run_dir, ..
        }
        | PipelineExecutionMode::FromModel3D {
            existing_run_dir, ..
        } => existing_run_dir.clone(),
    };

    if let Some(existing_dir) = reuse_candidate
        && existing_dir.is_dir()
    {
        let manifest_path = existing_dir.join(MANIFEST_FILENAME);
        let mut manifest = if let Ok(mut loaded) = RunManifest::load_from_file(&manifest_path) {
            if !job.raw_prompt.trim().is_empty() {
                loaded.raw_prompt = job.raw_prompt.clone();
            }
            if !job.refined_prompt.trim().is_empty() {
                loaded.refined_prompt = job.refined_prompt.clone();
            }
            loaded.view_side = job.config.view_side;
            loaded.frame_size = job.config.frame_size;
            loaded.completed = false;
            loaded
        } else {
            let run_id = existing_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("rerun")
                .to_string();
            RunManifest::new(
                run_id,
                job.raw_prompt.clone(),
                job.refined_prompt.clone(),
                &job.config,
            )
        };
        manifest.save_to_dir(&existing_dir)?;
        return Ok((existing_dir, manifest));
    }

    let output_root = expand_tilde(&job.config.output_dir);
    fs::create_dir_all(&output_root).map_err(|e| {
        format!(
            "Failed to create output root directory '{}': {e}",
            output_root.display()
        )
    })?;

    let ts = Local::now().format("%Y%m%d_%H%M%S");
    let slug = slugify_prompt(prompt_for_slug, 32);
    let base_run_id = format!("{ts}_{slug}");

    let mut run_id = base_run_id.clone();
    let mut run_dir = output_root.join(&run_id);
    let mut suffix = 2u32;
    while run_dir.exists() {
        run_id = format!("{base_run_id}_{suffix}");
        run_dir = output_root.join(&run_id);
        suffix += 1;
    }

    let mut manifest = RunManifest::new(
        run_id,
        job.raw_prompt.clone(),
        job.refined_prompt.clone(),
        &job.config,
    );
    manifest.save_to_dir(&run_dir)?;
    Ok((run_dir, manifest))
}

fn ensure_file_in_run_dir(src: &Path, dst: &Path) -> Result<(), String> {
    if !src.is_file() {
        return Err(format!("Source artifact does not exist: '{}'", src.display()));
    }
    if paths_refer_to_same_file(src, dst) {
        return Ok(());
    }
    fs::copy(src, dst).map_err(|e| {
        format!(
            "Failed to copy '{}' -> '{}': {e}",
            src.display(),
            dst.display()
        )
    })?;
    Ok(())
}

fn paths_refer_to_same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    if let (Ok(ca), Ok(cb)) = (fs::canonicalize(a), fs::canonicalize(b)) {
        return ca == cb;
    }
    false
}

/// Spawns `cmd` inheriting all parent ROCm/HSA env vars + `PYTHONUNBUFFERED=1`, streaming
/// `stdout` and `stderr` lines to `tx`, and immediately killing `child` if `cancel` is triggered.
fn run_streaming_command(
    mut cmd: Command,
    stage_label: &str,
    cancel: &PipelineCancelHandle,
    tx: &Sender<AppEvent>,
    on_event: &Arc<dyn Fn() + Send + Sync>,
) -> Result<(), StageError> {
    if cancel.is_cancelled() {
        return Err(StageError::Cancelled);
    }

    cmd.env("PYTHONUNBUFFERED", "1")
        .env("SAFETENSORS_FAST_GPU", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd
        .spawn()
        .map_err(|e| StageError::Failed(format!("Failed to launch {stage_label}: {e}")))?;

    let tail_lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let stdout_handle = child.stdout.take().map(|stdout| {
        let tx_out = tx.clone();
        let cancel_out = cancel.clone();
        let tail_out = Arc::clone(&tail_lines);
        thread::spawn(move || {
            stream_pipe_lines(stdout, false, &tx_out, &cancel_out, &tail_out);
            cancel_out.notify_pipe_closed();
        })
    });

    let stderr_handle = child.stderr.take().map(|stderr| {
        let tx_err = tx.clone();
        let cancel_err = cancel.clone();
        let tail_err = Arc::clone(&tail_lines);
        thread::spawn(move || {
            stream_pipe_lines(stderr, true, &tx_err, &cancel_err, &tail_err);
            cancel_err.notify_pipe_closed();
        })
    });

    let status = loop {
        if cancel.is_cancelled() {
            kill_child_process_tree(&mut child);
            let _ = child.wait();
            if let Some(h) = stdout_handle {
                let _ = h.join();
            }
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            on_event();
            return Err(StageError::Cancelled);
        }

        match child.try_wait() {
            Ok(Some(exit_status)) => break exit_status,
            Ok(None) => {
                on_event();
                let cancelled_now = cancel.wait_briefly(Duration::from_millis(30));
                if cancelled_now {
                    kill_child_process_tree(&mut child);
                    let _ = child.wait();
                    if let Some(h) = stdout_handle {
                        let _ = h.join();
                    }
                    if let Some(h) = stderr_handle {
                        let _ = h.join();
                    }
                    on_event();
                    return Err(StageError::Cancelled);
                }
            }
            Err(e) => {
                kill_child_process_tree(&mut child);
                return Err(StageError::Failed(format!(
                    "Error waiting for {stage_label}: {e}"
                )));
            }
        }
    };

    if let Some(h) = stdout_handle {
        let _ = h.join();
    }
    if let Some(h) = stderr_handle {
        let _ = h.join();
    }
    on_event();

    if status.success() {
        Ok(())
    } else {
        let code_desc = status
            .code()
            .map(|c| format!("exit code {c}"))
            .unwrap_or_else(|| "terminated by signal".to_string());
        let summary = tail_lines
            .lock()
            .ok()
            .and_then(|lines| {
                if lines.is_empty() {
                    None
                } else {
                    let start = lines.len().saturating_sub(4);
                    Some(lines[start..].join(" | "))
                }
            })
            .unwrap_or_else(|| "no console output captured".to_string());

        Err(StageError::Failed(format!(
            "{stage_label} failed ({code_desc}): {summary}"
        )))
    }
}

/// Terminates both the spawned child process and any nested grandchildren inside its OS process group.
fn kill_child_process_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        const SIGKILL: i32 = 9;
        let pgid = child.id() as i32;
        if pgid > 1 {
            // Negative PID signals every process in the child's process group (`killpg`).
            unsafe {
                let _ = kill(-pgid, SIGKILL);
            }
        }
    }
    let _ = child.kill();
}

fn stream_pipe_lines<R: std::io::Read>(
    reader: R,
    is_stderr: bool,
    tx: &Sender<AppEvent>,
    cancel: &PipelineCancelHandle,
    tail_lines: &Arc<Mutex<Vec<String>>>,
) {
    read_progress_and_lines(reader, |segment| match segment {
        StreamSegment::Progress(metrics) => {
            let _ = tx.send(AppEvent::StageProgress(metrics));
            // Wake main wait loop briefly so `on_event()` repaints the progress bar immediately
            cancel.notify_pipe_closed();
        }
        StreamSegment::Line(cleaned) => {
            if !is_verbose_blender_render_noise(&cleaned) {
                let level = classify_log_line(&cleaned, is_stderr);
                let display = strip_redundant_log_prefix(&cleaned).to_string();
                let _ = tx.send(AppEvent::Log(level, display));
                cancel.notify_pipe_closed();
            }

            if let Ok(mut guard) = tail_lines.lock() {
                if guard.len() >= 16 {
                    guard.remove(0);
                }
                guard.push(cleaned);
            }
        }
    });
}

fn is_verbose_blender_render_noise(line: &str) -> bool {
    line.starts_with("Fra:")
        || line.starts_with("Time: ")
        || line.starts_with("Saved: '")
}

fn strip_redundant_log_prefix(line: &str) -> &str {
    for prefix in ["[STAGE]", "[INFO]", "[WARN]"] {
        if let Some(rest) = line.strip_prefix(prefix) {
            return rest.trim_start();
        }
    }
    line
}

fn classify_log_line(line: &str, is_stderr: bool) -> LogLevel {
    if line.starts_with("[STAGE]") {
        return LogLevel::Stage;
    }
    if line.starts_with("[WARN]") {
        return LogLevel::Warn;
    }
    let lower = line.to_ascii_lowercase();
    if lower.starts_with("error:")
        || lower.starts_with("traceback")
        || lower.contains("runtimeerror:")
        || lower.contains("cuda out of memory")
        || lower.contains("hip out of memory")
    {
        return LogLevel::Error;
    }
    if is_stderr && (lower.contains("warning") || lower.starts_with("warn")) {
        return LogLevel::Warn;
    }
    LogLevel::Info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slugify_prompt_sanitizes_cleanly() {
        assert_eq!(
            slugify_prompt("Cute Stylized Monkey Warrior (Hanuman)!!", 28),
            "cute_stylized_monkey_warrior"
        );
        assert_eq!(slugify_prompt("   ???   ", 24), "character");
    }

    #[test]
    fn test_run_manifest_roundtrip() {
        let tmp = std::env::temp_dir().join("assetwright_manifest_unit_test");
        let _ = fs::remove_dir_all(&tmp);
        let cfg = AppConfig::default();
        let mut m = RunManifest::new(
            "20261115_183000_samurai_frog".to_string(),
            "samurai frog".to_string(),
            "armored cybernetic samurai frog".to_string(),
            &cfg,
        );
        m.concept_rgba_png = Some(CONCEPT_RGBA_FILENAME.to_string());
        m.stage1_secs = Some(14.5);

        let path = m.save_to_dir(&tmp).expect("save manifest");
        let loaded = RunManifest::load_from_file(&path).expect("load manifest");
        assert_eq!(loaded.run_id, "20261115_183000_samurai_frog");
        assert_eq!(loaded.concept_rgba_png.as_deref(), Some("character_rgba.png"));
        assert_eq!(loaded.stage1_secs, Some(14.5));

        let _ = fs::remove_dir_all(&tmp);
    }
}
