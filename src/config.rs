//! Persistent application configuration (`config.json`) and binary/venv path resolution.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::assets::AssetKind;
use crate::isolate::IsolationBackend;
use crate::postprocess::PixelArtConfig;

/// Default filename for persisted workspace settings.
pub const DEFAULT_CONFIG_FILE: &str = "config.json";

/// Maximum number of MRU project folders remembered in `config.json`.
pub const MAX_RECENT_PROJECTS: usize = 12;

/// Errors that can occur when reading or saving [`AppConfig`].
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error accessing config file: {0}")]
    Io(#[from] std::io::Error),
    #[error("Failed to parse or serialize JSON config: {0}")]
    Json(#[from] serde_json::Error),
}

/// Camera side used by headless Blender when rendering orthographic character spritesheets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ViewSide {
    #[default]
    Left,
    Right,
}

impl ViewSide {
    /// CLI token passed to `scripts/blender_3d_to_spritesheet.py`.
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::Left => "LEFT",
            Self::Right => "RIGHT",
        }
    }

    /// Human-readable UI label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Left (Facing Right)",
            Self::Right => "Right (Facing Left)",
        }
    }
}

/// Multi-angle orthographic camera rigs supported by Stage 3 Blender baking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CameraMode {
    #[default]
    Side,
    TopDown4,
    Iso4,
    Iso8,
}

impl CameraMode {
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::Side => "side",
            Self::TopDown4 => "topdown4",
            Self::Iso4 => "iso4",
            Self::Iso8 => "iso8",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Side => "Side-Scroller (2D)",
            Self::TopDown4 => "Top-Down RPG (4-Dir)",
            Self::Iso4 => "Isometric (4-Dir)",
            Self::Iso8 => "Isometric (8-Dir)",
        }
    }
}

pub fn default_animations_csv() -> String {
    "walk,idle,action".to_string()
}

/// Validation result for an external binary path (`python` venv or `blender`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryStatus {
    /// Resolved to an existing executable file on disk.
    Valid(PathBuf),
    /// Path string is empty.
    Empty,
    /// Path or command name could not be located.
    NotFound(String),
}

impl BinaryStatus {
    pub fn is_valid(&self) -> bool {
        matches!(self, Self::Valid(_))
    }

    pub fn resolved_path(&self) -> Option<&Path> {
        match self {
            Self::Valid(p) => Some(p.as_path()),
            _ => None,
        }
    }
}

/// Persistent settings for local LLM, Python venv, Blender, and generation parameters.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AppConfig {
    /// Whether the UI uses Dark Mode (`true`) or Light Mode (`false`).
    pub dark_mode: bool,
    /// Path to the Python venv directory (e.g. `~/.venv`) or interpreter (`.../bin/python`).
    /// Displayed directly on the main UI sidebar for quick editing.
    pub python_venv_path: String,
    /// Optional separate Python venv/interpreter for `Hunyuan3D-2` (if empty, uses `python_venv_path`).
    pub hunyuan_python_override: String,
    /// Path or command name for the Blender executable (`>= 4.0`).
    pub blender_bin: String,
    /// Base URL for the OpenAI-compatible localhost LLM server (e.g. LM Studio).
    pub llm_base_url: String,
    /// Optional explicit model identifier; when empty, auto-detects from `GET /v1/models`.
    pub llm_model: String,
    /// HTTP request timeout in seconds for local LLM calls.
    pub llm_timeout_secs: u64,
    /// HuggingFace / local model ID for FLUX.2 image generation.
    pub flux_model_id: String,
    /// Root output directory where per-run asset folders are written.
    pub output_dir: String,
    /// Deterministic RNG seed for image generation.
    pub seed: u64,
    /// Number of diffusion inference steps.
    pub inference_steps: u32,
    /// Classifier-free guidance scale for FLUX.2.
    pub guidance_scale: f32,
    /// Active asset pipeline category (`HumanoidCharacter`, `CreatureMonster`, `Prop3D`, `ItemIcon2D`, etc.).
    pub asset_kind: AssetKind,
    /// Orthographic camera side for Blender spritesheet rendering.
    pub view_side: ViewSide,
    /// Multi-angle camera projection mode (`side`, `topdown4`, `iso4`, `iso8`).
    pub camera_mode: CameraMode,
    /// Comma-separated animation clips to bake (`walk,idle,action,run,slash,...`).
    pub animations_csv: String,
    /// Apply quantized toon/cel shading bands in Blender.
    pub cel_shade: bool,
    /// Render a companion camera-space 2D normal-map spritesheet for dynamic 2D lighting.
    pub emit_normal_map: bool,
    /// Optional pure-Rust pixel-art quantization, palette snapping, and `1px` outline post-pass.
    pub pixel_art: PixelArtConfig,
    /// Per-frame square pixel resolution (`width = height`) in Blender.
    pub frame_size: u32,
    /// Keep `FLUX.2`, `BiRefNet`, and `Hunyuan3D-2` resident in VRAM via `scripts/worker_daemon.py`.
    pub keep_models_warm: bool,
    /// Seconds of inactivity before the warm daemon auto-unloads cached VRAM weights (`0` = never).
    pub warm_idle_unload_secs: u64,
    /// Stage 1 foreground isolation backend (`PythonBiRefNet` vs. `NativeRustStudioFlood`).
    pub isolation_backend: IsolationBackend,
    /// Last opened project directory path (auto-reopened on launch when non-empty and valid).
    pub last_opened_project: String,
    /// Most-recently-used project directory paths on this machine.
    pub recent_projects: Vec<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            dark_mode: true,
            python_venv_path: detect_default_python(),
            hunyuan_python_override: String::new(),
            blender_bin: detect_default_blender(),
            llm_base_url: "http://127.0.0.1:1234/v1".to_string(),
            llm_model: String::new(),
            llm_timeout_secs: 120,
            flux_model_id: "diffusers/FLUX.2-dev-bnb-4bit".to_string(),
            output_dir: "generated_assets".to_string(),
            seed: 42,
            inference_steps: 28,
            guidance_scale: 4.0,
            asset_kind: AssetKind::HumanoidCharacter,
            view_side: ViewSide::Left,
            camera_mode: CameraMode::Side,
            animations_csv: default_animations_csv(),
            cel_shade: false,
            emit_normal_map: false,
            pixel_art: PixelArtConfig::default(),
            frame_size: 256,
            keep_models_warm: false,
            warm_idle_unload_secs: 300,
            isolation_backend: IsolationBackend::PythonBiRefNet,
            last_opened_project: String::new(),
            recent_projects: Vec::new(),
        }
    }
}

fn detect_default_python() -> String {
    if let Ok(venv) = env::var("VIRTUAL_ENV") {
        let candidate = PathBuf::from(venv).join("bin").join("python");
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    let local_venv = PathBuf::from(".venv/bin/python");
    if local_venv.is_file() {
        return local_venv.to_string_lossy().into_owned();
    }
    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        let home_venv = home.join(".venv/bin/python");
        if home_venv.is_file() {
            return home_venv.to_string_lossy().into_owned();
        }
    }
    "python3".to_string()
}

fn detect_default_blender() -> String {
    if resolve_binary("blender").is_valid() {
        return "blender".to_string();
    }
    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        let apps_dir = home.join("apps");
        if let Ok(entries) = fs::read_dir(&apps_dir) {
            let mut candidates: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("blender"))
                })
                .map(|p| if p.is_dir() { p.join("blender") } else { p })
                .filter(|p| p.is_file())
                .collect();
            candidates.sort();
            if let Some(best) = candidates.pop() {
                return best.to_string_lossy().into_owned();
            }
        }
    }
    "blender".to_string()
}

impl AppConfig {
    /// Load configuration from `path` if it exists and parses cleanly, or fall back to [`Self::default`].
    pub fn load_or_default(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        match fs::read_to_string(path) {
            Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    /// Persist configuration as formatted JSON to `path`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let serialized = serde_json::to_string_pretty(self)?;
        fs::write(path, serialized)?;
        Ok(())
    }

    /// Effective resolved Python interpreter path for Stage 1 (FLUX.2 + BiRefNet).
    pub fn effective_image_python(&self) -> PathBuf {
        match resolve_python_path(&self.python_venv_path) {
            BinaryStatus::Valid(p) => p,
            _ => expand_tilde(self.python_venv_path.trim()),
        }
    }

    /// Effective resolved Python interpreter path for Stage 2 (Hunyuan3D-2).
    pub fn effective_hunyuan_python(&self) -> PathBuf {
        let override_trimmed = self.hunyuan_python_override.trim();
        if override_trimmed.is_empty() {
            self.effective_image_python()
        } else {
            match resolve_python_path(override_trimmed) {
                BinaryStatus::Valid(p) => p,
                _ => expand_tilde(override_trimmed),
            }
        }
    }

    /// Effective resolved Blender executable path for Stage 3.
    pub fn effective_blender_bin(&self) -> PathBuf {
        match self.validate_blender_path() {
            BinaryStatus::Valid(p) => p,
            _ => expand_tilde(self.blender_bin.trim()),
        }
    }

    /// Validate `python_venv_path` (accepts either a venv root directory like `~/.venv`
    /// or a direct interpreter file like `/path/to/.venv/bin/python`).
    pub fn validate_python_path(&self) -> BinaryStatus {
        resolve_python_path(&self.python_venv_path)
    }

    /// Validate `blender_bin` on disk, inside a directory, or via `PATH`.
    pub fn validate_blender_path(&self) -> BinaryStatus {
        let trimmed = self.blender_bin.trim();
        if trimmed.is_empty() {
            return BinaryStatus::Empty;
        }
        let expanded = expand_tilde(trimmed);
        if expanded.is_dir() {
            let inside = expanded.join("blender");
            if inside.is_file() {
                return BinaryStatus::Valid(inside);
            }
        }
        resolve_binary_expanded(trimmed, &expanded)
    }

    /// Records `project_dir` as the active project and moves it to the top of `recent_projects`.
    pub fn record_recent_project(&mut self, project_dir: &Path) {
        let canonical = fs::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf());
        let path_str = canonical.to_string_lossy().into_owned();
        self.last_opened_project = path_str.clone();
        self.recent_projects.retain(|existing| existing != &path_str);
        self.recent_projects.insert(0, path_str);
        if self.recent_projects.len() > MAX_RECENT_PROJECTS {
            self.recent_projects.truncate(MAX_RECENT_PROJECTS);
        }
    }

    /// Clears `last_opened_project` (e.g. when the user closes a project to return to Scratch Mode).
    pub fn clear_active_project(&mut self) {
        self.last_opened_project.clear();
    }

    /// Returns existing project directories from `recent_projects` that still contain `assetwright.json`.
    pub fn existing_recent_projects(&self) -> Vec<PathBuf> {
        self.recent_projects
            .iter()
            .map(|raw| expand_tilde(raw))
            .filter(|dir| dir.join(crate::project::PROJECT_FILE_NAME).is_file())
            .collect()
    }
}

/// Expands a leading `~` or `~/` using the `HOME` environment variable.
pub fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~"
        && let Some(home) = env::var_os("HOME")
    {
        return PathBuf::from(home);
    }
    if let Some(rest) = trimmed.strip_prefix("~/")
        && let Some(home) = env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(trimmed)
}

/// Resolves a Python virtual environment directory (`<venv>/bin/python`), explicit file path, or `PATH` command.
pub fn resolve_python_path(raw: &str) -> BinaryStatus {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return BinaryStatus::Empty;
    }

    let expanded = expand_tilde(trimmed);
    if expanded.is_dir() {
        for rel in ["bin/python", "bin/python3", "python", "python3"] {
            let candidate = expanded.join(rel);
            if candidate.is_file() {
                return BinaryStatus::Valid(candidate);
            }
        }
        return BinaryStatus::NotFound(format!("{} (no bin/python found)", expanded.display()));
    }

    resolve_binary_expanded(trimmed, &expanded)
}

/// Resolves an explicit file path or bare executable name via the `PATH` environment variable.
pub fn resolve_binary(raw: &str) -> BinaryStatus {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return BinaryStatus::Empty;
    }
    let expanded = expand_tilde(trimmed);
    resolve_binary_expanded(trimmed, &expanded)
}

fn resolve_binary_expanded(raw_trimmed: &str, expanded: &Path) -> BinaryStatus {
    if raw_trimmed.contains('/') || raw_trimmed.contains('\\') || raw_trimmed.starts_with('~') {
        return if expanded.is_file() {
            BinaryStatus::Valid(expanded.to_path_buf())
        } else {
            BinaryStatus::NotFound(expanded.display().to_string())
        };
    }

    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let full = dir.join(raw_trimmed);
            if full.is_file() {
                return BinaryStatus::Valid(full);
            }
        }
    }

    BinaryStatus::NotFound(raw_trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_roundtrip_and_partial_json_defaults() {
        let dir = std::env::temp_dir().join("assetwright_cfg_test");
        let _ = fs::create_dir_all(&dir);
        let cfg_path = dir.join("config.json");

        let mut cfg = AppConfig::default();
        cfg.python_venv_path = "/opt/rocm-venv/bin/python".to_string();
        cfg.seed = 1337;
        cfg.view_side = ViewSide::Right;
        cfg.save(&cfg_path).expect("save config");

        let loaded = AppConfig::load_or_default(&cfg_path);
        assert_eq!(loaded, cfg);
        assert_eq!(
            loaded.effective_hunyuan_python(),
            PathBuf::from("/opt/rocm-venv/bin/python")
        );

        let partial_path = dir.join("partial.json");
        fs::write(&partial_path, r#"{"python_venv_path": "/my/venv/bin/python"}"#)
            .expect("write partial");
        let partial = AppConfig::load_or_default(&partial_path);
        assert_eq!(partial.python_venv_path, "/my/venv/bin/python");
        assert_eq!(partial.inference_steps, 28);
        assert_eq!(partial.frame_size, 256);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_resolve_python_venv_directory_and_tilde() {
        let venv_root = std::env::temp_dir().join("fake_assetwright_venv_test");
        let bin_dir = venv_root.join("bin");
        let _ = fs::create_dir_all(&bin_dir);
        let py_bin = bin_dir.join("python");
        fs::write(&py_bin, b"#!/bin/sh\n").expect("write fake python");

        let status = resolve_python_path(&venv_root.to_string_lossy());
        assert_eq!(status, BinaryStatus::Valid(py_bin.clone()));

        let mut cfg = AppConfig::default();
        cfg.python_venv_path = venv_root.to_string_lossy().into_owned();
        assert_eq!(cfg.effective_image_python(), py_bin);

        let _ = fs::remove_dir_all(&venv_root);
    }
}
