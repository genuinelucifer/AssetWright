//! Persistent application configuration (`config.json`) and binary path validation.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default filename for persisted workspace settings.
pub const DEFAULT_CONFIG_FILE: &str = "config.json";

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

/// Validation result for an external binary path (`python` venv or `blender`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryStatus {
    /// Resolved to an existing file on disk.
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
}

/// Persistent settings for local LLM, Python venv, Blender, and generation parameters.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AppConfig {
    /// Whether the UI uses Dark Mode (`true`) or Light Mode (`false`).
    pub dark_mode: bool,
    /// Path to the Python interpreter inside the target virtual environment.
    /// Displayed directly on the main UI sidebar for quick editing.
    pub python_venv_path: String,
    /// Optional separate Python interpreter for `Hunyuan3D-2` (if empty, uses `python_venv_path`).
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
    /// Orthographic camera side for Blender spritesheet rendering.
    pub view_side: ViewSide,
    /// Per-frame square pixel resolution (`width = height`) in Blender.
    pub frame_size: u32,
}

impl Default for AppConfig {
    fn default() -> Self {
        let default_python = env::var("VIRTUAL_ENV")
            .ok()
            .map(|venv| PathBuf::from(venv).join("bin").join("python"))
            .filter(|p| p.is_file())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "python3".to_string());

        Self {
            dark_mode: true,
            python_venv_path: default_python,
            hunyuan_python_override: String::new(),
            blender_bin: "blender".to_string(),
            llm_base_url: "http://localhost:1234/v1".to_string(),
            llm_model: String::new(),
            llm_timeout_secs: 120,
            flux_model_id: "diffusers/FLUX.2-dev-bnb-4bit".to_string(),
            output_dir: "generated_assets".to_string(),
            seed: 42,
            inference_steps: 28,
            guidance_scale: 4.0,
            view_side: ViewSide::Left,
            frame_size: 256,
        }
    }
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

    /// Effective Python interpreter for Stage 1 (FLUX.2 + BiRefNet).
    pub fn effective_image_python(&self) -> &str {
        self.python_venv_path.trim()
    }

    /// Effective Python interpreter for Stage 2 (Hunyuan3D-2).
    pub fn effective_hunyuan_python(&self) -> &str {
        let override_trimmed = self.hunyuan_python_override.trim();
        if override_trimmed.is_empty() {
            self.effective_image_python()
        } else {
            override_trimmed
        }
    }

    /// Validate `python_venv_path` on disk or via `PATH`.
    pub fn validate_python_path(&self) -> BinaryStatus {
        resolve_binary(&self.python_venv_path)
    }

    /// Validate `blender_bin` on disk or via `PATH`.
    pub fn validate_blender_path(&self) -> BinaryStatus {
        resolve_binary(&self.blender_bin)
    }
}

/// Resolves an explicit file path or bare executable name via the `PATH` environment variable.
pub fn resolve_binary(raw: &str) -> BinaryStatus {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return BinaryStatus::Empty;
    }

    let candidate = Path::new(trimmed);
    if trimmed.contains('/') || trimmed.contains('\\') {
        return if candidate.is_file() {
            BinaryStatus::Valid(candidate.to_path_buf())
        } else {
            BinaryStatus::NotFound(trimmed.to_string())
        };
    }

    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let full = dir.join(trimmed);
            if full.is_file() {
                return BinaryStatus::Valid(full);
            }
        }
    }

    BinaryStatus::NotFound(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_roundtrip_and_partial_json_defaults() {
        let dir = std::env::temp_dir().join("game_asset_gen_cfg_test");
        let _ = fs::create_dir_all(&dir);
        let cfg_path = dir.join("config.json");

        let mut cfg = AppConfig::default();
        cfg.python_venv_path = "/opt/rocm-venv/bin/python".to_string();
        cfg.seed = 1337;
        cfg.view_side = ViewSide::Right;
        cfg.save(&cfg_path).expect("save config");

        let loaded = AppConfig::load_or_default(&cfg_path);
        assert_eq!(loaded, cfg);
        assert_eq!(loaded.effective_hunyuan_python(), "/opt/rocm-venv/bin/python");

        loaded_override_check(&dir);
        let _ = fs::remove_dir_all(&dir);
    }

    fn loaded_override_check(dir: &Path) {
        let partial_path = dir.join("partial.json");
        fs::write(&partial_path, r#"{"python_venv_path": "/my/venv/bin/python"}"#)
            .expect("write partial");
        let partial = AppConfig::load_or_default(&partial_path);
        assert_eq!(partial.python_venv_path, "/my/venv/bin/python");
        assert_eq!(partial.inference_steps, 28);
        assert_eq!(partial.frame_size, 256);
    }

    #[test]
    fn test_resolve_binary_validation() {
        assert_eq!(resolve_binary("   "), BinaryStatus::Empty);
        assert!(matches!(
            resolve_binary("/nonexistent/venv/bin/python"),
            BinaryStatus::NotFound(_)
        ));
        assert!(resolve_binary("sh").is_valid());
    }
}
