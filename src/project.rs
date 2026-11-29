//! Portable "1 Folder + 1 Config File" (`assetwright.json`) project workspace management.
//!
//! A project lives inside a single root directory containing `assetwright.json` and an `assets/`
//! subdirectory. Every path persisted inside `assetwright.json` is strictly relative to the project
//! root (using `/` separators) with zero machine-specific paths, allowing project folders to be
//! moved across drives, shared, or committed directly to Git.

use std::fs;
use std::path::{Component, Path, PathBuf};

use chrono::Local;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::art_director::{AestheticPreset, AssetPackPlan, StyleBible};
use crate::assets::AssetKind;
use crate::config::{AppConfig, CameraMode, ViewSide, default_animations_csv};
use crate::pipeline::{
    CONCEPT_RAW_FILENAME, CONCEPT_RGBA_FILENAME, FRAMES_DIRNAME, MANIFEST_FILENAME,
    MODEL_GLB_FILENAME, NORMAL_SPRITESHEET_FILENAME, RunManifest, SPRITESHEET_FILENAME,
    SPRITESHEET_META_FILENAME, slugify_prompt,
};
use crate::postprocess::PixelArtConfig;
use crate::state::SpritesheetMeta;
use crate::ui::viewports::ViewportSettings;

/// Canonical single project configuration filename at the root of every project directory.
pub const PROJECT_FILE_NAME: &str = "assetwright.json";

/// Subdirectory inside a project root where per-asset artifact folders live.
pub const PROJECT_ASSETS_DIR: &str = "assets";

/// Current schema version for `assetwright.json`.
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

/// Errors returned while creating, opening, saving, or mutating a [`ProjectWorkspace`].
#[derive(Debug, Error)]
pub enum ProjectError {
    #[error("I/O error accessing project workspace: {0}")]
    Io(#[from] std::io::Error),
    #[error("Failed to parse or serialize '{PROJECT_FILE_NAME}': {0}")]
    Json(#[from] serde_json::Error),
    #[error("Project config not found at '{0}'")]
    NotFound(PathBuf),
    #[error("Unsafe or invalid relative path inside project: '{0}'")]
    UnsafeRelativePath(String),
    #[error("Asset '{0}' not found in project")]
    AssetNotFound(String),
    #[error("Invalid project error: {0}")]
    Invalid(String),
}

/// Portable project-level generation defaults stored inside `assetwright.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProjectDefaults {
    pub flux_model_id: String,
    pub inference_steps: u32,
    pub guidance_scale: f32,
    pub view_side: ViewSide,
    pub camera_mode: CameraMode,
    pub animations_csv: String,
    pub cel_shade: bool,
    pub emit_normal_map: bool,
    pub pixel_art: PixelArtConfig,
    pub frame_size: u32,
}

impl Default for ProjectDefaults {
    fn default() -> Self {
        let app_default = AppConfig::default();
        Self {
            flux_model_id: app_default.flux_model_id,
            inference_steps: app_default.inference_steps,
            guidance_scale: app_default.guidance_scale,
            view_side: app_default.view_side,
            camera_mode: app_default.camera_mode,
            animations_csv: app_default.animations_csv,
            cel_shade: app_default.cel_shade,
            emit_normal_map: app_default.emit_normal_map,
            pixel_art: app_default.pixel_art,
            frame_size: app_default.frame_size,
        }
    }
}

impl ProjectDefaults {
    pub fn from_app_config(cfg: &AppConfig) -> Self {
        Self {
            flux_model_id: cfg.flux_model_id.clone(),
            inference_steps: cfg.inference_steps,
            guidance_scale: cfg.guidance_scale,
            view_side: cfg.view_side,
            camera_mode: cfg.camera_mode,
            animations_csv: cfg.animations_csv.clone(),
            cel_shade: cfg.cel_shade,
            emit_normal_map: cfg.emit_normal_map,
            pixel_art: cfg.pixel_art.clone(),
            frame_size: cfg.frame_size,
        }
    }
}

/// UI continuity state saved in `assetwright.json` so reopening a project restores the exact session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProjectSessionState {
    pub active_asset_id: Option<String>,
    pub concept_checkerboard: bool,
    pub spritesheet_checkerboard: bool,
    pub spritesheet_show_grid: bool,
    pub spritesheet_pixel_crisp: bool,
}

impl Default for ProjectSessionState {
    fn default() -> Self {
        let vp = ViewportSettings::default();
        Self {
            active_asset_id: None,
            concept_checkerboard: vp.concept_checkerboard,
            spritesheet_checkerboard: vp.spritesheet_checkerboard,
            spritesheet_show_grid: vp.spritesheet_show_grid,
            spritesheet_pixel_crisp: vp.spritesheet_pixel_crisp,
        }
    }
}

impl ProjectSessionState {
    pub fn apply_to_viewports(&self, vp: &mut ViewportSettings) {
        vp.concept_checkerboard = self.concept_checkerboard;
        vp.spritesheet_checkerboard = self.spritesheet_checkerboard;
        vp.spritesheet_show_grid = self.spritesheet_show_grid;
        vp.spritesheet_pixel_crisp = self.spritesheet_pixel_crisp;
    }

    pub fn capture_from_viewports(&mut self, vp: &ViewportSettings) {
        self.concept_checkerboard = vp.concept_checkerboard;
        self.spritesheet_checkerboard = vp.spritesheet_checkerboard;
        self.spritesheet_show_grid = vp.spritesheet_show_grid;
        self.spritesheet_pixel_crisp = vp.spritesheet_pixel_crisp;
    }
}

/// Metadata, prompts, parameters, and relative artifact paths for one asset inside a project.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProjectAssetEntry {
    pub id: String,
    pub name: String,
    pub asset_kind: AssetKind,
    pub created_at: String,
    pub updated_at: String,
    pub raw_prompt: String,
    pub refined_prompt: String,
    pub flux_model_id: String,
    pub seed: u64,
    pub inference_steps: u32,
    pub guidance_scale: f32,
    pub view_side: ViewSide,
    pub camera_mode: CameraMode,
    pub animations_csv: String,
    pub cel_shade: bool,
    pub emit_normal_map: bool,
    pub pixel_art: PixelArtConfig,
    pub frame_size: u32,
    /// Relative directory inside the project root (e.g. `"assets/hero_warrior"`).
    pub rel_dir: String,
    /// Relative paths from project root (always `/` normalized).
    pub concept_raw_png: Option<String>,
    pub concept_rgba_png: Option<String>,
    pub model_glb: Option<String>,
    pub spritesheet_png: Option<String>,
    pub normal_spritesheet_png: Option<String>,
    pub spritesheet_meta: Option<SpritesheetMeta>,
    pub stage1_secs: Option<f32>,
    pub stage2_secs: Option<f32>,
    pub stage3_secs: Option<f32>,
    pub completed: bool,
}

impl Default for ProjectAssetEntry {
    fn default() -> Self {
        let now = Local::now().to_rfc3339();
        let def = ProjectDefaults::default();
        Self {
            id: "main_character".to_string(),
            name: "Main Character".to_string(),
            asset_kind: AssetKind::HumanoidCharacter,
            created_at: now.clone(),
            updated_at: now,
            raw_prompt: String::new(),
            refined_prompt: String::new(),
            flux_model_id: def.flux_model_id,
            seed: 42,
            inference_steps: def.inference_steps,
            guidance_scale: def.guidance_scale,
            view_side: def.view_side,
            camera_mode: def.camera_mode,
            animations_csv: default_animations_csv(),
            cel_shade: def.cel_shade,
            emit_normal_map: def.emit_normal_map,
            pixel_art: def.pixel_art,
            frame_size: def.frame_size,
            rel_dir: format!("{PROJECT_ASSETS_DIR}/main_character"),
            concept_raw_png: None,
            concept_rgba_png: None,
            model_glb: None,
            spritesheet_png: None,
            normal_spritesheet_png: None,
            spritesheet_meta: None,
            stage1_secs: None,
            stage2_secs: None,
            stage3_secs: None,
            completed: false,
        }
    }
}

impl ProjectAssetEntry {
    pub fn new(id: String, name: String, defaults: &ProjectDefaults, seed: u64) -> Self {
        let now = Local::now().to_rfc3339();
        let rel_dir = format!("{PROJECT_ASSETS_DIR}/{id}");
        Self {
            id,
            name,
            asset_kind: AssetKind::HumanoidCharacter,
            created_at: now.clone(),
            updated_at: now,
            raw_prompt: String::new(),
            refined_prompt: String::new(),
            flux_model_id: defaults.flux_model_id.clone(),
            seed,
            inference_steps: defaults.inference_steps,
            guidance_scale: defaults.guidance_scale,
            view_side: defaults.view_side,
            camera_mode: defaults.camera_mode,
            animations_csv: defaults.animations_csv.clone(),
            cel_shade: defaults.cel_shade,
            emit_normal_map: defaults.emit_normal_map,
            pixel_art: defaults.pixel_art.clone(),
            frame_size: defaults.frame_size,
            rel_dir,
            concept_raw_png: None,
            concept_rgba_png: None,
            model_glb: None,
            spritesheet_png: None,
            normal_spritesheet_png: None,
            spritesheet_meta: None,
            stage1_secs: None,
            stage2_secs: None,
            stage3_secs: None,
            completed: false,
        }
    }

    /// Compact stage badge string for the Project Assets sidebar list.
    pub fn status_badge(&self) -> &'static str {
        if self.completed || self.spritesheet_png.is_some() {
            "√ 2D•3D•Sheet"
        } else if self.model_glb.is_some() {
            "◑ 2D•3D"
        } else if self.concept_rgba_png.is_some() {
            "◔ 2D"
        } else {
            "○ Draft"
        }
    }
}

/// Root JSON document stored in `<project_dir>/assetwright.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProjectConfig {
    pub schema_version: u32,
    pub project_name: String,
    pub created_at: String,
    pub updated_at: String,
    pub notes: String,
    pub game_concept: String,
    pub style_bible: StyleBible,
    pub defaults: ProjectDefaults,
    pub session: ProjectSessionState,
    pub assets: Vec<ProjectAssetEntry>,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        let now = Local::now().to_rfc3339();
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            project_name: "Untitled Project".to_string(),
            created_at: now.clone(),
            updated_at: now,
            notes: String::new(),
            game_concept: String::new(),
            style_bible: StyleBible::default(),
            defaults: ProjectDefaults::default(),
            session: ProjectSessionState::default(),
            assets: Vec::new(),
        }
    }
}

/// Active open project workspace pairing the root folder on disk with its [`ProjectConfig`].
#[derive(Debug, Clone)]
pub struct ProjectWorkspace {
    root_dir: PathBuf,
    config: ProjectConfig,
}

impl ProjectWorkspace {
    /// Creates a brand-new project inside `parent_dir/<project_slug>/` (or directly inside
    /// `target_dir` via [`Self::init_in_dir`]), initializes `assets/`, creates an initial
    /// `"Main Character"` asset entry, and writes `assetwright.json` atomically.
    pub fn create_in_parent(
        parent_dir: impl AsRef<Path>,
        project_name: &str,
        app_cfg: &AppConfig,
    ) -> Result<Self, ProjectError> {
        let trimmed = project_name.trim();
        if trimmed.is_empty() {
            return Err(ProjectError::Invalid(
                "Project name must not be empty.".to_string(),
            ));
        }
        let slug = slugify_project_identifier(trimmed, "new_project");
        let project_dir = parent_dir.as_ref().join(slug);
        Self::init_in_dir(project_dir, trimmed, app_cfg)
    }

    /// Initializes a project directly inside `project_dir` (`<project_dir>/assetwright.json`).
    pub fn init_in_dir(
        project_dir: impl AsRef<Path>,
        project_name: &str,
        app_cfg: &AppConfig,
    ) -> Result<Self, ProjectError> {
        let root_dir = project_dir.as_ref().to_path_buf();
        let trimmed_name = if project_name.trim().is_empty() {
            root_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Untitled Project")
        } else {
            project_name.trim()
        };

        fs::create_dir_all(root_dir.join(PROJECT_ASSETS_DIR))?;

        let now = Local::now().to_rfc3339();
        let defaults = ProjectDefaults::from_app_config(app_cfg);
        let starter_asset = ProjectAssetEntry::new(
            "main_character".to_string(),
            "Main Character".to_string(),
            &defaults,
            app_cfg.seed,
        );
        fs::create_dir_all(root_dir.join(&starter_asset.rel_dir))?;

        let mut session = ProjectSessionState::default();
        session.active_asset_id = Some(starter_asset.id.clone());

        let config = ProjectConfig {
            schema_version: PROJECT_SCHEMA_VERSION,
            project_name: trimmed_name.to_string(),
            created_at: now.clone(),
            updated_at: now,
            notes: String::new(),
            game_concept: String::new(),
            style_bible: StyleBible::default(),
            defaults,
            session,
            assets: vec![starter_asset],
        };

        let mut ws = Self { root_dir, config };
        ws.save_atomic()?;
        Ok(ws)
    }

    /// Opens an existing project from either its directory path or its `assetwright.json` file path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ProjectError> {
        let input = path.as_ref();
        let (root_dir, config_file) = if input.is_file() {
            let parent = input
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (parent, input.to_path_buf())
        } else {
            (input.to_path_buf(), input.join(PROJECT_FILE_NAME))
        };

        if !config_file.is_file() {
            return Err(ProjectError::NotFound(config_file));
        }

        let raw = fs::read_to_string(&config_file)?;
        let mut config: ProjectConfig = serde_json::from_str(&raw)?;

        // Validate all relative paths in the loaded asset registry so untrusted project files
        // can never traverse outside `root_dir`.
        for asset in &config.assets {
            validate_safe_relative_path(&asset.rel_dir)?;
            for opt_rel in [
                &asset.concept_raw_png,
                &asset.concept_rgba_png,
                &asset.model_glb,
                &asset.spritesheet_png,
                &asset.normal_spritesheet_png,
            ]
            .into_iter()
            .flatten()
            {
                validate_safe_relative_path(opt_rel)?;
            }
        }

        fs::create_dir_all(root_dir.join(PROJECT_ASSETS_DIR))?;

        // Ensure active_asset_id points to a valid asset if any exist
        let active_valid = config
            .session
            .active_asset_id
            .as_deref()
            .is_some_and(|id| config.assets.iter().any(|a| a.id == id));
        if !active_valid {
            config.session.active_asset_id = config.assets.first().map(|a| a.id.clone());
        }

        // Reconcile artifacts on disk inside each asset's `rel_dir` in case files were added/restored
        let mut ws = Self { root_dir, config };
        ws.reconcile_assets_from_disk();
        Ok(ws)
    }

    /// Writes `<root_dir>/assetwright.json` atomically via a sibling `.tmp` file rename.
    pub fn save_atomic(&mut self) -> Result<PathBuf, ProjectError> {
        fs::create_dir_all(&self.root_dir)?;
        self.config.updated_at = Local::now().to_rfc3339();
        let final_path = self.config_file_path();
        let tmp_path = self.root_dir.join(format!("{PROJECT_FILE_NAME}.tmp"));

        let serialized = serde_json::to_string_pretty(&self.config)?;
        fs::write(&tmp_path, serialized)?;
        fs::rename(&tmp_path, &final_path)?;
        Ok(final_path)
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn config_file_path(&self) -> PathBuf {
        self.root_dir.join(PROJECT_FILE_NAME)
    }

    pub fn config(&self) -> &ProjectConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut ProjectConfig {
        &mut self.config
    }

    pub fn assets(&self) -> &[ProjectAssetEntry] {
        &self.config.assets
    }

    pub fn active_asset_id(&self) -> Option<&str> {
        self.config.session.active_asset_id.as_deref()
    }

    pub fn active_asset(&self) -> Option<&ProjectAssetEntry> {
        let id = self.config.session.active_asset_id.as_deref()?;
        self.config.assets.iter().find(|a| a.id == id)
    }

    pub fn active_asset_mut(&mut self) -> Option<&mut ProjectAssetEntry> {
        let id = self.config.session.active_asset_id.clone()?;
        self.config.assets.iter_mut().find(|a| a.id == id)
    }

    pub fn asset_by_id(&self, asset_id: &str) -> Option<&ProjectAssetEntry> {
        self.config.assets.iter().find(|a| a.id == asset_id)
    }

    pub fn asset_by_id_mut(&mut self, asset_id: &str) -> Option<&mut ProjectAssetEntry> {
        self.config.assets.iter_mut().find(|a| a.id == asset_id)
    }

    /// Selects `asset_id` as the active session asset.
    pub fn select_asset(&mut self, asset_id: &str) -> bool {
        if self.config.assets.iter().any(|a| a.id == asset_id) {
            self.config.session.active_asset_id = Some(asset_id.to_string());
            true
        } else {
            false
        }
    }

    /// Resolves a portable `/` relative path stored in `assetwright.json` to an absolute disk path.
    pub fn resolve_rel_path(&self, rel: &str) -> PathBuf {
        let mut out = self.root_dir.clone();
        for part in rel.split('/').filter(|s| !s.is_empty() && *s != ".") {
            out.push(part);
        }
        out
    }

    /// Absolute directory on disk for `entry` (`<project_root>/<entry.rel_dir>`).
    pub fn asset_abs_dir(&self, entry: &ProjectAssetEntry) -> PathBuf {
        self.resolve_rel_path(&entry.rel_dir)
    }

    /// Converts an absolute path inside `self.root_dir` into a portable `/` relative path.
    pub fn to_portable_rel_path(&self, abs_path: &Path) -> Option<String> {
        let rel = abs_path.strip_prefix(&self.root_dir).ok().or_else(|| {
            let canon_root = fs::canonicalize(&self.root_dir).ok()?;
            let canon_abs = fs::canonicalize(abs_path).ok()?;
            canon_abs
                .strip_prefix(&canon_root)
                .ok()
                .map(Path::to_path_buf)
                .as_deref()
                .map(Path::to_path_buf)
                .as_deref()
                .and_then(|_| None)
        });
        if let Some(stripped) = rel {
            return Some(normalize_rel_slashes(stripped));
        }
        let canon_root = fs::canonicalize(&self.root_dir).ok()?;
        let canon_abs = fs::canonicalize(abs_path).ok()?;
        let stripped = canon_abs.strip_prefix(&canon_root).ok()?;
        Some(normalize_rel_slashes(stripped))
    }

    /// Allocates a unique asset ID slug inside this project and creates its `assets/<id>/` folder.
    pub fn add_new_asset(
        &mut self,
        display_name: &str,
        seed: u64,
    ) -> Result<ProjectAssetEntry, ProjectError> {
        let clean_name = if display_name.trim().is_empty() {
            format!("Asset {}", self.config.assets.len() + 1)
        } else {
            display_name.trim().to_string()
        };
        let id = self.next_unique_asset_id(&clean_name);
        let entry = ProjectAssetEntry::new(id, clean_name, &self.config.defaults, seed);
        fs::create_dir_all(self.asset_abs_dir(&entry))?;

        self.config.session.active_asset_id = Some(entry.id.clone());
        self.config.assets.push(entry.clone());
        self.save_atomic()?;
        Ok(entry)
    }

    /// Duplicates an existing project asset (including any generated PNG/GLB/frames on disk)
    /// so users can iterate on variants non-destructively.
    pub fn duplicate_asset(&mut self, source_id: &str) -> Result<ProjectAssetEntry, ProjectError> {
        let Some(src) = self.asset_by_id(source_id).cloned() else {
            return Err(ProjectError::AssetNotFound(source_id.to_string()));
        };

        let copy_name = format!("{} Copy", src.name);
        let new_id = self.next_unique_asset_id(&copy_name);
        let new_rel_dir = format!("{PROJECT_ASSETS_DIR}/{new_id}");
        let src_abs_dir = self.asset_abs_dir(&src);
        let dst_abs_dir = self.resolve_rel_path(&new_rel_dir);
        fs::create_dir_all(&dst_abs_dir)?;

        if src_abs_dir.is_dir() {
            copy_dir_recursive(&src_abs_dir, &dst_abs_dir)?;
        }

        let now = Local::now().to_rfc3339();
        let remap = |opt: &Option<String>| -> Option<String> {
            let old = opt.as_ref()?;
            let fname = Path::new(old).file_name()?.to_str()?;
            let candidate = format!("{new_rel_dir}/{fname}");
            if self.resolve_rel_path(&candidate).is_file() {
                Some(candidate)
            } else {
                None
            }
        };

        let duplicated = ProjectAssetEntry {
            id: new_id.clone(),
            name: copy_name,
            created_at: now.clone(),
            updated_at: now,
            concept_raw_png: remap(&src.concept_raw_png),
            concept_rgba_png: remap(&src.concept_rgba_png),
            model_glb: remap(&src.model_glb),
            spritesheet_png: remap(&src.spritesheet_png),
            normal_spritesheet_png: remap(&src.normal_spritesheet_png),
            rel_dir: new_rel_dir,
            ..src
        };

        self.config.session.active_asset_id = Some(new_id);
        self.config.assets.push(duplicated.clone());
        self.save_atomic()?;
        Ok(duplicated)
    }

    /// Renames the display title of `asset_id` (keeping its relative directory stable).
    pub fn rename_asset(
        &mut self,
        asset_id: &str,
        new_name: &str,
    ) -> Result<(), ProjectError> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let Some(entry) = self.asset_by_id_mut(asset_id) else {
            return Err(ProjectError::AssetNotFound(asset_id.to_string()));
        };
        entry.name = trimmed.to_string();
        entry.updated_at = Local::now().to_rfc3339();
        self.save_atomic()?;
        Ok(())
    }

    /// Removes `asset_id` from the project registry (and optionally removes `assets/<id>/` from disk).
    /// Always ensures at least one asset exists if all were deleted, or clears `active_asset_id`.
    pub fn delete_asset(
        &mut self,
        asset_id: &str,
        remove_files: bool,
    ) -> Result<(), ProjectError> {
        let Some(pos) = self.config.assets.iter().position(|a| a.id == asset_id) else {
            return Err(ProjectError::AssetNotFound(asset_id.to_string()));
        };
        let removed = self.config.assets.remove(pos);
        if remove_files {
            let abs_dir = self.asset_abs_dir(&removed);
            if abs_dir.starts_with(&self.root_dir) && abs_dir != self.root_dir && abs_dir.is_dir() {
                let _ = fs::remove_dir_all(&abs_dir);
            }
        }

        if self.config.session.active_asset_id.as_deref() == Some(asset_id) {
            self.config.session.active_asset_id = self
                .config
                .assets
                .get(pos.saturating_sub(1))
                .or_else(|| self.config.assets.first())
                .map(|a| a.id.clone());
        }
        self.save_atomic()?;
        Ok(())
    }

    /// Imports a legacy `v0.1` run folder (containing `manifest.json` and/or character artifacts)
    /// into `<project_dir>/assets/<slug>/` without carrying over the redundant `manifest.json`.
    pub fn import_v01_run_folder(
        &mut self,
        run_dir: impl AsRef<Path>,
    ) -> Result<ProjectAssetEntry, ProjectError> {
        let src_dir = run_dir.as_ref();
        if !src_dir.is_dir() {
            return Err(ProjectError::NotFound(src_dir.to_path_buf()));
        }

        let manifest_opt = RunManifest::load_from_file(src_dir.join(MANIFEST_FILENAME)).ok();
        let fallback_name = src_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Imported Asset");

        let preferred_title = manifest_opt
            .as_ref()
            .and_then(|m| {
                if !m.raw_prompt.trim().is_empty() {
                    Some(m.raw_prompt.trim().chars().take(40).collect::<String>())
                } else if !m.refined_prompt.trim().is_empty() {
                    Some(m.refined_prompt.trim().chars().take(40).collect::<String>())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| fallback_name.to_string());

        let id = self.next_unique_asset_id(&preferred_title);
        let rel_dir = format!("{PROJECT_ASSETS_DIR}/{id}");
        let dst_dir = self.resolve_rel_path(&rel_dir);
        fs::create_dir_all(&dst_dir)?;

        // Copy media artifacts (excluding legacy `manifest.json` so the project stays 1-config-file clean)
        for entry in fs::read_dir(src_dir)?.flatten() {
            let p = entry.path();
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname == MANIFEST_FILENAME {
                continue;
            }
            if p.is_file() {
                fs::copy(&p, dst_dir.join(fname))?;
            } else if p.is_dir() && fname == FRAMES_DIRNAME {
                copy_dir_recursive(&p, &dst_dir.join(FRAMES_DIRNAME))?;
            }
        }

        let meta_from_disk = fs::read_to_string(dst_dir.join(SPRITESHEET_META_FILENAME))
            .ok()
            .and_then(|raw| serde_json::from_str::<SpritesheetMeta>(&raw).ok());
        // Remove separate `spritesheet_meta.json` once absorbed into `assetwright.json`
        let _ = fs::remove_file(dst_dir.join(SPRITESHEET_META_FILENAME));

        let now = Local::now().to_rfc3339();
        let mut entry = ProjectAssetEntry::new(
            id.clone(),
            preferred_title,
            &self.config.defaults,
            manifest_opt
                .as_ref()
                .map(|m| m.seed)
                .unwrap_or(42),
        );
        entry.rel_dir = rel_dir.clone();
        entry.updated_at = now;

        if let Some(m) = manifest_opt {
            entry.raw_prompt = m.raw_prompt;
            entry.refined_prompt = m.refined_prompt;
            entry.flux_model_id = m.flux_model_id;
            entry.inference_steps = m.inference_steps;
            entry.guidance_scale = m.guidance_scale;
            entry.view_side = m.view_side;
            entry.frame_size = m.frame_size;
            entry.stage1_secs = m.stage1_secs;
            entry.stage2_secs = m.stage2_secs;
            entry.stage3_secs = m.stage3_secs;
            entry.completed = m.completed;
        }

        if dst_dir.join(CONCEPT_RAW_FILENAME).is_file() {
            entry.concept_raw_png = Some(format!("{rel_dir}/{CONCEPT_RAW_FILENAME}"));
        }
        if dst_dir.join(CONCEPT_RGBA_FILENAME).is_file() {
            entry.concept_rgba_png = Some(format!("{rel_dir}/{CONCEPT_RGBA_FILENAME}"));
        }
        if dst_dir.join(MODEL_GLB_FILENAME).is_file() {
            entry.model_glb = Some(format!("{rel_dir}/{MODEL_GLB_FILENAME}"));
        }
        if dst_dir.join(SPRITESHEET_FILENAME).is_file() {
            entry.spritesheet_png = Some(format!("{rel_dir}/{SPRITESHEET_FILENAME}"));
            if !entry.completed {
                entry.completed = true;
            }
        }
        entry.spritesheet_meta = meta_from_disk;

        self.config.session.active_asset_id = Some(id);
        self.config.assets.push(entry.clone());
        self.save_atomic()?;
        Ok(entry)
    }

    /// Populates this project with an [`AssetPackPlan`] (updating `project_name`, `style_bible`,
    /// and adding each planned asset row with shared camera/palette/scale rules). Returns the
    /// ordered list of `asset_id`s marked `queued == true` for unattended batch generation.
    pub fn apply_asset_pack_plan(
        &mut self,
        plan: &AssetPackPlan,
        pitch_notes: &str,
        base_seed: u64,
    ) -> Result<Vec<String>, ProjectError> {
        if !plan.project_title.trim().is_empty() {
            self.config.project_name = plan.project_title.trim().to_string();
        }
        if !pitch_notes.trim().is_empty() {
            self.config.game_concept = pitch_notes.trim().to_string();
        }
        self.config.style_bible = plan.style_bible.clone();
        self.config.defaults.camera_mode = plan.style_bible.camera_mode;
        self.config.defaults.cel_shade =
            matches!(plan.style_bible.aesthetic, AestheticPreset::CelShadedToon);

        // Remove untouched empty starter placeholder (`main_character`) if this is a brand-new project
        if self.config.assets.len() == 1 {
            let only = &self.config.assets[0];
            if !only.completed
                && only.raw_prompt.trim().is_empty()
                && only.refined_prompt.trim().is_empty()
                && only.concept_rgba_png.is_none()
                && only.model_glb.is_none()
                && only.spritesheet_png.is_none()
            {
                let stale_dir = self.asset_abs_dir(only);
                if stale_dir.starts_with(&self.root_dir) && stale_dir != self.root_dir {
                    let _ = fs::remove_dir_all(&stale_dir);
                }
                self.config.assets.clear();
            }
        }

        let mut queued_ids = Vec::new();
        let mut first_added_id: Option<String> = None;

        for (idx, row) in plan.assets.iter().enumerate() {
            let clean_name = if row.name.trim().is_empty() {
                format!("Pack Asset {}", idx + 1)
            } else {
                row.name.trim().to_string()
            };
            let id = self.next_unique_asset_id(&clean_name);
            let mut entry = ProjectAssetEntry::new(
                id.clone(),
                clean_name,
                &self.config.defaults,
                base_seed.wrapping_add(idx as u64),
            );
            entry.asset_kind = row.asset_kind;
            entry.raw_prompt = row.prompt.trim().to_string();
            entry.refined_prompt = row.prompt.trim().to_string();
            entry.camera_mode = plan.style_bible.camera_mode;
            entry.cel_shade = self.config.defaults.cel_shade;
            entry.frame_size = row.frame_size.clamp(16, 512);
            entry.pixel_art = plan.style_bible.build_pixel_art_config(entry.frame_size);

            fs::create_dir_all(self.asset_abs_dir(&entry))?;
            if first_added_id.is_none() {
                first_added_id = Some(id.clone());
            }
            if row.queued {
                queued_ids.push(id.clone());
            }
            self.config.assets.push(entry);
        }

        if let Some(sel) = queued_ids.first().cloned().or(first_added_id) {
            self.config.session.active_asset_id = Some(sel);
        }
        self.save_atomic()?;
        Ok(queued_ids)
    }

    fn next_unique_asset_id(&self, label: &str) -> String {
        let base = slugify_project_identifier(label, "asset");
        let mut candidate = base.clone();
        let mut idx = 2u32;
        while self.config.assets.iter().any(|a| a.id == candidate)
            || self
                .root_dir
                .join(PROJECT_ASSETS_DIR)
                .join(&candidate)
                .exists()
        {
            candidate = format!("{base}_{idx}");
            idx += 1;
        }
        candidate
    }

    fn reconcile_assets_from_disk(&mut self) {
        let root = self.root_dir.clone();
        for asset in &mut self.config.assets {
            let abs_dir = {
                let mut p = root.clone();
                for seg in asset.rel_dir.split('/').filter(|s| !s.is_empty()) {
                    p.push(seg);
                }
                p
            };
            if asset.concept_rgba_png.is_none() && abs_dir.join(CONCEPT_RGBA_FILENAME).is_file() {
                asset.concept_rgba_png =
                    Some(format!("{}/{CONCEPT_RGBA_FILENAME}", asset.rel_dir));
            }
            if asset.model_glb.is_none() && abs_dir.join(MODEL_GLB_FILENAME).is_file() {
                asset.model_glb = Some(format!("{}/{MODEL_GLB_FILENAME}", asset.rel_dir));
            }
            if asset.spritesheet_png.is_none() && abs_dir.join(SPRITESHEET_FILENAME).is_file() {
                asset.spritesheet_png =
                    Some(format!("{}/{SPRITESHEET_FILENAME}", asset.rel_dir));
            }
            if asset.normal_spritesheet_png.is_none()
                && abs_dir.join(NORMAL_SPRITESHEET_FILENAME).is_file()
            {
                asset.normal_spritesheet_png =
                    Some(format!("{}/{NORMAL_SPRITESHEET_FILENAME}", asset.rel_dir));
            }
        }
    }
}

/// Converts a human title into a clean lowercase ASCII folder slug (`max_len = 32`).
pub fn slugify_project_identifier(name: &str, fallback: &str) -> String {
    let s = slugify_prompt(name, 32);
    if s == "character" && !name.to_ascii_lowercase().contains("character") {
        fallback.to_string()
    } else {
        s
    }
}

fn normalize_rel_slashes(rel: &Path) -> String {
    rel.components()
        .filter_map(|c| match c {
            Component::Normal(os) => os.to_str(),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn validate_safe_relative_path(rel: &str) -> Result<(), ProjectError> {
    let trimmed = rel.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.starts_with('\\') || trimmed.contains(':') {
        return Err(ProjectError::UnsafeRelativePath(rel.to_string()));
    }
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ProjectError::UnsafeRelativePath(rel.to_string()));
            }
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target)?;
        } else if p.is_file() {
            fs::copy(&p, &target)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_project_create_relocate_and_reopen_portability() {
        let tmp = std::env::temp_dir().join("assetwright_project_unit_portability");
        let _ = fs::remove_dir_all(&tmp);
        let loc_a = tmp.join("location_a");
        let loc_b = tmp.join("moved_location_b").join("renamed_folder");
        fs::create_dir_all(&loc_a).unwrap();

        let cfg = AppConfig::default();
        let mut ws =
            ProjectWorkspace::create_in_parent(&loc_a, "Clockwork Sky Citadel", &cfg).unwrap();
        assert_eq!(ws.config().project_name, "Clockwork Sky Citadel");
        assert_eq!(ws.assets().len(), 1);

        // Simulate generated Stage 1 PNG inside the starter asset
        let active_dir = ws.asset_abs_dir(ws.active_asset().unwrap());
        let rgba_file = active_dir.join(CONCEPT_RGBA_FILENAME);
        fs::write(&rgba_file, b"fake_png").unwrap();
        let rel_rgba = ws.to_portable_rel_path(&rgba_file).unwrap();
        assert_eq!(rel_rgba, "assets/main_character/character_rgba.png");

        ws.active_asset_mut().unwrap().raw_prompt = "agile brass automaton".to_string();
        ws.active_asset_mut().unwrap().concept_rgba_png = Some(rel_rgba);
        ws.save_atomic().unwrap();

        // Ensure `assetwright.json` is the ONLY config file and contains zero absolute `/tmp` paths
        let raw_json = fs::read_to_string(ws.config_file_path()).unwrap();
        assert!(!raw_json.contains(&tmp.to_string_lossy().to_string()));

        // Move entire project folder to a brand-new location on disk and open via `assetwright.json`
        fs::create_dir_all(loc_b.parent().unwrap()).unwrap();
        fs::rename(ws.root_dir(), &loc_b).unwrap();

        let reopened = ProjectWorkspace::open(loc_b.join(PROJECT_FILE_NAME)).unwrap();
        assert_eq!(reopened.config().project_name, "Clockwork Sky Citadel");
        let active = reopened.active_asset().unwrap();
        assert_eq!(active.raw_prompt, "agile brass automaton");
        let resolved_png = reopened.resolve_rel_path(active.concept_rgba_png.as_deref().unwrap());
        assert!(resolved_png.is_file());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_rejects_parent_traversal_in_project_json() {
        let tmp = std::env::temp_dir().join("assetwright_project_unsafe_rel");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let malicious = r#"{
            "schema_version": 1,
            "project_name": "Bad",
            "assets": [{
                "id": "evil",
                "name": "Evil",
                "rel_dir": "../outside_project"
            }]
        }"#;
        fs::write(tmp.join(PROJECT_FILE_NAME), malicious).unwrap();

        let res = ProjectWorkspace::open(&tmp);
        assert!(matches!(res, Err(ProjectError::UnsafeRelativePath(_))));
        let _ = fs::remove_dir_all(&tmp);
    }
}
