//! Application state, pipeline stage state machine, log ring-buffer, and UI events.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};

use eframe::egui;
use serde::{Deserialize, Serialize};

use crate::diagnostics::DiagnosticReport;
use crate::llm::LlmStreamUpdate;
use crate::progress::ProgressMetrics;

/// Maximum number of log entries retained in memory for the Live Console panel.
pub const MAX_LOG_ENTRIES: usize = 1_000;

/// Overall high-level state of the asset generation workflow.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub enum PipelineStage {
    #[default]
    Idle,
    RefiningPrompt,
    GeneratingImage,
    Generating3D,
    GeneratingSpritesheet,
    Completed,
    Failed(String),
    Cancelled,
}

impl PipelineStage {
    /// Whether a background LLM or generation task is currently active.
    pub fn is_busy(&self) -> bool {
        matches!(
            self,
            Self::RefiningPrompt
                | Self::GeneratingImage
                | Self::Generating3D
                | Self::GeneratingSpritesheet
        )
    }

    /// Short status label for UI headers.
    pub fn label(&self) -> &str {
        match self {
            Self::Idle => "Idle",
            Self::RefiningPrompt => "Refining prompt via Local LLM...",
            Self::GeneratingImage => "Stage 1/3: Generating 2D Character (FLUX.2 + BiRefNet)...",
            Self::Generating3D => "Stage 2/3: Reconstructing 3D Mesh (Hunyuan3D-2)...",
            Self::GeneratingSpritesheet => {
                "Stage 3/3: Auto-Rigging & Rendering Spritesheet (Blender)..."
            }
            Self::Completed => "Completed",
            Self::Failed(_) => "Failed",
            Self::Cancelled => "Cancelled",
        }
    }
}

/// Execution status of an individual pipeline step in the stepper UI.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum StepState {
    #[default]
    Pending,
    Running,
    Done {
        elapsed_secs: f32,
    },
    Error(String),
}

/// Combined progress across the 3 generation stages.
#[derive(Debug, Clone, Default)]
pub struct PipelineProgress {
    pub image_2d: StepState,
    pub model_3d: StepState,
    pub spritesheet: StepState,
    /// Fine-grained sub-stage `%` / step progress parsed from `tqdm` or `[PROGRESS]` markers.
    pub active_subprogress: Option<ProgressMetrics>,
}

impl PipelineProgress {
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Connection state of the localhost OpenAI-compatible LLM endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub enum LlmConnectionState {
    #[default]
    NotChecked,
    Checking,
    Connected {
        models: Vec<String>,
    },
    Offline(String),
}

/// Severity level for console log lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Stage,
    Warn,
    Error,
}

impl LogLevel {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Stage => "STAGE",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

/// Single timestamped entry in the Live Console Log.
#[derive(Debug, Clone)]
pub struct LogEntry {
    pub timestamp: String,
    pub level: LogLevel,
    pub message: String,
}

/// Bounded ring-buffer of console output lines, optionally mirrored to a session log file.
#[derive(Debug, Default)]
pub struct LogBuffer {
    entries: VecDeque<LogEntry>,
    log_file: Option<PathBuf>,
}

impl LogBuffer {
    /// Mirrors all current and future log entries to `path` (best-effort append).
    pub fn enable_session_log(&mut self, path: PathBuf) {
        use std::io::Write;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
            let _ = writeln!(f, "\n=== AssetWright session started {now} ===");
            for entry in &self.entries {
                let _ = writeln!(
                    f,
                    "[{}] [{}] {}",
                    entry.timestamp,
                    entry.level.tag(),
                    entry.message
                );
            }
        }
        self.log_file = Some(path);
    }

    pub fn push(&mut self, level: LogLevel, message: impl Into<String>) {
        use std::io::Write;
        if self.entries.len() >= MAX_LOG_ENTRIES {
            self.entries.pop_front();
        }
        let timestamp = chrono::Local::now().format("%H:%M:%S").to_string();
        let message = message.into();
        if let Some(ref path) = self.log_file
            && let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
        {
            let _ = writeln!(f, "[{timestamp}] [{}] {message}", level.tag());
        }
        self.entries.push_back(LogEntry {
            timestamp,
            level,
            message,
        });
    }

    /// Formats the full in-memory console buffer as newline-separated text for clipboard export.
    pub fn format_all(&self) -> String {
        let mut out = String::new();
        for (idx, entry) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push('\n');
            }
            out.push_str(&format!(
                "[{}] [{}] {}",
                entry.timestamp,
                entry.level.tag(),
                entry.message
            ));
        }
        out
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn iter(&self) -> impl Iterator<Item = &LogEntry> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Per-frame 2D attachment socket coordinates (`"hand_r"`, `"hand_l"`, `"head"`, `"back"`)
/// in normalized `[u, v]` (`0.0..=1.0`, top-left origin).
pub type FrameSocketCoords = BTreeMap<String, [f32; 2]>;

fn default_camera_mode_str() -> String {
    "side".to_string()
}

/// Metadata for a single animation row inside the generated spritesheet.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpritesheetRowMeta {
    pub name: String,
    pub frame_count: u32,
    pub frames: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sockets: Vec<FrameSocketCoords>,
}

/// Companion metadata written by `scripts/blender_3d_to_spritesheet.py`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SpritesheetMeta {
    pub frame_width: u32,
    pub frame_height: u32,
    pub columns: u32,
    #[serde(default = "default_camera_mode_str")]
    pub camera_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nine_slice_margins: Option<[u32; 4]>,
    pub rows: Vec<SpritesheetRowMeta>,
}

impl Default for SpritesheetMeta {
    fn default() -> Self {
        Self {
            frame_width: 256,
            frame_height: 256,
            columns: 6,
            camera_mode: default_camera_mode_str(),
            nine_slice_margins: None,
            rows: vec![
                SpritesheetRowMeta {
                    name: "walk".to_string(),
                    frame_count: 6,
                    frames: (0..6).map(|i| format!("walk_{i:02}")).collect(),
                    sockets: Vec::new(),
                },
                SpritesheetRowMeta {
                    name: "idle".to_string(),
                    frame_count: 4,
                    frames: (0..4).map(|i| format!("idle_{i:02}")).collect(),
                    sockets: Vec::new(),
                },
                SpritesheetRowMeta {
                    name: "action".to_string(),
                    frame_count: 2,
                    frames: vec!["jump".to_string(), "fall".to_string()],
                    sockets: Vec::new(),
                },
            ],
        }
    }
}

/// Uploaded GPU texture and metadata for a 2D viewport (Concept PNG or Spritesheet PNG).
pub struct LoadedImageAsset {
    pub path: PathBuf,
    pub texture: egui::TextureHandle,
    pub width: usize,
    pub height: usize,
}

/// Events sent from background LLM / pipeline worker threads back to the `egui` UI thread.
#[derive(Debug)]
#[allow(dead_code)]
pub enum AppEvent {
    Log(LogLevel, String),
    LlmHealthResult(Result<Vec<String>, String>),
    AssetKindClassified(crate::assets::AssetKind),
    ArtDirectorPlanReady(crate::art_director::AssetPackPlan),
    PromptRefineStream(LlmStreamUpdate),
    PromptRefined(Result<String, String>),
    StageStarted(PipelineStage),
    StageProgress(ProgressMetrics),
    ImageGenerated {
        path: PathBuf,
        elapsed_secs: f32,
    },
    Model3DGenerated {
        path: PathBuf,
        elapsed_secs: f32,
    },
    SpritesheetGenerated {
        path: PathBuf,
        meta: Option<SpritesheetMeta>,
        elapsed_secs: f32,
    },
    NormalMapGenerated {
        path: PathBuf,
    },
    PipelineCompleted {
        run_dir: PathBuf,
    },
    PipelineFailed {
        stage: String,
        error: String,
    },
    PipelineCancelled,
    DiagnosticsCompleted(DiagnosticReport),
}

/// Decodes a PNG/JPEG file on disk into an [`egui::ColorImage`].
pub fn decode_color_image(path: impl AsRef<Path>) -> Result<egui::ColorImage, String> {
    let path = path.as_ref();
    let reader = image::ImageReader::open(path)
        .map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
    let dyn_img = reader
        .decode()
        .map_err(|e| format!("Failed to decode '{}': {e}", path.display()))?;
    let rgba = dyn_img.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        size,
        rgba.as_flat_samples().as_slice(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_buffer_bounds_capacity() {
        let mut logs = LogBuffer::default();
        for i in 0..(MAX_LOG_ENTRIES + 25) {
            logs.push(LogLevel::Info, format!("line {i}"));
        }
        assert_eq!(logs.len(), MAX_LOG_ENTRIES);
        assert_eq!(logs.iter().next().unwrap().message, "line 25");
    }

    #[test]
    fn test_log_buffer_format_all_and_session_log() {
        let tmp = std::env::temp_dir().join(format!(
            "test_assetwright_session_{}.log",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);

        let mut logs = LogBuffer::default();
        logs.push(LogLevel::Stage, "Booting");
        logs.enable_session_log(tmp.clone());
        logs.push(LogLevel::Warn, "Low headroom");

        let formatted = logs.format_all();
        assert!(formatted.contains("[STAGE] Booting"));
        assert!(formatted.contains("[WARN] Low headroom"));
        assert_eq!(formatted.lines().count(), 2);

        let on_disk = std::fs::read_to_string(&tmp).expect("read session log");
        assert!(on_disk.contains("AssetWright session started"));
        assert!(on_disk.contains("[STAGE] Booting"));
        assert!(on_disk.contains("[WARN] Low headroom"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_decode_color_image_valid_png() {
        let tmp = std::env::temp_dir().join("test_assetwright_rgba.png");
        let mut buf = image::RgbaImage::new(4, 4);
        buf.put_pixel(1, 2, image::Rgba([255, 128, 64, 200]));
        buf.save(&tmp).expect("save test png");

        let decoded = decode_color_image(&tmp).expect("decode test png");
        assert_eq!(decoded.size, [4, 4]);
        let _ = std::fs::remove_file(&tmp);
    }
}
