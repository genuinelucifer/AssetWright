//! Pre-flight environment diagnostics for Python venv, ROCm/CUDA GPU visibility,
//! required ML packages (`torch`, `diffusers`, `transformers`, `hy3dgen`), headless Blender,
//! pipeline scripts, and the localhost OpenAI-compatible LLM server.

use std::process::Command;
use std::time::Duration;

use chrono::Local;

use crate::config::{AppConfig, BinaryStatus, resolve_python_path};
use crate::llm::{LlmClient, LlmClientConfig};
use crate::pipeline::PipelineScripts;

/// Outcome severity of a single pre-flight diagnostic check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticStatus {
    Pass,
    Warn,
    Fail,
}

/// Individual row in a [`DiagnosticReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticItem {
    pub name: String,
    pub status: DiagnosticStatus,
    pub detail: String,
}

/// Complete snapshot of environment readiness across Python, GPU, Blender, scripts, and LLM.
#[derive(Debug, Clone)]
pub struct DiagnosticReport {
    pub checked_at: String,
    pub items: Vec<DiagnosticItem>,
}

impl DiagnosticReport {
    /// Returns `true` when zero checks failed (`Pass` or `Warn` only).
    pub fn is_ready_for_generation(&self) -> bool {
        self.items
            .iter()
            .all(|item| item.status != DiagnosticStatus::Fail)
    }

    pub fn pass_count(&self) -> usize {
        self.items
            .iter()
            .filter(|i| i.status == DiagnosticStatus::Pass)
            .count()
    }

    pub fn fail_count(&self) -> usize {
        self.items
            .iter()
            .filter(|i| i.status == DiagnosticStatus::Fail)
            .count()
    }
}

/// Runs synchronous pre-flight checks (intended to be called from a background thread or test).
pub fn run_environment_diagnostics(
    config: &AppConfig,
    scripts: &PipelineScripts,
    check_python_ml_imports: bool,
) -> DiagnosticReport {
    let mut items = Vec::with_capacity(6);

    // 1. Pipeline scripts on disk
    let missing_scripts: Vec<String> = [
        ("image_creator.py", &scripts.image_creator),
        ("image_to_3d.py", &scripts.image_to_3d),
        (
            "blender_3d_to_spritesheet.py",
            &scripts.blender_to_spritesheet,
        ),
    ]
    .into_iter()
    .filter(|(_, p)| !p.is_file())
    .map(|(label, p)| format!("{label} ({})", p.display()))
    .collect();

    if missing_scripts.is_empty() {
        items.push(DiagnosticItem {
            name: "Pipeline Scripts".to_string(),
            status: DiagnosticStatus::Pass,
            detail: "All 3 stage scripts found in scripts/".to_string(),
        });
    } else {
        items.push(DiagnosticItem {
            name: "Pipeline Scripts".to_string(),
            status: DiagnosticStatus::Fail,
            detail: format!("Missing: {}", missing_scripts.join(", ")),
        });
    }

    // 2. Python Venv Interpreter
    let mut resolved_py_opt = None;
    match config.validate_python_path() {
        BinaryStatus::Valid(py_path) => match query_first_line(&py_path, &["--version"]) {
            Ok(ver) => {
                items.push(DiagnosticItem {
                    name: "Python Venv".to_string(),
                    status: DiagnosticStatus::Pass,
                    detail: format!("{ver} ({})", py_path.display()),
                });
                resolved_py_opt = Some(py_path);
            }
            Err(err) => {
                items.push(DiagnosticItem {
                    name: "Python Venv".to_string(),
                    status: DiagnosticStatus::Fail,
                    detail: format!("Failed executing '{}': {err}", py_path.display()),
                });
            }
        },
        BinaryStatus::Empty => {
            items.push(DiagnosticItem {
                name: "Python Venv".to_string(),
                status: DiagnosticStatus::Fail,
                detail: "Python Venv Path is empty.".to_string(),
            });
        }
        BinaryStatus::NotFound(missing) => {
            items.push(DiagnosticItem {
                name: "Python Venv".to_string(),
                status: DiagnosticStatus::Fail,
                detail: format!("Not found: {missing}"),
            });
        }
    }

    // 3. Python ML Libraries & ROCm/CUDA GPU visibility
    if check_python_ml_imports
        && let Some(ref py_path) = resolved_py_opt
    {
        items.push(probe_python_ml_stack(py_path));
    }

    // Optional separate Hunyuan Python override check
    if !config.hunyuan_python_override.trim().is_empty() {
        match resolve_python_path(&config.hunyuan_python_override) {
            BinaryStatus::Valid(h_py) => match query_first_line(&h_py, &["--version"]) {
                Ok(ver) => items.push(DiagnosticItem {
                    name: "Hunyuan Python".to_string(),
                    status: DiagnosticStatus::Pass,
                    detail: format!("{ver} ({})", h_py.display()),
                }),
                Err(err) => items.push(DiagnosticItem {
                    name: "Hunyuan Python".to_string(),
                    status: DiagnosticStatus::Fail,
                    detail: format!("Failed executing '{}': {err}", h_py.display()),
                }),
            },
            other => items.push(DiagnosticItem {
                name: "Hunyuan Python".to_string(),
                status: DiagnosticStatus::Fail,
                detail: format!("Invalid Hunyuan override: {other:?}"),
            }),
        }
    }

    // 4. Headless Blender Executable
    match config.validate_blender_path() {
        BinaryStatus::Valid(blender_path) => match query_first_line(&blender_path, &["--version"]) {
            Ok(ver) => items.push(DiagnosticItem {
                name: "Headless Blender".to_string(),
                status: DiagnosticStatus::Pass,
                detail: format!("{ver} ({})", blender_path.display()),
            }),
            Err(err) => items.push(DiagnosticItem {
                name: "Headless Blender".to_string(),
                status: DiagnosticStatus::Fail,
                detail: format!("Failed executing '{}': {err}", blender_path.display()),
            }),
        },
        BinaryStatus::Empty => items.push(DiagnosticItem {
            name: "Headless Blender".to_string(),
            status: DiagnosticStatus::Fail,
            detail: "Blender Binary path is empty in Settings.".to_string(),
        }),
        BinaryStatus::NotFound(missing) => items.push(DiagnosticItem {
            name: "Headless Blender".to_string(),
            status: DiagnosticStatus::Fail,
            detail: format!("Not found: {missing}"),
        }),
    }

    // 5. Local LLM Server (Warn rather than Fail when offline, since manual prompts still work)
    let llm_probe = LlmClient::new(LlmClientConfig {
        base_url: config.llm_base_url.clone(),
        model_override: config.llm_model.clone(),
        timeout: Duration::from_secs(5),
    })
    .and_then(|c| c.list_chat_models());

    match llm_probe {
        Ok(models) if !models.is_empty() => {
            let preview: Vec<&str> = models.iter().take(3).map(String::as_str).collect();
            items.push(DiagnosticItem {
                name: "Local LLM Server".to_string(),
                status: DiagnosticStatus::Pass,
                detail: format!(
                    "{} chat model(s) online ({})",
                    models.len(),
                    preview.join(", ")
                ),
            });
        }
        Ok(_) => {
            items.push(DiagnosticItem {
                name: "Local LLM Server".to_string(),
                status: DiagnosticStatus::Warn,
                detail: format!(
                    "Reachable at {}, but no chat model is loaded (only embedding or none).",
                    config.llm_base_url
                ),
            });
        }
        Err(err) => {
            items.push(DiagnosticItem {
                name: "Local LLM Server".to_string(),
                status: DiagnosticStatus::Warn,
                detail: format!(
                    "Offline at {} ({err}). Manual prompts still work.",
                    config.llm_base_url
                ),
            });
        }
    }

    DiagnosticReport {
        checked_at: Local::now().format("%H:%M:%S").to_string(),
        items,
    }
}

fn query_first_line(bin: &std::path::Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(stderr.lines().next().unwrap_or("non-zero exit").to_string());
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(combined
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("OK")
        .to_string())
}

fn probe_python_ml_stack(py_path: &std::path::Path) -> DiagnosticItem {
    let probe_code = r#"
import importlib.util, json
mods = ["torch", "diffusers", "transformers", "PIL", "hy3dgen"]
missing = [m for m in mods if importlib.util.find_spec(m) is None]
gpu = False
device_name = "CPU"
if "torch" not in missing:
    import torch
    gpu = bool(torch.cuda.is_available())
    if gpu:
        try:
            device_name = torch.cuda.get_device_name(0)
        except Exception:
            device_name = "CUDA/ROCm GPU"
print(json.dumps({"missing": missing, "gpu": gpu, "device": device_name}))
"#;

    let Ok(out) = Command::new(py_path).args(["-c", probe_code]).output() else {
        return DiagnosticItem {
            name: "Python ML & GPU".to_string(),
            status: DiagnosticStatus::Warn,
            detail: "Could not spawn Python import probe.".to_string(),
        };
    };

    if !out.status.success() {
        return DiagnosticItem {
            name: "Python ML & GPU".to_string(),
            status: DiagnosticStatus::Warn,
            detail: format!(
                "Probe exited non-zero: {}",
                String::from_utf8_lossy(&out.stderr)
                    .lines()
                    .last()
                    .unwrap_or("unknown error")
            ),
        };
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let Some(json_line) = stdout.lines().rev().find(|l| l.trim_start().starts_with('{')) else {
        return DiagnosticItem {
            name: "Python ML & GPU".to_string(),
            status: DiagnosticStatus::Warn,
            detail: "Unexpected Python probe output.".to_string(),
        };
    };

    let Ok(val) = serde_json::from_str::<serde_json::Value>(json_line) else {
        return DiagnosticItem {
            name: "Python ML & GPU".to_string(),
            status: DiagnosticStatus::Warn,
            detail: "Could not parse Python probe JSON.".to_string(),
        };
    };

    let missing: Vec<String> = val
        .get("missing")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();

    if !missing.is_empty() {
        return DiagnosticItem {
            name: "Python ML & GPU".to_string(),
            status: DiagnosticStatus::Fail,
            detail: format!("Missing packages in venv: {}", missing.join(", ")),
        };
    }

    let gpu = val.get("gpu").and_then(|v| v.as_bool()).unwrap_or(false);
    let device = val
        .get("device")
        .and_then(|v| v.as_str())
        .unwrap_or("Unknown");

    if gpu {
        DiagnosticItem {
            name: "Python ML & GPU".to_string(),
            status: DiagnosticStatus::Pass,
            detail: format!("torch + diffusers + transformers + hy3dgen ready • GPU: {device}"),
        }
    } else {
        DiagnosticItem {
            name: "Python ML & GPU".to_string(),
            status: DiagnosticStatus::Warn,
            detail: "ML packages installed, but torch.cuda.is_available() is False (CPU fallback)."
                .to_string(),
        }
    }
}
