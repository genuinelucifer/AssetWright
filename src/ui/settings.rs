//! Settings modal window for configuring local LLM, Blender, and advanced generation options.

use eframe::egui;

use crate::config::{AppConfig, BinaryStatus};
use crate::diagnostics::{DiagnosticReport, DiagnosticStatus};
use crate::isolate::IsolationBackend;
use crate::state::LlmConnectionState;
use crate::ui::{StatusIconKind, paint_status_icon};

/// Action triggered inside the Settings window that the parent app should handle.
#[derive(Debug, Default)]
pub struct SettingsAction {
    pub config_changed: bool,
    pub theme_changed: bool,
    pub test_llm_clicked: bool,
    pub run_diagnostics_clicked: bool,
    pub unload_vram_clicked: bool,
}

/// Renders the `⚙ Settings` floating window when `open` is `true`.
pub fn show_settings_window(
    ctx: &egui::Context,
    open: &mut bool,
    config: &mut AppConfig,
    llm_state: &LlmConnectionState,
    diagnostics_running: bool,
    diagnostics: Option<&DiagnosticReport>,
) -> SettingsAction {
    let mut action = SettingsAction::default();
    if !*open {
        return action;
    }

    egui::Window::new("⚙ Pipeline & Environment Settings")
        .open(open)
        .resizable(true)
        .default_width(520.0)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);

            // 0. Appearance
            ui.horizontal(|ui| {
                ui.strong("Appearance:");
                let mode_btn = if config.dark_mode {
                    "☉ Switch to Light Mode"
                } else {
                    "☪ Switch to Dark Mode"
                };
                if ui.button(mode_btn).clicked() {
                    config.dark_mode = !config.dark_mode;
                    action.config_changed = true;
                    action.theme_changed = true;
                }
            });
            ui.separator();

            // 1. Local LLM Endpoint
            ui.heading("Local LLM (LM Studio / OpenAI-Compatible)");
            egui::Grid::new("settings_llm_grid")
                .num_columns(2)
                .spacing([12.0, 6.0])
                .striped(false)
                .show(ui, |ui| {
                    ui.label("Base URL:");
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut config.llm_base_url)
                                .hint_text("http://localhost:1234/v1")
                                .desired_width(340.0),
                        )
                        .changed()
                    {
                        action.config_changed = true;
                    }
                    ui.end_row();

                    ui.label("Model Override:");
                    ui.vertical(|ui| {
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut config.llm_model)
                                    .hint_text("(Auto) First available chat model")
                                    .desired_width(340.0),
                            )
                            .changed()
                        {
                            action.config_changed = true;
                        }
                        if let LlmConnectionState::Connected { models } = llm_state
                            && !models.is_empty()
                        {
                            let selected_label = if config.llm_model.trim().is_empty() {
                                format!("Auto ({})", models[0])
                            } else {
                                config.llm_model.clone()
                            };
                            egui::ComboBox::from_id_salt("llm_detected_models_combo")
                                .selected_text(selected_label)
                                .width(340.0)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            config.llm_model.trim().is_empty(),
                                            format!("Auto ({})", models[0]),
                                        )
                                        .clicked()
                                    {
                                        config.llm_model.clear();
                                        action.config_changed = true;
                                    }
                                    for m in models {
                                        if ui
                                            .selectable_label(config.llm_model == *m, m)
                                            .clicked()
                                        {
                                            config.llm_model = m.clone();
                                            action.config_changed = true;
                                        }
                                    }
                                });
                        }
                    });
                    ui.end_row();

                    ui.label("Timeout (s):");
                    if ui
                        .add(egui::DragValue::new(&mut config.llm_timeout_secs).range(5..=600))
                        .changed()
                    {
                        action.config_changed = true;
                    }
                    ui.end_row();
                });

            if ui.button("⌖ Test Local LLM Connection").clicked() {
                action.test_llm_clicked = true;
            }

            ui.separator();

            // 2. Executables & Paths
            ui.heading("Tool & Environment Paths");
            egui::Grid::new("settings_paths_grid")
                .num_columns(2)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Python Venv:");
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut config.python_venv_path)
                                    .hint_text("/path/to/venv/bin/python")
                                    .desired_width(270.0),
                            )
                            .changed()
                        {
                            action.config_changed = true;
                        }
                        if ui.button("🗀").on_hover_text("Browse Python executable").clicked()
                            && let Some(picked) = rfd::FileDialog::new()
                                .set_title("Select Python Venv Interpreter")
                                .pick_file()
                        {
                            config.python_venv_path = picked.to_string_lossy().into_owned();
                            action.config_changed = true;
                        }
                        render_binary_badge(ui, &config.validate_python_path());
                    });
                    ui.end_row();

                    ui.label("Hunyuan Python:")
                        .on_hover_text("Optional separate venv for Hunyuan3D-2; uses Python Venv if blank.");
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut config.hunyuan_python_override)
                                    .hint_text("(Same as Python Venv)")
                                    .desired_width(270.0),
                            )
                            .changed()
                        {
                            action.config_changed = true;
                        }
                        if ui.button("🗀").on_hover_text("Browse Hunyuan Python").clicked()
                            && let Some(picked) = rfd::FileDialog::new()
                                .set_title("Select Hunyuan3D Python Interpreter")
                                .pick_file()
                        {
                            config.hunyuan_python_override = picked.to_string_lossy().into_owned();
                            action.config_changed = true;
                        }
                    });
                    ui.end_row();

                    ui.label("Blender Binary:");
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut config.blender_bin)
                                    .hint_text("blender or /opt/blender/blender")
                                    .desired_width(270.0),
                            )
                            .changed()
                        {
                            action.config_changed = true;
                        }
                        if ui.button("🗀").on_hover_text("Browse Blender executable").clicked()
                            && let Some(picked) = rfd::FileDialog::new()
                                .set_title("Select Blender Executable")
                                .pick_file()
                        {
                            config.blender_bin = picked.to_string_lossy().into_owned();
                            action.config_changed = true;
                        }
                        render_binary_badge(ui, &config.validate_blender_path());
                    });
                    ui.end_row();

                    ui.label("Output Folder:");
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut config.output_dir)
                                    .desired_width(270.0),
                            )
                            .changed()
                        {
                            action.config_changed = true;
                        }
                        if ui.button("🗀").on_hover_text("Select output root folder").clicked()
                            && let Some(folder) = rfd::FileDialog::new()
                                .set_title("Select Generated Assets Root Directory")
                                .pick_folder()
                        {
                            config.output_dir = folder.to_string_lossy().into_owned();
                            action.config_changed = true;
                        }
                    });
                    ui.end_row();
                });

            ui.separator();

            // 3. Model & Rendering Parameters
            ui.heading("Model & Spritesheet Parameters");
            egui::Grid::new("settings_model_grid")
                .num_columns(2)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    ui.label("FLUX Model ID:").on_hover_text(
                        "Default: diffusers/FLUX.2-dev-bnb-4bit (or full bf16 black-forest-labs/FLUX.2-dev on high-VRAM GPUs)",
                    );
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut config.flux_model_id)
                                .desired_width(340.0),
                        )
                        .changed()
                    {
                        action.config_changed = true;
                    }
                    ui.end_row();

                    ui.label("Guidance Scale:");
                    if ui
                        .add(
                            egui::DragValue::new(&mut config.guidance_scale)
                                .speed(0.1)
                                .range(1.0..=15.0),
                        )
                        .changed()
                    {
                        action.config_changed = true;
                    }
                    ui.end_row();

                    ui.label("Frame Size (px):");
                    if ui
                        .add(
                            egui::DragValue::new(&mut config.frame_size)
                                .speed(16)
                                .range(64..=1024),
                        )
                        .changed()
                    {
                        action.config_changed = true;
                    }
                    ui.end_row();

                    ui.label("Isolation Backend:").on_hover_text(
                        "Choose between neural Python BiRefNet segmentation or zero-VRAM <5ms pure-Rust Oklab studio flood-fill.",
                    );
                    egui::ComboBox::from_id_salt("settings_isolation_backend_combo")
                        .selected_text(config.isolation_backend.label())
                        .width(340.0)
                        .show_ui(ui, |ui| {
                            for b in [
                                IsolationBackend::PythonBiRefNet,
                                IsolationBackend::NativeRustStudioFlood,
                            ] {
                                if ui
                                    .selectable_value(&mut config.isolation_backend, b, b.label())
                                    .changed()
                                {
                                    action.config_changed = true;
                                }
                            }
                        });
                    ui.end_row();

                    ui.label("Warm VRAM Daemon:").on_hover_text(
                        "Keep FLUX.2, BiRefNet, and Hunyuan3D-2 resident in unified/GPU memory across runs via worker_daemon.py.",
                    );
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .checkbox(&mut config.keep_models_warm, "⛭ Keep Models Warm")
                            .changed()
                        {
                            action.config_changed = true;
                        }
                        if config.keep_models_warm {
                            ui.label("Idle Unload (s):");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut config.warm_idle_unload_secs)
                                        .speed(15)
                                        .range(0..=7200),
                                )
                                .changed()
                            {
                                action.config_changed = true;
                            }
                            if ui.small_button("↺ Unload Now").clicked() {
                                action.unload_vram_clicked = true;
                            }
                        }
                    });
                    ui.end_row();
                });

            ui.separator();

            // 4. Pre-Flight Environment Diagnostics
            ui.horizontal(|ui| {
                ui.heading("Pre-Flight Environment Diagnostics");
                if ui
                    .add_enabled(
                        !diagnostics_running,
                        egui::Button::new("🛠 Run Diagnostics"),
                    )
                    .on_hover_text(
                        "Check Python venv, PyTorch ROCm/CUDA GPU, ML packages, Blender, scripts, and Local LLM",
                    )
                    .clicked()
                {
                    action.run_diagnostics_clicked = true;
                }
                if diagnostics_running {
                    ui.add(egui::Spinner::new().size(15.0));
                    ui.weak("Probing environment...");
                } else if let Some(rep) = diagnostics {
                    ui.weak(format!("Checked at {}", rep.checked_at));
                }
            });

            if let Some(report) = diagnostics {
                let dark = ui.visuals().dark_mode;
                let pass_col = if dark {
                    egui::Color32::from_rgb(90, 215, 125)
                } else {
                    egui::Color32::from_rgb(25, 135, 60)
                };
                let warn_col = if dark {
                    egui::Color32::from_rgb(240, 185, 75)
                } else {
                    egui::Color32::from_rgb(180, 110, 10)
                };
                let fail_col = if dark {
                    egui::Color32::from_rgb(245, 95, 95)
                } else {
                    egui::Color32::from_rgb(195, 40, 40)
                };

                egui::Frame::group(ui.style())
                    .inner_margin(egui::Margin::same(8))
                    .corner_radius(6.0)
                    .show(ui, |ui| {
                        for item in &report.items {
                            let (kind, col) = match item.status {
                                DiagnosticStatus::Pass => (StatusIconKind::Check, pass_col),
                                DiagnosticStatus::Warn => (StatusIconKind::Warn, warn_col),
                                DiagnosticStatus::Fail => (StatusIconKind::Cross, fail_col),
                            };
                            ui.horizontal_wrapped(|ui| {
                                paint_status_icon(ui, kind, col);
                                ui.strong(format!("{}:", item.name));
                                ui.label(&item.detail);
                            });
                        }
                    });
            }

            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("↺ Reset Defaults").clicked() {
                    let keep_python = config.python_venv_path.clone();
                    let prev_dark = config.dark_mode;
                    *config = AppConfig::default();
                    if !keep_python.trim().is_empty() {
                        config.python_venv_path = keep_python;
                    }
                    action.config_changed = true;
                    if config.dark_mode != prev_dark {
                        action.theme_changed = true;
                    }
                }
                ui.weak("Changes are saved automatically to config.json.");
            });
        });

    action
}

/// Renders a compact `✓` / `⚠` validation badge for an executable path.
pub fn render_binary_badge(ui: &mut egui::Ui, status: &BinaryStatus) {
    let dark = ui.visuals().dark_mode;
    let ok_col = if dark {
        egui::Color32::from_rgb(90, 210, 120)
    } else {
        egui::Color32::from_rgb(25, 135, 60)
    };
    let warn_col = if dark {
        egui::Color32::from_rgb(235, 175, 70)
    } else {
        egui::Color32::from_rgb(180, 110, 10)
    };
    let err_col = if dark {
        egui::Color32::from_rgb(235, 105, 95)
    } else {
        egui::Color32::from_rgb(195, 40, 40)
    };

    let (kind, col, text, tip) = match status {
        BinaryStatus::Valid(resolved) => (
            StatusIconKind::Check,
            ok_col,
            "Found",
            format!("Resolved: {}", resolved.display()),
        ),
        BinaryStatus::Empty => (
            StatusIconKind::Warn,
            warn_col,
            "Empty",
            "Enter the path to the executable.".to_string(),
        ),
        BinaryStatus::NotFound(raw) => (
            StatusIconKind::Cross,
            err_col,
            "Missing",
            format!("Executable not found: {raw}"),
        ),
    };

    if ui.layout().main_dir() == egui::Direction::RightToLeft {
        ui.colored_label(col, text).on_hover_text(&tip);
        paint_status_icon(ui, kind, col).on_hover_text(&tip);
    } else {
        paint_status_icon(ui, kind, col).on_hover_text(&tip);
        ui.colored_label(col, text).on_hover_text(&tip);
    }
}
