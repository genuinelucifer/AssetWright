mod app;
mod config;
mod state;
mod ui;

use app::AssetGeneratorApp;
use eframe::{NativeOptions, egui};

fn main() -> eframe::Result {
    let options = NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("AI Game Asset Generator v0.1")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 640.0]),
        ..Default::default()
    };

    eframe::run_native(
        "AI Game Asset Generator",
        options,
        Box::new(|cc| Ok(Box::new(AssetGeneratorApp::new(cc)))),
    )
}
