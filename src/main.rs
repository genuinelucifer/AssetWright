use assetwright::app::AssetWrightApp;
use eframe::{NativeOptions, egui};

fn main() -> eframe::Result {
    let options = NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_title("AssetWright v0.1")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 640.0]),
        ..Default::default()
    };

    eframe::run_native(
        "AssetWright",
        options,
        Box::new(|cc| Ok(Box::new(AssetWrightApp::new(cc)))),
    )
}
