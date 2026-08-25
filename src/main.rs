use clap::Parser;
use ai_roto::cli::{Cli, Commands, run_cli_propagation};
use ai_roto::gui::RotoApp;

fn main() -> eframe::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Some(Commands::Run {
            input,
            output,
            keyframes,
            start_frame,
            end_frame,
            feather,
            feather_radius,
        }) => {
            if let Err(e) = run_cli_propagation(
                &input,
                &output,
                &cli.models_dir,
                keyframes.as_deref(),
                start_frame,
                end_frame,
                feather,
                feather_radius,
            ) {
                eprintln!("[ai_roto error] {}", e);
                std::process::exit(1);
            }
            Ok(())
        }
        Some(Commands::Gui { input }) => {
            launch_gui(cli.models_dir, input)
        }
        None => {
            launch_gui(cli.models_dir, cli.input)
        }
    }
}

fn launch_gui(models_dir: std::path::PathBuf, initial_video: Option<std::path::PathBuf>) -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 600.0])
            .with_title("AI Roto Engine"),
        ..Default::default()
    };

    eframe::run_native(
        "AI Roto Engine",
        native_options,
        Box::new(move |cc| Ok(Box::new(RotoApp::new(cc, models_dir, initial_video)))),
    )
}
