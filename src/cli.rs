use std::collections::HashMap;
use std::path::{Path, PathBuf};
use clap::{Parser, Subcommand};
use crate::tracker::TrackerSession;
use crate::video::VideoSource;

#[derive(Parser, Debug)]
#[command(name = "ai_roto", version = "1.0.0", about = "AI Rotoscoping Engine (Cutie + ViTMatte + RITM)")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    #[arg(short, long, help = "Input video file or image sequence directory")]
    pub input: Option<PathBuf>,

    #[arg(short, long, help = "Path to models directory", default_value = "/data/projects/rotoscoping/blender_ai_roto/models")]
    pub models_dir: PathBuf,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    #[command(about = "Launch the interactive UI")]
    Gui {
        #[arg(short, long, help = "Input video file or image sequence directory")]
        input: Option<PathBuf>,
    },
    #[command(about = "Run headless video propagation")]
    Run {
        #[arg(short, long, help = "Input video file or image sequence directory", required = true)]
        input: PathBuf,

        #[arg(short, long, help = "Output directory for exported masks", default_value = "./output_masks")]
        output: PathBuf,

        #[arg(short, long, help = "JSON string or path to keyframes JSON (mapping frame to mask path)")]
        keyframes: Option<String>,

        #[arg(long, help = "Start frame index (0-based)", default_value_t = 0)]
        start_frame: usize,

        #[arg(long, help = "End frame index (0-based)")]
        end_frame: Option<usize>,

        #[arg(long, help = "Enable ViTMatte feather refinement")]
        feather: bool,

        #[arg(long, help = "Feather radius in pixels", default_value_t = 3)]
        feather_radius: usize,
    },
}

pub fn run_cli_propagation(
    input: &Path,
    output: &Path,
    models_dir: &Path,
    keyframes_arg: Option<&str>,
    start_frame: usize,
    end_frame: Option<usize>,
    feather: bool,
    feather_radius: usize,
) -> Result<(), String> {
    println!("[ai_roto] Opening video source: {:?}", input);
    let video_src = VideoSource::open(input)?;
    let total_frames = video_src.frame_count;
    let s_frame = start_frame.min(total_frames.saturating_sub(1));
    let e_frame = end_frame.unwrap_or(total_frames.saturating_sub(1)).min(total_frames.saturating_sub(1));

    println!("[ai_roto] Video loaded: {} frames ({}x{}) @ {:.1} fps", total_frames, video_src.width, video_src.height, video_src.fps);
    println!("[ai_roto] Propagating from frame {} to {}", s_frame, e_frame);

    let mut session = TrackerSession::new(models_dir);
    session.load_models()?;

    if let Some(layer) = session.get_layer_mut(0) {
        layer.use_feather = feather;
        layer.feather_radius = feather_radius;

        if let Some(kf_str) = keyframes_arg {
            let kf_json: HashMap<String, String> = if Path::new(kf_str).exists() {
                let content = std::fs::read_to_string(kf_str).map_err(|e| e.to_string())?;
                serde_json::from_str(&content).unwrap_or_default()
            } else {
                serde_json::from_str(kf_str).unwrap_or_default()
            };

            for (k, v) in kf_json {
                if let Ok(f_idx) = k.parse::<usize>() {
                    if let Ok(img) = image::open(&v) {
                        layer.keyframe_masks.insert(f_idx, img.to_luma8());
                    }
                }
            }
        }
    }

    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;

    for f in s_frame..=e_frame {
        let frame_img = video_src.get_frame(f)?;
        let results = session.step_frame(f, &frame_img)?;

        if let Some(mask) = results.get(&0) {
            let out_file = output.join(format!("mask_{:04}.png", f));
            let _ = mask.save(&out_file);
        }

        print!("\r[ai_roto] Processed frame {} / {}", f, e_frame);
        std::io::Write::flush(&mut std::io::stdout()).unwrap();
    }

    println!("\n[ai_roto] Done! Saved masks to {:?}", output);
    Ok(())
}
