pub mod ritm;
pub mod vitmatte;
pub mod cutie;

use std::path::Path;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;

pub fn create_session(model_path: &Path) -> Result<Session, String> {
    create_gpu_session(model_path)
}

pub fn create_cpu_session(model_path: &Path) -> Result<Session, String> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let b = Session::builder().map_err(|e| e.to_string())?;
    let b = b.with_intra_threads(num_threads).map_err(|e| e.to_string())?;
    let mut b = b.with_optimization_level(GraphOptimizationLevel::Level3).unwrap_or_else(|e| e.recover());

    b.commit_from_file(model_path).map_err(|e| format!("Failed to load {:?}: {}", model_path, e))
}

pub fn create_gpu_session(model_path: &Path) -> Result<Session, String> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let b = Session::builder().map_err(|e| e.to_string())?;
    let b = b.with_intra_threads(num_threads).map_err(|e| e.to_string())?;
    let b = b.with_optimization_level(GraphOptimizationLevel::Level3).unwrap_or_else(|e| e.recover());

    // Try GPU execution provider (WebGPU/Vulkan for AMD GPU)
    let mut b = b.with_execution_providers([ort::ep::WebGPU::default().build()])
        .unwrap_or_else(|e| e.recover());

    b.commit_from_file(model_path).map_err(|e| format!("Failed to load {:?}: {}", model_path, e))
}
