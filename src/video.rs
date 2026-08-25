use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use image::{GenericImageView, RgbImage};

pub struct VideoSource {
    pub path: PathBuf,
    pub is_video_file: bool,
    pub image_files: Vec<PathBuf>,
    pub frame_count: usize,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub temp_extract_dir: Option<PathBuf>,
    cache: Mutex<HashMap<usize, RgbImage>>,
}

impl VideoSource {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref().to_path_buf();
        if !p.exists() {
            return Err(format!("File or directory does not exist: {:?}", p));
        }

        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let is_video = ["mp4", "mov", "avi", "mkv", "webm"].contains(&ext.as_str());

        if is_video {
            let (count, w, h, fps) = Self::probe_video(&p)?;
            let tmp_extract_dir = std::env::temp_dir().join(format!("ai_roto_extract_{}_{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis()));
            let _ = fs::create_dir_all(&tmp_extract_dir);

            let out_pattern = tmp_extract_dir.join("frame_%06d.png");
            let _ = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i", p.to_str().unwrap(),
                    "-q:v", "2",
                    out_pattern.to_str().unwrap(),
                ])
                .output();

            let mut entries: Vec<PathBuf> = fs::read_dir(&tmp_extract_dir)
                .map_err(|e| e.to_string())?
                .filter_map(|r| r.ok().map(|e| e.path()))
                .filter(|f| f.extension().map_or(false, |e| e == "png"))
                .collect();
            entries.sort();

            let actual_count = if !entries.is_empty() { entries.len() } else { count.max(1) };

            let mut cache = HashMap::new();
            if let Some(first_file) = entries.first() {
                if let Ok(img) = image::open(first_file) {
                    cache.insert(0, img.to_rgb8());
                }
            }

            Ok(Self {
                path: p,
                is_video_file: true,
                image_files: entries,
                frame_count: actual_count,
                width: w,
                height: h,
                fps,
                temp_extract_dir: Some(tmp_extract_dir),
                cache: Mutex::new(cache),
            })
        } else if p.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(&p)
                .map_err(|e| e.to_string())?
                .filter_map(|r| r.ok().map(|e| e.path()))
                .filter(|p| {
                    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
                    ["png", "jpg", "jpeg", "webp", "bmp", "exr", "tif", "tiff"].contains(&ext.as_str())
                })
                .collect();
            entries.sort();
            if entries.is_empty() {
                return Err(format!("No image files found in directory: {:?}", p));
            }
            let first_img = image::open(&entries[0]).map_err(|e| e.to_string())?.to_rgb8();
            let (w, h) = first_img.dimensions();
            let count = entries.len();

            let mut cache = HashMap::new();
            cache.insert(0, first_img);

            Ok(Self {
                path: p,
                is_video_file: false,
                image_files: entries,
                frame_count: count,
                width: w,
                height: h,
                fps: 24.0,
                temp_extract_dir: None,
                cache: Mutex::new(cache),
            })
        } else {
            // Check if single image file is part of a sequence directory
            let parent_dir = p.parent();
            let file_stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let has_digits = file_stem.chars().any(|c| c.is_ascii_digit());

            if let Some(parent) = parent_dir {
                if has_digits {
                    if let Ok(rd) = fs::read_dir(parent) {
                        let mut entries: Vec<PathBuf> = rd
                            .filter_map(|r| r.ok().map(|e| e.path()))
                            .filter(|f| {
                                let f_ext = f.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
                                ["png", "jpg", "jpeg", "webp", "bmp", "exr", "tif", "tiff"].contains(&f_ext.as_str())
                            })
                            .collect();
                        entries.sort();

                        if entries.len() > 1 {
                            let first_img = image::open(&entries[0]).map_err(|e| e.to_string())?.to_rgb8();
                            let (w, h) = first_img.dimensions();
                            let count = entries.len();
                            let mut cache = HashMap::new();
                            cache.insert(0, first_img);

                            return Ok(Self {
                                path: parent.to_path_buf(),
                                is_video_file: false,
                                image_files: entries,
                                frame_count: count,
                                width: w,
                                height: h,
                                fps: 24.0,
                                temp_extract_dir: None,
                                cache: Mutex::new(cache),
                            });
                        }
                    }
                }
            }

            let first_img = image::open(&p).map_err(|e| e.to_string())?.to_rgb8();
            let (w, h) = first_img.dimensions();
            let mut cache = HashMap::new();
            cache.insert(0, first_img);

            Ok(Self {
                path: p.clone(),
                is_video_file: false,
                image_files: vec![p],
                frame_count: 1,
                width: w,
                height: h,
                fps: 24.0,
                temp_extract_dir: None,
                cache: Mutex::new(cache),
            })
        }
    }

    pub fn get_frame(&self, frame_idx: usize) -> Result<RgbImage, String> {
        let mut cache = self.cache.lock().unwrap();
        if let Some(img) = cache.get(&frame_idx) {
            return Ok(img.clone());
        }

        let img = if self.is_video_file || !self.image_files.is_empty() {
            if frame_idx >= self.image_files.len() {
                return Err(format!("Frame index {} out of bounds (total {})", frame_idx, self.image_files.len()));
            }
            let file_path = &self.image_files[frame_idx];
            image::open(file_path).map_err(|e| format!("Failed to load {:?}: {}", file_path, e))?.to_rgb8()
        } else {
            return Err("No video frames available".to_string());
        };

        if cache.len() > 30 {
            cache.clear();
        }
        cache.insert(frame_idx, img.clone());
        Ok(img)
    }

    fn probe_video(path: &Path) -> Result<(usize, u32, u32, f32), String> {
        let output = Command::new("ffprobe")
            .args([
                "-v", "error",
                "-select_streams", "v:0",
                "-count_packets",
                "-show_entries", "stream=width,height,nb_read_packets,r_frame_rate,duration_ts",
                "-of", "csv=p=0",
                path.to_str().unwrap(),
            ])
            .output()
            .map_err(|e| format!("Failed to run ffprobe: {}", e))?;

        let out_str = String::from_utf8_lossy(&output.stdout);
        let parts: Vec<&str> = out_str.trim().split(',').collect();

        if parts.len() < 3 {
            return Err(format!("ffprobe output too short: {}", out_str));
        }

        let w: u32 = parts[0].parse().unwrap_or(1920);
        let h: u32 = parts[1].parse().unwrap_or(1080);
        let fps_str = parts[2];
        let fps = if fps_str.contains('/') {
            let num_den: Vec<&str> = fps_str.split('/').collect();
            let num: f32 = num_den[0].parse().unwrap_or(24.0);
            let den: f32 = num_den.get(1).and_then(|d| d.parse().ok()).unwrap_or(1.0);
            num / den.max(1.0)
        } else {
            fps_str.parse().unwrap_or(24.0)
        };

        let count: usize = parts.get(3).and_then(|c| c.parse().ok()).unwrap_or(100);

        Ok((count, w, h, fps))
    }
}

impl Drop for VideoSource {
    fn drop(&mut self) {
        if let Some(ref dir) = self.temp_extract_dir {
            let _ = fs::remove_dir_all(dir);
        }
    }
}
