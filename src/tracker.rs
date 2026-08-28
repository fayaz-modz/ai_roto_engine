use std::collections::HashMap;
use std::path::{Path, PathBuf};
use image::{GrayImage, RgbImage, RgbaImage, Rgba};
use crate::models::cutie::{CutieEngine, LayerMemory};
use crate::models::ritm::RitmSegmenter;
use crate::models::vitmatte::{generate_trimap, VitMatte};
use crate::types::{Layer, ViewMode};

pub struct TrackerSession {
    pub models_dir: PathBuf,
    pub layers: Vec<Layer>,
    pub active_layer_id: usize,
    pub next_layer_id: usize,
    pub cutie: Option<CutieEngine>,
    pub segmenter: Option<RitmSegmenter>,
    pub vitmatte: Option<VitMatte>,
    pub memories: HashMap<usize, LayerMemory>,
}

impl TrackerSession {
    pub fn new(models_dir: &Path) -> Self {
        let mut session = Self {
            models_dir: models_dir.to_path_buf(),
            layers: Vec::new(),
            active_layer_id: 0,
            next_layer_id: 1,
            cutie: None,
            segmenter: None,
            vitmatte: None,
            memories: HashMap::new(),
        };

        let initial_layer = Layer::new(0, "Subject".to_string(), [46, 204, 113, 200]);
        session.layers.push(initial_layer);
        session
    }

    pub fn load_models(&mut self) -> Result<(), String> {
        let ritm_path = self.models_dir.join("ritm_interactive_segmenter.onnx");
        if ritm_path.exists() && self.segmenter.is_none() {
            if let Ok(seg) = RitmSegmenter::new(&ritm_path) {
                self.segmenter = Some(seg);
            }
        }

        if self.cutie.is_none() {
            if let Ok(cutie) = CutieEngine::new(&self.models_dir) {
                self.cutie = Some(cutie);
            }
        }

        let vitmatte_path = self.models_dir.join("vitmatte_small.onnx");
        if vitmatte_path.exists() && self.vitmatte.is_none() {
            if let Ok(vm) = VitMatte::new(&vitmatte_path) {
                self.vitmatte = Some(vm);
            }
        }

        Ok(())
    }

    pub fn add_layer(&mut self, name: String) -> usize {
        let id = self.next_layer_id;
        self.next_layer_id += 1;
        let color = Layer::default_color(id);
        self.layers.push(Layer::new(id, name, color));
        self.active_layer_id = id;
        id
    }

    pub fn remove_layer(&mut self, layer_id: usize) {
        if self.layers.len() <= 1 {
            return;
        }
        self.layers.retain(|l| l.id != layer_id);
        self.memories.remove(&layer_id);
        if self.active_layer_id == layer_id {
            self.active_layer_id = self.layers.first().map(|l| l.id).unwrap_or(0);
        }
    }

    pub fn select_layer(&mut self, layer_id: usize) {
        if self.layers.iter().any(|l| l.id == layer_id) {
            self.active_layer_id = layer_id;
        }
    }

    pub fn get_layer_mut(&mut self, layer_id: usize) -> Option<&mut Layer> {
        self.layers.iter_mut().find(|l| l.id == layer_id)
    }

    pub fn get_layer(&self, layer_id: usize) -> Option<&Layer> {
        self.layers.iter().find(|l| l.id == layer_id)
    }

    pub fn update_live_preview(&mut self, layer_id: usize, frame_idx: usize, img: &RgbImage) -> Result<Option<GrayImage>, String> {
        self.load_models()?;

        let points = {
            let layer = self.get_layer(layer_id).ok_or("Layer not found")?;
            layer.points_per_frame.get(&frame_idx).cloned().unwrap_or_default()
        };

        if points.is_empty() {
            if let Some(layer) = self.get_layer_mut(layer_id) {
                layer.keyframe_masks.remove(&frame_idx);
                layer.feather_masks.remove(&frame_idx);
                layer.trimap_masks.remove(&frame_idx);
            }
            return Ok(None);
        }

        let seg = self.segmenter.as_mut().ok_or("RITM segmenter model not loaded")?;
        let mask = seg.predict_rgb(img, &points, Some(960))?;


        if let Some(layer) = self.get_layer_mut(layer_id) {
            layer.keyframe_masks.insert(frame_idx, mask.clone());
            layer.feather_masks.remove(&frame_idx);
            layer.trimap_masks.remove(&frame_idx);
        }

        if let Some(mem) = self.memories.get_mut(&layer_id) {
            mem.truncate_after(frame_idx);
        }

        Ok(Some(mask))
    }

    pub fn process_feather_for_layer(&mut self, layer_id: usize, frame_idx: usize, img: &RgbImage) -> Result<(GrayImage, GrayImage), String> {
        self.load_models()?;
        let radius = {
            let layer = self.get_layer(layer_id).ok_or("Layer not found")?;
            layer.feather_radius
        };

        let base_mask = {
            let layer = self.get_layer(layer_id).ok_or("Layer not found")?;
            layer.keyframe_masks.get(&frame_idx)
                .or_else(|| layer.tracked_masks.get(&frame_idx))
                .cloned()
                .ok_or("No mask found on current frame for active layer")?
        };

        let vm = self.vitmatte.as_mut().ok_or("ViTMatte model not loaded")?;
        let (feathered, trimap) = vm.refine_mask(img, &base_mask, radius)?;

        if let Some(layer) = self.get_layer_mut(layer_id) {
            layer.feather_masks.insert(frame_idx, feathered.clone());
            layer.trimap_masks.insert(frame_idx, trimap.clone());
        }

        Ok((feathered, trimap))
    }

    pub fn set_keyframe_mask(&mut self, layer_id: usize, frame_idx: usize, mask: GrayImage) {
        if let Some(layer) = self.get_layer_mut(layer_id) {
            layer.keyframe_masks.insert(frame_idx, mask);
        }
        if let Some(mem) = self.memories.get_mut(&layer_id) {
            mem.truncate_after(frame_idx);
        }
    }

    pub fn reset_all_memories(&mut self) {
        for mem in self.memories.values_mut() {
            mem.clear();
        }
    }

    pub fn step_frame(&mut self, frame_idx: usize, img: &RgbImage) -> Result<HashMap<usize, GrayImage>, String> {
        self.load_models()?;
        let cutie = self.cutie.as_mut().ok_or("Cutie engine not loaded")?;
        let feat = cutie.encode_image(img)?;
        let (orig_w, orig_h) = img.dimensions();

        let mut results = HashMap::new();

        for layer in &mut self.layers {
            if !layer.visible {
                continue;
            }

            let layer_id = layer.id;
            let mem = self.memories.entry(layer_id).or_default();

            let mut final_mask = if let Some(kf_mask) = layer.keyframe_masks.get(&frame_idx) {
                let _ = cutie.memorize_mask(&feat, kf_mask, frame_idx, mem);
                kf_mask.clone()
            } else if let Some(pts) = layer.points_per_frame.get(&frame_idx).cloned() {
                if !pts.is_empty() && self.segmenter.is_some() {
                    let seg = self.segmenter.as_mut().unwrap();
                    let mask = seg.predict_rgb(img, &pts, Some(960))?;
                    layer.keyframe_masks.insert(frame_idx, mask.clone());

                    let _ = cutie.memorize_mask(&feat, &mask, frame_idx, mem);
                    mask
                } else if !mem.keys.is_empty() {
                    let should_update_mem = frame_idx % 5 == 0;
                    cutie.segment_with_memory(&feat, frame_idx, mem, orig_w, orig_h, should_update_mem)?
                } else {
                    GrayImage::new(orig_w, orig_h)
                }
            } else if !mem.keys.is_empty() {
                let should_update_mem = frame_idx % 5 == 0;
                cutie.segment_with_memory(&feat, frame_idx, mem, orig_w, orig_h, should_update_mem)?
            } else {
                GrayImage::new(orig_w, orig_h)
            };

            if layer.use_feather && self.vitmatte.is_some() {
                let vm = self.vitmatte.as_mut().unwrap();
                if let Ok((feathered, trimap)) = vm.refine_mask(img, &final_mask, layer.feather_radius) {
                    layer.feather_masks.insert(frame_idx, feathered.clone());
                    layer.trimap_masks.insert(frame_idx, trimap);
                    final_mask = feathered;
                }
            }

            layer.tracked_masks.insert(frame_idx, final_mask.clone());
            results.insert(layer_id, final_mask);
        }

        Ok(results)
    }

    pub fn render_view(
        &self,
        frame_idx: usize,
        mode: ViewMode,
        rgb_frame: &RgbImage,
    ) -> RgbaImage {
        let (w, h) = rgb_frame.dimensions();
        let mut out = RgbaImage::new(w, h);

        match mode {
            ViewMode::Composite => {
                let overlay = self.get_combined_overlay(frame_idx, w, h);
                for y in 0..h {
                    for x in 0..w {
                        let src = rgb_frame.get_pixel(x, y);
                        let ov = overlay.get_pixel(x, y);
                        let ov_a = ov[3] as f32 / 255.0;

                        let cr = ((src[0] as f32 * (1.0 - ov_a)) + (ov[0] as f32 * ov_a)) as u8;
                        let cg = ((src[1] as f32 * (1.0 - ov_a)) + (ov[1] as f32 * ov_a)) as u8;
                        let cb = ((src[2] as f32 * (1.0 - ov_a)) + (ov[2] as f32 * ov_a)) as u8;
                        out.put_pixel(x, y, Rgba([cr, cg, cb, 255]));
                    }
                }
            }
            ViewMode::BinaryMask => {
                let active_layer = self.get_layer(self.active_layer_id);
                let mask = active_layer.and_then(|l| {
                    l.keyframe_masks.get(&frame_idx).or_else(|| l.tracked_masks.get(&frame_idx))
                });

                for y in 0..h {
                    for x in 0..w {
                        let val = mask.map(|m| m.get_pixel(x, y)[0]).unwrap_or(0);
                        let b_val = if val > 128 { 255 } else { 0 };
                        out.put_pixel(x, y, Rgba([b_val, b_val, b_val, 255]));
                    }
                }
            }
            ViewMode::Trimap => {
                let active_layer = self.get_layer(self.active_layer_id);
                let trimap = active_layer.and_then(|l| l.trimap_masks.get(&frame_idx));
                let base_mask = active_layer.and_then(|l| {
                    l.keyframe_masks.get(&frame_idx).or_else(|| l.tracked_masks.get(&frame_idx))
                });

                if let Some(tm) = trimap {
                    for y in 0..h {
                        for x in 0..w {
                            let v = tm.get_pixel(x, y)[0];
                            out.put_pixel(x, y, Rgba([v, v, v, 255]));
                        }
                    }
                } else if let Some(bm) = base_mask {
                    let (tm, _, _) = generate_trimap(bm, active_layer.map(|l| l.feather_radius).unwrap_or(3));
                    for y in 0..h {
                        for x in 0..w {
                            let v = tm.get_pixel(x, y)[0];
                            out.put_pixel(x, y, Rgba([v, v, v, 255]));
                        }
                    }
                } else {
                    for y in 0..h {
                        for x in 0..w {
                            out.put_pixel(x, y, Rgba([0, 0, 0, 255]));
                        }
                    }
                }
            }
            ViewMode::FeatherMatte => {
                let active_layer = self.get_layer(self.active_layer_id);
                let feather = active_layer.and_then(|l| l.feather_masks.get(&frame_idx));
                let base_mask = active_layer.and_then(|l| {
                    l.keyframe_masks.get(&frame_idx).or_else(|| l.tracked_masks.get(&frame_idx))
                });

                for y in 0..h {
                    for x in 0..w {
                        let val = if let Some(fm) = feather {
                            fm.get_pixel(x, y)[0]
                        } else if let Some(bm) = base_mask {
                            bm.get_pixel(x, y)[0]
                        } else {
                            0
                        };
                        out.put_pixel(x, y, Rgba([val, val, val, 255]));
                    }
                }
            }
            ViewMode::GreenScreen => {
                let active_layer = self.get_layer(self.active_layer_id);
                let alpha_mask = active_layer.and_then(|l| {
                    l.feather_masks.get(&frame_idx)
                        .or_else(|| l.keyframe_masks.get(&frame_idx))
                        .or_else(|| l.tracked_masks.get(&frame_idx))
                });

                let bg_color = [0u8, 255, 0]; // Bright green
                for y in 0..h {
                    for x in 0..w {
                        let src = rgb_frame.get_pixel(x, y);
                        let a = alpha_mask.map(|m| m.get_pixel(x, y)[0] as f32 / 255.0).unwrap_or(0.0);

                        let cr = ((src[0] as f32 * a) + (bg_color[0] as f32 * (1.0 - a))) as u8;
                        let cg = ((src[1] as f32 * a) + (bg_color[1] as f32 * (1.0 - a))) as u8;
                        let cb = ((src[2] as f32 * a) + (bg_color[2] as f32 * (1.0 - a))) as u8;
                        out.put_pixel(x, y, Rgba([cr, cg, cb, 255]));
                    }
                }
            }
            ViewMode::Checkerboard => {
                let active_layer = self.get_layer(self.active_layer_id);
                let alpha_mask = active_layer.and_then(|l| {
                    l.feather_masks.get(&frame_idx)
                        .or_else(|| l.keyframe_masks.get(&frame_idx))
                        .or_else(|| l.tracked_masks.get(&frame_idx))
                });

                for y in 0..h {
                    for x in 0..w {
                        let src = rgb_frame.get_pixel(x, y);
                        let a = alpha_mask.map(|m| m.get_pixel(x, y)[0] as f32 / 255.0).unwrap_or(0.0);

                        let check = ((x / 16) + (y / 16)) % 2 == 0;
                        let bg_val = if check { 200u8 } else { 120u8 };

                        let cr = ((src[0] as f32 * a) + (bg_val as f32 * (1.0 - a))) as u8;
                        let cg = ((src[1] as f32 * a) + (bg_val as f32 * (1.0 - a))) as u8;
                        let cb = ((src[2] as f32 * a) + (bg_val as f32 * (1.0 - a))) as u8;
                        out.put_pixel(x, y, Rgba([cr, cg, cb, 255]));
                    }
                }
            }
        }

        out
    }

    pub fn get_combined_overlay(&self, frame_idx: usize, width: u32, height: u32) -> RgbaImage {
        let mut overlay = RgbaImage::new(width, height);

        for layer in &self.layers {
            if !layer.visible {
                continue;
            }

            let mask = layer.feather_masks.get(&frame_idx)
                .or_else(|| layer.keyframe_masks.get(&frame_idx))
                .or_else(|| layer.tracked_masks.get(&frame_idx));

            if let Some(m) = mask {
                let [r, g, b, a] = layer.color;
                for y in 0..height {
                    for x in 0..width {
                        let m_val = if x < m.width() && y < m.height() {
                            m.get_pixel(x, y)[0]
                        } else {
                            0
                        };

                        if m_val > 10 {
                            let alpha_factor = (m_val as f32 / 255.0) * (a as f32 / 255.0);
                            let dst = overlay.get_pixel_mut(x, y);
                            dst[0] = ((dst[0] as f32 * (1.0 - alpha_factor)) + (r as f32 * alpha_factor)) as u8;
                            dst[1] = ((dst[1] as f32 * (1.0 - alpha_factor)) + (g as f32 * alpha_factor)) as u8;
                            dst[2] = ((dst[2] as f32 * (1.0 - alpha_factor)) + (b as f32 * alpha_factor)) as u8;
                            dst[3] = (dst[3] as f32 + (alpha_factor * 255.0)).min(255.0) as u8;
                        }
                    }
                }
            }
        }

        overlay
    }
}
