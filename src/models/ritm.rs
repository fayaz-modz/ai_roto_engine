use std::path::Path;
use image::{GrayImage, Luma, RgbImage};
use ort::session::Session;
use crate::models::create_cpu_session;
use crate::types::Point;

pub struct RitmSegmenter {
    session: Session,
}

impl RitmSegmenter {
    pub fn new(model_path: &Path) -> Result<Self, String> {
        let session = create_cpu_session(model_path)?;
        Ok(Self { session })
    }

    pub fn predict_rgb(&mut self, img: &RgbImage, points: &[Point]) -> Result<GrayImage, String> {
        let (w, h) = img.dimensions();
        let num_pixels = (w * h) as usize;

        let mut img_vec = vec![0.0f32; 3 * num_pixels];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = img.get_pixel(x as u32, y as u32);
                let idx = y * w as usize + x;
                img_vec[0 * num_pixels + idx] = p[0] as f32 / 255.0;
                img_vec[1 * num_pixels + idx] = p[1] as f32 / 255.0;
                img_vec[2 * num_pixels + idx] = p[2] as f32 / 255.0;
            }
        }

        let mut coord_vec = vec![0.0f32; 3 * num_pixels];
        let r = 6i64;
        let r_sq = r * r;

        for pt in points {
            let cx = pt.x.clamp(0.0, 1.0);
            let cy = pt.y.clamp(0.0, 1.0);
            let px = (cx * (w - 1) as f32).round() as i64;
            let py = (cy * (h - 1) as f32).round() as i64;
            let ch = if pt.is_positive() { 1 } else { 2 };

            let y_min = (py - r).max(0) as usize;
            let y_max = (py + r).min(h as i64 - 1) as usize;
            let x_min = (px - r).max(0) as usize;
            let x_max = (px + r).min(w as i64 - 1) as usize;

            for y in y_min..=y_max {
                for x in x_min..=x_max {
                    let dy = y as i64 - py;
                    let dx = x as i64 - px;
                    if dx * dx + dy * dy <= r_sq {
                        let idx = y * w as usize + x;
                        coord_vec[ch * num_pixels + idx] = 1.0;
                    }
                }
            }
        }

        let img_val = ort::value::Tensor::from_array(([1, 3, h as usize, w as usize], img_vec))
            .map_err(|e| e.to_string())?;
        let coord_val = ort::value::Tensor::from_array(([1, 3, h as usize, w as usize], coord_vec))
            .map_err(|e| e.to_string())?;

        let outputs = self.session.run(ort::inputs![img_val, coord_val])
            .map_err(|e| e.to_string())?;

        let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;

        let mut mask = GrayImage::new(w, h);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let prob = out_slice[y * w as usize + x];
                let val = if prob > 0.5 { 255u8 } else { 0u8 };
                mask.put_pixel(x as u32, y as u32, Luma([val]));
            }
        }

        Ok(mask)
    }

    pub fn predict_rgba_raw(
        &mut self,
        rgba_slice: &[f32],
        w: usize,
        h: usize,
        points: &[Point],
        flip_y: bool,
    ) -> Result<Vec<u8>, String> {
        let num_pixels = w * h;
        let mut img_vec = vec![0.0f32; 3 * num_pixels];

        for y in 0..h {
            let src_y = if flip_y { h - 1 - y } else { y };
            for x in 0..w {
                let src_idx = (src_y * w + x) * 4;
                let dst_idx = y * w + x;
                img_vec[0 * num_pixels + dst_idx] = rgba_slice[src_idx + 0];
                img_vec[1 * num_pixels + dst_idx] = rgba_slice[src_idx + 1];
                img_vec[2 * num_pixels + dst_idx] = rgba_slice[src_idx + 2];
            }
        }

        let mut coord_vec = vec![0.0f32; 3 * num_pixels];
        let r = 6i64;
        let r_sq = r * r;

        for pt in points {
            let cx = pt.x.clamp(0.0, 1.0);
            let cy = pt.y.clamp(0.0, 1.0);
            let px = (cx * (w - 1) as f32).round() as i64;
            let py = if flip_y {
                ((1.0 - cy) * (h - 1) as f32).round() as i64
            } else {
                (cy * (h - 1) as f32).round() as i64
            };
            let ch = if pt.is_positive() { 1 } else { 2 };

            let y_min = (py - r).max(0) as usize;
            let y_max = (py + r).min(h as i64 - 1) as usize;
            let x_min = (px - r).max(0) as usize;
            let x_max = (px + r).min(w as i64 - 1) as usize;

            for y in y_min..=y_max {
                for x in x_min..=x_max {
                    let dy = y as i64 - py;
                    let dx = x as i64 - px;
                    if dx * dx + dy * dy <= r_sq {
                        let idx = y * w + x;
                        coord_vec[ch * num_pixels + idx] = 1.0;
                    }
                }
            }
        }

        let img_val = ort::value::Tensor::from_array(([1, 3, h, w], img_vec))
            .map_err(|e| e.to_string())?;
        let coord_val = ort::value::Tensor::from_array(([1, 3, h, w], coord_vec))
            .map_err(|e| e.to_string())?;

        let outputs = self.session.run(ort::inputs![img_val, coord_val])
            .map_err(|e| e.to_string())?;

        let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;

        let mut out_mask = vec![0u8; num_pixels];
        for y in 0..h {
            let dst_y = if flip_y { h - 1 - y } else { y };
            for x in 0..w {
                let prob = out_slice[y * w + x];
                let val = if prob > 0.5 { 255u8 } else { 0u8 };
                out_mask[dst_y * w + x] = val;
            }
        }

        Ok(out_mask)
    }
}
