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

    pub fn predict_rgb(&mut self, img: &RgbImage, points: &[Point], max_dim: Option<usize>) -> Result<GrayImage, String> {
        let (orig_w, orig_h) = img.dimensions();
        let scale = match max_dim {
            Some(m) if m > 0 => {
                let orig_max = (orig_w.max(orig_h)) as f32;
                if orig_max > m as f32 { m as f32 / orig_max } else { 1.0f32 }
            }
            _ => 1.0f32,
        };
        let model_w = (((orig_w as f32 * scale).round() as usize).max(32) / 16) * 16;
        let model_h = (((orig_h as f32 * scale).round() as usize).max(32) / 16) * 16;

        let resized_img = if orig_w as usize != model_w || orig_h as usize != model_h {
            image::imageops::resize(img, model_w as u32, model_h as u32, image::imageops::FilterType::Triangle)
        } else {
            img.clone()
        };

        let num_pixels = model_w * model_h;
        let mut img_vec = vec![0.0f32; 3 * num_pixels];
        for y in 0..model_h {
            for x in 0..model_w {
                let p = resized_img.get_pixel(x as u32, y as u32);
                let idx = y * model_w + x;
                img_vec[0 * num_pixels + idx] = p[0] as f32 / 255.0;
                img_vec[1 * num_pixels + idx] = p[1] as f32 / 255.0;
                img_vec[2 * num_pixels + idx] = p[2] as f32 / 255.0;
            }
        }

        let mut coord_vec = vec![0.0f32; 3 * num_pixels];
        let r = 4i64;
        let r_sq = r * r;

        for pt in points {
            let cx = pt.x.clamp(0.0, 1.0);
            let cy = pt.y.clamp(0.0, 1.0);
            let px = (cx * (model_w - 1) as f32).round() as i64;
            let py = (cy * (model_h - 1) as f32).round() as i64;
            let ch = if pt.is_positive() { 1 } else { 2 };

            let y_min = (py - r).max(0) as usize;
            let y_max = (py + r).min(model_h as i64 - 1) as usize;
            let x_min = (px - r).max(0) as usize;
            let x_max = (px + r).min(model_w as i64 - 1) as usize;

            for y in y_min..=y_max {
                for x in x_min..=x_max {
                    let dy = y as i64 - py;
                    let dx = x as i64 - px;
                    if dx * dx + dy * dy <= r_sq {
                        let idx = y * model_w + x;
                        coord_vec[ch * num_pixels + idx] = 1.0;
                    }
                }
            }
        }

        let img_val = ort::value::Tensor::from_array(([1, 3, model_h, model_w], img_vec))
            .map_err(|e| e.to_string())?;
        let coord_val = ort::value::Tensor::from_array(([1, 3, model_h, model_w], coord_vec))
            .map_err(|e| e.to_string())?;

        let outputs = self.session.run(ort::inputs![img_val, coord_val])
            .map_err(|e| e.to_string())?;

        let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;

        let mut out_mask = GrayImage::new(orig_w, orig_h);
        for orig_y in 0..orig_h {
            let my_f = (orig_y as f32 / (orig_h - 1).max(1) as f32) * (model_h - 1) as f32;
            let y0 = (my_f.floor() as usize).min(model_h - 1);
            let y1 = (y0 + 1).min(model_h - 1);
            let wy = my_f - y0 as f32;

            for orig_x in 0..orig_w {
                let mx_f = (orig_x as f32 / (orig_w - 1).max(1) as f32) * (model_w - 1) as f32;
                let x0 = (mx_f.floor() as usize).min(model_w - 1);
                let x1 = (x0 + 1).min(model_w - 1);
                let wx = mx_f - x0 as f32;

                let p00 = out_slice[y0 * model_w + x0];
                let p01 = out_slice[y0 * model_w + x1];
                let p10 = out_slice[y1 * model_w + x0];
                let p11 = out_slice[y1 * model_w + x1];

                let prob = (p00 * (1.0 - wx) + p01 * wx) * (1.0 - wy) + (p10 * (1.0 - wx) + p11 * wx) * wy;
                let val = if prob > 0.5 { 255u8 } else { 0u8 };
                out_mask.put_pixel(orig_x, orig_y, Luma([val]));
            }
        }

        Ok(out_mask)
    }

    pub fn predict_rgba_raw(
        &mut self,
        rgba_slice: &[f32],
        w: usize,
        h: usize,
        points: &[Point],
        max_dim: Option<usize>,
        flip_y: bool,
    ) -> Result<Vec<u8>, String> {
        let scale = match max_dim {
            Some(m) if m > 0 => {
                let orig_max = (w.max(h)) as f32;
                if orig_max > m as f32 { m as f32 / orig_max } else { 1.0f32 }
            }
            _ => 1.0f32,
        };
        let model_w = (((w as f32 * scale).round() as usize).max(32) / 16) * 16;
        let model_h = (((h as f32 * scale).round() as usize).max(32) / 16) * 16;

        let num_pixels = model_w * model_h;
        let mut img_vec = vec![0.0f32; 3 * num_pixels];

        for y in 0..model_h {
            let orig_y = ((y as f32 / model_h as f32) * h as f32).min((h - 1) as f32) as usize;
            let src_y = if flip_y { h - 1 - orig_y } else { orig_y };
            for x in 0..model_w {
                let orig_x = ((x as f32 / model_w as f32) * w as f32).min((w - 1) as f32) as usize;
                let src_idx = (src_y * w + orig_x) * 4;
                let dst_idx = y * model_w + x;
                img_vec[0 * num_pixels + dst_idx] = rgba_slice[src_idx + 0];
                img_vec[1 * num_pixels + dst_idx] = rgba_slice[src_idx + 1];
                img_vec[2 * num_pixels + dst_idx] = rgba_slice[src_idx + 2];
            }
        }

        let mut coord_vec = vec![0.0f32; 3 * num_pixels];
        let r = 4i64;
        let r_sq = r * r;

        for pt in points {
            let cx = pt.x.clamp(0.0, 1.0);
            let cy = pt.y.clamp(0.0, 1.0);
            let px = (cx * (model_w - 1) as f32).round() as i64;
            let py = if flip_y {
                ((1.0 - cy) * (model_h - 1) as f32).round() as i64
            } else {
                (cy * (model_h - 1) as f32).round() as i64
            };
            let ch = if pt.is_positive() { 1 } else { 2 };

            let y_min = (py - r).max(0) as usize;
            let y_max = (py + r).min(model_h as i64 - 1) as usize;
            let x_min = (px - r).max(0) as usize;
            let x_max = (px + r).min(model_w as i64 - 1) as usize;

            for y in y_min..=y_max {
                for x in x_min..=x_max {
                    let dy = y as i64 - py;
                    let dx = x as i64 - px;
                    if dx * dx + dy * dy <= r_sq {
                        let idx = y * model_w + x;
                        coord_vec[ch * num_pixels + idx] = 1.0;
                    }
                }
            }
        }

        let img_val = ort::value::Tensor::from_array(([1, 3, model_h, model_w], img_vec))
            .map_err(|e| e.to_string())?;
        let coord_val = ort::value::Tensor::from_array(([1, 3, model_h, model_w], coord_vec))
            .map_err(|e| e.to_string())?;

        let outputs = self.session.run(ort::inputs![img_val, coord_val])
            .map_err(|e| e.to_string())?;

        let (_, out_slice) = outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;

        let mut out_mask = vec![0u8; w * h];
        for orig_y in 0..h {
            let dst_y = if flip_y { h - 1 - orig_y } else { orig_y };
            let my_f = (orig_y as f32 / (h - 1).max(1) as f32) * (model_h - 1) as f32;
            let y0 = (my_f.floor() as usize).min(model_h - 1);
            let y1 = (y0 + 1).min(model_h - 1);
            let wy = my_f - y0 as f32;

            for orig_x in 0..w {
                let mx_f = (orig_x as f32 / (w - 1).max(1) as f32) * (model_w - 1) as f32;
                let x0 = (mx_f.floor() as usize).min(model_w - 1);
                let x1 = (x0 + 1).min(model_w - 1);
                let wx = mx_f - x0 as f32;

                let p00 = out_slice[y0 * model_w + x0];
                let p01 = out_slice[y0 * model_w + x1];
                let p10 = out_slice[y1 * model_w + x0];
                let p11 = out_slice[y1 * model_w + x1];

                let prob = (p00 * (1.0 - wx) + p01 * wx) * (1.0 - wy) + (p10 * (1.0 - wx) + p11 * wx) * wy;
                let val = if prob > 0.5 { 255u8 } else { 0u8 };
                out_mask[dst_y * w + orig_x] = val;
            }
        }

        Ok(out_mask)
    }


}
