use std::path::Path;
use image::{GrayImage, Luma, RgbImage};
use ort::session::Session;
use rayon::prelude::*;
use crate::models::create_session;

pub fn dilate_mask(mask: &GrayImage, radius: usize) -> GrayImage {
    let (w, h) = mask.dimensions();
    let (w_us, h_us) = (w as usize, h as usize);
    let r = radius.max(1) as isize;

    let src = mask.as_raw();
    let mut temp = vec![0u8; w_us * h_us];

    // 1. Horizontal 1D max pass in parallel
    temp.par_chunks_mut(w_us).enumerate().for_each(|(y, row_out)| {
        let row_src = &src[y * w_us..(y + 1) * w_us];
        for x in 0..w_us {
            let x_i = x as isize;
            let x_min = (x_i - r).max(0) as usize;
            let x_max = (x_i + r).min(w_us as isize - 1) as usize;
            let mut max_val = 0u8;
            for kx in x_min..=x_max {
                let v = row_src[kx];
                if v > max_val {
                    max_val = v;
                    if max_val == 255 { break; }
                }
            }
            row_out[x] = max_val;
        }
    });

    // 2. Vertical 1D max pass in parallel across rows
    let mut out_raw = vec![0u8; w_us * h_us];
    out_raw.par_chunks_mut(w_us).enumerate().for_each(|(y, row_out)| {
        let y_i = y as isize;
        let y_min = (y_i - r).max(0) as usize;
        let y_max = (y_i + r).min(h_us as isize - 1) as usize;
        for x in 0..w_us {
            let mut max_val = 0u8;
            for ky in y_min..=y_max {
                let v = temp[ky * w_us + x];
                if v > max_val {
                    max_val = v;
                    if max_val == 255 { break; }
                }
            }
            row_out[x] = max_val;
        }
    });

    GrayImage::from_raw(w, h, out_raw).unwrap_or_else(|| GrayImage::new(w, h))
}

pub fn erode_mask(mask: &GrayImage, radius: usize) -> GrayImage {
    let (w, h) = mask.dimensions();
    let (w_us, h_us) = (w as usize, h as usize);
    let r = radius.max(1) as isize;

    let src = mask.as_raw();
    let mut temp = vec![255u8; w_us * h_us];

    // 1. Horizontal 1D min pass in parallel
    temp.par_chunks_mut(w_us).enumerate().for_each(|(y, row_out)| {
        let row_src = &src[y * w_us..(y + 1) * w_us];
        for x in 0..w_us {
            let x_i = x as isize;
            let x_min = (x_i - r).max(0) as usize;
            let x_max = (x_i + r).min(w_us as isize - 1) as usize;
            let mut min_val = 255u8;
            for kx in x_min..=x_max {
                let v = row_src[kx];
                if v < min_val {
                    min_val = v;
                    if min_val == 0 { break; }
                }
            }
            row_out[x] = min_val;
        }
    });

    // 2. Vertical 1D min pass in parallel across rows
    let mut out_raw = vec![0u8; w_us * h_us];
    out_raw.par_chunks_mut(w_us).enumerate().for_each(|(y, row_out)| {
        let y_i = y as isize;
        let y_min = (y_i - r).max(0) as usize;
        let y_max = (y_i + r).min(h_us as isize - 1) as usize;
        for x in 0..w_us {
            let mut min_val = 255u8;
            for ky in y_min..=y_max {
                let v = temp[ky * w_us + x];
                if v < min_val {
                    min_val = v;
                    if min_val == 0 { break; }
                }
            }
            row_out[x] = min_val;
        }
    });

    GrayImage::from_raw(w, h, out_raw).unwrap_or_else(|| GrayImage::new(w, h))
}

pub fn generate_trimap(mask: &GrayImage, radius: usize) -> (GrayImage, GrayImage, GrayImage) {
    let (w, h) = mask.dimensions();
    let rad = radius.max(2);
    let dilated = dilate_mask(mask, rad);

    let mut orig_fg_count = 0usize;
    for p in mask.pixels() {
        if p[0] > 128 { orig_fg_count += 1; }
    }

    let mut e_rad = rad;
    let mut eroded = erode_mask(mask, e_rad);
    while e_rad > 1 {
        let mut e_count = 0usize;
        for p in eroded.pixels() {
            if p[0] > 128 { e_count += 1; }
        }
        if e_count >= (orig_fg_count / 4).max(10) {
            break;
        }
        e_rad = (e_rad / 2).max(1);
        eroded = erode_mask(mask, e_rad);
        if e_rad == 1 {
            break;
        }
    }

    let mut trimap = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let e = eroded.get_pixel(x, y)[0];
            let d = dilated.get_pixel(x, y)[0];

            let val = if e > 128 {
                255u8
            } else if d > 128 {
                128u8
            } else {
                0u8
            };
            trimap.put_pixel(x, y, Luma([val]));
        }
    }

    (trimap, eroded, dilated)
}

pub struct VitMatte {
    session: Session,
}

impl VitMatte {
    pub fn new(model_path: &Path) -> Result<Self, String> {
        let session = create_session(model_path)?;
        Ok(Self { session })
    }

    fn run_crop_inference(
        &mut self,
        crop_img: &RgbImage,
        crop_trimap: &GrayImage,
    ) -> Result<Vec<f32>, String> {
        let (cw, ch) = crop_img.dimensions();
        let num_pixels = (cw * ch) as usize;

        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];

        let mut pixel_values = vec![0.0f32; 4 * num_pixels];
        for y in 0..ch as usize {
            for x in 0..cw as usize {
                let p = crop_img.get_pixel(x as u32, y as u32);
                let idx = y * cw as usize + x;
                pixel_values[0 * num_pixels + idx] = (p[0] as f32 / 255.0 - mean[0]) / std[0];
                pixel_values[1 * num_pixels + idx] = (p[1] as f32 / 255.0 - mean[1]) / std[1];
                pixel_values[2 * num_pixels + idx] = (p[2] as f32 / 255.0 - mean[2]) / std[2];

                let t_val = crop_trimap.get_pixel(x as u32, y as u32)[0];
                let trimap_norm = if t_val >= 200 {
                    1.0f32
                } else if t_val >= 64 {
                    0.5f32
                } else {
                    0.0f32
                };
                pixel_values[3 * num_pixels + idx] = trimap_norm;
            }
        }

        let in_val = ort::value::Tensor::from_array(([1, 4, ch as usize, cw as usize], pixel_values))
            .map_err(|e| e.to_string())?;
        let outputs = self.session.run(ort::inputs![in_val])
            .map_err(|e| e.to_string())?;

        let (_, alphas_slice) = outputs[0].try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;

        Ok(alphas_slice.to_vec())
    }

    pub fn refine_mask(
        &mut self,
        img: &RgbImage,
        mask: &GrayImage,
        radius: usize,
    ) -> Result<(GrayImage, GrayImage), String> {
        let (orig_w, orig_h) = img.dimensions();
        let (trimap, eroded, dilated) = generate_trimap(mask, radius);

        // 1. Find bounding box of unknown transition region (trimap == 128)
        let mut min_x = orig_w;
        let mut max_x = 0u32;
        let mut min_y = orig_h;
        let mut max_y = 0u32;
        let mut has_unknown = false;

        for y in 0..orig_h {
            for x in 0..orig_w {
                if trimap.get_pixel(x, y)[0] == 128 {
                    has_unknown = true;
                    if x < min_x { min_x = x; }
                    if x > max_x { max_x = x; }
                    if y < min_y { min_y = y; }
                    if y > max_y { max_y = y; }
                }
            }
        }

        if !has_unknown {
            return Ok((mask.clone(), trimap));
        }

        // Add 16px padding context around the unknown region
        let pad = 16u32;
        let x0 = min_x.saturating_sub(pad);
        let y0 = min_y.saturating_sub(pad);
        let x1 = (max_x + pad + 1).min(orig_w);
        let y1 = (max_y + pad + 1).min(orig_h);

        let crop_raw_w = x1 - x0;
        let crop_raw_h = y1 - y0;

        // Snap crop dimensions to multiples of 32 for ViTMatte
        let cw = ((crop_raw_w + 31) / 32) * 32;
        let ch = ((crop_raw_h + 31) / 32) * 32;

        let final_x1 = (x0 + cw).min(orig_w);
        let final_x0 = final_x1.saturating_sub(cw);
        let final_y1 = (y0 + ch).min(orig_h);
        let final_y0 = final_y1.saturating_sub(ch);

        let final_cw = ((final_x1 - final_x0) / 32) * 32;
        let final_ch = ((final_y1 - final_y0) / 32) * 32;

        if final_cw == 0 || final_ch == 0 {
            return Ok((mask.clone(), trimap));
        }

        // 2. Crop 1:1 Full-Resolution Image and Trimap at native pixel scale
        let mut crop_img = RgbImage::new(final_cw, final_ch);
        let mut crop_trimap = GrayImage::new(final_cw, final_ch);

        for cy in 0..final_ch {
            for cx in 0..final_cw {
                let sx = final_x0 + cx;
                let sy = final_y0 + cy;
                crop_img.put_pixel(cx, cy, *img.get_pixel(sx, sy));
                crop_trimap.put_pixel(cx, cy, *trimap.get_pixel(sx, sy));
            }
        }

        // 3. Run ViTMatte on 1:1 Native Resolution Crop
        let alpha_crop = self.run_crop_inference(&crop_img, &crop_trimap)?;

        // 4. Composite result back into the full-resolution mask canvas
        let mut final_mask = GrayImage::new(orig_w, orig_h);

        for y in 0..orig_h {
            for x in 0..orig_w {
                let e = eroded.get_pixel(x, y)[0];
                let d = dilated.get_pixel(x, y)[0];

                let val = if e > 128 {
                    255u8
                } else if d <= 128 {
                    0u8
                } else if x >= final_x0 && x < final_x0 + final_cw && y >= final_y0 && y < final_y0 + final_ch {
                    let cx = x - final_x0;
                    let cy = y - final_y0;
                    let idx = cy as usize * final_cw as usize + cx as usize;
                    let a = alpha_crop[idx].clamp(0.0, 1.0);
                    (a * 255.0).round() as u8
                } else {
                    128u8
                };

                final_mask.put_pixel(x, y, Luma([val]));
            }
        }

        Ok((final_mask, trimap))
    }

    pub fn refine_rgba_raw(
        &mut self,
        rgba_slice: &[f32],
        mask_in: &[u8],
        w: usize,
        h: usize,
        radius: usize,
        flip_y: bool,
    ) -> Result<Vec<u8>, String> {
        let mut rgb_img = RgbImage::new(w as u32, h as u32);
        let mut gray_mask = GrayImage::new(w as u32, h as u32);

        for y in 0..h {
            let src_y = if flip_y { h - 1 - y } else { y };
            for x in 0..w {
                let src_idx = (src_y * w + x) * 4;
                let r = (rgba_slice[src_idx + 0].clamp(0.0, 1.0) * 255.0) as u8;
                let g = (rgba_slice[src_idx + 1].clamp(0.0, 1.0) * 255.0) as u8;
                let b = (rgba_slice[src_idx + 2].clamp(0.0, 1.0) * 255.0) as u8;
                rgb_img.put_pixel(x as u32, y as u32, image::Rgb([r, g, b]));

                let m_idx = src_y * w + x;
                gray_mask.put_pixel(x as u32, y as u32, Luma([mask_in[m_idx]]));
            }
        }

        let (refined, _) = self.refine_mask(&rgb_img, &gray_mask, radius)?;
        let mut out_bytes = vec![0u8; w * h];
        for y in 0..h {
            let dst_y = if flip_y { h - 1 - y } else { y };
            for x in 0..w {
                let val = refined.get_pixel(x as u32, y as u32)[0];
                out_bytes[dst_y * w + x] = val;
            }
        }

        Ok(out_bytes)
    }
}
