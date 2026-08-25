use std::path::Path;
use image::{GrayImage, Luma, RgbImage};
use ort::session::Session;
use rayon::prelude::*;
use crate::models::create_session;

#[derive(Clone, Default)]
pub struct LayerMemory {
    pub frame_indices: Vec<usize>,
    pub keys: Vec<Vec<f32>>,
    pub keys_sq: Vec<Vec<f32>>,
    pub shrinkages: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    pub obj_sums: Vec<Vec<f32>>,
    pub sensory: Option<Vec<f32>>,
    pub last_mask: Option<Vec<f32>>,
}

impl LayerMemory {
    pub fn clear(&mut self) {
        self.frame_indices.clear();
        self.keys.clear();
        self.keys_sq.clear();
        self.shrinkages.clear();
        self.values.clear();
        self.obj_sums.clear();
        self.sensory = None;
        self.last_mask = None;
    }

    pub fn truncate_after(&mut self, frame_idx: usize) {
        while let Some(&last_f) = self.frame_indices.last() {
            if last_f >= frame_idx {
                self.frame_indices.pop();
                self.keys.pop();
                self.keys_sq.pop();
                self.shrinkages.pop();
                self.values.pop();
                self.obj_sums.pop();
            } else {
                break;
            }
        }
    }

    pub fn add_entry(
        &mut self,
        frame_idx: usize,
        key: Vec<f32>,
        shrink: Vec<f32>,
        val: Vec<f32>,
        obj_sum: Vec<f32>,
    ) {
        let key_sq: Vec<f32> = key.iter().map(|&x| x * x).collect();

        if let Some(pos) = self.frame_indices.iter().position(|&f| f == frame_idx) {
            self.keys[pos] = key;
            self.keys_sq[pos] = key_sq;
            self.shrinkages[pos] = shrink;
            self.values[pos] = val;
            self.obj_sums[pos] = obj_sum;
        } else {
            self.frame_indices.push(frame_idx);
            self.keys.push(key);
            self.keys_sq.push(key_sq);
            self.shrinkages.push(shrink);
            self.values.push(val);
            self.obj_sums.push(obj_sum);
        }
    }
}

pub struct CutieEngine {
    img_enc: Session,
    mask_enc: Session,
    decoder: Session,
}

pub struct ImageFeatures {
    pub model_w: usize,
    pub model_h: usize,
    pub h16: usize,
    pub w16: usize,
    pub hw16: usize,
    pub img_vec: Vec<f32>,
    pub f16: Vec<f32>,
    pub f8: Vec<f32>,
    pub f4: Vec<f32>,
    pub pix_feat: Vec<f32>,
    pub key: Vec<f32>,
    pub shrink: Vec<f32>,
    pub sel: Vec<f32>,
}

impl CutieEngine {
    pub fn new(models_dir: &Path) -> Result<Self, String> {
        let img_p = models_dir.join("cutie_image_encoder.onnx");
        let mask_p = models_dir.join("cutie_mask_encoder.onnx");
        let dec_p = models_dir.join("cutie_decoder.onnx");

        let img_enc = create_session(&img_p)?;
        let mask_enc = create_session(&mask_p)?;
        let decoder = create_session(&dec_p)?;

        Ok(Self {
            img_enc,
            mask_enc,
            decoder,
        })
    }

    pub fn compute_model_dimensions(orig_w: usize, orig_h: usize) -> (usize, usize) {
        let max_internal_size = 480.0f32;
        let min_dim = orig_w.min(orig_h) as f32;
        let scale = if min_dim > max_internal_size {
            max_internal_size / min_dim
        } else {
            1.0
        };

        let target_w = ((orig_w as f32 * scale).round() as usize / 16) * 16;
        let target_h = ((orig_h as f32 * scale).round() as usize / 16) * 16;

        (target_w.max(16), target_h.max(16))
    }

    pub fn encode_image(&mut self, img: &RgbImage) -> Result<ImageFeatures, String> {
        let orig_w = img.width() as usize;
        let orig_h = img.height() as usize;
        let (model_w, model_h) = Self::compute_model_dimensions(orig_w, orig_h);

        let h16 = model_h / 16;
        let w16 = model_w / 16;
        let hw16 = h16 * w16;

        let resized_img = if orig_w != model_w || orig_h != model_h {
            image::imageops::resize(img, model_w as u32, model_h as u32, image::imageops::FilterType::Triangle)
        } else {
            img.clone()
        };

        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];
        let num_pixels = model_w * model_h;

        let mut img_vec = vec![0.0f32; 3 * num_pixels];
        for y in 0..model_h {
            for x in 0..model_w {
                let p = resized_img.get_pixel(x as u32, y as u32);
                let idx = y * model_w + x;
                img_vec[0 * num_pixels + idx] = (p[0] as f32 / 255.0 - mean[0]) / std[0];
                img_vec[1 * num_pixels + idx] = (p[1] as f32 / 255.0 - mean[1]) / std[1];
                img_vec[2 * num_pixels + idx] = (p[2] as f32 / 255.0 - mean[2]) / std[2];
            }
        }

        let img_tensor = ort::value::Tensor::from_array(([1, 3, model_h, model_w], img_vec.clone()))
            .map_err(|e| e.to_string())?;

        let enc_outputs = self.img_enc.run(ort::inputs![img_tensor])
            .map_err(|e| e.to_string())?;

        let (_, f16_raw) = enc_outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, f8_raw) = enc_outputs[1].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, f4_raw) = enc_outputs[2].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, pix_raw) = enc_outputs[3].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, key_raw) = enc_outputs[4].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, shrink_raw) = enc_outputs[5].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, sel_raw) = enc_outputs[6].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;

        Ok(ImageFeatures {
            model_w,
            model_h,
            h16,
            w16,
            hw16,
            img_vec,
            f16: f16_raw.to_vec(),
            f8: f8_raw.to_vec(),
            f4: f4_raw.to_vec(),
            pix_feat: pix_raw.to_vec(),
            key: key_raw.to_vec(),
            shrink: shrink_raw.to_vec(),
            sel: sel_raw.to_vec(),
        })
    }

    pub fn memorize_mask(
        &mut self,
        feat: &ImageFeatures,
        mask: &GrayImage,
        frame_idx: usize,
        mem: &mut LayerMemory,
    ) -> Result<(), String> {
        let (mw, mh) = (feat.model_w, feat.model_h);
        let num_pixels = mw * mh;

        let resized_mask = if mask.width() as usize != mw || mask.height() as usize != mh {
            image::imageops::resize(mask, mw as u32, mh as u32, image::imageops::FilterType::Nearest)
        } else {
            mask.clone()
        };

        let mut mask_vec = vec![0.0f32; num_pixels];
        for y in 0..mh {
            for x in 0..mw {
                let p = resized_mask.get_pixel(x as u32, y as u32)[0];
                mask_vec[y * mw + x] = if p > 128 { 1.0 } else { 0.0 };
            }
        }

        let sensory_vec = mem.sensory.clone().unwrap_or_else(|| vec![0.0f32; 256 * feat.hw16]);

        let img_t = ort::value::Tensor::from_array(([1, 3, mh, mw], feat.img_vec.clone()))
            .map_err(|e| e.to_string())?;
        let pix_t = ort::value::Tensor::from_array(([1, 256, feat.h16, feat.w16], feat.pix_feat.clone()))
            .map_err(|e| e.to_string())?;
        let sen_t = ort::value::Tensor::from_array(([1, 1, 256, feat.h16, feat.w16], sensory_vec))
            .map_err(|e| e.to_string())?;
        let msk_t = ort::value::Tensor::from_array(([1, 1, mh, mw], mask_vec.clone()))
            .map_err(|e| e.to_string())?;

        let outputs = self.mask_enc.run(ort::inputs![img_t, pix_t, sen_t, msk_t])
            .map_err(|e| e.to_string())?;

        let (_, val_raw) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, new_sen_raw) = outputs[1].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, obj_sum_raw) = outputs[2].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;

        mem.sensory = Some(new_sen_raw.to_vec());
        mem.last_mask = Some(mask_vec);
        mem.add_entry(
            frame_idx,
            feat.key.clone(),
            feat.shrink.clone(),
            val_raw.to_vec(),
            obj_sum_raw.to_vec(),
        );

        Ok(())
    }

    pub fn segment_with_memory(
        &mut self,
        feat: &ImageFeatures,
        frame_idx: usize,
        mem: &mut LayerMemory,
        orig_w: u32,
        orig_h: u32,
        update_memory: bool,
    ) -> Result<GrayImage, String> {
        let num_memories = mem.keys.len();
        if num_memories == 0 {
            return Ok(GrayImage::new(orig_w, orig_h));
        }

        let hw16 = feat.hw16;
        let total_mem_tokens = num_memories * hw16;

        // 1. Flatten MK, MK_SQ, MS, MV for SIMD matrix multiplication
        // MK layout: [T * HW, 64]
        let mut mk_mat = vec![0.0f32; total_mem_tokens * 64];
        let mut mk_sq_mat = vec![0.0f32; total_mem_tokens * 64];
        let mut ms_vec = vec![0.0f32; total_mem_tokens];
        let mut mv_mat = vec![0.0f32; 256 * total_mem_tokens];

        for f_idx in 0..num_memories {
            for token_idx in 0..hw16 {
                let m_idx = f_idx * hw16 + token_idx;
                ms_vec[m_idx] = mem.shrinkages[f_idx][token_idx];

                for c in 0..64 {
                    mk_mat[m_idx * 64 + c] = mem.keys[f_idx][c * hw16 + token_idx];
                    mk_sq_mat[m_idx * 64 + c] = mem.keys_sq[f_idx][c * hw16 + token_idx];
                }

                for c in 0..256 {
                    mv_mat[c * total_mem_tokens + m_idx] = mem.values[f_idx][c * hw16 + token_idx];
                }
            }
        }

        // 2. QK, QE, QK_QE: shape [64, HW]
        let mut qk_qe = vec![0.0f32; 64 * hw16];
        let mut b_sq = vec![0.0f32; hw16];

        for q_idx in 0..hw16 {
            let mut b_val = 0.0f32;
            for c in 0..64 {
                let qk_val = feat.key[c * hw16 + q_idx];
                let qe_val = feat.sel[c * hw16 + q_idx];
                qk_qe[c * hw16 + q_idx] = qk_val * qe_val;
                b_val += qe_val * qk_val * qk_val;
            }
            b_sq[q_idx] = b_val;
        }

        // 3. Fast Matrix Multiplications via matrixmultiply::sgemm
        // a_sq = mk_sq @ qe -> shape [T*HW, HW]
        let mut a_sq = vec![0.0f32; total_mem_tokens * hw16];
        unsafe {
            matrixmultiply::sgemm(
                total_mem_tokens, 64, hw16,
                1.0,
                mk_sq_mat.as_ptr(), 64, 1,
                feat.sel.as_ptr(), hw16 as isize, 1,
                0.0,
                a_sq.as_mut_ptr(), hw16 as isize, 1,
            );
        }

        // two_ab = 2 * (mk @ qk_qe) -> shape [T*HW, HW]
        let mut two_ab = vec![0.0f32; total_mem_tokens * hw16];
        unsafe {
            matrixmultiply::sgemm(
                total_mem_tokens, 64, hw16,
                2.0,
                mk_mat.as_ptr(), 64, 1,
                qk_qe.as_ptr(), hw16 as isize, 1,
                0.0,
                two_ab.as_mut_ptr(), hw16 as isize, 1,
            );
        }

        // 4. Similarity & Softmax along Memory Dimension (axis 0 of shape [T*HW, HW])
        let mut affinity = vec![0.0f32; total_mem_tokens * hw16];

        // Parallelize across query columns
        affinity.par_chunks_exact_mut(1).enumerate().for_each(|_| {}); // warmup
        (0..hw16).into_par_iter().for_each(|q| {
            let b = b_sq[q];
            let mut max_sim = f32::NEG_INFINITY;

            for m in 0..total_mem_tokens {
                let idx = m * hw16 + q;
                let s = (-a_sq[idx] + two_ab[idx] - b) * ms_vec[m] / 8.0f32;
                if s > max_sim {
                    max_sim = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for m in 0..total_mem_tokens {
                let idx = m * hw16 + q;
                let s = (-a_sq[idx] + two_ab[idx] - b) * ms_vec[m] / 8.0f32;
                let e = (s - max_sim).exp();
                sum_exp += e;
            }

            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            for m in 0..total_mem_tokens {
                let idx = m * hw16 + q;
                let s = (-a_sq[idx] + two_ab[idx] - b) * ms_vec[m] / 8.0f32;
                let e = (s - max_sim).exp();
                unsafe {
                    let ptr = affinity.as_ptr() as *mut f32;
                    *ptr.add(idx) = e * inv_sum;
                }
            }
        });

        // 5. Visual Readout = mv @ affinity -> shape [256, HW]
        let mut visual_readout = vec![0.0f32; 256 * hw16];
        unsafe {
            matrixmultiply::sgemm(
                256, total_mem_tokens, hw16,
                1.0,
                mv_mat.as_ptr(), total_mem_tokens as isize, 1,
                affinity.as_ptr(), hw16 as isize, 1,
                0.0,
                visual_readout.as_mut_ptr(), hw16 as isize, 1,
            );
        }

        let sensory_vec = mem.sensory.clone().unwrap_or_else(|| vec![0.0f32; 256 * feat.hw16]);
        let last_mask_vec = mem.last_mask.clone().unwrap_or_else(|| vec![0.0f32; feat.model_w * feat.model_h]);

        // Concatenate all object summaries [1, 1, T, 16, 257]
        let mut all_obj_sums = Vec::with_capacity(num_memories * 16 * 257);
        for os in &mem.obj_sums {
            all_obj_sums.extend_from_slice(os);
        }

        let f16_t = ort::value::Tensor::from_array(([1, 1024, feat.h16, feat.w16], feat.f16.clone()))
            .map_err(|e| e.to_string())?;
        let f8_t = ort::value::Tensor::from_array(([1, 512, feat.h16 * 2, feat.w16 * 2], feat.f8.clone()))
            .map_err(|e| e.to_string())?;
        let f4_t = ort::value::Tensor::from_array(([1, 256, feat.h16 * 4, feat.w16 * 4], feat.f4.clone()))
            .map_err(|e| e.to_string())?;
        let pix_t = ort::value::Tensor::from_array(([1, 256, feat.h16, feat.w16], feat.pix_feat.clone()))
            .map_err(|e| e.to_string())?;
        let sen_t = ort::value::Tensor::from_array(([1, 1, 256, feat.h16, feat.w16], sensory_vec))
            .map_err(|e| e.to_string())?;
        let msk_t = ort::value::Tensor::from_array(([1, 1, feat.model_h, feat.model_w], last_mask_vec))
            .map_err(|e| e.to_string())?;
        let vread_t = ort::value::Tensor::from_array(([1, 1, 256, feat.h16, feat.w16], visual_readout))
            .map_err(|e| e.to_string())?;
        let osum_t = ort::value::Tensor::from_array(([1, 1, num_memories, 16, 257], all_obj_sums))
            .map_err(|e| e.to_string())?;

        let (new_sen_vec, prob_raw_vec) = {
            let dec_outputs = self.decoder.run(ort::inputs![
                f16_t, f8_t, f4_t, pix_t, sen_t, msk_t, vread_t, osum_t
            ]).map_err(|e| e.to_string())?;

            let (_, new_sen_raw) = dec_outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let (_, prob_raw) = dec_outputs[1].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            (new_sen_raw.to_vec(), prob_raw.to_vec())
        };

        mem.sensory = Some(new_sen_vec);

        let num_pixels = feat.model_w * feat.model_h;
        let mut current_mask = GrayImage::new(feat.model_w as u32, feat.model_h as u32);
        let mut curr_mask_vec = vec![0.0f32; num_pixels];

        for y in 0..feat.model_h {
            for x in 0..feat.model_w {
                let idx = y * feat.model_w + x;
                let bg_p = prob_raw_vec[0 * num_pixels + idx];
                let fg_p = prob_raw_vec[1 * num_pixels + idx];
                let is_fg = fg_p > bg_p;
                let val = if is_fg { 255u8 } else { 0u8 };
                curr_mask_vec[idx] = if is_fg { 1.0 } else { 0.0 };
                current_mask.put_pixel(x as u32, y as u32, Luma([val]));
            }
        }

        mem.last_mask = Some(curr_mask_vec);

        if update_memory {
            let _ = self.memorize_mask(feat, &current_mask, frame_idx, mem);
        }

        let final_mask = if feat.model_w as u32 != orig_w || feat.model_h as u32 != orig_h {
            image::imageops::resize(&current_mask, orig_w, orig_h, image::imageops::FilterType::Nearest)
        } else {
            current_mask
        };

        Ok(final_mask)
    }
}
