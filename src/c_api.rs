use std::collections::HashMap;
use std::ffi::CStr;
use std::fs;
use std::os::raw::{c_char, c_float, c_int, c_uchar, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use image::RgbImage;
use crate::models::cutie::CutieEngine;
use crate::models::ritm::RitmSegmenter;
use crate::models::vitmatte::VitMatte;
use crate::tracker::TrackerSession;
use crate::types::Point;

struct GlobalState {
    models_dir: PathBuf,
    segmenter: Option<RitmSegmenter>,
    vitmatte: Option<VitMatte>,
    cutie: Option<CutieEngine>,
}

static GLOBAL_STATE: OnceLock<Mutex<GlobalState>> = OnceLock::new();
static GLOBAL_CANCEL: AtomicBool = AtomicBool::new(false);

fn get_global_state() -> &'static Mutex<GlobalState> {
    GLOBAL_STATE.get_or_init(|| {
        Mutex::new(GlobalState {
            models_dir: PathBuf::from("/data/projects/rotoscoping/blender_ai_roto/models"),
            segmenter: None,
            vitmatte: None,
            cutie: None,
        })
    })
}

#[no_mangle]
pub extern "C" fn ai_roto_init(models_dir: *const c_char) -> c_int {
    let mut state = get_global_state().lock().unwrap();
    if !models_dir.is_null() {
        let c_str = unsafe { CStr::from_ptr(models_dir) };
        if let Ok(s) = c_str.to_str() {
            state.models_dir = PathBuf::from(s);
        }
    }

    let ritm_path = state.models_dir.join("ritm_interactive_segmenter.onnx");
    if ritm_path.exists() && state.segmenter.is_none() {
        if let Ok(seg) = RitmSegmenter::new(&ritm_path) {
            state.segmenter = Some(seg);
        }
    }

    let vm_path = state.models_dir.join("vitmatte_small.onnx");
    if vm_path.exists() && state.vitmatte.is_none() {
        if let Ok(vm) = VitMatte::new(&vm_path) {
            state.vitmatte = Some(vm);
        }
    }

    if state.cutie.is_none() {
        if let Ok(c) = CutieEngine::new(&state.models_dir) {
            state.cutie = Some(c);
        }
    }

    0
}

#[no_mangle]
pub extern "C" fn ai_roto_stop_propagate() {
    GLOBAL_CANCEL.store(true, Ordering::SeqCst);
}

#[no_mangle]
pub extern "C" fn ai_roto_segment_rgba(
    image_rgba: *const c_float,
    width: c_int,
    height: c_int,
    points_x: *const c_float,
    points_y: *const c_float,
    points_label: *const c_int,
    num_points: c_int,
    max_dim: c_int,
    out_mask: *mut c_uchar,
) -> c_int {
    if image_rgba.is_null() || out_mask.is_null() || width <= 0 || height <= 0 {
        return -1;
    }

    let w = width as usize;
    let h = height as usize;
    let num_pixels = w * h;

    let mut state = get_global_state().lock().unwrap();
    if state.segmenter.is_none() {
        let seg_path = state.models_dir.join("ritm_interactive_segmenter.onnx");
        if let Ok(seg) = RitmSegmenter::new(&seg_path) {
            state.segmenter = Some(seg);
        } else {
            return -2;
        }
    }

    let seg = state.segmenter.as_mut().unwrap();
    let rgba_slice = unsafe { std::slice::from_raw_parts(image_rgba, num_pixels * 4) };

    let mut points = Vec::new();
    if num_points > 0 && !points_x.is_null() && !points_y.is_null() && !points_label.is_null() {
        let px_slice = unsafe { std::slice::from_raw_parts(points_x, num_points as usize) };
        let py_slice = unsafe { std::slice::from_raw_parts(points_y, num_points as usize) };
        let pl_slice = unsafe { std::slice::from_raw_parts(points_label, num_points as usize) };

        for i in 0..num_points as usize {
            points.push(Point {
                x: px_slice[i],
                y: py_slice[i],
                label: pl_slice[i],
            });
        }
    }

    let max_d = if max_dim <= 0 { None } else { Some(max_dim as usize) };
    match seg.predict_rgba_raw(rgba_slice, w, h, &points, max_d, true) {
        Ok(mask_vec) => {
            let out_slice_mut = unsafe { std::slice::from_raw_parts_mut(out_mask, num_pixels) };
            let mut positive_count = 0i32;
            for i in 0..num_pixels {
                out_slice_mut[i] = mask_vec[i];
                if mask_vec[i] > 128 {
                    positive_count += 1;
                }
            }
            positive_count
        }
        Err(_) => -5,
    }
}


#[no_mangle]
pub extern "C" fn ai_roto_refine_feather_rgba(
    image_rgba: *const c_float,
    in_mask: *const c_uchar,
    width: c_int,
    height: c_int,
    radius: c_int,
    out_mask: *mut c_uchar,
) -> c_int {
    if image_rgba.is_null() || in_mask.is_null() || out_mask.is_null() || width <= 0 || height <= 0 {
        return -1;
    }

    let w = width as usize;
    let h = height as usize;
    let num_pixels = w * h;

    let mut state = get_global_state().lock().unwrap();
    if state.vitmatte.is_none() {
        let vm_path = state.models_dir.join("vitmatte_small.onnx");
        if let Ok(vm) = VitMatte::new(&vm_path) {
            state.vitmatte = Some(vm);
        } else {
            return -2;
        }
    }

    let vm = state.vitmatte.as_mut().unwrap();
    let rgba_slice = unsafe { std::slice::from_raw_parts(image_rgba, num_pixels * 4) };
    let mask_slice = unsafe { std::slice::from_raw_parts(in_mask, num_pixels) };

    match vm.refine_rgba_raw(rgba_slice, mask_slice, w, h, radius as usize, true) {
        Ok(feathered) => {
            let out_slice_mut = unsafe { std::slice::from_raw_parts_mut(out_mask, num_pixels) };
            let mut positive_count = 0i32;
            for i in 0..num_pixels {
                out_slice_mut[i] = feathered[i];
                if feathered[i] > 128 {
                    positive_count += 1;
                }
            }
            positive_count
        }
        Err(_) => -4,
    }
}

#[no_mangle]
pub extern "C" fn ai_roto_save_mask_png(
    file_path: *const c_char,
    mask_data: *const c_uchar,
    width: c_int,
    height: c_int,
) -> c_int {
    if file_path.is_null() || mask_data.is_null() || width <= 0 || height <= 0 {
        return -1;
    }
    let p_str = match unsafe { CStr::from_ptr(file_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let w = width as usize;
    let h = height as usize;
    let slice = unsafe { std::slice::from_raw_parts(mask_data, w * h) };
    if let Some(img) = image::GrayImage::from_raw(width as u32, height as u32, slice.to_vec()) {
        if img.save(p_str).is_ok() {
            return 0;
        }
    }
    -3
}

#[no_mangle]
pub extern "C" fn ai_roto_propagate_keyframes(
    input_path: *const c_char,
    keyframes_json: *const c_char,
    output_dir: *const c_char,
    start_frame: c_int,
    end_frame: c_int,
    use_feather: c_int,
    feather_radius: c_int,
    progress_cb: Option<extern "C" fn(c_int, c_int)>,
) -> c_int {
    GLOBAL_CANCEL.store(false, Ordering::SeqCst);

    if output_dir.is_null() { return -1; }
    let out_dir_str = match unsafe { CStr::from_ptr(output_dir) }.to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    let _ = fs::create_dir_all(out_dir_str);

    let in_path_str = if !input_path.is_null() {
        unsafe { CStr::from_ptr(input_path) }.to_str().unwrap_or("")
    } else {
        ""
    };

    let kf_json_str = if !keyframes_json.is_null() {
        unsafe { CStr::from_ptr(keyframes_json) }.to_str().unwrap_or("{}")
    } else {
        "{}"
    };

    let keyframes: HashMap<String, String> = serde_json::from_str(kf_json_str).unwrap_or_default();
    let s_frame = if start_frame >= 1 { start_frame as usize } else { 1 };
    let e_frame = if end_frame >= start_frame { end_frame as usize } else { s_frame };
    let total_span = (e_frame.saturating_sub(s_frame) + 1) as c_int;

    let video_src = match crate::video::VideoSource::open(in_path_str) {
        Ok(v) => v,
        Err(_) => return -2,
    };

    let mut session = TrackerSession::new(&get_global_state().lock().unwrap().models_dir);
    if session.load_models().is_err() {
        return -3;
    }

    if let Some(layer) = session.get_layer_mut(0) {
        layer.use_feather = use_feather != 0;
        layer.feather_radius = feather_radius.max(2) as usize;

        for (k, v) in &keyframes {
            if let Ok(f_num) = k.parse::<usize>() {
                if let Ok(mask_img) = image::open(v) {
                    layer.keyframe_masks.insert(f_num.saturating_sub(1), mask_img.to_luma8());
                }
            }
        }
    }

    for (step_idx, blender_frame) in (s_frame..=e_frame).enumerate() {
        if GLOBAL_CANCEL.load(Ordering::SeqCst) {
            return step_idx as c_int;
        }

        let ti = blender_frame - 1;
        let out_path = Path::new(out_dir_str).join(format!("mask_{:04}.png", blender_frame));

        if let Ok(frame_img) = video_src.get_frame(ti) {
            if let Ok(results) = session.step_frame(ti, &frame_img) {
                if let Some(mask) = results.get(&0) {
                    let _ = mask.save(&out_path);
                }
            }
        }

        if let Some(cb) = progress_cb {
            cb(blender_frame as c_int, total_span);
        }
    }

    total_span
}

// Session-based Stateful C API for Host Apps / Blender
#[no_mangle]
pub extern "C" fn ai_roto_session_create(models_dir: *const c_char) -> *mut c_void {
    let dir = if !models_dir.is_null() {
        unsafe { CStr::from_ptr(models_dir) }.to_str().unwrap_or("/data/projects/rotoscoping/blender_ai_roto/models")
    } else {
        "/data/projects/rotoscoping/blender_ai_roto/models"
    };

    let mut session = Box::new(TrackerSession::new(Path::new(dir)));
    let _ = session.load_models();
    Box::into_raw(session) as *mut c_void
}

#[no_mangle]
pub extern "C" fn ai_roto_session_destroy(session: *mut c_void) {
    if !session.is_null() {
        unsafe {
            drop(Box::from_raw(session as *mut TrackerSession));
        }
    }
}

#[no_mangle]
pub extern "C" fn ai_roto_session_add_layer(session: *mut c_void, name: *const c_char) -> c_int {
    if session.is_null() { return -1; }
    let sess = unsafe { &mut *(session as *mut TrackerSession) };
    let n = if !name.is_null() {
        unsafe { CStr::from_ptr(name) }.to_str().unwrap_or("Layer")
    } else {
        "Layer"
    };
    sess.add_layer(n.to_string()) as c_int
}

#[no_mangle]
pub extern "C" fn ai_roto_session_remove_layer(session: *mut c_void, layer_id: c_int) {
    if session.is_null() || layer_id < 0 { return; }
    let sess = unsafe { &mut *(session as *mut TrackerSession) };
    sess.remove_layer(layer_id as usize);
}

#[no_mangle]
pub extern "C" fn ai_roto_session_set_layer_feather(
    session: *mut c_void,
    layer_id: c_int,
    use_feather: c_int,
    radius: c_int,
) {
    if session.is_null() || layer_id < 0 { return; }
    let sess = unsafe { &mut *(session as *mut TrackerSession) };
    if let Some(l) = sess.get_layer_mut(layer_id as usize) {
        l.use_feather = use_feather != 0;
        l.feather_radius = radius.max(2) as usize;
    }
}

#[no_mangle]
pub extern "C" fn ai_roto_session_add_point(
    session: *mut c_void,
    layer_id: c_int,
    frame_idx: c_int,
    x: c_float,
    y: c_float,
    positive: c_int,
) {
    if session.is_null() || layer_id < 0 || frame_idx < 0 { return; }
    let sess = unsafe { &mut *(session as *mut TrackerSession) };
    if let Some(l) = sess.get_layer_mut(layer_id as usize) {
        l.add_point(frame_idx as usize, Point::new(x, y, positive != 0));
    }
}

#[no_mangle]
pub extern "C" fn ai_roto_session_clear_points(session: *mut c_void, layer_id: c_int, frame_idx: c_int) {
    if session.is_null() || layer_id < 0 || frame_idx < 0 { return; }
    let sess = unsafe { &mut *(session as *mut TrackerSession) };
    if let Some(l) = sess.get_layer_mut(layer_id as usize) {
        l.clear_points(frame_idx as usize);
    }
}

#[no_mangle]
pub extern "C" fn ai_roto_session_step(
    session: *mut c_void,
    frame_idx: c_int,
    rgb_data: *const c_uchar,
    w: c_int,
    h: c_int,
    out_mask: *mut c_uchar,
    layer_id: c_int,
) -> c_int {
    if session.is_null() || rgb_data.is_null() || out_mask.is_null() || w <= 0 || h <= 0 {
        return -1;
    }
    let sess = unsafe { &mut *(session as *mut TrackerSession) };
    let num_pixels = (w * h) as usize;
    let slice = unsafe { std::slice::from_raw_parts(rgb_data, num_pixels * 3) };

    let img = match RgbImage::from_raw(w as u32, h as u32, slice.to_vec()) {
        Some(i) => i,
        None => return -2,
    };

    match sess.step_frame(frame_idx as usize, &img) {
        Ok(results) => {
            let lid = if layer_id >= 0 { layer_id as usize } else { sess.active_layer_id };
            if let Some(mask) = results.get(&lid) {
                let out_slice = unsafe { std::slice::from_raw_parts_mut(out_mask, num_pixels) };
                out_slice.copy_from_slice(mask.as_raw());
                0
            } else {
                -3
            }
        }
        Err(_) => -4,
    }
}
