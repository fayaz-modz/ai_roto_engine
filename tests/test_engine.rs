use std::path::PathBuf;
use ai_roto::types::{Layer, Point};
use ai_roto::tracker::TrackerSession;
use ai_roto::models::vitmatte::{dilate_mask, erode_mask};
use image::{GrayImage, Luma};

#[test]
fn test_layer_management() {
    let mut layer = Layer::new(0, "Subject".to_string(), [46, 204, 113, 200]);
    assert_eq!(layer.id, 0);
    assert_eq!(layer.name, "Subject");
    assert!(!layer.has_keyframe(0));

    let pt1 = Point::new(0.5, 0.5, true);
    let pt2 = Point::new(0.1, 0.1, false);
    layer.add_point(0, pt1);
    layer.add_point(0, pt2);

    assert!(layer.has_keyframe(0));
    assert_eq!(layer.points_per_frame.get(&0).unwrap().len(), 2);

    layer.remove_last_point(0);
    assert_eq!(layer.points_per_frame.get(&0).unwrap().len(), 1);

    layer.clear_points(0);
    assert!(!layer.has_keyframe(0));
}

#[test]
fn test_morphology() {
    let mut mask = GrayImage::new(100, 100);
    for y in 40..60 {
        for x in 40..60 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }

    let dilated = dilate_mask(&mask, 5);
    assert_eq!(dilated.get_pixel(38, 38)[0], 255);

    let eroded = erode_mask(&mask, 5);
    assert_eq!(eroded.get_pixel(42, 42)[0], 0);
    assert_eq!(eroded.get_pixel(50, 50)[0], 255);
}

#[test]
fn test_session_lifecycle() {
    let models_dir = PathBuf::from("/data/projects/rotoscoping/blender_ai_roto/models");
    let mut session = TrackerSession::new(&models_dir);
    assert_eq!(session.layers.len(), 1);

    let layer2_id = session.add_layer("Hair".to_string());
    assert_eq!(layer2_id, 1);
    assert_eq!(session.layers.len(), 2);

    session.select_layer(layer2_id);
    assert_eq!(session.active_layer_id, 1);

    session.remove_layer(0);
    assert_eq!(session.layers.len(), 1);
}

#[test]
fn test_ritm_inference_accuracy() {
    let models_dir = PathBuf::from("/data/projects/rotoscoping/blender_ai_roto/models");
    let ritm_path = models_dir.join("ritm_interactive_segmenter.onnx");
    if !ritm_path.exists() { return; }

    let img_path = PathBuf::from("/data/projects/rotoscoping/sample_videos/hair_clip_2_sequence/frame_0001.png");
    if !img_path.exists() { return; }

    let img = image::open(&img_path).unwrap().to_rgb8();
    let mut segmenter = ai_roto::models::ritm::RitmSegmenter::new(&ritm_path).unwrap();

    let points = vec![
        Point::new(0.5, 0.3, true),
    ];

    let mask = segmenter.predict_rgb(&img, &points).unwrap();
    let (w, h) = mask.dimensions();
    let mut fg_count = 0;
    for p in mask.pixels() {
        if p[0] > 128 { fg_count += 1; }
    }
    let total = (w * h) as f32;
    let ratio = fg_count as f32 / total;
    println!("RITM FG Ratio: {:.4} (fg: {}, total: {})", ratio, fg_count, total);
    assert!(ratio > 0.01 && ratio < 0.8, "RITM mask is invalid (ratio = {:.4})", ratio);
}

#[test]
fn test_cutie_propagation_accuracy() {
    let models_dir = PathBuf::from("/data/projects/rotoscoping/blender_ai_roto/models");
    let seq_dir = PathBuf::from("/data/projects/rotoscoping/sample_videos/hair_clip_2_sequence");
    if !seq_dir.exists() { return; }

    let mut session = TrackerSession::new(&models_dir);
    session.load_models().unwrap();

    let img0 = image::open(seq_dir.join("frame_0001.png")).unwrap().to_rgb8();
    session.get_layer_mut(0).unwrap().add_point(0, Point::new(0.5, 0.3, true));

    // Preview / keyframe on frame 0
    let kf_mask = session.update_live_preview(0, 0, &img0).unwrap().unwrap();
    let mut fg0 = 0;
    for p in kf_mask.pixels() {
        if p[0] > 128 { fg0 += 1; }
    }
    println!("Frame 0 Keyframe FG pixels: {}", fg0);
    assert!(fg0 > 1000);

    // Step frame 0 to memorize keyframe
    let _ = session.step_frame(0, &img0).unwrap();

    // Propagate to frame 1
    let img1 = image::open(seq_dir.join("frame_0002.png")).unwrap().to_rgb8();
    let res1 = session.step_frame(1, &img1).unwrap();
    let mask1 = res1.get(&0).unwrap();
    let mut fg1 = 0;
    for p in mask1.pixels() {
        if p[0] > 128 { fg1 += 1; }
    }
    println!("Frame 1 Tracked FG pixels: {}", fg1);
    assert!(fg1 > 1000);
}

#[test]
fn test_vitmatte_feather_and_trimap() {
    let models_dir = PathBuf::from("/data/projects/rotoscoping/blender_ai_roto/models");
    let seq_dir = PathBuf::from("/data/projects/rotoscoping/sample_videos/hair_clip_2_sequence");
    if !seq_dir.exists() { return; }

    let mut session = TrackerSession::new(&models_dir);
    session.load_models().unwrap();

    let img0 = image::open(seq_dir.join("frame_0001.png")).unwrap().to_rgb8();
    session.get_layer_mut(0).unwrap().add_point(0, Point::new(0.5, 0.3, true));
    let _ = session.update_live_preview(0, 0, &img0).unwrap();

    let (feathered, trimap) = session.process_feather_for_layer(0, 0, &img0).unwrap();
    let (w, h) = img0.dimensions();
    assert_eq!(feathered.dimensions(), (w, h));
    assert_eq!(trimap.dimensions(), (w, h));

    let mut unknown_count = 0;
    for p in trimap.pixels() {
        if p[0] == 128 { unknown_count += 1; }
    }
    println!("Trimap unknown pixel count: {}", unknown_count);
    assert!(unknown_count > 0);

    // Test render views
    let comp = session.render_view(0, ai_roto::types::ViewMode::Composite, &img0);
    assert_eq!(comp.dimensions(), (w, h));

    let green = session.render_view(0, ai_roto::types::ViewMode::GreenScreen, &img0);
    assert_eq!(green.dimensions(), (w, h));
}
