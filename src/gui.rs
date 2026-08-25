use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use image::RgbaImage;
use crate::tracker::TrackerSession;
use crate::types::{Point, ViewMode};
use crate::video::VideoSource;

pub enum WorkerMsg {
    Progress { frame: usize, total: usize, preview: RgbaImage },
    Finished { last_frame: usize },
    Error(String),
}

pub struct RotoApp {
    pub video_source: Option<VideoSource>,
    pub video_path: Option<PathBuf>,
    pub current_frame: usize,
    pub is_playing: bool,
    pub is_propagating: bool,
    pub tracker: Arc<Mutex<TrackerSession>>,
    pub cancel_flag: Arc<AtomicBool>,
    pub models_dir: PathBuf,
    pub export_dir: Option<PathBuf>,
    pub status_msg: String,
    pub view_mode: ViewMode,
    
    rx: Option<Receiver<WorkerMsg>>,
    tx: Sender<WorkerMsg>,

    frame_texture: Option<egui::TextureHandle>,
    last_rendered_frame: Option<usize>,
    last_rendered_view_mode: Option<ViewMode>,
    last_mask_revision: usize,
    current_mask_revision: usize,
}

impl RotoApp {
    pub fn new(_cc: &eframe::CreationContext<'_>, models_dir: PathBuf, initial_video: Option<PathBuf>) -> Self {
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let mut tracker_session = TrackerSession::new(&models_dir);
        let _ = tracker_session.load_models();

        let (tx, rx) = channel();

        let mut app = Self {
            video_source: None,
            video_path: None,
            current_frame: 0,
            is_playing: false,
            is_propagating: false,
            tracker: Arc::new(Mutex::new(tracker_session)),
            cancel_flag,
            models_dir,
            export_dir: None,
            status_msg: "Ready. Open a video or image sequence to start rotoscoping.".to_string(),
            view_mode: ViewMode::Composite,
            rx: Some(rx),
            tx,
            frame_texture: None,
            last_rendered_frame: None,
            last_rendered_view_mode: None,
            last_mask_revision: 0,
            current_mask_revision: 1,
        };

        if let Some(vp) = initial_video {
            app.load_video(vp);
        }

        app
    }

    pub fn load_video(&mut self, path: PathBuf) {
        self.status_msg = format!("Loading {:?}...", path.file_name().unwrap_or_default());
        match VideoSource::open(&path) {
            Ok(vs) => {
                let count = vs.frame_count;
                let (w, h) = (vs.width, vs.height);
                self.video_source = Some(vs);
                self.video_path = Some(path.clone());
                self.current_frame = 0;
                self.last_rendered_frame = None;
                self.last_rendered_view_mode = None;
                self.status_msg = format!("Loaded {:?} ({} frames, {}x{})", path.file_name().unwrap_or_default(), count, w, h);
                self.current_mask_revision += 1;
            }
            Err(e) => {
                self.status_msg = format!("Failed to open video: {}", e);
            }
        }
    }

    fn update_texture_if_needed(&mut self, ctx: &egui::Context) {
        if self.is_propagating {
            return;
        }

        let vs = match &self.video_source {
            Some(v) => v,
            None => return,
        };

        if self.last_rendered_frame == Some(self.current_frame) 
            && self.last_rendered_view_mode == Some(self.view_mode) 
            && self.last_mask_revision == self.current_mask_revision 
        {
            return;
        }

        let rgb_frame = match vs.get_frame(self.current_frame) {
            Ok(img) => img,
            Err(_) => return,
        };

        let (w, h) = rgb_frame.dimensions();
        let rendered_rgba = {
            let tracker = self.tracker.lock().unwrap();
            tracker.render_view(self.current_frame, self.view_mode, &rgb_frame)
        };

        let color_image = egui::ColorImage::from_rgba_unmultiplied(
            [w as usize, h as usize],
            rendered_rgba.as_raw(),
        );

        match &mut self.frame_texture {
            Some(tex) => tex.set(color_image, egui::TextureOptions::LINEAR),
            None => {
                self.frame_texture = Some(ctx.load_texture("current_frame", color_image, egui::TextureOptions::LINEAR));
            }
        }

        self.last_rendered_frame = Some(self.current_frame);
        self.last_rendered_view_mode = Some(self.view_mode);
        self.last_mask_revision = self.current_mask_revision;
    }

    fn handle_click_on_canvas(&mut self, norm_x: f32, norm_y: f32, is_positive: bool) {
        let vs = match &self.video_source {
            Some(v) => v,
            None => return,
        };

        let rgb_frame = match vs.get_frame(self.current_frame) {
            Ok(img) => img,
            Err(_) => return,
        };

        let pt = Point::new(norm_x, norm_y, is_positive);

        {
            let mut tracker = self.tracker.lock().unwrap();
            let active_id = tracker.active_layer_id;
            if let Some(layer) = tracker.get_layer_mut(active_id) {
                layer.add_point(self.current_frame, pt);
            }
            let _ = tracker.update_live_preview(active_id, self.current_frame, &rgb_frame);
        }

        self.current_mask_revision += 1;
        self.status_msg = format!("Added {} prompt at ({:.3}, {:.3}) on frame {}", if is_positive { "Positive" } else { "Negative" }, norm_x, norm_y, self.current_frame);
    }

    fn process_feather(&mut self) {
        let vs = match &self.video_source {
            Some(v) => v,
            None => {
                self.status_msg = "No video loaded".to_string();
                return;
            }
        };

        let rgb_frame = match vs.get_frame(self.current_frame) {
            Ok(img) => img,
            Err(e) => {
                self.status_msg = format!("Failed to get frame: {}", e);
                return;
            }
        };

        let active_id = {
            let tracker = self.tracker.lock().unwrap();
            tracker.active_layer_id
        };

        let mut tracker = self.tracker.lock().unwrap();
        match tracker.process_feather_for_layer(active_id, self.current_frame, &rgb_frame) {
            Ok(_) => {
                self.status_msg = format!("ViTMatte feather refinement applied to Layer {} on frame {}", active_id, self.current_frame);
                self.current_mask_revision += 1;
            }
            Err(e) => {
                self.status_msg = format!("Feather error: {}", e);
            }
        }
    }

    fn start_forward_pass(&mut self, ctx: egui::Context) {
        if self.is_propagating || self.video_source.is_none() {
            return;
        }

        self.is_propagating = true;
        self.cancel_flag.store(false, Ordering::SeqCst);
        let tracker_arc = self.tracker.clone();
        let cancel_flag = self.cancel_flag.clone();
        let vs_path = self.video_path.clone().unwrap();
        let start_f = self.current_frame;
        let total_frames = self.video_source.as_ref().unwrap().frame_count;
        let view_mode = self.view_mode;
        let tx = self.tx.clone();

        self.status_msg = format!("Starting Cutie forward pass from frame {} to {}...", start_f, total_frames - 1);

        thread::spawn(move || {
            if let Ok(video_src) = VideoSource::open(&vs_path) {
                let mut last_processed = start_f;
                for f in start_f..total_frames {
                    if cancel_flag.load(Ordering::Relaxed) {
                        break;
                    }

                    if let Ok(img) = video_src.get_frame(f) {
                        let render_res = {
                            let mut tracker = tracker_arc.lock().unwrap();
                            if let Err(e) = tracker.step_frame(f, &img) {
                                let _ = tx.send(WorkerMsg::Error(e));
                                break;
                            }
                            tracker.render_view(f, view_mode, &img)
                        };

                        let _ = tx.send(WorkerMsg::Progress { frame: f, total: total_frames, preview: render_res });
                        ctx.request_repaint();
                    }

                    last_processed = f;
                    if cancel_flag.load(Ordering::Relaxed) {
                        break;
                    }
                }
                let _ = tx.send(WorkerMsg::Finished { last_frame: last_processed });
            } else {
                let _ = tx.send(WorkerMsg::Error("Could not open video source in worker".to_string()));
            }
            cancel_flag.store(false, Ordering::Relaxed);
            ctx.request_repaint();
        });
    }

    fn export_masks(&mut self) {
        let export_dir = match &self.export_dir {
            Some(d) => d.clone(),
            None => {
                if let Some(chosen) = rfd::FileDialog::new().pick_folder() {
                    self.export_dir = Some(chosen.clone());
                    chosen
                } else {
                    return;
                }
            }
        };

        let tracker = self.tracker.lock().unwrap();
        let mut exported_count = 0;

        for layer in &tracker.layers {
            let layer_dir = export_dir.join(&layer.name);
            let _ = std::fs::create_dir_all(&layer_dir);

            for (f, mask) in &layer.tracked_masks {
                let path = layer_dir.join(format!("mask_{:04}.png", f));
                let _ = mask.save(path);
                exported_count += 1;
            }

            for (f, mask) in &layer.keyframe_masks {
                let path = layer_dir.join(format!("mask_{:04}.png", f));
                let _ = mask.save(path);
                exported_count += 1;
            }

            for (f, mask) in &layer.feather_masks {
                let path = layer_dir.join(format!("feather_{:04}.png", f));
                let _ = mask.save(path);
            }

            for (f, mask) in &layer.trimap_masks {
                let path = layer_dir.join(format!("trimap_{:04}.png", f));
                let _ = mask.save(path);
            }
        }

        self.status_msg = format!("Exported {} masks to {:?}", exported_count, export_dir);
    }
}

impl eframe::App for RotoApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(ref rx) = self.rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    WorkerMsg::Progress { frame, total, preview } => {
                        self.current_frame = frame;
                        self.status_msg = format!("Tracking frame {} / {}...", frame, total - 1);
                        
                        let (w, h) = preview.dimensions();
                        let color_image = egui::ColorImage::from_rgba_unmultiplied(
                            [w as usize, h as usize],
                            preview.as_raw(),
                        );
                        
                        match &mut self.frame_texture {
                            Some(tex) => tex.set(color_image, egui::TextureOptions::LINEAR),
                            None => {
                                self.frame_texture = Some(ctx.load_texture("current_frame", color_image, egui::TextureOptions::LINEAR));
                            }
                        }
                        
                        self.last_rendered_frame = Some(frame);
                        self.last_rendered_view_mode = Some(self.view_mode);
                        self.last_mask_revision = self.current_mask_revision;
                    }
                    WorkerMsg::Finished { last_frame } => {
                        self.is_propagating = false;
                        self.current_frame = last_frame;
                        self.current_mask_revision += 1;
                        self.status_msg = format!("Forward pass finished at frame {}.", last_frame);
                    }
                    WorkerMsg::Error(err) => {
                        self.is_propagating = false;
                        self.status_msg = format!("Error: {}", err);
                    }
                }
            }
        }

        if self.is_playing && !self.is_propagating {
            if let Some(ref vs) = self.video_source {
                if self.current_frame + 1 < vs.frame_count {
                    self.current_frame += 1;
                } else {
                    self.current_frame = 0;
                }
                self.current_mask_revision += 1;
                ctx.request_repaint_after(Duration::from_millis(33));
            }
        }

        self.update_texture_if_needed(ctx);

        egui::TopBottomPanel::top("top_panel").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Open Video / Image Sequence...").clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_file() {
                            self.load_video(path);
                        } else if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.load_video(dir);
                        }
                        ui.close_menu();
                    }
                    if ui.button("Set Export Directory...").clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() {
                            self.export_dir = Some(path);
                        }
                        ui.close_menu();
                    }
                    if ui.button("Export All Masks").clicked() {
                        self.export_masks();
                        ui.close_menu();
                    }
                });

                ui.separator();
                ui.label(egui::RichText::new("AI Roto Engine (Cutie + ViTMatte + RITM)").strong());

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(&self.status_msg);
                });
            });
        });

        egui::SidePanel::left("layers_panel").default_width(260.0).show(ctx, |ui| {
            ui.heading("Layers");
            ui.separator();

            let mut add_layer_clicked = false;
            let mut layer_to_remove = None;
            let mut active_layer_changed = None;
            let mut clear_points_frame = None;

            {
                let mut tracker = self.tracker.lock().unwrap();
                let active_id = tracker.active_layer_id;
                let total_layers = tracker.layers.len();

                for layer in &mut tracker.layers {
                    ui.horizontal(|ui| {
                        let is_active = layer.id == active_id;
                        let radio_resp = ui.radio(is_active, &layer.name);
                        if radio_resp.clicked() {
                            active_layer_changed = Some(layer.id);
                        }

                        let [r, g, b, _] = layer.color;
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(14.0, 14.0), egui::Sense::hover());
                        ui.painter().rect_filled(rect, 3.0, Color32::from_rgb(r, g, b));

                        ui.checkbox(&mut layer.visible, "👁");

                        if total_layers > 1 && ui.button("🗑").clicked() {
                            layer_to_remove = Some(layer.id);
                        }
                    });

                    if layer.id == active_id {
                        ui.indent("layer_settings", |ui| {
                            ui.checkbox(&mut layer.use_feather, "Auto-Feather (ViTMatte)");
                            ui.add(egui::Slider::new(&mut layer.feather_radius, 1..=20).text("Radius"));

                            let num_pts = layer.points_per_frame.get(&self.current_frame).map(|p| p.len()).unwrap_or(0);
                            let has_kf = layer.has_keyframe(self.current_frame);
                            let has_tracked = layer.tracked_masks.contains_key(&self.current_frame);
                            let has_feather = layer.feather_masks.contains_key(&self.current_frame);

                            ui.label(format!("Frame {}: {} points {}", self.current_frame, num_pts, if has_kf { "⭐ Keyframe" } else if has_feather { "🪶 Feathered" } else if has_tracked { "Tracked" } else { "Empty" }));

                            if num_pts > 0 && ui.button("Clear Frame Points").clicked() {
                                clear_points_frame = Some(layer.id);
                            }
                        });
                    }
                    ui.separator();
                }

                if ui.button("+ Add Layer").clicked() {
                    add_layer_clicked = true;
                }
            }

            if add_layer_clicked {
                let mut tracker = self.tracker.lock().unwrap();
                let count = tracker.layers.len() + 1;
                tracker.add_layer(format!("Object {}", count));
                self.current_mask_revision += 1;
            }

            if let Some(remove_id) = layer_to_remove {
                let mut tracker = self.tracker.lock().unwrap();
                tracker.remove_layer(remove_id);
                self.current_mask_revision += 1;
            }

            if let Some(new_active) = active_layer_changed {
                let mut tracker = self.tracker.lock().unwrap();
                tracker.select_layer(new_active);
                self.current_mask_revision += 1;
            }

            if let Some(layer_id) = clear_points_frame {
                let vs = self.video_source.as_ref();
                if let Some(vs) = vs {
                    if let Ok(img) = vs.get_frame(self.current_frame) {
                        let mut tracker = self.tracker.lock().unwrap();
                        if let Some(l) = tracker.get_layer_mut(layer_id) {
                            l.clear_points(self.current_frame);
                        }
                        let _ = tracker.update_live_preview(layer_id, self.current_frame, &img);
                        self.current_mask_revision += 1;
                    }
                }
            }

            ui.add_space(15.0);
            ui.heading("View Mode");
            ui.separator();

            let prev_mode = self.view_mode;
            ui.selectable_value(&mut self.view_mode, ViewMode::Composite, "🎨 Composite Overlay");
            ui.selectable_value(&mut self.view_mode, ViewMode::BinaryMask, "⬛ Binary Mask");
            ui.selectable_value(&mut self.view_mode, ViewMode::Trimap, "📐 Trimap (FG/Unknown/BG)");
            ui.selectable_value(&mut self.view_mode, ViewMode::FeatherMatte, "🪶 Feather Alpha Matte");
            ui.selectable_value(&mut self.view_mode, ViewMode::GreenScreen, "🟩 Green Screen Cutout");
            ui.selectable_value(&mut self.view_mode, ViewMode::Checkerboard, "🏁 Checkerboard Cutout");

            if prev_mode != self.view_mode {
                self.current_mask_revision += 1;
            }

            ui.add_space(15.0);
            ui.heading("Feather Tools");
            ui.separator();

            if ui.button("✨ Process Feather").clicked() {
                self.process_feather();
            }

            ui.add_space(20.0);
            ui.heading("Instructions");
            ui.label("• Left-Click: Add positive prompt (Green)");
            ui.label("• Right-Click: Add negative prompt (Red)");
            ui.label("• Scrubber: Navigate frames");
            ui.label("• Forward Pass: Propagates across frames");
            ui.label("• Stop: Pause to add correction keyframes");
            ui.label("• Process Feather: Refines hair/edges via ViTMatte");
        });

        egui::TopBottomPanel::bottom("bottom_panel").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if !self.is_propagating {
                    if ui.button("▶ Forward Pass").clicked() {
                        self.start_forward_pass(ctx.clone());
                    }
                } else {
                    let btn = ui.add(egui::Button::new(egui::RichText::new("⏸ Stop").color(Color32::WHITE)).fill(Color32::from_rgb(180, 40, 40)));
                    if btn.clicked() {
                        self.cancel_flag.store(true, Ordering::SeqCst);
                        self.status_msg = "Stopping forward pass...".to_string();
                    }
                }

                if ui.button(if self.is_playing { "⏸ Pause" } else { "▶ Play" }).clicked() {
                    self.is_playing = !self.is_playing;
                }

                ui.separator();

                if ui.button("✨ Process Feather").clicked() {
                    self.process_feather();
                }

                ui.separator();

                let total_f = self.video_source.as_ref().map(|v| v.frame_count).unwrap_or(1);
                ui.label(format!("Frame: {} / {}", self.current_frame, total_f.saturating_sub(1)));

                let mut frame_slider = self.current_frame;
                let max_f = total_f.saturating_sub(1);
                if ui.add(egui::Slider::new(&mut frame_slider, 0..=max_f).show_value(false)).changed() {
                    self.current_frame = frame_slider;
                    self.current_mask_revision += 1;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Export Masks").clicked() {
                        self.export_masks();
                    }
                });
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(tex) = &self.frame_texture {
                let avail_size = ui.available_size();
                let tex_size = tex.size_vec2();
                let scale = (avail_size.x / tex_size.x).min(avail_size.y / tex_size.y).max(0.1);
                let display_size = tex_size * scale;

                let (response, painter) = ui.allocate_painter(avail_size, egui::Sense::click_and_drag());
                let rect = response.rect;
                let offset = (avail_size - display_size) * 0.5;
                let img_rect = Rect::from_min_size(rect.min + offset, display_size);

                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );

                if !self.is_propagating && (response.clicked() || response.secondary_clicked()) {
                    if let Some(pointer_pos) = response.interact_pointer_pos() {
                        if img_rect.contains(pointer_pos) {
                            let norm_x = (pointer_pos.x - img_rect.min.x) / img_rect.width();
                            let norm_y = (pointer_pos.y - img_rect.min.y) / img_rect.height();
                            let is_pos = !response.secondary_clicked();
                            self.handle_click_on_canvas(norm_x, norm_y, is_pos);
                        }
                    }
                }

                if !self.is_propagating {
                    let tracker = self.tracker.lock().unwrap();
                    for layer in &tracker.layers {
                        if !layer.visible {
                            continue;
                        }
                        if let Some(points) = layer.points_per_frame.get(&self.current_frame) {
                            for pt in points {
                                let screen_x = img_rect.min.x + pt.x * img_rect.width();
                                let screen_y = img_rect.min.y + pt.y * img_rect.height();
                                let pt_pos = Pos2::new(screen_x, screen_y);

                                let color = if pt.is_positive() {
                                    Color32::from_rgb(46, 204, 113) // Green
                                } else {
                                    Color32::from_rgb(231, 76, 60)  // Red
                                };

                                painter.circle_filled(pt_pos, 5.0, color);
                                painter.circle_stroke(pt_pos, 5.0, Stroke::new(1.5_f32, Color32::WHITE));
                            }
                        }
                    }
                }
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("No video loaded. Click File -> Open Video to get started.");
                });
            }
        });
    }
}
