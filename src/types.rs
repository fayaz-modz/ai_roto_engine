use std::collections::HashMap;
use image::GrayImage;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViewMode {
    Composite,
    BinaryMask,
    Trimap,
    FeatherMatte,
    GreenScreen,
    Checkerboard,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub label: i32,
}

impl Point {
    pub fn new(x: f32, y: f32, positive: bool) -> Self {
        Self {
            x,
            y,
            label: if positive { 1 } else { 0 },
        }
    }

    pub fn is_positive(&self) -> bool {
        self.label == 1
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Layer {
    pub id: usize,
    pub name: String,
    pub color: [u8; 4],
    pub visible: bool,
    pub use_feather: bool,
    pub feather_radius: usize,
    pub points_per_frame: HashMap<usize, Vec<Point>>,
    #[serde(skip)]
    pub keyframe_masks: HashMap<usize, GrayImage>,
    #[serde(skip)]
    pub tracked_masks: HashMap<usize, GrayImage>,
    #[serde(skip)]
    pub feather_masks: HashMap<usize, GrayImage>,
    #[serde(skip)]
    pub trimap_masks: HashMap<usize, GrayImage>,
}

impl Layer {
    pub fn new(id: usize, name: String, color: [u8; 4]) -> Self {
        Self {
            id,
            name,
            color,
            visible: true,
            use_feather: false,
            feather_radius: 3,
            points_per_frame: HashMap::new(),
            keyframe_masks: HashMap::new(),
            tracked_masks: HashMap::new(),
            feather_masks: HashMap::new(),
            trimap_masks: HashMap::new(),
        }
    }

    pub fn default_color(id: usize) -> [u8; 4] {
        let palette: &[[u8; 4]] = &[
            [46, 204, 113, 200],  // Green
            [52, 152, 219, 200],  // Blue
            [230, 126, 34, 200],  // Orange
            [155, 89, 182, 200],  // Purple
            [241, 196, 15, 200],  // Yellow
            [231, 76, 60, 200],   // Red
            [26, 188, 156, 200],  // Turquoise
            [253, 121, 168, 200], // Pink
        ];
        palette[id % palette.len()]
    }

    pub fn add_point(&mut self, frame_idx: usize, pt: Point) {
        self.points_per_frame.entry(frame_idx).or_default().push(pt);
    }

    pub fn remove_last_point(&mut self, frame_idx: usize) {
        if let Some(pts) = self.points_per_frame.get_mut(&frame_idx) {
            pts.pop();
        }
    }

    pub fn clear_points(&mut self, frame_idx: usize) {
        self.points_per_frame.remove(&frame_idx);
        self.keyframe_masks.remove(&frame_idx);
    }

    pub fn has_keyframe(&self, frame_idx: usize) -> bool {
        self.keyframe_masks.contains_key(&frame_idx) || self.points_per_frame.get(&frame_idx).map_or(false, |p| !p.is_empty())
    }
}
