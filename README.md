# AI Roto Engine (`ai_roto_engine`)

High-performance AI rotoscoping engine built in Rust, powered by ONNX Runtime (`ort`). Available as an interactive GUI application, headless CLI tool, and C-ABI shared library (`libai_roto.so`) for host applications such as Blender.

## Key Features

1. **Interactive Visual Prompting (RITM)**:
   - Click-to-segment visual prompts (Left-click for positive points, Right-click for negative points).
   - Instant live mask preview on keyframes.
2. **Video Object Tracking (Cutie)**:
   - Multi-frame video matting with sensory and long-term memory attention.
   - Forward pass propagation with intermediate correction keyframes.
   - Non-blocking background worker thread with instant pause/stop.
3. **Detail & Feather Refinement (ViTMatte)**:
   - Morphological trimap generation with ViTMatte alpha matte extraction for hair and fine details.
   - Dedicated **Process Feather** tool with interactive Trimap and Alpha Matte inspection views.
4. **Multiple View Inspection Modes**:
   - 🎨 **Composite Overlay**: Video frame with tinted layer masks.
   - ⬛ **Binary Mask**: Crisp black & white tracked mask.
   - 📐 **Trimap View**: Visualizes White (Foreground), Gray (Unknown transition zone), and Black (Background).
   - 🪶 **Feather Alpha Matte**: Continuous anti-aliased hair alpha channel.
   - 🟩 **Green Screen Cutout**: Matte composited over bright green for edge review.
   - 🏁 **Checkerboard Cutout**: Matte composited over transparency checkerboard.
5. **Multi-Layer Mask Groups**:
   - Organize prompts and masks into independent compositing layers (e.g. Subject, Background, Hair, Props).
6. **Fast Video Scrubbing & Extraction**:
   - High-throughput batch frame extraction with zero-latency timeline navigation.

---

## Project Structure

```
ai_roto_engine/
├── include/
│   └── ai_roto.h          # C-ABI header definitions
├── src/
│   ├── models/
│   │   ├── mod.rs         # ONNX session builders
│   │   ├── ritm.rs        # RITM interactive point segmenter
│   │   ├── cutie.rs       # Cutie tracker (encoder, memory readout, full decoder)
│   │   └── vitmatte.rs    # ViTMatte refiner & morphology
│   ├── c_api.rs           # C-ABI shared library exports
│   ├── cli.rs             # CLI argument parsing & headless runner
│   ├── gui.rs             # egui/eframe desktop UI
│   ├── tracker.rs         # Multi-layer tracking session manager
│   ├── types.rs           # Layer, Point, and ViewMode data structures
│   ├── video.rs           # Fast video & image sequence loader
│   ├── lib.rs             # Library entry point
│   └── main.rs            # Binary entry point
├── tests/
│   └── test_engine.rs     # Integration test suite
├── build.rs               # Runtime library path ($ORIGIN) configuration
└── Cargo.toml
```

---

## Building from Source

### Compile Release Binary and Shared Library
```bash
cd ai_roto_engine
cargo build --release
```

Outputs:
- CLI/GUI binary: `target/release/ai_roto`
- C-ABI shared library: `target/release/libai_roto.so`

---

## Usage

### 1. Interactive Desktop GUI
Launch the UI with a video file or image sequence directory:

```bash
./target/release/ai_roto -i /path/to/video.mp4
# or
./target/release/ai_roto -i /path/to/image_sequence_folder
```

#### GUI Controls
- **Left-Click on Canvas**: Add positive prompt point (green).
- **Right-Click on Canvas**: Add negative prompt point (red).
- **Layers Panel**:
  - Add / remove / select layers.
  - Toggle layer visibility.
  - Adjust ViTMatte feather radius per layer.
- **View Mode Selector**:
  - Switch between Composite Overlay, Binary Mask, Trimap, Feather Matte, Green Screen, and Checkerboard views.
- **Feather Tools**:
  - Click **"✨ Process Feather"** to run ViTMatte detail extraction on the active layer for the current frame.
- **Timeline Controls**:
  - **▶ Forward Pass**: Smoothly propagates masks forward in a background thread.
  - **⏸ Stop**: Immediately pauses the forward pass to allow adding correction points.
  - **Clear Points**: Reset prompts on current frame.

### 2. Headless CLI
```bash
./target/release/ai_roto run \
  -i /path/to/video.mp4 \
  -o /path/to/output_masks \
  --start-frame 0 \
  --end-frame 100 \
  --refine
```

### 3. C-ABI Shared Library (`libai_roto.so`)
Link host applications against `libai_roto.so` with `include/ai_roto.h`.

---

## Blender Addon (`blender_ai_roto`)

The complete engine is bundled as a native Blender addon requiring **zero external python/pip dependencies**.

### Installation in Blender (4.2+)
1. Open Blender -> **Edit** -> **Preferences** -> **Add-ons**.
2. Click the dropdown arrow (top right) -> **Install from Disk...**
3. Select `ai_roto_blender_addon.zip` (located in `/data/projects/rotoscoping/ai_roto_blender_addon.zip`).
4. Enable **AI Roto**.

### Addon Features
- **Interactive Image Editor Sidebar** (`N` key -> `AI Roto` tab):
  - Click-to-place prompt points (Left-click for `+`, Right-click or Ctrl+click for `-`).
  - Multi-subject Roto Groups with custom color coding.
  - Live OpenGL/Vulkan Viewport Overlay.
  - 1:1 Full-Resolution ViTMatte Feather Preview.
  - Forward Pass video tracking (Cutie) with responsive pause/stop.
  - Automatic Compositor Node Group creation that directly pipes mask image sequences into your compositing nodes.
