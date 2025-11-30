# 🤸 Mox: A Motion-Visualisation Playground

**mox** is a small creative tool for visualizing motion in videos. Built with OpenCV and Python, it turns video files or webcam feeds into dynamic motion-art.

Inspired by a simple motion extraction technique, **mox** compares frames over time to reveal **where motion happens** using a variety of visual modes. It's a fun way to analyze wildlife footage, create trippy visual effects, or just play with video data.

---

## ✨ Features

- **Real-time & File-based:** Works with both live **webcam feeds** and pre-recorded **video files**.
- **Multiple Visual Modes:** Go beyond simple diffing with creative overlays and effects.
- **Interactive Controls:** Fine-tune the motion detection parameters in real-time.
- **High-Quality Exports:** Save your creations at the **original resolution and FPS**.

| Mode              | Description                                  |
| ----------------- | -------------------------------------------- |
| **Heatmap**       | A classic thermal-style overlay of movement. |
| **Highlight**     | Shows *only* the moving regions on a black background. |
| **Blur-on-motion**| Blurs areas of movement, keeping the background sharp. |
| **Bright-on-motion**| Brightens moving parts for a dynamic emphasis. |
| **Glow**          | Adds a soft, ethereal aura around moving objects. |

---

## 🚀 Getting Started

### 1. Setup

It's recommended to use a Python virtual environment.

```bash
# Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Usage

**mox** has two main scripts: an interactive viewer (`mox_v2.py`) and a command-line export tool (`mox_export.py`).

#### Interactive Viewer (`src/mox_v2.py`)

This is the best way to play with the different modes and settings.

**Run from a video file:**

```bash
python3 src/mox_v2.py path/to/your/video.mp4
```

**Run from a webcam:**

```bash
# Usually works automatically
python3 src/mox_v2.py

# Or specify webcam index 0
python3 src/mox_v2.py 0
```

**Controls:**

| Control            | Action                                             |
| ------------------ | -------------------------------------------------- |
| `Delay` Slider     | How many frames back to compare (creates motion "lag"). |
| `Threshold` Slider | Motion sensitivity (lower is more sensitive).       |
| `b` Key            | Toggle bounding boxes and object count.            |
| `0` Key            | Show all 6 views in a grid.                        |
| `1-6` Keys         | Switch to a single view (1: Original, 2: Heatmap, etc.). |
| `ESC` Key          | Quit the application.                              |

**Save the multi-view output:**

```bash
python3 src/mox_v2.py path/to/video.mp4 -o output_panels.mp4
```

#### Export Tool (`src/mox_export.py`)

Use this for clean, high-quality video exports in a single style.

**Basic command structure:**

```bash
python3 src/mox_export.py <input_video> -o <output_video> --mode <mode_name>
```

**Examples:**

*   **Glow version (no boxes):**
    ```bash
    python3 src/mox_export.py input.mp4 -o glow_motion.mp4 --mode glow
    ```

*   **Brightened motion with bounding boxes:**
    ```bash
    python3 src/mox_export.py input.mp4 -o bright_boxes.mp4 --mode bright --boxes
    ```

*   **Heatmap with a longer delay and lower threshold:**
    ```bash
    python3 src/mox_export.py input.mp4 -o heatmap_soft.mp4 --mode heatmap --delay 10 --thresh 15
    ```

---

## Project Structure

- `input/`: Contains input video files.
- `output/`: Default directory for exported videos.
- `src/`: All Python source code.
- `backup/`: Backup of older scripts.
- `requirements.txt`: Python dependencies.

---

## 🤝 Contributing

Pull requests are welcome! If you have ideas for new modes or features, feel free to open an issue to discuss it.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.