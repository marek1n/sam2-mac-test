# SAM 2.1 on Mac - Demo

Run [SAM 2.1 (Segment Anything Model 2.1)](https://github.com/facebookresearch/sam2) locally on Apple Silicon (M1/M2/M3/M4) with GPU acceleration via PyTorch MPS.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **Multi-Point Segmentation** - Click multiple points to refine masks, just like the official SAM demo
  - Include (+) points to select regions
  - Exclude (-) points to remove regions
  - Undo / Clear controls
- **Segment Everything** - Auto-segment all objects in one click
- **MPS GPU Acceleration** - Native Apple Silicon GPU support via PyTorch MPS backend
- **Gradio Web UI** - Interactive browser-based demo

## Quick Start

### Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager

### Install & Run

```bash
git clone https://github.com/ice-ice-bear/sam2-mac-test.git
cd sam2-mac-test
uv sync
```

**Launch the demo UI:**

```bash
uv run python app.py
```

Open http://127.0.0.1:7860 in your browser.

**Run the CLI test:**

```bash
uv run python main.py
```

## Usage

### Multi-Point Segmentation

1. Upload an image
2. Select **Include (+)** or **Exclude (-)** mode
3. Click on the image to add points
4. Each click refines the segmentation mask
5. Use **Undo** to remove the last point or **Clear All** to reset

### Segment Everything

1. Upload an image
2. Click **Run**
3. All detected objects are highlighted with different colors

## Performance

Tested on M1 MacBook (first run includes model warmup):

| Mode | Time |
|------|------|
| Single point | ~1.6s |
| Multi-point | ~1.5s per update |
| Segment Everything | varies by image |

Model: **SAM 2.1 Tiny** (74.5 MB) - auto-downloaded on first run.

## Project Structure

```
sam2-mac-test/
├── app.py           # Gradio demo UI (multi-point + segment everything)
├── main.py          # CLI test script
├── pyproject.toml   # Dependencies (managed by uv)
├── uv.lock          # Lock file
└── .gitignore
```

## Tech Stack

- [SAM 2.1](https://github.com/facebookresearch/sam2) via [Ultralytics](https://docs.ultralytics.com/models/sam-2/)
- [PyTorch](https://pytorch.org/) with MPS backend
- [Gradio](https://www.gradio.app/) for the web UI
- [uv](https://docs.astral.sh/uv/) for dependency management

## License

[MIT](LICENSE)
