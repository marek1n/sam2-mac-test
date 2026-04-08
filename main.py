"""SAM 2.1 on M1 Mac - Quick Test"""

import sys
import time
import torch
from pathlib import Path


def check_environment():
    print("=== Environment Check ===")
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"MPS built: {torch.backends.mps.is_built()}")

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        x = torch.randn(3, 3, device=device)
        print(f"MPS tensor test: OK (device={x.device})")
    else:
        print("WARNING: MPS not available, will fall back to CPU")
    print()


def download_test_image():
    """Download a sample image for segmentation."""
    import urllib.request

    url = "https://ultralytics.com/images/bus.jpg"
    path = Path("test_bus.jpg")
    if not path.exists():
        print("Downloading test image...")
        urllib.request.urlretrieve(url, path)
    print(f"Test image: {path} ({path.stat().st_size // 1024} KB)")
    return str(path)


def run_sam2(image_path: str):
    """Run SAM 2.1 inference with bounding box prompt."""
    from ultralytics import SAM

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"=== SAM 2.1 Inference (device={device}) ===")

    # Use the tiny model for fastest download & inference
    model = SAM("sam2.1_t.pt")

    # Bounding box prompt: [x1, y1, x2, y2] - a person region in bus.jpg
    print("Running segmentation with bbox prompt...")
    t0 = time.time()
    results = model(image_path, bboxes=[100, 100, 500, 400], device=device)
    elapsed = time.time() - t0

    print(f"Inference time: {elapsed:.2f}s")
    print(f"Results: {len(results)} image(s) processed")

    if results and results[0].masks is not None:
        masks = results[0].masks
        print(f"Masks found: {masks.data.shape[0]}")
        print(f"Mask shape: {masks.data.shape[1:]}")
        results[0].save("result.jpg")
        print("Saved annotated result to result.jpg")
    else:
        print("No masks returned!")

    return results


def run_sam2_points(image_path: str):
    """Run SAM 2.1 with point prompts."""
    from ultralytics import SAM

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"\n=== SAM 2.1 Point Prompt (device={device}) ===")

    model = SAM("sam2.1_t.pt")

    print("Running segmentation with point prompt...")
    t0 = time.time()
    results = model(image_path, points=[300, 300], labels=[1], device=device)
    elapsed = time.time() - t0

    print(f"Inference time: {elapsed:.2f}s")

    if results and results[0].masks is not None:
        masks = results[0].masks
        print(f"Masks found: {masks.data.shape[0]}")
        results[0].save("result_points.jpg")
        print("Saved annotated result to result_points.jpg")
    else:
        print("No masks returned!")


if __name__ == "__main__":
    check_environment()
    image_path = download_test_image()
    print()
    run_sam2(image_path)
    run_sam2_points(image_path)
    print("\nDone! SAM 2.1 works on this Mac.")
