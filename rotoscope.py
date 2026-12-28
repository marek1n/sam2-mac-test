"""Track one subject through a video with SAM 2.1 and save a PNG mask per frame.

Usage: uv run python rotoscope.py clip.mp4 [--model sam2.1_b.pt] [--out masks]
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics.models.sam import SAM2VideoPredictor


def pick_points(frame):
    """Click on the first frame. Returns points and labels (1 include, 0 exclude)."""
    points, labels = [], []
    plt.figure(figsize=(14, 8))
    plt.imshow(frame[..., ::-1])
    plt.axis("off")
    for label, title in ((1, "Click the SUBJECT, then press Enter"),
                         (0, "Click areas to EXCLUDE (optional), then press Enter")):
        plt.title(title)
        for x, y in plt.ginput(n=-1, timeout=0):
            points.append([int(x), int(y)])
            labels.append(label)
            plt.plot(x, y, "go" if label else "ro")
    plt.close()
    return points, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--model", default="sam2.1_b.pt")
    ap.add_argument("--out", default="masks")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    ok, first = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read {args.video}")

    points, labels = pick_points(first)
    if 1 not in labels:
        raise SystemExit("No subject point clicked.")

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    predictor = SAM2VideoPredictor(overrides=dict(
        model=args.model, task="segment", mode="predict",
        imgsz=1024, conf=0.25, device=device, save=False,
    ))

    # The extra list makes all points describe ONE object
    results = predictor(source=args.video, points=[points], labels=[labels], stream=True)

    for i, r in enumerate(results):
        mask = np.zeros(r.orig_shape, np.uint8)  # black if the subject is not visible
        if r.masks is not None:
            for m in r.masks.data.cpu().numpy():
                mask[m > 0] = 255
        cv2.imwrite(str(out / f"mask_{i:05d}.png"), mask)

    print(f"Saved masks to {out.resolve()}")


if __name__ == "__main__":
    main()
