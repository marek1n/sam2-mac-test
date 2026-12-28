"""SAM 2.1 Demo UI - Gradio (Multi-point support)"""

import cv2
import numpy as np
import torch
import gradio as gr
from ultralytics import SAM

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = SAM("sam2.1_b.pt")

# Colors
MASK_COLOR = np.array([0, 120, 255])
POS_COLOR = (0, 200, 80)    # green for include (+)
NEG_COLOR = (220, 50, 50)   # red for exclude (-)


def draw_points(image, points, labels):
    """Draw point markers on image."""
    vis = image.copy()
    for (x, y), label in zip(points, labels):
        color = POS_COLOR if label == 1 else NEG_COLOR
        cv2.circle(vis, (x, y), 8, color, -1)
        cv2.circle(vis, (x, y), 8, (255, 255, 255), 2)
        # Draw +/- symbol
        sign = "+" if label == 1 else "-"
        cv2.putText(vis, sign, (x - 5, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return vis


def apply_mask(image, mask):
    """Apply blue mask overlay."""
    overlay = image.copy()
    overlay[mask > 0] = (
        overlay[mask > 0] * 0.5 + MASK_COLOR * 0.5
    ).astype(np.uint8)
    return overlay


def run_sam(image, points, labels):
    """Run SAM with accumulated points as a single object."""
    if not points:
        return image
    # Wrap in extra list so all points refer to ONE object
    results = MODEL(
        # image,
        image[..., ::-1].copy(), # Ultralytics expects BGR for arrays, so the model sees red and blue swapped
        points=[points],
        labels=[labels],
        device=DEVICE,
    )
    if results and results[0].masks is not None:
        mask = results[0].masks.data[0].cpu().numpy()
        cv2.imwrite("mask.png", (mask > 0).astype(np.uint8) * 255)
        return apply_mask(image, mask)
    return image


def on_click(image, original, state, evt: gr.SelectData, mode):
    """Handle click: accumulate point and re-run SAM."""
    if image is None or original is None:
        return image, original, state, ""

    x, y = evt.index
    label = 1 if mode == "Include (+)" else 0

    points = state.get("points", [])
    labels = state.get("labels", [])
    points.append([x, y])
    labels.append(label)
    state = {"points": points, "labels": labels}

    # Run SAM with all points
    result = run_sam(original, points, labels)
    # Draw point markers on result
    result_with_points = draw_points(result, points, labels)

    info = f"{len(points)} point(s): {sum(1 for l in labels if l==1)}+ / {sum(1 for l in labels if l==0)}-"
    return result_with_points, original, state, info


def on_upload(image):
    """Store original image on upload."""
    return image, image, {"points": [], "labels": []}, ""


def on_undo(original, state):
    """Remove last point and re-run."""
    if original is None:
        return None, state, ""

    points = state.get("points", [])
    labels = state.get("labels", [])

    if not points:
        return original, state, ""

    points.pop()
    labels.pop()
    state = {"points": points, "labels": labels}

    if not points:
        return original, state, ""

    result = run_sam(original, points, labels)
    result_with_points = draw_points(result, points, labels)
    info = f"{len(points)} point(s): {sum(1 for l in labels if l==1)}+ / {sum(1 for l in labels if l==0)}-"
    return result_with_points, state, info


def on_clear(original):
    """Clear all points, show original."""
    return original, {"points": [], "labels": []}, ""


def segment_everything(image):
    """Auto-segment everything in the image."""
    if image is None:
        return None
    results = MODEL(image, device=DEVICE)
    if results and results[0].masks is not None:
        overlay = image.copy()
        masks = results[0].masks.data.cpu().numpy()
        colors = np.random.RandomState(42).randint(50, 255, size=(len(masks), 3))
        for i, mask in enumerate(masks):
            overlay[mask > 0] = (
                overlay[mask > 0] * 0.4 + colors[i] * 0.6
            ).astype(np.uint8)
        return overlay
    return image


with gr.Blocks(title="SAM 2.1 Mac Demo") as demo:
    gr.Markdown("# SAM 2.1 on Mac - Demo")
    gr.Markdown(f"**Device:** `{DEVICE}` | **Model:** SAM 2.1 Tiny")

    with gr.Tab("Multi-Point"):
        gr.Markdown(
            "Upload an image, then **click** to add points. "
            "Use **Include (+)** to select, **Exclude (-)** to remove regions."
        )

        # State
        original_img = gr.State(value=None)
        point_state = gr.State(value={"points": [], "labels": []})

        with gr.Row():
            mode = gr.Radio(
                ["Include (+)", "Exclude (-)"],
                value="Include (+)",
                label="Click Mode",
            )
            info = gr.Textbox(label="Points", interactive=False)

        canvas = gr.Image(label="Click to segment", type="numpy")

        with gr.Row():
            undo_btn = gr.Button("Undo Last Point")
            clear_btn = gr.Button("Clear All")

        # Upload -> store original
        canvas.upload(on_upload, canvas, [canvas, original_img, point_state, info])

        # Click -> add point & segment
        canvas.select(
            on_click,
            [canvas, original_img, point_state, mode],
            [canvas, original_img, point_state, info],
        )

        # Undo / Clear
        undo_btn.click(on_undo, [original_img, point_state], [canvas, point_state, info])
        clear_btn.click(on_clear, [original_img], [canvas, point_state, info])

    with gr.Tab("Segment Everything"):
        gr.Markdown("Upload an image and click **Run** to auto-segment all objects.")
        with gr.Row():
            auto_in = gr.Image(label="Upload Image", type="numpy")
            auto_out = gr.Image(label="All Segments")
        auto_btn = gr.Button("Run", variant="primary")
        auto_btn.click(segment_everything, auto_in, auto_out)

demo.launch()
