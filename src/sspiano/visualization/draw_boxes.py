"""Utilities for drawing Ground Truth and predicted bounding boxes."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_audit_overlay(
    image_path: Path,
    boxes_info: Sequence[dict],
    output_path: Path,
    reason_tag: str = "",
) -> None:
    """Render an original image with Ground Truth boxes, metadata, and logo crop(s).

    Original images are read in read-only mode; output is written to ``output_path``.
    """
    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image for visualization: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img_h, img_w = rgb.shape[:2]

    annotated = rgb.copy()
    crops: list[Tuple[np.ndarray, str]] = []

    for info in boxes_info:
        x1 = int(round(info["x_min"]))
        y1 = int(round(info["y_min"]))
        x2 = int(round(info["x_max"]))
        y2 = int(round(info["y_max"]))
        brand = info["brand"]
        cid = info["class_id"]

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label_txt = f"{brand} (id={cid})"
        text_y = max(18, y1 - 6)
        cv2.putText(
            annotated,
            label_txt,
            (max(2, x1), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

        cx1 = max(0, min(img_w - 1, x1))
        cy1 = max(0, min(img_h - 1, y1))
        cx2 = max(cx1 + 1, min(img_w, x2))
        cy2 = max(cy1 + 1, min(img_h, y2))
        crop = rgb[cy1:cy2, cx1:cx2]
        coord_str = (
            f"id={cid} {brand} | px=({x1},{y1},{x2},{y2}) "
            f"| norm=({info['x_center']:.3f},{info['y_center']:.3f},{info['width']:.3f},{info['height']:.3f})"
        )
        crops.append((crop, coord_str))

    n_cols = 1 + max(1, len(crops))
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    axes[0].imshow(annotated)
    title = f"{image_path.name} ({img_w}x{img_h})"
    if reason_tag:
        title += f"\n[{reason_tag}]"
    axes[0].set_title(title, fontsize=9)
    axes[0].axis("off")

    for idx, (crop, coord_str) in enumerate(crops, start=1):
        axes[idx].imshow(crop)
        axes[idx].set_title(coord_str, fontsize=8)
        axes[idx].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
