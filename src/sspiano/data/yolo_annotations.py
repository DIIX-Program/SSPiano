"""Utilities for reading, validating, and converting YOLO label files."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class YoloBox:
    """Single normalized YOLO bounding box record."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(frozen=True)
class YoloLineParseResult:
    """Result of strict single-line YOLO annotation parsing."""

    line_no: int
    raw_line: str
    box: Optional[YoloBox]
    error: str


def load_classes(classes_path: Path) -> List[str]:
    """Load ordered brand names from a YOLO ``classes.txt`` file."""
    if not classes_path.is_file():
        raise FileNotFoundError(f"classes.txt not found: {classes_path}")
    return [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_yolo_line_strict(
    raw_line: str,
    line_no: int = 1,
    valid_class_ids: Optional[Iterable[int]] = None,
) -> YoloLineParseResult:
    """Strictly parse and validate one non-empty YOLO annotation line."""
    parts = raw_line.strip().split()
    if len(parts) != 5:
        return YoloLineParseResult(
            line_no=line_no,
            raw_line=raw_line,
            box=None,
            error=f"Expected 5 fields, got {len(parts)}",
        )

    class_token = parts[0]
    try:
        # Reject floats like '1.0' or non-integer tokens
        if "." in class_token:
            raise ValueError("class_id must be an integer")
        class_id = int(class_token)
    except ValueError:
        return YoloLineParseResult(
            line_no=line_no,
            raw_line=raw_line,
            box=None,
            error=f"Invalid integer class_id: '{class_token}'",
        )

    if valid_class_ids is not None and class_id not in set(valid_class_ids):
        return YoloLineParseResult(
            line_no=line_no,
            raw_line=raw_line,
            box=None,
            error=f"class_id {class_id} out of allowed range",
        )

    coords: List[float] = []
    for idx, token in enumerate(parts[1:], start=1):
        try:
            val = float(token)
        except ValueError:
            return YoloLineParseResult(
                line_no=line_no,
                raw_line=raw_line,
                box=None,
                error=f"Non-numeric coordinate at field {idx}: '{token}'",
            )
        if not math.isfinite(val):
            return YoloLineParseResult(
                line_no=line_no,
                raw_line=raw_line,
                box=None,
                error=f"Non-finite coordinate at field {idx}: '{token}'",
            )
        coords.append(val)

    return YoloLineParseResult(
        line_no=line_no,
        raw_line=raw_line,
        box=YoloBox(
            class_id=class_id,
            x_center=coords[0],
            y_center=coords[1],
            width=coords[2],
            height=coords[3],
        ),
        error="",
    )


def validate_yolo_label_file(
    label_path: Path,
    valid_class_ids: Optional[Iterable[int]] = None,
) -> List[YoloLineParseResult]:
    """Parse all non-empty lines of a YOLO ``.txt`` file with per-line error reporting."""
    if not label_path.is_file():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    results: List[YoloLineParseResult] = []
    for line_no, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        results.append(
            parse_yolo_line_strict(
                raw_line=stripped,
                line_no=line_no,
                valid_class_ids=valid_class_ids,
            )
        )
    return results


def parse_yolo_label_file(label_path: Path) -> List[YoloBox]:
    """Parse a YOLO ``.txt`` label file into a list of :class:`YoloBox` items.

    Empty label files return an empty list (representing negative samples).
    """
    results = validate_yolo_label_file(label_path)
    boxes: List[YoloBox] = []
    for res in results:
        if res.error or res.box is None:
            raise ValueError(f"{label_path}:{res.line_no}: {res.error}")
        boxes.append(res.box)
    return boxes


def yolo_to_pixel_bbox(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> Tuple[float, float, float, float]:
    """Convert normalized YOLO coordinates to pixel ``(x_min, y_min, x_max, y_max)``."""
    x_min = (x_center - width / 2.0) * image_width
    y_min = (y_center - height / 2.0) * image_height
    x_max = (x_center + width / 2.0) * image_width
    y_max = (y_center + height / 2.0) * image_height
    return x_min, y_min, x_max, y_max


def compute_bbox_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) for two ``(x_min, y_min, x_max, y_max)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union
