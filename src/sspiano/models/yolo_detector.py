"""Supervised YOLO logo detector wrapper and manifest utilities (Task 12)."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image
from ultralytics import YOLO


@dataclass(frozen=True)
class YOLOTrainConfig:
    """Configurable hyperparameters for supervised YOLO training."""

    model_weights: str = "yolov8n.pt"
    imgsz: int = 640
    epochs: int = 60
    patience: int = 15
    batch: int = 16
    seed: int = 42
    fliplr: float = 0.0
    degrees: float = 8.0
    hsv_h: float = 0.015
    hsv_s: float = 0.3
    hsv_v: float = 0.3
    scale: float = 0.3
    mosaic: float = 0.3
    mixup: float = 0.0


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ultralytics_result(
    result: Any,
    brands: Sequence[str],
    conf_threshold: float = 0.25,
) -> List[Dict[str, Any]]:
    """Convert an Ultralytics Results object into standardized detection dicts."""
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return []

    xyxy_list = result.boxes.xyxy.detach().cpu().tolist()
    conf_list = result.boxes.conf.detach().cpu().tolist()
    cls_list = result.boxes.cls.detach().cpu().tolist()

    preds: List[Dict[str, Any]] = []
    for box, conf, cls_f in zip(xyxy_list, conf_list, cls_list):
        score = float(conf)
        if score < conf_threshold:
            continue
        cid = int(round(cls_f))
        if not (0 <= cid < len(brands)):
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        preds.append(
            {
                "brand": str(brands[cid]),
                "class_id": cid,
                "bbox_xyxy": (x1, y1, x2, y2),
                "score": round(score, 4),
            }
        )
    return preds


def predict_yolo_images(
    model: YOLO,
    image_paths: Sequence[Path],
    brands: Sequence[str],
    imgsz: int = 640,
    conf_threshold: float = 0.25,
    iou_nms: float = 0.45,
    device: str | int = 0,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[float]]:
    """Run YOLO inference on a list of full-scene images and measure latency (ms)."""
    preds_by_img: Dict[str, List[Dict[str, Any]]] = {}
    latencies_ms: List[float] = []

    # Warmup on first image if available
    if image_paths:
        with Image.open(image_paths[0]) as im:
            _ = model.predict(
                im.convert("RGB"),
                imgsz=imgsz,
                conf=conf_threshold,
                iou=iou_nms,
                device=device,
                verbose=False,
            )

    for img_path in image_paths:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        t0 = time.perf_counter()
        results = model.predict(
            rgb,
            imgsz=imgsz,
            conf=conf_threshold,
            iou=iou_nms,
            device=device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        preds_by_img[img_path.name] = parse_ultralytics_result(
            results[0] if results else None,
            brands=brands,
            conf_threshold=conf_threshold,
        )

    return preds_by_img, latencies_ms
