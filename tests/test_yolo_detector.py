"""Unit tests for Task 12 YOLO prediction parsing, class mapping, and evaluation."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.yolo_annotations import parse_yolo_line_strict, yolo_to_pixel_bbox
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.models.yolo_detector import parse_ultralytics_result

BRANDS = ["Yamaha", "Roland", "Kawai", "Casio", "Bosendorfer", "Fazioli"]


def test_yolo_label_and_bbox_conversion() -> None:
    res = parse_yolo_line_strict("4 0.5 0.5 0.2 0.1", valid_class_ids=range(6))
    assert res.box is not None and res.box.class_id == 4
    assert BRANDS[res.box.class_id] == "Bosendorfer"
    px = yolo_to_pixel_bbox(res.box.x_center, res.box.y_center, res.box.width, res.box.height, 1000, 1000)
    assert px == (400.0, 450.0, 600.0, 550.0)


def test_parse_ultralytics_result_and_empty() -> None:
    empty_res = SimpleNamespace(boxes=None)
    assert parse_ultralytics_result(empty_res, BRANDS, conf_threshold=0.25) == []

    class FakeBoxes:
        xyxy = torch.tensor([[10.0, 20.0, 110.0, 60.0], [5.0, 5.0, 20.0, 20.0]])
        conf = torch.tensor([0.85, 0.15])
        cls = torch.tensor([0.0, 2.0])

        def __len__(self) -> int:
            return 2

    parsed = parse_ultralytics_result(SimpleNamespace(boxes=FakeBoxes()), BRANDS, conf_threshold=0.25)
    assert len(parsed) == 1
    assert parsed[0]["brand"] == "Yamaha"
    assert parsed[0]["class_id"] == 0
    assert parsed[0]["score"] == 0.85


def test_evaluation_matching_and_empty_preds() -> None:
    gt = {"img1.jpg": [{"brand": "Yamaha", "bbox_xyxy": (10.0, 20.0, 110.0, 60.0)}]}
    _, sum_empty = evaluate_detections_one_to_one({}, gt, BRANDS, iou_threshold=0.5)
    assert sum_empty["total_tp"] == 0 and sum_empty["total_fn"] == 1

    preds = {"img1.jpg": [{"brand": "Yamaha", "bbox_xyxy": (10.0, 20.0, 110.0, 60.0), "score": 0.85}]}
    _, sum_ok = evaluate_detections_one_to_one(preds, gt, BRANDS, iou_threshold=0.5)
    assert sum_ok["total_tp"] == 1 and sum_ok["micro_f1"] == 1.0
