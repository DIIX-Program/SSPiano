"""Unit tests for Task 07 runtime statistics and undefined-precision handling."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.evaluation.runtime import summarize_runtime_series


def test_runtime_summary_statistics() -> None:
    s = pd.Series([10.0, 20.0, 30.0])
    res = summarize_runtime_series(s, "A1", "total")
    assert res["count"] == 3
    assert res["mean_ms"] == 20.0
    assert res["median_ms"] == 20.0
    assert res["min_ms"] == 10.0
    assert res["max_ms"] == 30.0


def test_zero_prediction_evaluation_reports_zero_tp_fp() -> None:
    gt = {"img1.jpg": [{"brand": "Yamaha", "bbox_xyxy": (10.0, 10.0, 50.0, 30.0)}]}
    _, summary = evaluate_detections_one_to_one({}, gt, ["Yamaha"], iou_threshold=0.5)
    assert summary["total_tp"] == 0
    assert summary["total_fp"] == 0
    assert summary["total_fn"] == 1
    assert summary["micro_precision"] == 0.0
    assert summary["micro_recall"] == 0.0
