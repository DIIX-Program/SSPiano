"""Unit tests for Task 05 ORB detection, Ratio Test, RANSAC Homography, and evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.matching.feature_matcher import knn_match_hamming
from sspiano.matching.homography import (
    HomographyConfig,
    LogoDetection,
    estimate_and_validate_homography,
    suppress_duplicate_detections,
)
from sspiano.matching.orb_detector import ORBConfig, extract_orb_features
from sspiano.matching.ratio_test import apply_lowes_ratio_test


def test_orb_pipeline_on_synthetic_textured_logo() -> None:
    rng = np.random.default_rng(42)
    ref = np.zeros((100, 200), dtype=np.uint8)
    for _ in range(40):
        x1, y1 = int(rng.integers(10, 190)), int(rng.integers(10, 90))
        cv2.circle(ref, (x1, y1), int(rng.integers(4, 14)), int(rng.integers(150, 255)), 2)

    scene = np.zeros((400, 500), dtype=np.uint8)
    scene[120:220, 150:350] = ref

    cfg = ORBConfig(nfeatures=500, edge_threshold=7, patch_size=15)
    kp_ref, desc_ref, _ = extract_orb_features(ref, cfg=cfg)
    kp_sc, desc_sc, _ = extract_orb_features(scene, cfg=cfg)
    assert len(kp_ref) >= 10
    assert desc_ref is not None and desc_sc is not None

    knn = knn_match_hamming(desc_ref, desc_sc, k=2)
    good = apply_lowes_ratio_test(knn, ratio_threshold=0.75)
    h_res = estimate_and_validate_homography(
        kp_ref,
        kp_sc,
        good,
        ref.shape,
        scene.shape,
        HomographyConfig(min_matches=6, min_inliers=5),
    )
    assert h_res.accepted
    assert h_res.bbox_xyxy is not None
    x1, y1, x2, y2 = h_res.bbox_xyxy
    assert 135 <= x1 <= 165 and 105 <= y1 <= 135
    assert 335 <= x2 <= 365 and 205 <= y2 <= 235


def test_nms_and_one_to_one_evaluation() -> None:
    d1 = LogoDetection("Yamaha", 0, "t1", (10, 10, 110, 60), 12, 0.8, 15, 12.0)
    d2 = LogoDetection("Yamaha", 0, "t2", (12, 12, 112, 62), 8, 0.6, 12, 8.0)
    kept = suppress_duplicate_detections([d1, d2], iou_threshold=0.4)
    assert len(kept) == 1

    gt = {"img1.jpg": [{"brand": "Yamaha", "bbox_xyxy": (10.0, 10.0, 110.0, 60.0)}]}
    preds = {
        "img1.jpg": [
            {"brand": "Yamaha", "bbox_xyxy": (10.0, 10.0, 110.0, 60.0), "score": 12.0},
            {"brand": "Yamaha", "bbox_xyxy": (12.0, 12.0, 112.0, 62.0), "score": 8.0},
        ]
    }
    per_brand, summary = evaluate_detections_one_to_one(preds, gt, ["Yamaha"], iou_threshold=0.5)
    assert summary["total_tp"] == 1
    assert summary["total_fp"] == 1
    assert summary["total_fn"] == 0
