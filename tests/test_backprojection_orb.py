"""Unit tests for Task 06 candidate expansion, coordinate transforms, and BP+ORB."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.matching.feature_matcher import knn_match_hamming
from sspiano.matching.homography import (
    HomographyConfig,
    estimate_and_validate_homography,
    expand_and_clip_box,
    local_box_to_global,
)
from sspiano.matching.orb_detector import ORBConfig, extract_orb_features
from sspiano.matching.ratio_test import apply_lowes_ratio_test


def test_expand_and_clip_and_local_to_global() -> None:
    ex = expand_and_clip_box((100, 100, 140, 120), scale=1.5, image_width=300, image_height=200)
    # width 40 -> 60 (90..150), height 20 -> 30 (95..125)
    assert ex == (90, 95, 150, 125)

    ex_clip = expand_and_clip_box((0, 0, 40, 20), scale=1.5, image_width=300, image_height=200)
    assert ex_clip[0] == 0 and ex_clip[1] == 0

    g = local_box_to_global((10.0, 5.0, 50.0, 25.0), roi_origin_xy=(90, 95), image_width=300, image_height=200)
    assert g == (100.0, 100.0, 140.0, 120.0)


def test_orb_inside_roi_maps_to_global_coordinates() -> None:
    rng = np.random.default_rng(7)
    ref = np.zeros((80, 160), dtype=np.uint8)
    for _ in range(35):
        cv2.circle(
            ref,
            (int(rng.integers(10, 150)), int(rng.integers(10, 70))),
            int(rng.integers(4, 10)),
            220,
            2,
        )
    scene = np.zeros((400, 400), dtype=np.uint8)
    scene[200:280, 180:340] = ref

    roi = expand_and_clip_box((180, 200, 340, 280), scale=1.5, image_width=400, image_height=400)
    crop = scene[roi[1] : roi[3], roi[0] : roi[2]]

    cfg = ORBConfig(nfeatures=500, edge_threshold=7, patch_size=15)
    kp_ref, desc_ref, _ = extract_orb_features(ref, cfg=cfg)
    kp_crop, desc_crop, _ = extract_orb_features(crop, cfg=cfg)

    knn = knn_match_hamming(desc_ref, desc_crop, k=2)
    good = apply_lowes_ratio_test(knn, ratio_threshold=0.75)
    h_res = estimate_and_validate_homography(
        kp_ref, kp_crop, good, ref.shape, crop.shape, HomographyConfig(min_matches=6, min_inliers=5)
    )
    assert h_res.accepted and h_res.bbox_xyxy is not None
    gx1, gy1, gx2, gy2 = local_box_to_global(h_res.bbox_xyxy, (roi[0], roi[1]), 400, 400)
    assert 165 <= gx1 <= 195 and 185 <= gy1 <= 215
    assert 325 <= gx2 <= 355 and 265 <= gy2 <= 295
