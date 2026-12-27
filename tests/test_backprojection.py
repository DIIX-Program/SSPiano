"""Unit tests for Task 04 histogram ratio and Backprojection pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.color.backprojection import (
    BackprojectionConfig,
    apply_backprojection,
    compute_histogram_ratio,
    compute_mask_coverage_and_area_ratio,
)
from sspiano.color.histogram import extract_hs_histogram


def test_histogram_ratio_identical_and_zeros() -> None:
    h = np.array([[0.0, 0.25], [0.25, 0.5]], dtype=np.float32)
    r_same = compute_histogram_ratio(h, h, epsilon=1e-8)
    assert np.isfinite(r_same).all()
    assert r_same[0, 0] == 0.0
    assert np.allclose(r_same[0, 1], 1.0, atol=1e-5)
    assert np.all((r_same >= 0.0) & (r_same <= 1.0))

    h_zero_bg = np.zeros_like(h)
    r_div0 = compute_histogram_ratio(h, h_zero_bg, epsilon=1e-8)
    assert np.isfinite(r_div0).all()
    assert np.all((r_div0 >= 0.0) & (r_div0 <= 1.0))


def test_backprojection_locates_colored_patch() -> None:
    # Create a 200x200 dark scene with a 40x60 bright yellow/gold patch
    scene = np.zeros((200, 200, 3), dtype=np.uint8)
    scene[80:120, 70:130] = (0, 215, 255)  # BGR gold/yellow

    patch = scene[80:120, 70:130].copy()
    model_hs = extract_hs_histogram(patch, h_bins=30, s_bins=32, normalization="prob")
    cfg = BackprojectionConfig(blur_kernel=5, threshold=0.2, min_candidate_area_px=100)
    res = apply_backprojection(scene, model_hs, mode="HS", cfg=cfg)

    cov, area_ratio = compute_mask_coverage_and_area_ratio(
        [(70.0, 80.0, 130.0, 120.0)], res.filtered_mask
    )
    assert cov > 80.0
    assert 3.0 < area_ratio < 20.0
    assert len(res.candidate_boxes) >= 1
