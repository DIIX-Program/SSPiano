"""Unit tests for Task 03 HSV histogram extraction and Bhattacharyya distance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.color.bhattacharyya import (
    bhattacharyya_distance,
    opencv_bhattacharyya_distance,
)
from sspiano.color.histogram import extract_hs_histogram, extract_sv_histogram


def test_bhattacharyya_matches_opencv() -> None:
    rng = np.random.default_rng(42)
    p = rng.uniform(0.0, 1.0, size=(30, 32)).astype(np.float32)
    q = rng.uniform(0.0, 1.0, size=(30, 32)).astype(np.float32)
    p /= p.sum()
    q /= q.sum()

    d_ours = bhattacharyya_distance(p, q)
    d_cv = opencv_bhattacharyya_distance(p, q)
    assert np.isfinite(d_ours)
    assert 0.0 <= d_ours <= 1.0
    assert abs(d_ours - d_cv) < 1e-4

    assert bhattacharyya_distance(p, p) < 1e-6


def test_hs_and_sv_histogram_extraction() -> None:
    red_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    red_bgr[:, :] = (0, 0, 255)
    blue_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    blue_bgr[:, :] = (255, 0, 0)

    hs_red = extract_hs_histogram(red_bgr, h_bins=30, s_bins=32, normalization="prob")
    hs_blue = extract_hs_histogram(blue_bgr, h_bins=30, s_bins=32, normalization="prob")
    sv_red = extract_sv_histogram(red_bgr, s_bins=32, v_bins=32, normalization="prob")

    assert hs_red.shape == (30, 32)
    assert sv_red.shape == (32, 32)
    assert abs(float(hs_red.sum()) - 1.0) < 1e-5
    assert bhattacharyya_distance(hs_red, hs_blue) > 0.99
