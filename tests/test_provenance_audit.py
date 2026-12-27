"""Unit and integration tests for Task 02.3 provenance & duplicate detection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.duplicate_detection import (
    compute_dhash,
    compute_phash,
    compute_ssim_gray,
    hamming_distance_int,
)
from sspiano.data.scene_independence import _connected_components


def test_hashes_and_ssim_identical() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    assert hamming_distance_int(compute_dhash(img), compute_dhash(img)) == 0
    assert hamming_distance_int(compute_phash(img), compute_phash(img)) == 0
    assert compute_ssim_gray(img, img, size=128) > 0.999


def test_connected_components_grouping() -> None:
    comps = _connected_components(["a", "b", "c", "d"], [("a", "b")])
    assert len(comps) == 3
    assert {"a", "b"} in comps
