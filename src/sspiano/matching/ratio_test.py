"""Lowe's Ratio Test filtering for KNN feature matches (Task 05.3)."""

from __future__ import annotations

from typing import List, Sequence

import cv2


def apply_lowes_ratio_test(
    knn_matches: Sequence[Sequence[cv2.DMatch]],
    ratio_threshold: float = 0.75,
) -> List[cv2.DMatch]:
    """Filter KNN (k>=2) matches using Lowe's Ratio Test."""
    if not (0.0 < ratio_threshold <= 1.0):
        raise ValueError(f"ratio_threshold must be in (0, 1], got {ratio_threshold}")

    good: List[cv2.DMatch] = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio_threshold * n.distance:
            good.append(m)
    return good
