"""Hamming-distance KNN feature matcher for binary ORB descriptors (Task 05.3)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np


def knn_match_hamming(
    query_descriptors: Optional[np.ndarray],
    train_descriptors: Optional[np.ndarray],
    k: int = 2,
) -> List[Sequence[cv2.DMatch]]:
    """Perform KNN matching using ``cv2.BFMatcher(cv2.NORM_HAMMING)``."""
    if (
        query_descriptors is None
        or train_descriptors is None
        or len(query_descriptors) < k
        or len(train_descriptors) < k
    ):
        return []

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    return list(matcher.knnMatch(query_descriptors, train_descriptors, k=k))
