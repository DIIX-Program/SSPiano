"""ORB keypoint detection and descriptor extraction (Task 05.1–05.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ORBConfig:
    """Configurable parameters for OpenCV ORB feature extraction."""

    nfeatures: int = 1500
    scale_factor: float = 1.2
    nlevels: int = 8
    edge_threshold: int = 15
    first_level: int = 0
    wta_k: int = 2
    patch_size: int = 31
    fast_threshold: int = 20


def create_orb(cfg: Optional[ORBConfig] = None) -> cv2.ORB:
    """Create a configured ``cv2.ORB`` instance."""
    if cfg is None:
        cfg = ORBConfig()
    return cv2.ORB_create(
        nfeatures=cfg.nfeatures,
        scaleFactor=cfg.scale_factor,
        nlevels=cfg.nlevels,
        edgeThreshold=cfg.edge_threshold,
        firstLevel=cfg.first_level,
        WTA_K=cfg.wta_k,
        patchSize=cfg.patch_size,
        fastThreshold=cfg.fast_threshold,
    )


def extract_orb_features(
    gray_image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    cfg: Optional[ORBConfig] = None,
) -> Tuple[Sequence[cv2.KeyPoint], Optional[np.ndarray], float]:
    """Extract ORB keypoints and binary descriptors from a grayscale image.

    Returns ``(keypoints, descriptors, elapsed_ms)``.
    """
    if gray_image is None or gray_image.size == 0:
        raise ValueError("Input grayscale image is empty.")
    if gray_image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray_image.shape}.")

    orb = create_orb(cfg)
    t0 = time.perf_counter()
    keypoints, descriptors = orb.detectAndCompute(gray_image, mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return keypoints or (), descriptors, elapsed_ms
