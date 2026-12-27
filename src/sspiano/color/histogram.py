"""HSV 2D color histogram extraction utilities (Task 03.3)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _validate_image(img: np.ndarray) -> None:
    """Validate that an image array is non-empty and 3-channel."""
    if img is None or not isinstance(img, np.ndarray) or img.size == 0:
        raise ValueError("Input image is empty or None.")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected 3-channel image, got shape {img.shape}.")


def normalize_histogram(hist: np.ndarray, method: str = "prob") -> np.ndarray:
    """Normalize a histogram as a probability distribution ('prob') or 'minmax'."""
    arr = hist.astype(np.float32, copy=True)
    if method == "prob":
        total = float(arr.sum())
        if total > 0.0:
            arr /= total
        return arr
    if method == "minmax":
        return cv2.normalize(arr, None, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    raise ValueError(f"Unsupported normalization method: '{method}'")


def extract_hs_histogram(
    image: np.ndarray,
    h_bins: int = 30,
    s_bins: int = 32,
    input_color_space: str = "BGR",
    normalization: str = "prob",
) -> np.ndarray:
    """Extract a 2D Hue-Saturation histogram in OpenCV HSV space.

    OpenCV HSV ranges: H in [0, 180), S in [0, 256).
    """
    _validate_image(image)
    if input_color_space.upper() == "BGR":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    elif input_color_space.upper() == "RGB":
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    else:
        raise ValueError(f"Unsupported input_color_space: {input_color_space}")

    hist = cv2.calcHist(
        [hsv],
        channels=[0, 1],
        mask=None,
        histSize=[h_bins, s_bins],
        ranges=[0, 180, 0, 256],
    )
    if hist.shape != (h_bins, s_bins):
        raise RuntimeError(f"Unexpected H-S histogram shape {hist.shape}")
    return normalize_histogram(hist, method=normalization)


def extract_sv_histogram(
    image: np.ndarray,
    s_bins: int = 32,
    v_bins: int = 32,
    input_color_space: str = "BGR",
    normalization: str = "prob",
) -> np.ndarray:
    """Extract a 2D Saturation-Value histogram in OpenCV HSV space.

    OpenCV HSV ranges: S in [0, 256), V in [0, 256).
    """
    _validate_image(image)
    if input_color_space.upper() == "BGR":
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    elif input_color_space.upper() == "RGB":
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    else:
        raise ValueError(f"Unsupported input_color_space: {input_color_space}")

    hist = cv2.calcHist(
        [hsv],
        channels=[1, 2],
        mask=None,
        histSize=[s_bins, v_bins],
        ranges=[0, 256, 0, 256],
    )
    if hist.shape != (s_bins, v_bins):
        raise RuntimeError(f"Unexpected S-V histogram shape {hist.shape}")
    return normalize_histogram(hist, method=normalization)


def extract_hs_and_sv(
    image: np.ndarray,
    hs_bins: Tuple[int, int] = (30, 32),
    sv_bins: Tuple[int, int] = (32, 32),
    input_color_space: str = "BGR",
    normalization: str = "prob",
) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper returning both (H-S, S-V) histograms."""
    hs = extract_hs_histogram(
        image,
        h_bins=hs_bins[0],
        s_bins=hs_bins[1],
        input_color_space=input_color_space,
        normalization=normalization,
    )
    sv = extract_sv_histogram(
        image,
        s_bins=sv_bins[0],
        v_bins=sv_bins[1],
        input_color_space=input_color_space,
        normalization=normalization,
    )
    return hs, sv
