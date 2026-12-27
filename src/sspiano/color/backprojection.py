"""Color histogram Backprojection for piano brand logo localization (Task 04).

PROVISIONAL NOTE:
The instructor's original Lab 3 source code was not found in the workspace.
This module implements Swain & Ballard's (1991) histogram ratio formulation:
    R_i = min(M_i / (I_i + eps), 1.0)
where M is the normalized foreground/model logo histogram and I is the normalized
target scene image histogram. Results should be marked PROVISIONAL until the
Lab 3 definition of M and I is confirmed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from sspiano.color.histogram import extract_hs_histogram, extract_sv_histogram


@dataclass(frozen=True)
class BackprojectionConfig:
    """Configurable parameters for Backprojection candidate extraction."""

    hs_bins: Tuple[int, int] = (30, 32)
    sv_bins: Tuple[int, int] = (32, 32)
    ratio_epsilon: float = 1e-8
    blur_kernel: int = 9
    threshold: float = 0.15
    morph_kernel: int = 5
    morph_iterations: int = 1
    min_candidate_area_px: int = 100
    max_candidate_area_ratio: float = 0.60
    min_aspect_ratio: float = 0.25
    max_aspect_ratio: float = 15.0


@dataclass
class BackprojectionResult:
    """Outputs of Backprojection on a single scene image."""

    raw_prob_map: np.ndarray
    smoothed_map: np.ndarray
    binary_mask: np.ndarray
    filtered_mask: np.ndarray
    candidate_boxes: List[Tuple[int, int, int, int]]  # (x1, y1, x2, y2)
    component_areas: List[int]


def segment_uniform_border_foreground(
    bgr_crop: np.ndarray,
    color_dist_thresh: float = 25.0,
) -> Tuple[np.ndarray, float]:
    """Create a foreground mask for uniform-background templates using border color.

    Samples a 2-pixel border to estimate the background BGR color, then keeps
    pixels whose Euclidean BGR distance from the border median exceeds
    ``color_dist_thresh``. Preserves low-saturation white/silver logos on dark
    backgrounds and dark/black logos on light backgrounds.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        raise ValueError("Empty crop passed to foreground segmentation.")
    h, w = bgr_crop.shape[:2]
    b = min(2, h // 4, w // 4)
    if b < 1:
        mask = np.full((h, w), 255, dtype=np.uint8)
        return mask, 1.0

    border_pixels = np.concatenate(
        [
            bgr_crop[:b, :, :].reshape(-1, 3),
            bgr_crop[-b:, :, :].reshape(-1, 3),
            bgr_crop[:, :b, :].reshape(-1, 3),
            bgr_crop[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels.astype(np.float32), axis=0)
    dist = np.linalg.norm(bgr_crop.astype(np.float32) - bg_median, axis=2)
    fg_mask = (dist > color_dist_thresh).astype(np.uint8) * 255
    fg_ratio = float(np.mean(fg_mask > 0))
    return fg_mask, fg_ratio


def extract_masked_histogram(
    bgr_img: np.ndarray,
    mask: Optional[np.ndarray],
    mode: str,
    bins: Tuple[int, int],
) -> np.ndarray:
    """Extract an L1-normalized H-S or S-V histogram with an optional uint8 mask."""
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    mode_u = mode.upper()
    if mode_u == "HS":
        channels = [0, 1]
        ranges = [0, 180, 0, 256]
    elif mode_u == "SV":
        channels = [1, 2]
        ranges = [0, 256, 0, 256]
    else:
        raise ValueError(f"Unsupported histogram mode: {mode}")

    hist = cv2.calcHist([hsv], channels, mask, list(bins), ranges).astype(np.float32)
    total = float(hist.sum())
    if total > 0.0:
        hist /= total
    return hist


def compute_histogram_ratio(
    model_hist: np.ndarray,
    image_hist: np.ndarray,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compute Swain & Ballard histogram ratio: R_i = min(M_i / (I_i + eps), 1.0)."""
    m = np.asarray(model_hist, dtype=np.float64)
    i = np.asarray(image_hist, dtype=np.float64)
    if m.shape != i.shape:
        raise ValueError(f"Histogram shape mismatch: {m.shape} vs {i.shape}")
    if np.any(m < 0) or np.any(i < 0):
        raise ValueError("Histograms must be non-negative.")

    sum_m = float(m.sum())
    sum_i = float(i.sum())
    if sum_m > 0.0:
        m = m / sum_m
    if sum_i > 0.0:
        i = i / sum_i

    ratio = np.where(m > 0.0, m / (i + epsilon), 0.0)
    ratio = np.clip(ratio, 0.0, 1.0)
    return ratio.astype(np.float32)


def apply_backprojection(
    bgr_image: np.ndarray,
    model_hist: np.ndarray,
    mode: str = "HS",
    cfg: Optional[BackprojectionConfig] = None,
) -> BackprojectionResult:
    """Run full Backprojection -> Smoothing -> Thresholding -> Connected Components."""
    if cfg is None:
        cfg = BackprojectionConfig()
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Input scene image is empty.")

    img_h, img_w = bgr_image.shape[:2]
    img_area = float(img_h * img_w)
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mode_u = mode.upper()

    if mode_u == "HS":
        image_hist = extract_hs_histogram(
            bgr_image, h_bins=cfg.hs_bins[0], s_bins=cfg.hs_bins[1], normalization="prob"
        )
        channels = [0, 1]
        ranges = [0, 180, 0, 256]
    elif mode_u == "SV":
        image_hist = extract_sv_histogram(
            bgr_image, s_bins=cfg.sv_bins[0], v_bins=cfg.sv_bins[1], normalization="prob"
        )
        channels = [1, 2]
        ranges = [0, 256, 0, 256]
    else:
        raise ValueError(f"Unsupported Backprojection mode: {mode}")

    ratio_hist = compute_histogram_ratio(
        model_hist=model_hist,
        image_hist=image_hist,
        epsilon=cfg.ratio_epsilon,
    )

    raw_prob = cv2.calcBackProject([hsv], channels, ratio_hist, ranges, scale=1.0)
    raw_prob = np.clip(raw_prob, 0.0, 1.0).astype(np.float32)

    k = cfg.blur_kernel if cfg.blur_kernel % 2 == 1 else cfg.blur_kernel + 1
    smoothed = cv2.GaussianBlur(raw_prob, (k, k), 0)

    binary_mask = (smoothed >= cfg.threshold).astype(np.uint8) * 255
    if cfg.morph_kernel > 1 and cfg.morph_iterations > 0:
        mk = cv2.getStructuringElement(
            cv2.MORPH_RECT, (cfg.morph_kernel, cfg.morph_kernel)
        )
        binary_mask = cv2.morphologyEx(
            binary_mask, cv2.MORPH_CLOSE, mk, iterations=cfg.morph_iterations
        )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    filtered_mask = np.zeros_like(binary_mask)
    candidate_boxes: List[Tuple[int, int, int, int]] = []
    component_areas: List[int] = []

    for label_id in range(1, num_labels):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])

        if area < cfg.min_candidate_area_px:
            continue
        if (area / img_area) > cfg.max_candidate_area_ratio:
            continue
        ar = w / float(h) if h > 0 else 0.0
        if ar < cfg.min_aspect_ratio or ar > cfg.max_aspect_ratio:
            continue

        filtered_mask[labels == label_id] = 255
        candidate_boxes.append((x, y, x + w, y + h))
        component_areas.append(area)

    return BackprojectionResult(
        raw_prob_map=raw_prob,
        smoothed_map=smoothed,
        binary_mask=binary_mask,
        filtered_mask=filtered_mask,
        candidate_boxes=candidate_boxes,
        component_areas=component_areas,
    )


def compute_mask_coverage_and_area_ratio(
    gt_boxes_px: List[Tuple[float, float, float, float]],
    candidate_mask: np.ndarray,
) -> Tuple[float, float]:
    """Compute Candidate Coverage (%) over GT boxes and Candidate Area Ratio (%).

    Note: GT boxes are rectangular YOLO boxes, not pixel segmentation masks;
    Coverage therefore approximates logo coverage against the GT bounding box.
    """
    img_h, img_w = candidate_mask.shape[:2]
    img_area = float(img_h * img_w)
    mask_bool = candidate_mask > 0
    area_ratio_pct = 100.0 * float(np.sum(mask_bool)) / img_area if img_area > 0 else 0.0

    if not gt_boxes_px:
        return 0.0, area_ratio_pct

    coverages: List[float] = []
    for x1_f, y1_f, x2_f, y2_f in gt_boxes_px:
        x1 = max(0, min(img_w - 1, int(round(x1_f))))
        y1 = max(0, min(img_h - 1, int(round(y1_f))))
        x2 = max(x1 + 1, min(img_w, int(round(x2_f))))
        y2 = max(y1 + 1, min(img_h, int(round(y2_f))))
        gt_area = float((x2 - x1) * (y2 - y1))
        inter_area = float(np.sum(mask_bool[y1:y2, x1:x2]))
        coverages.append(100.0 * inter_area / gt_area if gt_area > 0 else 0.0)

    return float(np.mean(coverages)), area_ratio_pct
