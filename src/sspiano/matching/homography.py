"""RANSAC Homography estimation, geometric validation, and duplicate suppression (Task 05.4–05.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from sspiano.data.yolo_annotations import compute_bbox_iou


@dataclass(frozen=True)
class HomographyConfig:
    """Configurable thresholds for RANSAC Homography and box acceptance."""

    min_matches: int = 8
    min_inliers: int = 6
    min_inlier_ratio: float = 0.25
    reprojection_threshold: float = 5.0
    max_iterations: int = 2000
    min_box_area_px: float = 100.0
    max_box_area_ratio: float = 0.65
    min_aspect_ratio: float = 0.25
    max_aspect_ratio: float = 15.0
    nms_iou_threshold: float = 0.40


@dataclass
class HomographyMatchResult:
    """Result of RANSAC Homography estimation and geometric validation."""

    accepted: bool
    rejection_reason: str
    homography: Optional[np.ndarray]
    inlier_mask: Optional[np.ndarray]
    inlier_count: int
    inlier_ratio: float
    mean_reproj_error: float
    projected_polygon: Optional[np.ndarray]
    bbox_xyxy: Optional[Tuple[float, float, float, float]]


@dataclass
class LogoDetection:
    """Single accepted logo detection."""

    brand: str
    class_id: int
    template_name: str
    bbox_xyxy: Tuple[float, float, float, float]
    inliers: int
    inlier_ratio: float
    good_matches: int
    score: float


def estimate_and_validate_homography(
    kp_ref: Sequence[cv2.KeyPoint],
    kp_scene: Sequence[cv2.KeyPoint],
    good_matches: Sequence[cv2.DMatch],
    ref_shape: Tuple[int, int],
    scene_shape: Tuple[int, int],
    cfg: Optional[HomographyConfig] = None,
) -> HomographyMatchResult:
    """Estimate Homography via RANSAC, project logo corners, and validate geometry."""
    if cfg is None:
        cfg = HomographyConfig()

    n_good = len(good_matches)
    if n_good < max(4, cfg.min_matches):
        return HomographyMatchResult(
            accepted=False,
            rejection_reason=f"insufficient_matches ({n_good} < {cfg.min_matches})",
            homography=None,
            inlier_mask=None,
            inlier_count=0,
            inlier_ratio=0.0,
            mean_reproj_error=float("inf"),
            projected_polygon=None,
            bbox_xyxy=None,
        )

    src_pts = np.float32([kp_ref[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_scene[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        cfg.reprojection_threshold,
        maxIters=cfg.max_iterations,
    )
    if H is None or not np.isfinite(H).all():
        return HomographyMatchResult(
            accepted=False,
            rejection_reason="homography_none_or_nonfinite",
            homography=None,
            inlier_mask=None,
            inlier_count=0,
            inlier_ratio=0.0,
            mean_reproj_error=float("inf"),
            projected_polygon=None,
            bbox_xyxy=None,
        )

    inlier_bool = mask.ravel().astype(bool) if mask is not None else np.zeros(n_good, dtype=bool)
    inliers = int(inlier_bool.sum())
    inlier_ratio = inliers / float(n_good)

    if inliers < cfg.min_inliers:
        return HomographyMatchResult(
            accepted=False,
            rejection_reason=f"insufficient_inliers ({inliers} < {cfg.min_inliers})",
            homography=H,
            inlier_mask=inlier_bool,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            mean_reproj_error=float("inf"),
            projected_polygon=None,
            bbox_xyxy=None,
        )

    if inlier_ratio < cfg.min_inlier_ratio:
        return HomographyMatchResult(
            accepted=False,
            rejection_reason=f"low_inlier_ratio ({inlier_ratio:.3f} < {cfg.min_inlier_ratio})",
            homography=H,
            inlier_mask=inlier_bool,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            mean_reproj_error=float("inf"),
            projected_polygon=None,
            bbox_xyxy=None,
        )

    # Mean reprojection error on inliers
    proj_inliers = cv2.perspectiveTransform(src_pts[inlier_bool], H)
    reproj_err = float(
        np.mean(np.linalg.norm(proj_inliers.reshape(-1, 2) - dst_pts[inlier_bool].reshape(-1, 2), axis=1))
    )

    ref_h, ref_w = ref_shape[:2]
    scene_h, scene_w = scene_shape[:2]
    corners = np.float32(
        [[0, 0], [ref_w, 0], [ref_w, ref_h], [0, ref_h]]
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, H)
    if projected is None or not np.isfinite(projected).all():
        return HomographyMatchResult(
            accepted=False,
            rejection_reason="projected_corners_nonfinite",
            homography=H,
            inlier_mask=inlier_bool,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            mean_reproj_error=reproj_err,
            projected_polygon=None,
            bbox_xyxy=None,
        )

    poly = projected.reshape(-1, 2)
    if not cv2.isContourConvex(np.round(poly).astype(np.int32)):
        return HomographyMatchResult(
            accepted=False,
            rejection_reason="non_convex_polygon",
            homography=H,
            inlier_mask=inlier_bool,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            mean_reproj_error=reproj_err,
            projected_polygon=poly,
            bbox_xyxy=None,
        )

    poly_area = float(cv2.contourArea(poly.astype(np.float32)))
    scene_area = float(scene_h * scene_w)
    if poly_area < cfg.min_box_area_px or (poly_area / scene_area) > cfg.max_box_area_ratio:
        return HomographyMatchResult(
            accepted=False,
            rejection_reason=f"implausible_polygon_area ({poly_area:.1f} px)",
            homography=H,
            inlier_mask=inlier_bool,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            mean_reproj_error=reproj_err,
            projected_polygon=poly,
            bbox_xyxy=None,
        )

    x1 = max(0.0, min(float(scene_w), float(np.min(poly[:, 0]))))
    y1 = max(0.0, min(float(scene_h), float(np.min(poly[:, 1]))))
    x2 = max(0.0, min(float(scene_w), float(np.max(poly[:, 0]))))
    y2 = max(0.0, min(float(scene_h), float(np.max(poly[:, 1]))))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return HomographyMatchResult(
            accepted=False,
            rejection_reason="degenerate_clipped_bbox",
            homography=H,
            inlier_mask=inlier_bool,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            mean_reproj_error=reproj_err,
            projected_polygon=poly,
            bbox_xyxy=None,
        )

    ar = bw / bh
    if ar < cfg.min_aspect_ratio or ar > cfg.max_aspect_ratio:
        return HomographyMatchResult(
            accepted=False,
            rejection_reason=f"implausible_aspect_ratio ({ar:.2f})",
            homography=H,
            inlier_mask=inlier_bool,
            inlier_count=inliers,
            inlier_ratio=inlier_ratio,
            mean_reproj_error=reproj_err,
            projected_polygon=poly,
            bbox_xyxy=None,
        )

    return HomographyMatchResult(
        accepted=True,
        rejection_reason="",
        homography=H,
        inlier_mask=inlier_bool,
        inlier_count=inliers,
        inlier_ratio=inlier_ratio,
        mean_reproj_error=reproj_err,
        projected_polygon=poly,
        bbox_xyxy=(x1, y1, x2, y2),
    )


def suppress_duplicate_detections(
    detections: Sequence[LogoDetection],
    iou_threshold: float = 0.40,
) -> List[LogoDetection]:
    """Apply greedy Non-Maximum Suppression across detections sorted by score."""
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: List[LogoDetection] = []
    for cand in ordered:
        if any(
            compute_bbox_iou(cand.bbox_xyxy, prev.bbox_xyxy) >= iou_threshold
            for prev in kept
        ):
            continue
        kept.append(cand)
    return kept


def expand_and_clip_box(
    box_xyxy: Tuple[int, int, int, int],
    scale: float,
    image_width: int,
    image_height: int,
) -> Tuple[int, int, int, int]:
    """Expand a bounding box around its center by ``scale`` and clip to image bounds."""
    x1, y1, x2, y2 = box_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = 0.5 * (x2 - x1) * scale
    half_h = 0.5 * (y2 - y1) * scale

    nx1 = max(0, int(np.floor(cx - half_w)))
    ny1 = max(0, int(np.floor(cy - half_h)))
    nx2 = min(image_width, int(np.ceil(cx + half_w)))
    ny2 = min(image_height, int(np.ceil(cy + half_h)))
    return nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2)


def local_box_to_global(
    local_box_xyxy: Tuple[float, float, float, float],
    roi_origin_xy: Tuple[int, int],
    image_width: int,
    image_height: int,
) -> Tuple[float, float, float, float]:
    """Transform a bounding box from local ROI crop coordinates to global image coordinates."""
    ox, oy = roi_origin_xy
    lx1, ly1, lx2, ly2 = local_box_xyxy
    gx1 = max(0.0, min(float(image_width), lx1 + ox))
    gy1 = max(0.0, min(float(image_height), ly1 + oy))
    gx2 = max(0.0, min(float(image_width), lx2 + ox))
    gy2 = max(0.0, min(float(image_height), ly2 + oy))
    return gx1, gy1, gx2, gy2
