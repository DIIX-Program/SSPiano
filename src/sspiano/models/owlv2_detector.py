"""Open-Vocabulary zero-shot logo detector using OWLv2 (Tasks 09 & 11)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from sspiano.data.yolo_annotations import compute_bbox_iou
from sspiano.matching.homography import LogoDetection, suppress_duplicate_detections

DEFAULT_MODEL_ID = "google/owlv2-base-patch16-ensemble"


@dataclass(frozen=True)
class OWLv2Config:
    """Configuration for OWLv2 zero-shot logo detection."""

    model_id: str = DEFAULT_MODEL_ID
    score_threshold: float = 0.30
    nms_type: str = "baseline"
    nms_iou_threshold: float = 0.45
    containment_threshold: float = 0.70


def compute_bbox_iomin(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Compute Intersection over Minimum Area (containment ratio) in [0, 1]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    min_area = min(area_a, area_b)
    if min_area <= 0.0:
        return 0.0
    return inter_area / min_area


def load_owlv2(
    model_id: str = DEFAULT_MODEL_ID,
    device: torch.device | None = None,
) -> Tuple[Owlv2Processor, Owlv2ForObjectDetection, torch.device, float]:
    """Load official pretrained OWLv2 processor and model onto device."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    processor = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()
    init_ms = (time.perf_counter() - t0) * 1000.0
    return processor, model, device, init_ms


@torch.no_grad()
def predict_owlv2_raw(
    image: Image.Image,
    prompts: Sequence[str],
    processor: Owlv2Processor,
    model: Owlv2ForObjectDetection,
    device: torch.device,
    min_score: float = 0.05,
) -> Tuple[List[Dict[str, object]], float]:
    """Run OWLv2 forward pass on one PIL RGB image and return raw boxes >= min_score."""
    w, h = image.size
    inputs = processor(text=[list(prompts)], images=image, return_tensors="pt").to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    outputs = model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    target_sizes = torch.tensor([[h, w]], device=device)
    results = processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=min_score,
    )[0]

    raw_preds: List[Dict[str, object]] = []
    boxes = results["boxes"].detach().cpu().tolist()
    scores = results["scores"].detach().cpu().tolist()
    labels = results["labels"].detach().cpu().tolist()
    for box, score, label_idx in zip(boxes, scores, labels):
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        raw_preds.append(
            {
                "class_id": int(label_idx),
                "bbox_xyxy": (x1, y1, x2, y2),
                "score": float(score),
            }
        )
    return raw_preds, infer_ms


def _to_logo_detections(
    raw_preds: Sequence[Dict[str, object]],
    brands: Sequence[str],
    score_threshold: float,
) -> List[LogoDetection]:
    """Filter raw predictions by threshold and convert to LogoDetection objects."""
    cands: List[LogoDetection] = []
    for p in raw_preds:
        score = float(p["score"])
        if score < score_threshold:
            continue
        cid = int(p["class_id"])
        if not (0 <= cid < len(brands)):
            continue
        x1, y1, x2, y2 = (float(v) for v in p["bbox_xyxy"])
        if x2 <= x1 or y2 <= y1:
            continue
        cands.append(
            LogoDetection(
                brand=str(brands[cid]),
                class_id=cid,
                template_name="owlv2_prompt",
                bbox_xyxy=(x1, y1, x2, y2),
                inliers=0,
                inlier_ratio=0.0,
                good_matches=0,
                score=score,
            )
        )
    return cands


def apply_nms_variant(
    raw_preds: Sequence[Dict[str, object]],
    brands: Sequence[str],
    score_threshold: float,
    nms_type: str = "baseline",
    nms_iou_threshold: float = 0.45,
    containment_threshold: float = 0.70,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply a configurable NMS variant (baseline/global, class_aware, region_arbitration).

    Returns ``(kept_predictions, discarded_diagnostics)``.
    """
    cands = _to_logo_detections(raw_preds, brands, score_threshold)
    if not cands:
        return [], []

    # Deterministic tie-breaking by (-score, class_id, bbox)
    ordered = sorted(cands, key=lambda d: (-d.score, d.class_id, d.bbox_xyxy))
    kept: List[LogoDetection] = []
    discarded: List[Dict[str, Any]] = []

    if nms_type in ("baseline", "global"):
        for cand in ordered:
            suppressed_by = next(
                (
                    prev
                    for prev in kept
                    if compute_bbox_iou(cand.bbox_xyxy, prev.bbox_xyxy) >= nms_iou_threshold
                ),
                None,
            )
            if suppressed_by is not None:
                discarded.append(
                    {
                        "discarded_brand": cand.brand,
                        "discarded_score": round(cand.score, 4),
                        "kept_brand": suppressed_by.brand,
                        "kept_score": round(suppressed_by.score, 4),
                        "iou": round(compute_bbox_iou(cand.bbox_xyxy, suppressed_by.bbox_xyxy), 4),
                        "reason": f"{nms_type}_iou>={nms_iou_threshold}",
                    }
                )
                continue
            kept.append(cand)

    elif nms_type == "class_aware":
        for cand in ordered:
            suppressed_by = next(
                (
                    prev
                    for prev in kept
                    if prev.class_id == cand.class_id
                    and compute_bbox_iou(cand.bbox_xyxy, prev.bbox_xyxy) >= nms_iou_threshold
                ),
                None,
            )
            if suppressed_by is not None:
                discarded.append(
                    {
                        "discarded_brand": cand.brand,
                        "discarded_score": round(cand.score, 4),
                        "kept_brand": suppressed_by.brand,
                        "kept_score": round(suppressed_by.score, 4),
                        "iou": round(compute_bbox_iou(cand.bbox_xyxy, suppressed_by.bbox_xyxy), 4),
                        "reason": f"class_aware_iou>={nms_iou_threshold}",
                    }
                )
                continue
            kept.append(cand)

    elif nms_type == "region_arbitration":
        for cand in ordered:
            suppressed_by = None
            reason = ""
            for prev in kept:
                iou = compute_bbox_iou(cand.bbox_xyxy, prev.bbox_xyxy)
                iomin = compute_bbox_iomin(cand.bbox_xyxy, prev.bbox_xyxy)
                if iou >= nms_iou_threshold:
                    suppressed_by = prev
                    reason = f"region_iou={iou:.3f}>={nms_iou_threshold}"
                    break
                if iomin >= containment_threshold:
                    suppressed_by = prev
                    reason = f"region_containment_iomin={iomin:.3f}>={containment_threshold}"
                    break
            if suppressed_by is not None:
                discarded.append(
                    {
                        "discarded_brand": cand.brand,
                        "discarded_score": round(cand.score, 4),
                        "kept_brand": suppressed_by.brand,
                        "kept_score": round(suppressed_by.score, 4),
                        "iou": round(compute_bbox_iou(cand.bbox_xyxy, suppressed_by.bbox_xyxy), 4),
                        "reason": reason,
                    }
                )
                continue
            kept.append(cand)
    else:
        raise ValueError(f"Unknown nms_type: {nms_type}")

    kept_dicts = [
        {
            "brand": d.brand,
            "class_id": d.class_id,
            "bbox_xyxy": d.bbox_xyxy,
            "score": round(d.score, 4),
        }
        for d in kept
    ]
    return kept_dicts, discarded


def filter_and_nms_owlv2(
    raw_preds: Sequence[Dict[str, object]],
    brands: Sequence[str],
    score_threshold: float,
    nms_iou_threshold: float = 0.45,
) -> List[Dict[str, object]]:
    """Backward-compatible Task 09 filter + global class-agnostic NMS."""
    cands = _to_logo_detections(raw_preds, brands, score_threshold)
    kept = suppress_duplicate_detections(cands, iou_threshold=nms_iou_threshold)
    return [
        {
            "brand": d.brand,
            "class_id": d.class_id,
            "bbox_xyxy": d.bbox_xyxy,
            "score": round(d.score, 4),
        }
        for d in kept
    ]
