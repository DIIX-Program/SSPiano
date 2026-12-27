"""Object detection evaluation with strict one-to-one GT matching (Tasks 05–07)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import pandas as pd

from sspiano.data.yolo_annotations import compute_bbox_iou


def evaluate_detections_one_to_one(
    predictions_by_image: Dict[str, List[Dict[str, Any]]],
    gt_by_image: Dict[str, List[Dict[str, Any]]],
    brands: Sequence[str],
    iou_threshold: float = 0.5,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate predictions against Ground Truth using one-to-one matching.

    A prediction is True Positive iff:
    1. ``pred['brand'] == gt['brand']``
    2. ``IoU(pred_box, gt_box) >= iou_threshold``
    3. That GT object has not already been matched to a higher-scoring prediction.
    """
    counts: Dict[str, Dict[str, int]] = {
        b: {"tp": 0, "fp": 0, "fn": 0} for b in brands
    }

    all_images = sorted(set(gt_by_image.keys()) | set(predictions_by_image.keys()))
    for fname in all_images:
        gts = gt_by_image.get(fname, [])
        preds = sorted(
            predictions_by_image.get(fname, []),
            key=lambda p: float(p.get("score", 0.0)),
            reverse=True,
        )
        matched_gt_indices: set[int] = set()

        for pred in preds:
            p_brand = str(pred["brand"])
            p_box = tuple(pred["bbox_xyxy"])
            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gts):
                if gt_idx in matched_gt_indices:
                    continue
                if str(gt["brand"]) != p_brand:
                    continue
                iou = compute_bbox_iou(p_box, tuple(gt["bbox_xyxy"]))
                if iou >= iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_gt_idx >= 0:
                matched_gt_indices.add(best_gt_idx)
                counts[p_brand]["tp"] += 1
            else:
                if p_brand in counts:
                    counts[p_brand]["fp"] += 1

        for gt_idx, gt in enumerate(gts):
            if gt_idx not in matched_gt_indices:
                g_brand = str(gt["brand"])
                if g_brand in counts:
                    counts[g_brand]["fn"] += 1

    rows: List[Dict[str, Any]] = []
    for b in brands:
        tp = counts[b]["tp"]
        fp = counts[b]["fp"]
        fn = counts[b]["fn"]
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "brand": b,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    per_brand_df = pd.DataFrame(rows)
    tot_tp = int(per_brand_df["tp"].sum())
    tot_fp = int(per_brand_df["fp"].sum())
    tot_fn = int(per_brand_df["fn"].sum())
    micro_p = tot_tp / float(tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / float(tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    summary = {
        "total_tp": tot_tp,
        "total_fp": tot_fp,
        "total_fn": tot_fn,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(float(per_brand_df["precision"].mean()), 4),
        "macro_recall": round(float(per_brand_df["recall"].mean()), 4),
        "macro_f1": round(float(per_brand_df["f1"].mean()), 4),
    }
    return per_brand_df, summary
