"""Task 13: Instructor-guided ORB & Backprojection+ORB repair (Padded Multi-Scale + Val-only tuning).

1. Tunes min_inliers strictly on Validation (75 images).
2. Evaluates frozen A1 (ORB Full Image) and A2 (Backprojection H-S + ORB) on the canonical 46 Test images.
3. Saves per-brand metrics, 4-method comparison (ORB, BP+ORB, OWLv2 T11, YOLOv8n T12), and GT+Pred overlays.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import numpy as np
import pandas as pd

from sspiano.color.backprojection import BackprojectionConfig, apply_backprojection
from sspiano.color.histogram import extract_hs_histogram
from sspiano.data.logo_cropper import read_image_bgr_unicode
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.matching.feature_matcher import knn_match_hamming
from sspiano.matching.homography import (
    HomographyConfig,
    LogoDetection,
    estimate_and_validate_homography,
    suppress_duplicate_detections,
)
from sspiano.matching.orb_detector import ORBConfig, extract_orb_features
from sspiano.matching.ratio_test import apply_lowes_ratio_test

DATASET_ROOT = PROJECT_ROOT / "piano-logo-dataset" / "piano-logo-dataset"
BRANDS = ["Yamaha", "Roland", "Kawai", "Casio", "Bosendorfer", "Fazioli"]
EXCLUDED = {"negative_020.jpg", "negative_006.jpg", "negative_058.jpg"}
SCALES = (0.20, 0.35, 0.55)
PAD_PX = 16


def load_split_gt(split: str) -> Tuple[List[Dict[str, Any]], Dict[str, List[Tuple[int, Tuple[float, float, float, float]]]]]:
    img_dir = DATASET_ROOT / "images" / split
    lbl_dir = DATASET_ROOT / "labels" / split
    items = []
    gt_map: Dict[str, List[Tuple[int, Tuple[float, float, float, float]]]] = {}
    for p in sorted(img_dir.glob("*")):
        if p.name in EXCLUDED:
            continue
        bgr = read_image_bgr_unicode(p)
        h, w = bgr.shape[:2]
        lbl_p = lbl_dir / f"{p.stem}.txt"
        boxes: List[Tuple[int, Tuple[float, float, float, float]]] = []
        if lbl_p.is_file():
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) == 5:
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    boxes.append((cid, ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)))
        items.append({"filename": p.name, "path": p, "width": w, "height": h})
        gt_map[p.name] = boxes
    return items, gt_map


def build_padded_multiscale_refs(ref_cfg: ORBConfig) -> List[Dict[str, Any]]:
    tpl_df = pd.read_csv(PROJECT_ROOT / "outputs" / "experiments" / "task03" / "templates" / "selected_templates.csv")
    refs = []
    for _, r in tpl_df.iterrows():
        bgr = read_image_bgr_unicode(Path(str(r["crop_path"])))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        for s in SCALES:
            rs = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            pad = cv2.copyMakeBorder(rs, PAD_PX, PAD_PX, PAD_PX, PAD_PX, cv2.BORDER_REPLICATE)
            kp, desc, _ = extract_orb_features(pad, cfg=ref_cfg)
            if desc is not None and len(kp) >= 6:
                refs.append(
                    {
                        "filename": str(r["filename"]),
                        "brand": str(r["brand"]),
                        "class_id": int(r["class_id"]),
                        "scale": s,
                        "shape": pad.shape,
                        "kp": kp,
                        "desc": desc,
                    }
                )
    return refs


def run_orb_on_region(
    gray_region: np.ndarray,
    refs: List[Dict[str, Any]],
    sc_cfg: ORBConfig,
    h_cfg: HomographyConfig,
    ratio_t: float = 0.78,
    offset_xy: Tuple[int, int] = (0, 0),
) -> List[LogoDetection]:
    kp_s, d_s, _ = extract_orb_features(gray_region, cfg=sc_cfg)
    if d_s is None or len(kp_s) < 6:
        return []
    ox, oy = offset_xy
    dets: List[LogoDetection] = []
    for ref in refs:
        knn = knn_match_hamming(ref["desc"], d_s, k=2)
        good = apply_lowes_ratio_test(knn, ratio_threshold=ratio_t)
        hr = estimate_and_validate_homography(ref["kp"], kp_s, good, ref["shape"], gray_region.shape, h_cfg)
        if hr.accepted and hr.bbox_xyxy is not None:
            x1, y1, x2, y2 = hr.bbox_xyxy
            dets.append(
                LogoDetection(
                    brand=ref["brand"],
                    class_id=ref["class_id"],
                    template_name=f"{ref['filename']}@{ref['scale']}",
                    bbox_xyxy=(x1 + ox, y1 + oy, x2 + ox, y2 + oy),
                    inliers=hr.inlier_count,
                    inlier_ratio=hr.inlier_ratio,
                    good_matches=len(good),
                    score=float(hr.inlier_count) + hr.inlier_ratio,
                )
            )
    return dets


def eval_split(
    items: List[Dict[str, Any]],
    gt_map: Dict[str, List[Tuple[int, Tuple[float, float, float, float]]]],
    refs: List[Dict[str, Any]],
    sc_cfg: ORBConfig,
    h_cfg: HomographyConfig,
    use_bp: bool = False,
    bp_refs: Dict[str, np.ndarray] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[float]]:
    all_preds: List[Dict[str, Any]] = []
    runtimes: List[float] = []
    bp_cfg = BackprojectionConfig(blur_kernel=5, threshold=0.15)

    for it in items:
        bgr = read_image_bgr_unicode(it["path"])
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()

        raw_dets: List[LogoDetection] = []
        if not use_bp:
            raw_dets = run_orb_on_region(gray, refs, sc_cfg, h_cfg)
        else:
            assert bp_refs is not None
            img_area = float(it["width"] * it["height"])
            for brand, fg_hist in bp_refs.items():
                bp_res = apply_backprojection(bgr, fg_hist, mode="HS", cfg=bp_cfg)
                brand_refs = [r for r in refs if r["brand"] == brand]
                sorted_rois = sorted(
                    bp_res.candidate_boxes,
                    key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
                    reverse=True,
                )[:5]
                for x1, y1, x2, y2 in sorted_rois:
                    rw, rh = x2 - x1, y2 - y1
                    ex1 = max(0, int(x1 - 0.25 * rw))
                    ey1 = max(0, int(y1 - 0.25 * rh))
                    ex2 = min(it["width"], int(x2 + 0.25 * rw))
                    ey2 = min(it["height"], int(y2 + 0.25 * rh))
                    cw, ch = ex2 - ex1, ey2 - ey1
                    if cw < 24 or ch < 14:
                        continue
                    roi_nfeat = max(400, min(2500, int(2500 * ((cw * ch) / max(1.0, img_area)) * 2.0)))
                    roi_sc_cfg = ORBConfig(
                        nfeatures=roi_nfeat,
                        edge_threshold=sc_cfg.edge_threshold,
                        patch_size=sc_cfg.patch_size,
                        fast_threshold=sc_cfg.fast_threshold,
                    )
                    crop_g = gray[ey1:ey2, ex1:ex2]
                    raw_dets.extend(run_orb_on_region(crop_g, brand_refs, roi_sc_cfg, h_cfg, offset_xy=(ex1, ey1)))

        kept = suppress_duplicate_detections(raw_dets, iou_threshold=0.40)
        runtimes.append((time.perf_counter() - t0) * 1000.0)
        for d in kept:
            all_preds.append(
                {
                    "filename": it["filename"],
                    "brand": d.brand,
                    "class_id": d.class_id,
                    "score": round(d.score, 4),
                    "inliers": d.inliers,
                    "template": d.template_name,
                    "bbox_xyxy": [round(v, 2) for v in d.bbox_xyxy],
                }
            )

    preds_by_img: Dict[str, List[Dict[str, Any]]] = {}
    for p in all_preds:
        preds_by_img.setdefault(p["filename"], []).append(p)
    gt_by_img: Dict[str, List[Dict[str, Any]]] = {}
    for fn, boxes in gt_map.items():
        gt_by_img[fn] = [{"brand": BRANDS[cid], "bbox_xyxy": box} for cid, box in boxes]

    per_brand, summary = evaluate_detections_one_to_one(preds_by_img, gt_by_img, BRANDS, iou_threshold=0.50)
    return all_preds, {"per_brand": per_brand, "summary": summary}, runtimes


def main() -> None:
    out_dir = PROJECT_ROOT / "outputs" / "experiments" / "task13_orb_repaired"
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    ref_cfg = ORBConfig(nfeatures=1000, edge_threshold=5, patch_size=15, fast_threshold=10)
    sc_cfg = ORBConfig(nfeatures=2500, edge_threshold=7, patch_size=15, fast_threshold=10)
    refs = build_padded_multiscale_refs(ref_cfg)

    # Build BP references from train_real_crops (same as Task 04)
    bp_refs: Dict[str, np.ndarray] = {}
    crops_df = pd.read_csv(PROJECT_ROOT / "outputs" / "experiments" / "task03" / "train_crops" / "train_logo_crops.csv")
    real_crops = crops_df[crops_df["source_type"].isin(["real_photo_cleaned", "real_photo_web"])]
    for brand in BRANDS:
        sub = real_crops[real_crops["brand"] == brand]
        acc = None
        for _, r in sub.iterrows():
            bgr = read_image_bgr_unicode(Path(str(r["crop_path"])))
            h = extract_hs_histogram(bgr, h_bins=30, s_bins=32, normalization="prob")
            acc = h if acc is None else acc + h
        if acc is not None:
            s_acc = float(acc.sum())
            if s_acc > 0:
                acc = acc / s_acc
            bp_refs[brand] = acc

    # 1. Tune min_inliers strictly on Validation (run matching ONCE with min_inliers=6, then sweep thresholds)
    val_items, val_gt = load_split_gt("val")
    base_h = HomographyConfig(min_matches=6, min_inliers=6, min_inlier_ratio=0.15)
    val_all_preds, _, val_rts = eval_split(val_items, val_gt, refs, sc_cfg, base_h, use_bp=False)
    val_gt_by_img = {
        fn: [{"brand": BRANDS[cid], "bbox_xyxy": box} for cid, box in boxes]
        for fn, boxes in val_gt.items()
    }
    val_rows = []
    best_inliers = 10
    best_f1 = -1.0
    for min_inl in (6, 8, 10, 12, 15):
        preds_by_img: Dict[str, List[Dict[str, Any]]] = {}
        for p in val_all_preds:
            if p["inliers"] >= min_inl:
                preds_by_img.setdefault(p["filename"], []).append(p)
        _, s = evaluate_detections_one_to_one(preds_by_img, val_gt_by_img, BRANDS, iou_threshold=0.50)
        val_rows.append(
            {
                "min_inliers": min_inl,
                "tp": s["total_tp"],
                "fp": s["total_fp"],
                "fn": s["total_fn"],
                "micro_precision": s["micro_precision"],
                "micro_recall": s["micro_recall"],
                "micro_f1": s["micro_f1"],
                "macro_f1": s["macro_f1"],
                "mean_ms": round(float(np.mean(val_rts)), 2),
            }
        )
        if s["micro_f1"] > best_f1:
            best_f1 = s["micro_f1"]
            best_inliers = min_inl

    pd.DataFrame(val_rows).to_csv(tbl_dir / "val_tuning_orb.csv", index=False)
    print("Validation tuning:\n", pd.DataFrame(val_rows).to_string(index=False))
    print(f"Selected min_inliers={best_inliers} (Val Micro F1={best_f1:.4f})")

    # 1b. Tune min_inliers separately for BP + ORB on Validation
    bp_val_all, _, bp_val_rts = eval_split(val_items, val_gt, refs, sc_cfg, base_h, use_bp=True, bp_refs=bp_refs)
    bp_val_rows = []
    best_bp_inliers = 12
    best_bp_f1 = -1.0
    for min_inl in (6, 8, 10, 12, 15):
        preds_by_img = {}
        for p in bp_val_all:
            if p["inliers"] >= min_inl:
                preds_by_img.setdefault(p["filename"], []).append(p)
        _, s = evaluate_detections_one_to_one(preds_by_img, val_gt_by_img, BRANDS, iou_threshold=0.50)
        bp_val_rows.append(
            {
                "min_inliers": min_inl,
                "tp": s["total_tp"],
                "fp": s["total_fp"],
                "fn": s["total_fn"],
                "micro_precision": s["micro_precision"],
                "micro_recall": s["micro_recall"],
                "micro_f1": s["micro_f1"],
                "macro_f1": s["macro_f1"],
                "mean_ms": round(float(np.mean(bp_val_rts)), 2),
            }
        )
        if s["micro_f1"] > best_bp_f1:
            best_bp_f1 = s["micro_f1"]
            best_bp_inliers = min_inl

    pd.DataFrame(bp_val_rows).to_csv(tbl_dir / "val_tuning_bp_orb.csv", index=False)
    print("BP+ORB Validation tuning:\n", pd.DataFrame(bp_val_rows).to_string(index=False))
    print(f"Selected BP+ORB min_inliers={best_bp_inliers} (Val Micro F1={best_bp_f1:.4f})")

    # 2. Freeze and evaluate A1 (ORB Full) & A2 (BP + ORB) on Test
    test_items, test_gt = load_split_gt("test")
    frozen_h = HomographyConfig(min_matches=6, min_inliers=best_inliers, min_inlier_ratio=0.15)
    frozen_bp_h = HomographyConfig(min_matches=6, min_inliers=best_bp_inliers, min_inlier_ratio=0.15, min_box_area_px=400.0)

    a1_preds, a1_eval, a1_rts = eval_split(test_items, test_gt, refs, sc_cfg, frozen_h, use_bp=False)
    a2_preds, a2_eval, a2_rts = eval_split(test_items, test_gt, refs, sc_cfg, frozen_bp_h, use_bp=True, bp_refs=bp_refs)

    pd.DataFrame(a1_preds).to_csv(tbl_dir / "test_preds_orb_repaired.csv", index=False)
    pd.DataFrame(a2_preds).to_csv(tbl_dir / "test_preds_bp_orb_repaired.csv", index=False)
    a1_eval["per_brand"].to_csv(tbl_dir / "per_brand_orb_repaired.csv", index=False)
    a2_eval["per_brand"].to_csv(tbl_dir / "per_brand_bp_orb_repaired.csv", index=False)

    # 3. 4-Method Comparison on Test
    yolo_s = pd.read_csv(PROJECT_ROOT / "outputs" / "experiments" / "task12_yolo" / "tables" / "cross_method_comparison.csv")
    yolo_row = yolo_s[yolo_s["method"].str.contains("yolo_a", na=False)].iloc[0]

    comp_rows = [
        {
            "method": f"ORB Full Image (Repaired, min_inliers={best_inliers})",
            "tp": a1_eval["summary"]["total_tp"],
            "fp": a1_eval["summary"]["total_fp"],
            "fn": a1_eval["summary"]["total_fn"],
            "micro_precision": a1_eval["summary"]["micro_precision"],
            "micro_recall": a1_eval["summary"]["micro_recall"],
            "micro_f1": a1_eval["summary"]["micro_f1"],
            "macro_f1": a1_eval["summary"]["macro_f1"],
            "mean_ms": round(float(np.mean(a1_rts)), 2),
        },
        {
            "method": f"Backprojection + ORB (Repaired, min_inliers={best_bp_inliers})",
            "tp": a2_eval["summary"]["total_tp"],
            "fp": a2_eval["summary"]["total_fp"],
            "fn": a2_eval["summary"]["total_fn"],
            "micro_precision": a2_eval["summary"]["micro_precision"],
            "micro_recall": a2_eval["summary"]["micro_recall"],
            "micro_f1": a2_eval["summary"]["micro_f1"],
            "macro_f1": a2_eval["summary"]["macro_f1"],
            "mean_ms": round(float(np.mean(a2_rts)), 2),
        },
        {
            "method": "OWLv2 Optimized (Task 11)",
            "tp": 14,
            "fp": 13,
            "fn": 24,
            "micro_precision": float(yolo_s.iloc[3]["micro_precision"]),
            "micro_recall": float(yolo_s.iloc[3]["micro_recall"]),
            "micro_f1": float(yolo_s.iloc[3]["micro_f1"]),
            "macro_f1": float(yolo_s.iloc[3]["macro_f1"]),
            "mean_ms": float(yolo_s.iloc[3]["mean_ms"]),
        },
        {
            "method": "Supervised YOLOv8n (Task 12)",
            "tp": 23,
            "fp": 7,
            "fn": 15,
            "micro_precision": float(yolo_row["micro_precision"]),
            "micro_recall": float(yolo_row["micro_recall"]),
            "micro_f1": float(yolo_row["micro_f1"]),
            "macro_f1": float(yolo_row["macro_f1"]),
            "mean_ms": float(yolo_row["mean_ms"]),
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tbl_dir / "four_method_comparison.csv", index=False)
    print("\nTest 4-Method Comparison:\n", comp_df.to_string(index=False))

    # 4. Draw GT (green) + ORB Pred (red) on representative Test images
    preds_by_file: Dict[str, List[Dict[str, Any]]] = {}
    for p in a1_preds:
        preds_by_file.setdefault(p["filename"], []).append(p)

    vis_targets = [it for it in test_items if it["filename"] in preds_by_file][:6]
    if len(vis_targets) < 6:
        for it in test_items:
            if it not in vis_targets and test_gt[it["filename"]]:
                vis_targets.append(it)
            if len(vis_targets) >= 6:
                break

    for idx, it in enumerate(vis_targets, start=1):
        img = read_image_bgr_unicode(it["path"])
        for cid, (gx1, gy1, gx2, gy2) in test_gt[it["filename"]]:
            cv2.rectangle(img, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (34, 197, 94), 2)
            cv2.putText(img, f"GT:{BRANDS[cid]}", (int(gx1), max(16, int(gy1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2)
        for pr in preds_by_file.get(it["filename"], []):
            px1, py1, px2, py2 = [int(v) for v in pr["bbox_xyxy"]]
            cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 239), 2)
            cv2.putText(img, f"ORB:{pr['brand']}({pr['inliers']})", (px1, min(img.shape[0] - 8, py2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 239), 2)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            (fig_dir / f"orb_gt_vs_pred_{idx:02d}_{it['filename']}.png").write_bytes(buf.tobytes())

    print("Saved figures and tables to", out_dir)


if __name__ == "__main__":
    main()
