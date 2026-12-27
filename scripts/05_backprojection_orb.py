"""CLI entry point for Task 06: Backprojection + ORB (Controlled & Diagnostic Ablation)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.color.backprojection import (
    BackprojectionConfig,
    apply_backprojection,
    extract_masked_histogram,
    segment_uniform_border_foreground,
)
from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.matching.feature_matcher import knn_match_hamming
from sspiano.matching.homography import (
    HomographyConfig,
    LogoDetection,
    estimate_and_validate_homography,
    expand_and_clip_box,
    local_box_to_global,
    suppress_duplicate_detections,
)
from sspiano.matching.orb_detector import ORBConfig, extract_orb_features
from sspiano.matching.ratio_test import apply_lowes_ratio_test


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Task 06 Backprojection + ORB (Experiment A & Experiment B)."
    )
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--experiment-config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument(
        "--selected-templates",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task03" / "templates" / "selected_templates.csv",
    )
    parser.add_argument(
        "--train-crops",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task03" / "train_crops" / "train_logo_crops.csv",
    )
    parser.add_argument(
        "--task05-summary",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task05" / "tables" / "detection_metrics_summary.csv",
    )
    parser.add_argument(
        "--task05-runtime",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task05" / "tables" / "runtime_comparison.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task06",
    )
    return parser.parse_args()


def _build_train_real_histograms(
    train_crops_df: pd.DataFrame,
    brands: List[str],
    hs_bins: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    """Build per-brand H-S histograms from real Train crops (frozen Task 04 reference)."""
    real_crops = train_crops_df[
        (train_crops_df["usable"] == True) & (train_crops_df["is_real_photo"] == True)  # noqa: E712
    ]
    out: Dict[str, np.ndarray] = {}
    for brand in brands:
        sub = real_crops[real_crops["brand"] == brand]
        hs_l = [
            extract_masked_histogram(
                read_image_bgr_unicode(Path(str(r["crop_path"]))), None, "HS", hs_bins
            )
            for _, r in sub.iterrows()
        ]
        m = np.mean(hs_l, axis=0).astype(np.float32)
        m /= max(float(m.sum()), 1e-12)
        out[brand] = m
    return out


def _build_template_refs(
    selected_tpl_df: pd.DataFrame,
    ref_orb_cfg: ORBConfig,
    border_dist: float,
    target_widths: List[int] | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract ORB references from primary templates (original or multi-scale widths)."""
    refs_by_brand: Dict[str, List[Dict[str, Any]]] = {}
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for _, r in selected_tpl_df.iterrows():
        brand = str(r["brand"])
        cid = int(r["class_id"])
        bgr_orig = read_image_bgr_unicode(Path(str(r["crop_path"])))
        fg_orig, _ = segment_uniform_border_foreground(bgr_orig, color_dist_thresh=border_dist)
        if np.mean(fg_orig > 0) < 0.02:
            fg_orig = None
        else:
            fg_orig = cv2.dilate(fg_orig, dilate_kernel, iterations=1)

        scales = [None] if target_widths is None else target_widths
        for tw in scales:
            if tw is None or tw >= bgr_orig.shape[1]:
                bgr = bgr_orig
                mask = fg_orig
                scale_tag = "orig"
            else:
                ratio = tw / float(bgr_orig.shape[1])
                nh = max(8, int(round(bgr_orig.shape[0] * ratio)))
                bgr = cv2.resize(bgr_orig, (tw, nh), interpolation=cv2.INTER_AREA)
                mask = (
                    cv2.resize(fg_orig, (tw, nh), interpolation=cv2.INTER_NEAREST)
                    if fg_orig is not None
                    else None
                )
                scale_tag = f"w{tw}"

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            kp, desc, _ = extract_orb_features(gray, mask=mask, cfg=ref_orb_cfg)
            if desc is not None and len(kp) >= 4:
                refs_by_brand.setdefault(brand, []).append(
                    {
                        "filename": f"{r['filename']}_{scale_tag}",
                        "brand": brand,
                        "class_id": cid,
                        "shape": gray.shape,
                        "kp": kp,
                        "desc": desc,
                    }
                )
    return refs_by_brand


def _build_real_crop_refs(
    train_crops_df: pd.DataFrame,
    brands: List[str],
    ref_orb_cfg: ORBConfig,
    max_per_brand: int = 8,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build alternative ORB references from real Train logo crops."""
    real_crops = train_crops_df[
        (train_crops_df["usable"] == True) & (train_crops_df["is_real_photo"] == True)  # noqa: E712
    ]
    refs_by_brand: Dict[str, List[Dict[str, Any]]] = {b: [] for b in brands}
    for brand in brands:
        sub = real_crops[real_crops["brand"] == brand].sort_values(
            "crop_width", ascending=False
        )
        for _, r in sub.iterrows():
            bgr = read_image_bgr_unicode(Path(str(r["crop_path"])))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            kp, desc, _ = extract_orb_features(gray, mask=None, cfg=ref_orb_cfg)
            if desc is not None and len(kp) >= 8:
                refs_by_brand[brand].append(
                    {
                        "filename": str(r["crop_id"]),
                        "brand": brand,
                        "class_id": int(r["class_id"]),
                        "shape": gray.shape,
                        "kp": kp,
                        "desc": desc,
                    }
                )
                if len(refs_by_brand[brand]) >= max_per_brand:
                    break
    return refs_by_brand


def _load_split_scenes(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    split: str,
    brands_map: Dict[int, str],
    excluded_files: set[str],
) -> List[Dict[str, Any]]:
    """Load scenes, grayscale, GT boxes, and source_type for a split."""
    dataset_root = (project_root / ds_cfg["dataset"]["root"]).resolve()
    ann_df = pd.read_csv(
        dataset_root / ds_cfg["dataset"]["metadata"]["annotation_report"],
        keep_default_na=False,
    )
    stype_map = {
        str(r["filename"]).strip(): str(r["source_type"]).strip()
        for _, r in ann_df.iterrows()
    }
    img_dir = dataset_root / ds_cfg["dataset"][f"{split}_images"]
    lbl_dir = dataset_root / ds_cfg["dataset"][f"{split}_labels"]

    scenes: List[Dict[str, Any]] = []
    for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
        if img_path.name in excluded_files:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        bgr = read_image_bgr_unicode(img_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape[:2]
        boxes = parse_yolo_label_file(lbl_path)
        gt_list: List[Dict[str, Any]] = []
        for b in boxes:
            brand = brands_map.get(b.class_id)
            if brand is None:
                continue
            gt_list.append(
                {
                    "brand": brand,
                    "class_id": b.class_id,
                    "bbox_xyxy": yolo_to_pixel_bbox(
                        b.x_center, b.y_center, b.width, b.height, img_w, img_h
                    ),
                }
            )
        stype = stype_map.get(img_path.name, "unknown")
        scenes.append(
            {
                "filename": img_path.name,
                "split": split,
                "bgr": bgr,
                "gray": gray,
                "shape": (img_h, img_w),
                "source_type": stype,
                "is_real_photo": stype in ("real_photo_cleaned", "real_photo_web", "real_photo"),
                "is_negative": len(gt_list) == 0,
                "gt_list": gt_list,
            }
        )
    return scenes


def _run_bp_orb_experiment(
    scenes: List[Dict[str, Any]],
    brands: List[str],
    model_hists: Dict[str, np.ndarray],
    refs_by_brand: Dict[str, List[Dict[str, Any]]],
    bp_cfg: BackprojectionConfig,
    scene_orb_cfg: ORBConfig,
    ratio_thresh: float,
    homo_cfg: HomographyConfig,
    expand_scale: float = 1.5,
) -> Tuple[Dict[str, List[Dict[str, Any]]], pd.DataFrame, pd.DataFrame]:
    """Run Backprojection -> 1.5x ROI expansion -> ORB -> Ratio Test -> RANSAC -> Global Boxes."""
    preds_by_img: Dict[str, List[Dict[str, Any]]] = {}
    diag_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    for sc in scenes:
        fname = sc["filename"]
        img_h, img_w = sc["shape"]
        img_area = float(img_h * img_w)
        t0 = time.perf_counter()
        raw_detections: List[LogoDetection] = []
        bp_ms_total = 0.0
        orb_ms_total = 0.0

        for brand in brands:
            t_bp = time.perf_counter()
            bp_res = apply_backprojection(sc["bgr"], model_hists[brand], mode="HS", cfg=bp_cfg)
            bp_ms_total += (time.perf_counter() - t_bp) * 1000.0
            brand_refs = refs_by_brand.get(brand, [])

            for cand_idx, cand_box in enumerate(bp_res.candidate_boxes):
                gx1, gy1, gx2, gy2 = expand_and_clip_box(cand_box, expand_scale, img_w, img_h)
                roi_gray = sc["gray"][gy1:gy2, gx1:gx2]
                roi_h, roi_w = roi_gray.shape[:2]
                roi_area_ratio = (roi_w * roi_h) / img_area

                kp_roi, desc_roi, orb_ms = extract_orb_features(roi_gray, cfg=scene_orb_cfg)
                orb_ms_total += orb_ms
                n_kp = len(kp_roi)
                n_desc = len(desc_roi) if desc_roi is not None else 0

                for ref in brand_refs:
                    knn = knn_match_hamming(ref["desc"], desc_roi, k=2)
                    d1s = [p[0].distance for p in knn if len(p) >= 2]
                    d2s = [p[1].distance for p in knn if len(p) >= 2]
                    ratios = [d1 / d2 for d1, d2 in zip(d1s, d2s) if d2 > 0]
                    good = apply_lowes_ratio_test(knn, ratio_threshold=ratio_thresh)

                    h_res = estimate_and_validate_homography(
                        kp_ref=ref["kp"],
                        kp_scene=kp_roi,
                        good_matches=good,
                        ref_shape=ref["shape"],
                        scene_shape=(roi_h, roi_w),
                        cfg=homo_cfg,
                    )

                    diag_rows.append(
                        {
                            "filename": fname,
                            "brand": brand,
                            "cand_idx": cand_idx,
                            "template": ref["filename"],
                            "roi_width": roi_w,
                            "roi_height": roi_h,
                            "roi_area_ratio": round(roi_area_ratio, 4),
                            "roi_orb_keypoints": n_kp,
                            "roi_orb_descriptors": n_desc,
                            "knn_matches": len(knn),
                            "ratio_test_matches": len(good),
                            "best_d1_mean": round(float(np.mean(d1s)), 2) if d1s else np.nan,
                            "second_d2_mean": round(float(np.mean(d2s)), 2) if d2s else np.nan,
                            "mean_ratio": round(float(np.mean(ratios)), 4) if ratios else np.nan,
                            "ransac_inliers": h_res.inlier_count,
                            "inlier_ratio": round(h_res.inlier_ratio, 4),
                            "accepted": h_res.accepted,
                            "rejection_reason": h_res.rejection_reason,
                        }
                    )

                    if h_res.accepted and h_res.bbox_xyxy is not None:
                        global_box = local_box_to_global(
                            h_res.bbox_xyxy, (gx1, gy1), img_w, img_h
                        )
                        raw_detections.append(
                            LogoDetection(
                                brand=brand,
                                class_id=ref["class_id"],
                                template_name=ref["filename"],
                                bbox_xyxy=global_box,
                                inliers=h_res.inlier_count,
                                inlier_ratio=h_res.inlier_ratio,
                                good_matches=len(good),
                                score=float(h_res.inlier_count) + h_res.inlier_ratio,
                            )
                        )

        kept = suppress_duplicate_detections(
            raw_detections, iou_threshold=homo_cfg.nms_iou_threshold
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        preds_by_img[fname] = [
            {
                "brand": d.brand,
                "class_id": d.class_id,
                "template_name": d.template_name,
                "bbox_xyxy": d.bbox_xyxy,
                "inliers": d.inliers,
                "inlier_ratio": round(d.inlier_ratio, 4),
                "good_matches": d.good_matches,
                "score": round(d.score, 4),
            }
            for d in kept
        ]
        runtime_rows.append(
            {
                "filename": fname,
                "bp_ms": round(bp_ms_total, 3),
                "orb_ms": round(orb_ms_total, 3),
                "total_ms": round(total_ms, 3),
                "final_detections": len(kept),
            }
        )

    return preds_by_img, pd.DataFrame(diag_rows), pd.DataFrame(runtime_rows)


def _render_task06_visuals(
    test_scenes: List[Dict[str, Any]],
    model_hists: Dict[str, np.ndarray],
    bp_cfg: BackprojectionConfig,
    preds_a2: Dict[str, List[Dict[str, Any]]],
    preds_b1: Dict[str, List[Dict[str, Any]]],
    fig_dir: Path,
) -> None:
    """Render candidate ROI expansion and BP+ORB comparison visuals."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    pos_scenes = [s for s in test_scenes if not s["is_negative"] and s["is_real_photo"]][:4]
    if not pos_scenes:
        return

    fig, axes = plt.subplots(len(pos_scenes), 3, figsize=(13, 4.0 * len(pos_scenes)))
    if len(pos_scenes) == 1:
        axes = [axes]

    for idx, sc in enumerate(pos_scenes):
        gt = sc["gt_list"][0]
        brand = gt["brand"]
        img_h, img_w = sc["shape"]
        bp_res = apply_backprojection(sc["bgr"], model_hists[brand], mode="HS", cfg=bp_cfg)
        rgb = cv2.cvtColor(sc["bgr"], cv2.COLOR_BGR2RGB)

        roi_vis = rgb.copy()
        for cbox in bp_res.candidate_boxes:
            ex = expand_and_clip_box(cbox, 1.5, img_w, img_h)
            cv2.rectangle(roi_vis, (cbox[0], cbox[1]), (cbox[2], cbox[3]), (255, 165, 0), 2)
            cv2.rectangle(roi_vis, (ex[0], ex[1]), (ex[2], ex[3]), (0, 200, 255), 2)
        gx1, gy1, gx2, gy2 = [int(round(v)) for v in gt["bbox_xyxy"]]
        cv2.rectangle(roi_vis, (gx1, gy1), (gx2, gy2), (0, 255, 0), 3)

        det_vis = rgb.copy()
        cv2.rectangle(det_vis, (gx1, gy1), (gx2, gy2), (0, 255, 0), 3)
        for pr in preds_b1.get(sc["filename"], preds_a2.get(sc["filename"], [])):
            px1, py1, px2, py2 = [int(round(v)) for v in pr["bbox_xyxy"]]
            cv2.rectangle(det_vis, (px1, py1), (px2, py2), (255, 50, 50), 2)
            cv2.putText(det_vis, f"{pr['brand']}({pr['inliers']})", (px1, max(18, py1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 50, 50), 2)

        axes[idx][0].imshow(bp_res.filtered_mask, cmap="gray")
        axes[idx][0].set_title(f"{sc['filename']} ({brand})\nBP Mask", fontsize=8)
        axes[idx][1].imshow(roi_vis)
        axes[idx][1].set_title(f"1.5x Expanded ROIs (n={len(bp_res.candidate_boxes)})", fontsize=8)
        axes[idx][2].imshow(det_vis)
        axes[idx][2].set_title("GT (Green) vs Pred (Red)", fontsize=8)
        for ax in axes[idx]:
            ax.axis("off")

    fig.suptitle("Backprojection + 1.5x ROI Expansion + ORB (Test — PROVISIONAL)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "bp_orb_examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    """Execute Task 06 Experiment A (Controlled) and Experiment B (Ablation)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    out_dir: Path = args.output_dir
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = load_dataset_config(args.dataset_config)
    with args.experiment_config.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    brands_map: Dict[int, str] = {int(k): str(v) for k, v in ds_cfg["brands"].items()}
    brands = [brands_map[i] for i in sorted(brands_map)]
    excluded = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))

    # Frozen configs from Task 04 & Task 05
    hs_bins = tuple(int(x) for x in exp_cfg["histogram"]["hs_bins"])
    bp_yaml = exp_cfg["backprojection"]
    bp_cfg = BackprojectionConfig(
        hs_bins=hs_bins,
        ratio_epsilon=float(bp_yaml["ratio_epsilon"]),
        blur_kernel=5,
        threshold=0.15,
        morph_kernel=int(bp_yaml["morph_kernel"]),
        morph_iterations=int(bp_yaml["morph_iterations"]),
        min_candidate_area_px=int(bp_yaml["min_candidate_area_px"]),
        max_candidate_area_ratio=float(bp_yaml["max_candidate_area_ratio"]),
        min_aspect_ratio=float(bp_yaml["min_aspect_ratio"]),
        max_aspect_ratio=float(bp_yaml["max_aspect_ratio"]),
    )

    orb_yaml = exp_cfg["orb"]
    ransac_yaml = exp_cfg["ransac"]
    scene_orb_cfg = ORBConfig(
        nfeatures=int(orb_yaml["nfeatures"]),
        edge_threshold=int(orb_yaml["edge_threshold"]),
        patch_size=int(orb_yaml["patch_size"]),
    )
    ref_orb_cfg = ORBConfig(
        nfeatures=int(orb_yaml["ref_nfeatures"]),
        edge_threshold=int(orb_yaml["ref_edge_threshold"]),
        patch_size=int(orb_yaml["ref_patch_size"]),
    )
    ratio_thresh = float(orb_yaml["ratio_threshold"])
    homo_cfg = HomographyConfig(
        min_matches=int(orb_yaml["min_matches"]),
        min_inliers=int(orb_yaml["min_inliers"]),
        min_inlier_ratio=float(orb_yaml["min_inlier_ratio"]),
        reprojection_threshold=float(ransac_yaml["reprojection_threshold"]),
        max_iterations=int(ransac_yaml["max_iterations"]),
    )

    selected_tpl_df = pd.read_csv(args.selected_templates)
    train_crops_df = pd.read_csv(args.train_crops)
    model_hists = _build_train_real_histograms(train_crops_df, brands, hs_bins)
    border_dist = float(bp_yaml["border_bg_color_dist"])

    test_scenes = _load_split_scenes(PROJECT_ROOT, ds_cfg, "test", brands_map, excluded)
    gt_all = {s["filename"]: s["gt_list"] for s in test_scenes}
    gt_real = {s["filename"]: s["gt_list"] for s in test_scenes if s["is_real_photo"]}

    # --- EXPERIMENT A: Controlled Comparison (A2: BP + ORB, identical original templates & params) ---
    refs_orig = _build_template_refs(selected_tpl_df, ref_orb_cfg, border_dist, target_widths=None)
    preds_a2, diag_a2, rt_a2 = _run_bp_orb_experiment(
        test_scenes, brands, model_hists, refs_orig, bp_cfg, scene_orb_cfg, ratio_thresh, homo_cfg
    )
    pb_a2_all, sum_a2_all = evaluate_detections_one_to_one(preds_a2, gt_all, brands)
    _, sum_a2_real = evaluate_detections_one_to_one(
        {k: preds_a2.get(k, []) for k in gt_real}, gt_real, brands
    )

    # --- EXPERIMENT B: Diagnostic Ablation (Multi-scale templates & Real Train crops) ---
    refs_ms = _build_template_refs(selected_tpl_df, ref_orb_cfg, border_dist, target_widths=[120, 220, 360])
    preds_b1, diag_b1, rt_b1 = _run_bp_orb_experiment(
        test_scenes, brands, model_hists, refs_ms, bp_cfg, scene_orb_cfg, ratio_thresh, homo_cfg
    )
    pb_b1_all, sum_b1_all = evaluate_detections_one_to_one(preds_b1, gt_all, brands)
    _, sum_b1_real = evaluate_detections_one_to_one(
        {k: preds_b1.get(k, []) for k in gt_real}, gt_real, brands
    )

    refs_real = _build_real_crop_refs(train_crops_df, brands, ref_orb_cfg, max_per_brand=8)
    preds_b2, diag_b2, rt_b2 = _run_bp_orb_experiment(
        test_scenes, brands, model_hists, refs_real, bp_cfg, scene_orb_cfg, ratio_thresh, homo_cfg
    )
    pb_b2_all, sum_b2_all = evaluate_detections_one_to_one(preds_b2, gt_all, brands)
    _, sum_b2_real = evaluate_detections_one_to_one(
        {k: preds_b2.get(k, []) for k in gt_real}, gt_real, brands
    )

    # Load Task 05 A1 baseline
    t05_sum_df = pd.read_csv(args.task05_summary)
    t05_rt_df = pd.read_csv(args.task05_runtime)
    a1_all = t05_sum_df[t05_sum_df["subset"] == "all_test"].iloc[0].to_dict()
    a1_real = t05_sum_df[t05_sum_df["subset"] == "real_only"].iloc[0].to_dict()
    a1_ms = float(t05_rt_df["total_ms"].mean())

    # Save tables
    exp_a_df = pd.DataFrame(
        [
            {"method": "A1_orb_full_image", "subset": "all_test", "mean_ms": round(a1_ms, 2), **{k: a1_all[k] for k in sum_a2_all}},
            {"method": "A1_orb_full_image", "subset": "real_only", "mean_ms": round(a1_ms, 2), **{k: a1_real[k] for k in sum_a2_all}},
            {"method": "A2_bp_orb_controlled_PROVISIONAL", "subset": "all_test", "mean_ms": round(float(rt_a2["total_ms"].mean()), 2), **sum_a2_all},
            {"method": "A2_bp_orb_controlled_PROVISIONAL", "subset": "real_only", "mean_ms": round(float(rt_a2["total_ms"].mean()), 2), **sum_a2_real},
        ]
    )
    exp_b_df = pd.DataFrame(
        [
            {"method": "B1_bp_orb_multiscale_tpl_PROVISIONAL", "subset": "all_test", "mean_ms": round(float(rt_b1["total_ms"].mean()), 2), **sum_b1_all},
            {"method": "B1_bp_orb_multiscale_tpl_PROVISIONAL", "subset": "real_only", "mean_ms": round(float(rt_b1["total_ms"].mean()), 2), **sum_b1_real},
            {"method": "B2_bp_orb_train_real_crops_PROVISIONAL", "subset": "all_test", "mean_ms": round(float(rt_b2["total_ms"].mean()), 2), **sum_b2_all},
            {"method": "B2_bp_orb_train_real_crops_PROVISIONAL", "subset": "real_only", "mean_ms": round(float(rt_b2["total_ms"].mean()), 2), **sum_b2_real},
        ]
    )

    exp_a_df.to_csv(tables_dir / "experiment_a_controlled.csv", index=False)
    exp_b_df.to_csv(tables_dir / "experiment_b_ablation.csv", index=False)
    diag_a2.to_csv(tables_dir / "diagnostics_a2_controlled.csv", index=False)
    diag_b1.to_csv(tables_dir / "diagnostics_b1_multiscale.csv", index=False)
    diag_b2.to_csv(tables_dir / "diagnostics_b2_train_crops.csv", index=False)
    rt_a2.to_csv(tables_dir / "runtime_a2.csv", index=False)

    pb_a2_all["method"] = "A2_controlled"
    pb_b1_all["method"] = "B1_multiscale_tpl"
    pb_b2_all["method"] = "B2_train_real_crops"
    pd.concat([pb_a2_all, pb_b1_all, pb_b2_all], ignore_index=True).to_csv(
        tables_dir / "per_brand_comparison.csv", index=False
    )

    # Diagnostic summary across A2, B1, B2
    diag_summary_rows = []
    for name, df_d in (("A2_controlled", diag_a2), ("B1_multiscale_tpl", diag_b1), ("B2_train_real_crops", diag_b2)):
        if df_d.empty:
            continue
        diag_summary_rows.append(
            {
                "experiment": name,
                "roi_eval_pairs": len(df_d),
                "mean_roi_kp": round(float(df_d["roi_orb_keypoints"].mean()), 1),
                "max_knn_matches": int(df_d["knn_matches"].max()),
                "max_ratio_matches": int(df_d["ratio_test_matches"].max()),
                "mean_d1": round(float(df_d["best_d1_mean"].mean()), 2),
                "mean_d2": round(float(df_d["second_d2_mean"].mean()), 2),
                "mean_ratio": round(float(df_d["mean_ratio"].mean()), 4),
                "max_inliers": int(df_d["ransac_inliers"].max()),
                "accepted_count": int(df_d["accepted"].sum()),
            }
        )
    diag_sum_df = pd.DataFrame(diag_summary_rows)
    diag_sum_df.to_csv(tables_dir / "diagnostic_summary.csv", index=False)

    _render_task06_visuals(test_scenes, model_hists, bp_cfg, preds_a2, preds_b1, out_dir / "figures")

    report_lines = [
        "# SSPiano — Task 06: Backprojection + ORB Report (PROVISIONAL)",
        "",
        "> **PROVISIONAL**: Uses the Task 04 provisional Backprojection formulation ($R = \\min(M/I, 1)$).",
        "",
        "## 1. Experiment A — Controlled Comparison (A1 Full-Image ORB vs A2 BP+ORB)",
        "",
        _df_to_markdown(exp_a_df),
        "",
        "## 2. Experiment B — Diagnostic Ablation (Scale & Domain Mismatch)",
        "",
        _df_to_markdown(exp_b_df),
        "",
        "## 3. Key Descriptor & Matching Diagnostics",
        "",
        _df_to_markdown(diag_sum_df),
        "",
    ]
    (out_dir / "task06_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 06. Report saved to %s", out_dir / "task06_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
