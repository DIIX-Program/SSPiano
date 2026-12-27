"""CLI entry point for Task 05: ORB Full-Image Detection Baseline."""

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

from sspiano.color.backprojection import segment_uniform_border_foreground
from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox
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


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Task 05 ORB Full-Image Detection Baseline (Val tuning + Test eval)."
    )
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset.yaml",
    )
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiment.yaml",
    )
    parser.add_argument(
        "--selected-templates",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task03" / "templates" / "selected_templates.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task05",
    )
    return parser.parse_args()


def _extract_reference_features(
    selected_tpl_df: pd.DataFrame,
    ref_orb_cfg: ORBConfig,
    border_dist: float,
    out_csv: Path,
) -> List[Dict[str, Any]]:
    """Extract ORB features from primary templates using dilated foreground masks."""
    refs: List[Dict[str, Any]] = []
    meta_rows: List[Dict[str, Any]] = []
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for _, r in selected_tpl_df.iterrows():
        bgr = read_image_bgr_unicode(Path(str(r["crop_path"])))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fg_mask, _ = segment_uniform_border_foreground(bgr, color_dist_thresh=border_dist)
        if np.mean(fg_mask > 0) < 0.02:
            mask = None
            mask_used = False
        else:
            mask = cv2.dilate(fg_mask, dilate_kernel, iterations=1)
            mask_used = True

        kp, desc, elapsed_ms = extract_orb_features(gray, mask=mask, cfg=ref_orb_cfg)
        n_kp = len(kp)
        insufficient = desc is None or n_kp < 8
        meta_rows.append(
            {
                "filename": r["filename"],
                "brand": r["brand"],
                "class_id": int(r["class_id"]),
                "variant": r["variant"],
                "crop_width": int(r["crop_width"]),
                "crop_height": int(r["crop_height"]),
                "fg_mask_used": mask_used,
                "keypoint_count": n_kp,
                "descriptor_count": len(desc) if desc is not None else 0,
                "insufficient_features": insufficient,
                "extract_ms": round(elapsed_ms, 3),
            }
        )
        if desc is not None and n_kp > 0:
            refs.append(
                {
                    "filename": str(r["filename"]),
                    "brand": str(r["brand"]),
                    "class_id": int(r["class_id"]),
                    "gray": gray,
                    "shape": gray.shape,
                    "kp": kp,
                    "desc": desc,
                }
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta_rows).to_csv(out_csv, index=False)
    return refs


def _load_split_scenes(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    split: str,
    brands_map: Dict[int, str],
    excluded_files: set[str],
) -> List[Dict[str, Any]]:
    """Load scene images, grayscale, GT boxes, and metadata for a split."""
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


def _precompute_scene_knn(
    scenes: List[Dict[str, Any]],
    refs: List[Dict[str, Any]],
    scene_orb_cfg: ORBConfig,
) -> List[Dict[str, Any]]:
    """Extract scene ORB features and KNN matches once per nfeatures setting."""
    cached: List[Dict[str, Any]] = []
    for sc in scenes:
        t0 = time.perf_counter()
        kp_sc, desc_sc, orb_ms = extract_orb_features(sc["gray"], cfg=scene_orb_cfg)
        knn_by_ref: List[Tuple[Dict[str, Any], List[Any]]] = []
        for ref in refs:
            knn = knn_match_hamming(ref["desc"], desc_sc, k=2)
            knn_by_ref.append((ref, knn))
        total_ms = (time.perf_counter() - t0) * 1000.0
        cached.append(
            {
                "scene": sc,
                "kp": kp_sc,
                "desc": desc_sc,
                "orb_ms": orb_ms,
                "pre_ms": total_ms,
                "knn_by_ref": knn_by_ref,
            }
        )
    return cached


def _run_matching_from_cache(
    cached_scenes: List[Dict[str, Any]],
    ratio_thresh: float,
    homo_cfg: HomographyConfig,
    collect_stats: bool = False,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    """Run Ratio Test, RANSAC Homography, and NMS on precomputed KNN matches."""
    preds_by_img: Dict[str, List[Dict[str, Any]]] = {}
    orb_stats, match_stats, homo_stats, runtime_rows = [], [], [], []

    for item in cached_scenes:
        sc = item["scene"]
        fname = sc["filename"]
        t_match0 = time.perf_counter()
        raw_detections: List[LogoDetection] = []
        best_vis = None

        for ref, knn in item["knn_by_ref"]:
            good = apply_lowes_ratio_test(knn, ratio_threshold=ratio_thresh)
            h_res = estimate_and_validate_homography(
                kp_ref=ref["kp"],
                kp_scene=item["kp"],
                good_matches=good,
                ref_shape=ref["shape"],
                scene_shape=sc["shape"],
                cfg=homo_cfg,
            )

            if collect_stats:
                match_stats.append(
                    {
                        "filename": fname,
                        "template": ref["filename"],
                        "brand": ref["brand"],
                        "knn_matches": len(knn),
                        "ratio_test_matches": len(good),
                        "match_ratio": round(len(good) / float(len(knn)), 4) if knn else 0.0,
                    }
                )
                homo_stats.append(
                    {
                        "filename": fname,
                        "template": ref["filename"],
                        "brand": ref["brand"],
                        "good_matches": len(good),
                        "inliers": h_res.inlier_count,
                        "inlier_ratio": round(h_res.inlier_ratio, 4),
                        "mean_reproj_error": round(h_res.mean_reproj_error, 3)
                        if np.isfinite(h_res.mean_reproj_error)
                        else np.nan,
                        "accepted": h_res.accepted,
                        "rejection_reason": h_res.rejection_reason,
                    }
                )

            if h_res.accepted and h_res.bbox_xyxy is not None:
                det = LogoDetection(
                    brand=ref["brand"],
                    class_id=ref["class_id"],
                    template_name=ref["filename"],
                    bbox_xyxy=h_res.bbox_xyxy,
                    inliers=h_res.inlier_count,
                    inlier_ratio=h_res.inlier_ratio,
                    good_matches=len(good),
                    score=float(h_res.inlier_count) + h_res.inlier_ratio,
                )
                raw_detections.append(det)
                if best_vis is None or det.score > best_vis["det"].score:
                    best_vis = {"det": det, "ref": ref, "good": good, "h_res": h_res}

        kept = suppress_duplicate_detections(raw_detections, iou_threshold=homo_cfg.nms_iou_threshold)
        post_ms = (time.perf_counter() - t_match0) * 1000.0
        total_ms = item["pre_ms"] + post_ms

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

        if collect_stats:
            orb_stats.append(
                {
                    "filename": fname,
                    "split": sc["split"],
                    "source_type": sc["source_type"],
                    "keypoint_count": len(item["kp"]),
                    "orb_extract_ms": round(item["orb_ms"], 3),
                    "raw_detections": len(raw_detections),
                    "final_detections": len(kept),
                }
            )
            runtime_rows.append(
                {
                    "filename": fname,
                    "method": "orb_full_image",
                    "orb_extract_ms": round(item["orb_ms"], 3),
                    "total_ms": round(total_ms, 3),
                }
            )

    return preds_by_img, orb_stats, match_stats, homo_stats, runtime_rows


def _render_task05_visuals(
    test_scenes: List[Dict[str, Any]],
    refs: List[Dict[str, Any]],
    preds_by_img: Dict[str, List[Dict[str, Any]]],
    scene_orb_cfg: ORBConfig,
    ratio_thresh: float,
    homo_cfg: HomographyConfig,
    fig_dir: Path,
) -> None:
    """Render ORB keypoints, Ratio Test, RANSAC inliers, Homography, and failure cases."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    pos_scenes = [s for s in test_scenes if not s["is_negative"]]
    if not pos_scenes:
        return

    # 1. ORB keypoints on 4 representative Test scenes
    sample_scenes = pos_scenes[:4]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, sc in zip(axes.flatten(), sample_scenes):
        kp, _, _ = extract_orb_features(sc["gray"], cfg=scene_orb_cfg)
        vis = cv2.drawKeypoints(
            cv2.cvtColor(sc["bgr"], cv2.COLOR_BGR2RGB),
            kp,
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT,
        )
        ax.imshow(vis)
        ax.set_title(f"{sc['filename']} (kp={len(kp)})", fontsize=9)
        ax.axis("off")
    fig.suptitle("Full-Image ORB Keypoints (Test Samples)", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "orb_keypoints.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. Pick a scene with an accepted detection (or highest good matches) for Ratio Test & RANSAC
    best_match_info = None
    for sc in pos_scenes:
        kp_sc, desc_sc, _ = extract_orb_features(sc["gray"], cfg=scene_orb_cfg)
        for ref in refs:
            knn = knn_match_hamming(ref["desc"], desc_sc, k=2)
            good = apply_lowes_ratio_test(knn, ratio_threshold=ratio_thresh)
            h_res = estimate_and_validate_homography(
                ref["kp"], kp_sc, good, ref["shape"], sc["shape"], homo_cfg
            )
            score = (1000 if h_res.accepted else 0) + len(good)
            if best_match_info is None or score > best_match_info["score"]:
                best_match_info = {
                    "sc": sc,
                    "kp_sc": kp_sc,
                    "ref": ref,
                    "good": good,
                    "h_res": h_res,
                    "score": score,
                }

    if best_match_info is not None:
        sc = best_match_info["sc"]
        ref = best_match_info["ref"]
        good = best_match_info["good"]
        h_res = best_match_info["h_res"]
        ref_rgb = cv2.cvtColor(cv2.cvtColor(ref["gray"], cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2RGB)
        sc_rgb = cv2.cvtColor(sc["bgr"], cv2.COLOR_BGR2RGB)

        m_vis = cv2.drawMatches(
            ref_rgb, ref["kp"], sc_rgb, best_match_info["kp_sc"], good[:30], None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        fig, ax = plt.subplots(figsize=(13, 6))
        ax.imshow(m_vis)
        ax.set_title(
            f"Lowe's Ratio Test Matches: {ref['filename']} -> {sc['filename']} (good={len(good)})",
            fontsize=10,
        )
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / "ratio_test_matches.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        if h_res.inlier_mask is not None:
            inlier_matches = [m for m, ok in zip(good, h_res.inlier_mask) if ok]
            in_vis = cv2.drawMatches(
                ref_rgb, ref["kp"], sc_rgb, best_match_info["kp_sc"], inlier_matches[:30], None,
                matchColor=(0, 255, 0),
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
            fig, ax = plt.subplots(figsize=(13, 6))
            ax.imshow(in_vis)
            ax.set_title(
                f"RANSAC Inliers: {ref['filename']} -> {sc['filename']} "
                f"(inliers={h_res.inlier_count}/{len(good)}, accepted={h_res.accepted})",
                fontsize=10,
            )
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(fig_dir / "ransac_inliers.png", dpi=130, bbox_inches="tight")
            plt.close(fig)

    # 3. Homography / Predicted vs GT examples & Failure cases
    accepted_scenes = [s for s in pos_scenes if preds_by_img.get(s["filename"])][:4]
    failed_scenes = [s for s in pos_scenes if not preds_by_img.get(s["filename"])][:4]

    for title, subset, out_name in (
        ("ORB Full-Image Predictions (Green=GT, Red=Pred)", accepted_scenes or pos_scenes[:4], "homography_examples.png"),
        ("ORB Full-Image Failure Cases (Missed Detections)", failed_scenes or pos_scenes[:4], "detection_failure_cases.png"),
    ):
        n = len(subset)
        cols = min(2, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(11, 5 * rows))
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for ax, sc in zip(axes_flat, subset):
            vis = cv2.cvtColor(sc["bgr"], cv2.COLOR_BGR2RGB).copy()
            for gt in sc["gt_list"]:
                x1, y1, x2, y2 = [int(round(v)) for v in gt["bbox_xyxy"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 3)
                cv2.putText(vis, f"GT:{gt['brand']}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
            for pr in preds_by_img.get(sc["filename"], []):
                x1, y1, x2, y2 = [int(round(v)) for v in pr["bbox_xyxy"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 50, 50), 2)
                cv2.putText(vis, f"P:{pr['brand']}({pr['inliers']})", (x1, min(vis.shape[0] - 8, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 50, 50), 2)
            ax.imshow(vis)
            ax.set_title(sc["filename"], fontsize=9)
            ax.axis("off")
        for ax in axes_flat[n:]:
            ax.axis("off")
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / out_name, dpi=130, bbox_inches="tight")
        plt.close(fig)


def main() -> int:
    """Execute Task 05 ORB Full-Image Baseline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = load_dataset_config(args.dataset_config)
    with args.experiment_config.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    brands_map: Dict[int, str] = {int(k): str(v) for k, v in ds_cfg["brands"].items()}
    brands = [brands_map[i] for i in sorted(brands_map)]
    excluded = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))
    border_dist = float(exp_cfg["backprojection"]["border_bg_color_dist"])

    # Subtask 05.1: Reference ORB extraction
    selected_tpl_df = pd.read_csv(args.selected_templates)
    ref_orb_cfg = ORBConfig(nfeatures=1000, edge_threshold=7, patch_size=15)
    refs = _extract_reference_features(
        selected_tpl_df=selected_tpl_df,
        ref_orb_cfg=ref_orb_cfg,
        border_dist=border_dist,
        out_csv=out_dir / "references" / "reference_features.csv",
    )
    logging.info("Extracted ORB descriptors for %d usable primary templates.", len(refs))

    # Subtask 05.6: Validation Tuning (NEVER touch Test here)
    val_scenes = _load_split_scenes(PROJECT_ROOT, ds_cfg, "val", brands_map, excluded)
    val_gt_by_img = {s["filename"]: s["gt_list"] for s in val_scenes}

    tuning_rows: List[Dict[str, Any]] = []
    for nfeat in (1500, 3000):
        sc_cfg = ORBConfig(nfeatures=nfeat, edge_threshold=15, patch_size=31)
        cached_val = _precompute_scene_knn(val_scenes, refs, sc_cfg)
        for ratio_t in (0.75, 0.80):
            for min_m in (6, 8):
                for min_in in (5, 6):
                    for min_ir in (0.20, 0.30):
                        if min_in > min_m:
                            continue
                        h_cfg = HomographyConfig(
                            min_matches=min_m,
                            min_inliers=min_in,
                            min_inlier_ratio=min_ir,
                            reprojection_threshold=5.0,
                        )
                        preds_val, _, _, _, _ = _run_matching_from_cache(
                            cached_val, ratio_t, h_cfg, collect_stats=False
                        )
                        _, summary = evaluate_detections_one_to_one(
                            preds_val, val_gt_by_img, brands, iou_threshold=0.5
                        )
                        tuning_rows.append(
                            {
                                "nfeatures": nfeat,
                                "ratio_threshold": ratio_t,
                                "min_matches": min_m,
                                "min_inliers": min_in,
                                "min_inlier_ratio": min_ir,
                                **summary,
                            }
                        )

    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        by=["macro_f1", "macro_recall", "macro_precision"], ascending=False
    )
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    tuning_df.to_csv(tables_dir / "validation_tuning.csv", index=False)

    best = tuning_df.iloc[0]
    logging.info("Frozen Val ORB config: %s", dict(best))

    # Freeze configuration to configs/experiment.yaml
    exp_cfg["orb"] = {
        "nfeatures": int(best["nfeatures"]),
        "edge_threshold": 15,
        "patch_size": 31,
        "ref_nfeatures": 1000,
        "ref_edge_threshold": 7,
        "ref_patch_size": 15,
        "ratio_threshold": float(best["ratio_threshold"]),
        "min_matches": int(best["min_matches"]),
        "min_inliers": int(best["min_inliers"]),
        "min_inlier_ratio": float(best["min_inlier_ratio"]),
    }
    exp_cfg["ransac"] = {
        "reprojection_threshold": 5.0,
        "max_iterations": 2000,
    }
    with args.experiment_config.open("w", encoding="utf-8") as f:
        yaml.safe_dump(exp_cfg, f, sort_keys=False)

    # Subtask 05.7: Frozen Test Evaluation
    frozen_sc_cfg = ORBConfig(
        nfeatures=int(best["nfeatures"]), edge_threshold=15, patch_size=31
    )
    frozen_h_cfg = HomographyConfig(
        min_matches=int(best["min_matches"]),
        min_inliers=int(best["min_inliers"]),
        min_inlier_ratio=float(best["min_inlier_ratio"]),
        reprojection_threshold=5.0,
    )
    test_scenes = _load_split_scenes(PROJECT_ROOT, ds_cfg, "test", brands_map, excluded)
    cached_test = _precompute_scene_knn(test_scenes, refs, frozen_sc_cfg)
    preds_test, orb_stats, match_stats, homo_stats, runtime_rows = _run_matching_from_cache(
        cached_test, float(best["ratio_threshold"]), frozen_h_cfg, collect_stats=True
    )

    pd.DataFrame(orb_stats).to_csv(tables_dir / "orb_feature_statistics.csv", index=False)
    pd.DataFrame(match_stats).to_csv(tables_dir / "match_statistics.csv", index=False)
    pd.DataFrame(homo_stats).to_csv(tables_dir / "homography_statistics.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(tables_dir / "runtime_comparison.csv", index=False)

    # Flatten predictions CSV
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_flat = [
        {"filename": fn, **p}
        for fn, plist in sorted(preds_test.items())
        for p in plist
    ]
    pd.DataFrame(pred_flat).to_csv(pred_dir / "test_predictions.csv", index=False)

    # Evaluate All, Real-Only, and Aug/AI subsets
    gt_all = {s["filename"]: s["gt_list"] for s in test_scenes}
    gt_real = {s["filename"]: s["gt_list"] for s in test_scenes if s["is_real_photo"]}
    preds_real = {fn: preds_test.get(fn, []) for fn in gt_real}
    gt_aug = {s["filename"]: s["gt_list"] for s in test_scenes if not s["is_real_photo"]}
    preds_aug = {fn: preds_test.get(fn, []) for fn in gt_aug}

    per_brand_all, sum_all = evaluate_detections_one_to_one(preds_test, gt_all, brands)
    per_brand_real, sum_real = evaluate_detections_one_to_one(preds_real, gt_real, brands)
    per_brand_aug, sum_aug = evaluate_detections_one_to_one(preds_aug, gt_aug, brands)

    per_brand_all["subset"] = "all_test"
    per_brand_real["subset"] = "real_only"
    per_brand_aug["subset"] = "aug_ai_supplementary"
    pd.concat([per_brand_all, per_brand_real, per_brand_aug], ignore_index=True).to_csv(
        tables_dir / "detection_metrics_per_brand.csv", index=False
    )

    summary_df = pd.DataFrame(
        [
            {"subset": "all_test", **sum_all},
            {"subset": "real_only", **sum_real},
            {"subset": "aug_ai_supplementary", **sum_aug},
        ]
    )
    summary_df.to_csv(tables_dir / "detection_metrics_summary.csv", index=False)

    # Visuals
    _render_task05_visuals(
        test_scenes=test_scenes,
        refs=refs,
        preds_by_img=preds_test,
        scene_orb_cfg=frozen_sc_cfg,
        ratio_thresh=float(best["ratio_threshold"]),
        homo_cfg=frozen_h_cfg,
        fig_dir=out_dir / "figures",
    )

    mean_ms = float(np.mean([r["total_ms"] for r in runtime_rows])) if runtime_rows else 0.0
    report_lines = [
        "# SSPiano — Task 05: ORB Full-Image Detection Baseline Report",
        "",
        f"- **Usable Primary Templates**: {len(refs)} / {len(selected_tpl_df)}",
        f"- **Frozen Validation Config**: `nfeatures={int(best['nfeatures'])}`, `ratio_threshold={float(best['ratio_threshold'])}`, `min_matches={int(best['min_matches'])}`, `min_inliers={int(best['min_inliers'])}`, `min_inlier_ratio={float(best['min_inlier_ratio'])}`",
        f"- **Mean Test Runtime per Image**: {mean_ms:.2f} ms",
        "",
        "## 1. Test Detection Summary (IoU >= 0.5, One-to-One Matching)",
        "",
        _df_to_markdown(summary_df),
        "",
        "## 2. Test Per-Brand Metrics (All Test)",
        "",
        _df_to_markdown(per_brand_all),
        "",
    ]
    (out_dir / "task05_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 05. Report saved to %s", out_dir / "task05_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
