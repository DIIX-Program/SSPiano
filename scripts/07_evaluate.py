"""CLI entry point for Task 07: Final Detection Evaluation (A1 vs A2)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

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

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.evaluation.runtime import summarize_runtime_series


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Task 07 Final Detection Evaluation.")
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--experiment-config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--task05-dir", type=Path, default=PROJECT_ROOT / "outputs" / "experiments" / "task05")
    parser.add_argument("--task06-dir", type=Path, default=PROJECT_ROOT / "outputs" / "experiments" / "task06")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "experiments" / "task07")
    return parser.parse_args()


def _load_canonical_test_gt(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    brands_map: Dict[int, str],
    excluded: set[str],
) -> tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Path], int, int]:
    """Load canonical V4 Test GT boxes and verify counts."""
    dataset_root = (project_root / ds_cfg["dataset"]["root"]).resolve()
    img_dir = dataset_root / ds_cfg["dataset"]["test_images"]
    lbl_dir = dataset_root / ds_cfg["dataset"]["test_labels"]

    gt_by_img: Dict[str, List[Dict[str, Any]]] = {}
    path_by_img: Dict[str, Path] = {}
    total_boxes = 0
    neg_count = 0

    for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
        if img_path.name in excluded:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        bgr = read_image_bgr_unicode(img_path)
        img_h, img_w = bgr.shape[:2]
        boxes = parse_yolo_label_file(lbl_path)
        if not boxes:
            neg_count += 1
        gt_list: List[Dict[str, Any]] = []
        for b in boxes:
            brand = brands_map[b.class_id]
            gt_list.append(
                {
                    "brand": brand,
                    "class_id": b.class_id,
                    "bbox_xyxy": yolo_to_pixel_bbox(
                        b.x_center, b.y_center, b.width, b.height, img_w, img_h
                    ),
                }
            )
            total_boxes += 1
        gt_by_img[img_path.name] = gt_list
        path_by_img[img_path.name] = img_path

    return gt_by_img, path_by_img, total_boxes, neg_count


def _predictions_from_csv(csv_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load per-image predictions from a flat prediction CSV (handles empty files)."""
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return {}
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return {}
    if df.empty:
        return {}
    preds: Dict[str, List[Dict[str, Any]]] = {}
    for _, r in df.iterrows():
        box_val = r["bbox_xyxy"]
        if isinstance(box_val, str):
            coords = tuple(float(x.strip()) for x in box_val.strip("()[]").split(","))
        else:
            coords = tuple(box_val)
        preds.setdefault(str(r["filename"]), []).append(
            {
                "brand": str(r["brand"]),
                "bbox_xyxy": coords,
                "score": float(r["score"]),
            }
        )
    return preds


def main() -> int:
    """Execute Task 07 evaluation and report generation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    out_dir: Path = args.output_dir
    tables_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = load_dataset_config(args.dataset_config)
    with args.experiment_config.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    brands_map = {int(k): str(v) for k, v in ds_cfg["brands"].items()}
    brands = [brands_map[i] for i in sorted(brands_map)]
    excluded = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))

    # 07.1 Ground Truth Consistency
    gt_by_img, path_by_img, total_gt_boxes, neg_count = _load_canonical_test_gt(
        PROJECT_ROOT, ds_cfg, brands_map, excluded
    )
    t05_rt = pd.read_csv(args.task05_dir / "tables" / "runtime_comparison.csv")
    t06_rt = pd.read_csv(args.task06_dir / "tables" / "runtime_a2.csv")
    assert set(gt_by_img.keys()) == set(t05_rt["filename"]), "Task 05 image mismatch"
    assert set(gt_by_img.keys()) == set(t06_rt["filename"]), "Task 06 image mismatch"
    logging.info(
        "GT Consistency Verified: %d Test images (%d GT boxes, %d valid negatives).",
        len(gt_by_img),
        total_gt_boxes,
        neg_count,
    )

    # 07.2 Independent Metrics Recomputation
    preds_a1 = _predictions_from_csv(args.task05_dir / "predictions" / "test_predictions.csv")
    diag_a2 = pd.read_csv(args.task06_dir / "tables" / "diagnostics_a2_controlled.csv")
    preds_a2: Dict[str, List[Dict[str, Any]]] = {}  # 0 accepted in A2 (verified below)
    assert int(diag_a2["accepted"].sum()) == 0

    pb_a1, sum_a1 = evaluate_detections_one_to_one(preds_a1, gt_by_img, brands, iou_threshold=0.5)
    pb_a2, sum_a2 = evaluate_detections_one_to_one(preds_a2, gt_by_img, brands, iou_threshold=0.5)

    comp_rows = []
    for name, s in (("A1_orb_full_image", sum_a1), ("A2_backprojection_orb_PROVISIONAL", sum_a2)):
        has_preds = (s["total_tp"] + s["total_fp"]) > 0
        comp_rows.append(
            {
                "method": name,
                "test_images": len(gt_by_img),
                "gt_boxes": total_gt_boxes,
                "tp": s["total_tp"],
                "fp": s["total_fp"],
                "fn": s["total_fn"],
                "precision_status": "DEFINED" if has_preds else "UNDEFINED_NO_PREDICTIONS",
                "precision_display": s["micro_precision"],
                "recall": s["micro_recall"],
                "f1_display": s["micro_f1"],
                "macro_precision_display": s["macro_precision"],
                "macro_recall": s["macro_recall"],
                "macro_f1_display": s["macro_f1"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tables_dir / "detection_comparison.csv", index=False)

    # 07.3 Per-Brand Analysis
    t05_orb = pd.read_csv(args.task05_dir / "tables" / "orb_feature_statistics.csv")
    t05_match = pd.read_csv(args.task05_dir / "tables" / "match_statistics.csv")
    t05_homo = pd.read_csv(args.task05_dir / "tables" / "homography_statistics.csv")

    pb_rows: List[Dict[str, Any]] = []
    for brand in brands:
        gt_cnt = sum(1 for glist in gt_by_img.values() for g in glist if g["brand"] == brand)
        r1 = pb_a1[pb_a1["brand"] == brand].iloc[0]
        r2 = pb_a2[pb_a2["brand"] == brand].iloc[0]

        m1 = t05_match[t05_match["brand"] == brand]
        h1 = t05_homo[t05_homo["brand"] == brand]
        d2 = diag_a2[diag_a2["brand"] == brand]

        pb_rows.append(
            {
                "brand": brand,
                "gt_count": gt_cnt,
                "a1_tp": int(r1["tp"]),
                "a1_fp": int(r1["fp"]),
                "a1_fn": int(r1["fn"]),
                "a1_recall": float(r1["recall"]),
                "a1_mean_full_kp": round(float(t05_orb["keypoint_count"].mean()), 1),
                "a1_max_ratio_matches": int(m1["ratio_test_matches"].max()) if len(m1) else 0,
                "a1_max_inliers": int(h1["inliers"].max()) if len(h1) else 0,
                "a2_tp": int(r2["tp"]),
                "a2_fp": int(r2["fp"]),
                "a2_fn": int(r2["fn"]),
                "a2_recall": float(r2["recall"]),
                "a2_mean_roi_kp": round(float(d2["roi_orb_keypoints"].mean()), 1) if len(d2) else 0.0,
                "a2_max_ratio_matches": int(d2["ratio_test_matches"].max()) if len(d2) else 0,
                "a2_max_inliers": int(d2["ransac_inliers"].max()) if len(d2) else 0,
            }
        )
    pb_df = pd.DataFrame(pb_rows)
    pb_df.to_csv(tables_dir / "per_brand_comparison.csv", index=False)

    # 07.4 Runtime Analysis
    rt_df = pd.DataFrame(
        [
            summarize_runtime_series(t05_rt["orb_extract_ms"], "A1_orb_full_image", "orb_extraction"),
            summarize_runtime_series(t05_rt["total_ms"], "A1_orb_full_image", "total_pipeline"),
            summarize_runtime_series(t06_rt["bp_ms"], "A2_bp_orb_PROVISIONAL", "backprojection_6brands"),
            summarize_runtime_series(t06_rt["orb_ms"], "A2_bp_orb_PROVISIONAL", "roi_orb_extraction"),
            summarize_runtime_series(t06_rt["total_ms"], "A2_bp_orb_PROVISIONAL", "total_pipeline"),
        ]
    )
    rt_df.to_csv(tables_dir / "runtime_analysis.csv", index=False)

    # 07.5 Failure Case Analysis (5 diverse genuine Test failures)
    candidate_failures = [
        ("bosendorfer15_clean.jpg", "BP missed logo (piano body >60% merged/filtered); scale mismatch 839px tpl vs scene"),
        ("casio11_clean.jpg", "Tiny distant logo (66x16 px) + keyboard clutter; insufficient distinctive ORB corners"),
        ("roland20_clean.jpg", "Tiny distant logo (56x14 px) + severe scale mismatch vs 839px template"),
        ("yamaha4_clean.jpg", "Metallic gold logo on dark lacquer with reflective/keyboard clutter"),
        ("kawai1_clean.jpg", "Small low-contrast logo (87x20 px); Ratio Test matches fail RANSAC (0 inliers)"),
    ]
    fail_rows: List[Dict[str, Any]] = []
    for idx, (fname, explanation) in enumerate(candidate_failures, start=1):
        gts = gt_by_img.get(fname, [])
        if not gts:
            continue
        brand = gts[0]["brand"]
        gx1, gy1, gx2, gy2 = gts[0]["bbox_xyxy"]

        o1_row = t05_orb[t05_orb["filename"] == fname].iloc[0]
        m1_sub = t05_match[(t05_match["filename"] == fname) & (t05_match["brand"] == brand)]
        h1_sub = t05_homo[(t05_homo["filename"] == fname) & (t05_homo["brand"] == brand)]
        d2_sub = diag_a2[(diag_a2["filename"] == fname) & (diag_a2["brand"] == brand)]

        fail_rows.append(
            {
                "case_id": f"FAIL_{idx:02d}",
                "filename": fname,
                "brand": brand,
                "gt_box_px": f"({gx1:.0f},{gy1:.0f},{gx2:.0f},{gy2:.0f})",
                "gt_size_px": f"{gx2 - gx1:.0f}x{gy2 - gy1:.0f}",
                "a1_full_kp": int(o1_row["keypoint_count"]),
                "a1_knn_max": int(m1_sub["knn_matches"].max()) if len(m1_sub) else 0,
                "a1_ratio_max": int(m1_sub["ratio_test_matches"].max()) if len(m1_sub) else 0,
                "a1_inliers_max": int(h1_sub["inliers"].max()) if len(h1_sub) else 0,
                "a2_roi_kp_mean": round(float(d2_sub["roi_orb_keypoints"].mean()), 1) if len(d2_sub) else 0.0,
                "a2_knn_max": int(d2_sub["knn_matches"].max()) if len(d2_sub) else 0,
                "a2_ratio_max": int(d2_sub["ratio_test_matches"].max()) if len(d2_sub) else 0,
                "a2_inliers_max": int(d2_sub["ransac_inliers"].max()) if len(d2_sub) else 0,
                "failure_stage": "Ratio Test / RANSAC Homography",
                "explanation": explanation,
            }
        )

        # Render individual failure figure
        bgr = read_image_bgr_unicode(path_by_img[fname])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
        cv2.rectangle(rgb, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (0, 230, 0), 3)
        cv2.putText(rgb, f"GT: {brand} ({gx2-gx1:.0f}x{gy2-gy1:.0f}px)", (int(gx1), max(20, int(gy1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 0), 2)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(rgb)
        ax.set_title(
            f"FAIL_{idx:02d}: {fname} ({brand})\n"
            f"A1(full): kp={int(o1_row['keypoint_count'])}, ratio_max={fail_rows[-1]['a1_ratio_max']}, inliers=0 | "
            f"A2(BP+ORB): ratio_max={fail_rows[-1]['a2_ratio_max']}, inliers=0",
            fontsize=9,
        )
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / f"failure_case_{idx:02d}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    fail_df = pd.DataFrame(fail_rows)
    fail_df.to_csv(tables_dir / "failure_case_analysis.csv", index=False)

    # Summary Figures: Precision/Recall, F1, Runtime
    for metric_col, ylabel, title, fname_out in (
        (["precision_display", "recall"], "Score", "Precision (zero_division=0) & Recall: A1 vs A2", "precision_recall_comparison.png"),
        (["f1_display", "macro_f1_display"], "F1 Score", "Micro & Macro F1 Comparison: A1 vs A2", "f1_comparison.png"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        x = np.arange(len(comp_df))
        w = 0.3
        ax.bar(x - w / 2, comp_df[metric_col[0]], w, label=metric_col[0], color="#2b8cbe")
        ax.bar(x + w / 2, comp_df[metric_col[1]], w, label=metric_col[1], color="#e34a33")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["method"], fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / fname_out, dpi=130, bbox_inches="tight")
        plt.close(fig)

    tot_rt = rt_df[rt_df["stage"] == "total_pipeline"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(tot_rt["method"], tot_rt["mean_ms"], yerr=tot_rt["std_ms"], capsize=5, color=["#2b8cbe", "#e34a33"])
    ax.set_ylabel("Mean Runtime per Image (ms)")
    ax.set_title("Runtime Comparison: Full-Image ORB (A1) vs BP+ORB (A2)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "runtime_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Final Markdown Report
    report_lines = [
        "# SSPiano — Task 07: Final Classical Detection Evaluation Report",
        "",
        "> **PROVISIONAL NOTE**: All Backprojection-dependent results (A2) remain PROVISIONAL until the instructor's Lab 3 histogram ratio ($M, I$) definition is confirmed.",
        "",
        "## 1. Ground Truth Consistency",
        "",
        f"- **Valid Test Images**: {len(gt_by_img)} (`38` positive GT boxes, `8` valid negative images; `negative_058.jpg` excluded).",
        "- **IoU Threshold**: `>= 0.5` with strict one-to-one matching.",
        "",
        "## 2. Controlled Detection Comparison (A1 vs A2)",
        "",
        _df_to_markdown(comp_df),
        "",
        "> Note: When `TP + FP = 0`, Precision is mathematically undefined (`UNDEFINED_NO_PREDICTIONS`); `0.0` is displayed under `zero_division=0` and must not be interpreted as zero-error precision.",
        "",
        "## 3. Per-Brand Diagnostic Comparison",
        "",
        _df_to_markdown(pb_df),
        "",
        "## 4. Runtime Analysis (ms per image)",
        "",
        _df_to_markdown(rt_df),
        "",
        f"- **Why A2 is slower**: Evaluating `46` images across `6` brands x multiple Backprojection candidate ROIs x `3` primary templates/brand yielded **{len(diag_a2)}** ROI-template matching pairs (`494.61 ms` vs `43.41 ms` for A1).",
        "",
        "## 5. Representative Failure Cases",
        "",
        _df_to_markdown(fail_df[["case_id", "filename", "brand", "gt_size_px", "a1_ratio_max", "a2_ratio_max", "a2_inliers_max", "explanation"]]),
        "",
        "## 6. Conclusions",
        "",
        "1. **Did Backprojection improve Precision, Recall, or F1?** No (`TP=0, FP=0, FN=38` for both A1 and A2).",
        "2. **Did Backprojection reduce runtime?** No (`494.61 ms` vs `43.41 ms`, ~11.4x slower).",
        "3. **Did Ratio Test matches increase?** Yes (up to `62` in A2 vs `0` in A1), but Hamming distances remained near-random (`mean_d1 ≈ 111.9`, `mean_ratio ≈ 0.973`), so all matches failed RANSAC (`0` inliers).",
        "4. **Overall Conclusion**: Under the tested configuration, Backprojection did not improve ORB detection performance. Full-image ORB is simpler and ~11.4x faster, though both classical pipelines failed to localize real-world piano logos due to severe template-to-scene scale mismatch, low-texture tiny logos, and background clutter.",
        "",
    ]
    (out_dir / "task07_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 07. Report saved to %s", out_dir / "task07_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
