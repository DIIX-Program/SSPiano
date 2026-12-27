"""CLI entry point for Task 11: OWLv2 Error Diagnosis, NMS & Validation Optimization."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import (
    compute_bbox_iou,
    parse_yolo_label_file,
    yolo_to_pixel_bbox,
)
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.models.owlv2_detector import (
    DEFAULT_MODEL_ID,
    apply_nms_variant,
    load_owlv2,
    predict_owlv2_raw,
)

PROMPT_SETS: Dict[str, List[str]] = {
    "Prompt_Set_A_Baseline": [
        "Yamaha logo",
        "Roland logo",
        "Kawai logo",
        "Casio logo",
        "Bosendorfer logo",
        "Fazioli logo",
    ],
    "Prompt_Set_B_BrandDesc": [
        "Yamaha brand wordmark on a piano fallboard",
        "Roland manufacturer logo on a piano",
        "Kawai piano manufacturer wordmark",
        "Casio brand logo on a digital piano",
        "Bösendorfer piano manufacturer wordmark in gothic lettering",
        "Fazioli piano manufacturer wordmark on a piano",
    ],
    "Prompt_Set_C_VisualDesc": [
        "Yamaha gold or silver metallic wordmark on piano",
        "Roland stylized brand lettering on keyboard",
        "Kawai gold or silver lettering on piano fallboard",
        "Casio metallic logo on digital keyboard",
        "Bosendorfer ornate gothic gold lettering on black piano",
        "Fazioli gold italic wordmark on piano",
    ],
    "Prompt_Set_D_Typography": [
        "Yamaha",
        "Roland",
        "Kawai",
        "Casio",
        "Bösendorfer piano logo",
        "Fazioli",
    ],
}

THRESHOLD_SWEEP = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
NMS_VARIANTS = ("baseline", "global", "class_aware", "region_arbitration")
NMS_IOUS = (0.30, 0.45, 0.60)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Task 11 OWLv2 diagnosis & Val optimization.")
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--experiment-config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument(
        "--task09-preds",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task09" / "predictions" / "test_predictions.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task11_owlv2_optimization",
    )
    return parser.parse_args()


def _load_split(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    split: str,
    brands_map: Dict[int, str],
    excluded: set[str],
) -> List[Dict[str, Any]]:
    dataset_root = (project_root / ds_cfg["dataset"]["root"]).resolve()
    img_dir = dataset_root / ds_cfg["dataset"][f"{split}_images"]
    lbl_dir = dataset_root / ds_cfg["dataset"][f"{split}_labels"]
    scenes: List[Dict[str, Any]] = []
    for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
        if img_path.name in excluded:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        boxes = parse_yolo_label_file(lbl_path)
        gt_list = [
            {
                "brand": brands_map[b.class_id],
                "class_id": b.class_id,
                "bbox_xyxy": yolo_to_pixel_bbox(b.x_center, b.y_center, b.width, b.height, w, h),
            }
            for b in boxes
            if b.class_id in brands_map
        ]
        scenes.append(
            {
                "filename": img_path.name,
                "path": img_path,
                "pil_rgb": rgb,
                "gt_list": gt_list,
            }
        )
    return scenes


def _phase_a_diagnose_bosendorfer(
    task09_preds_csv: Path,
    project_root: Path,
    ds_cfg: Dict[str, Any],
    brands_map: Dict[int, str],
    diag_dir: Path,
) -> pd.DataFrame:
    """Inspect bosendorfer15_aug.jpg & bosendorfer15_clean.jpg predictions and render diagnostic visual."""
    diag_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(task09_preds_csv)
    dataset_root = (project_root / ds_cfg["dataset"]["root"]).resolve()
    rows: List[Dict[str, Any]] = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, fn in zip(axes, ("bosendorfer15_aug.jpg", "bosendorfer15_clean.jpg")):
        img_path = dataset_root / ds_cfg["dataset"]["test_images"] / fn
        lbl_path = dataset_root / ds_cfg["dataset"]["test_labels"] / f"{Path(fn).stem}.txt"
        bgr = read_image_bgr_unicode(img_path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
        h, w = rgb.shape[:2]
        gts = parse_yolo_label_file(lbl_path)
        gt_box = yolo_to_pixel_bbox(gts[0].x_center, gts[0].y_center, gts[0].width, gts[0].height, w, h)
        gt_brand = brands_map[gts[0].class_id]

        cv2.rectangle(rgb, (int(gt_box[0]), int(gt_box[1])), (int(gt_box[2]), int(gt_box[3])), (0, 230, 0), 3)
        cv2.putText(rgb, f"GT:{gt_brand}", (int(gt_box[0]), max(20, int(gt_box[1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 0), 2)

        sub = df[df["filename"] == fn]
        parsed_preds = []
        for idx, (_, r) in enumerate(sub.iterrows(), start=1):
            b = tuple(float(x.strip()) for x in str(r["bbox_xyxy"]).strip("()[]").split(","))
            parsed_preds.append((idx, str(r["brand"]), float(r["score"]), b))

        for idx, br, sc, b in parsed_preds:
            gt_iou = compute_bbox_iou(b, gt_box)
            pair_ious = [
                compute_bbox_iou(b, ob) for oidx, _, _, ob in parsed_preds if oidx != idx
            ]
            max_pair_iou = max(pair_ious) if pair_ious else 0.0

            if br == gt_brand and gt_iou >= 0.5:
                err_type = "PARTIAL_LOCALIZATION_TP"
                expl = "Overlaps 'Bösendorf' leaving out trailing 'er', yet IoU >= 0.50 counts as TP."
            elif br == "Roland":
                err_type = "FALSE_POSITIVE_PLAQUE"
                expl = "Misclassifies brass/gold hinge plate above fallboard as Roland (gt_iou=0.0)."
            elif br == "Fazioli":
                err_type = "NESTED_CROSS_BRAND_CONFUSION"
                expl = f"Boxes ornate 'B' glyph inside Bosendorfer box; pairwise IoU={max_pair_iou:.4f} < 0.45 escaped standard NMS."
            else:
                err_type = "OTHER_FP"
                expl = "False positive."

            rows.append(
                {
                    "image_id": fn,
                    "prediction_id": f"{Path(fn).stem}_p{idx}",
                    "predicted_class": br,
                    "score": round(sc, 4),
                    "x1": round(b[0], 1),
                    "y1": round(b[1], 1),
                    "x2": round(b[2], 1),
                    "y2": round(b[3], 1),
                    "gt_class": gt_brand,
                    "gt_iou": round(gt_iou, 4),
                    "pairwise_max_iou": round(max_pair_iou, 4),
                    "nms_status": "SURVIVED_GLOBAL_NMS_0.45",
                    "error_type": err_type,
                    "explanation": expl,
                }
            )
            cv2.rectangle(rgb, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 40, 40), 2)
            cv2.putText(
                rgb,
                f"{br} {sc:.2f} (IoU={gt_iou:.2f})",
                (int(b[0]), min(h - 8, int(b[3]) + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 40, 40),
                2,
            )

        ax.imshow(rgb)
        ax.set_title(f"{fn} — GT (Green) vs OWLv2 Preds (Red)", fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(diag_dir / "failure_visualization.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    diag_df = pd.DataFrame(rows)
    diag_df.to_csv(diag_dir / "bosendorfer_failure_diagnostics.csv", index=False)
    return diag_df


def main() -> int:
    """Execute Task 11 diagnosis, Validation ablations, and single frozen Test check."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    out_dir: Path = args.output_dir
    for sub in ("diagnostics", "prompts", "tables", "figures", "predictions"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    ds_cfg = load_dataset_config(args.dataset_config)
    with args.experiment_config.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    brands_map = {int(k): str(v) for k, v in ds_cfg["brands"].items()}
    brands = [brands_map[i] for i in sorted(brands_map)]
    excluded = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))

    # Phase A: Diagnose Bosendorfer failure
    _phase_a_diagnose_bosendorfer(
        args.task09_preds, PROJECT_ROOT, ds_cfg, brands_map, out_dir / "diagnostics"
    )

    # Load model & Validation split
    processor, model, device, init_ms = load_owlv2(DEFAULT_MODEL_ID)
    val_scenes = _load_split(PROJECT_ROOT, ds_cfg, "val", brands_map, excluded)
    val_gt = {s["filename"]: s["gt_list"] for s in val_scenes}

    # Cache raw OWLv2 predictions on Validation for all 4 prompt sets (min_score=0.20)
    raw_val_by_prompt: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    prompt_infer_ms: Dict[str, float] = {}
    for pset_name, prompts in PROMPT_SETS.items():
        cache: Dict[str, List[Dict[str, object]]] = {}
        times: List[float] = []
        for sc in val_scenes:
            raw_p, inf_ms = predict_owlv2_raw(
                sc["pil_rgb"], prompts, processor, model, device, min_score=0.20
            )
            cache[sc["filename"]] = raw_p
            times.append(inf_ms)
        raw_val_by_prompt[pset_name] = cache
        prompt_infer_ms[pset_name] = float(np.mean(times))

    # Phase B: NMS Ablation on Validation (Prompt_Set_A_Baseline, threshold=0.30)
    nms_rows: List[Dict[str, Any]] = []
    nms_diag_rows: List[Dict[str, Any]] = []
    base_cache = raw_val_by_prompt["Prompt_Set_A_Baseline"]

    for nms_t in NMS_VARIANTS:
        for iou_t in NMS_IOUS:
            t0 = time.perf_counter()
            preds_val = {}
            suppressed_cnt = 0
            for fn, raw_p in base_cache.items():
                kept, disc = apply_nms_variant(
                    raw_p, brands, score_threshold=0.30, nms_type=nms_t, nms_iou_threshold=iou_t
                )
                preds_val[fn] = kept
                suppressed_cnt += len(disc)
                for d in disc:
                    nms_diag_rows.append({"nms_type": nms_t, "nms_iou": iou_t, "filename": fn, **d})
            pp_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(base_cache))
            _, sum_v = evaluate_detections_one_to_one(preds_val, val_gt, brands, iou_threshold=0.5)
            nms_rows.append(
                {
                    "nms_type": nms_t,
                    "nms_iou": iou_t,
                    "kept_detections": sum(len(v) for v in preds_val.values()),
                    "suppressed_detections": suppressed_cnt,
                    "postproc_ms_per_img": round(pp_ms, 3),
                    **sum_v,
                }
            )

    nms_df = pd.DataFrame(nms_rows).sort_values(by=["macro_f1", "micro_f1", "macro_precision"], ascending=False)
    nms_df.to_csv(out_dir / "tables" / "nms_ablation.csv", index=False)
    pd.DataFrame(nms_diag_rows).to_csv(out_dir / "diagnostics" / "nms_diagnostics.csv", index=False)

    best_nms_row = nms_df.iloc[0]
    best_nms_type = str(best_nms_row["nms_type"])
    best_nms_iou = float(best_nms_row["nms_iou"])

    # Phase C: Threshold Sweep on Validation (Prompt_Set_A_Baseline with best NMS)
    thresh_rows: List[Dict[str, Any]] = []
    for th in THRESHOLD_SWEEP:
        preds_val = {
            fn: apply_nms_variant(
                raw_p, brands, score_threshold=th, nms_type=best_nms_type, nms_iou_threshold=best_nms_iou
            )[0]
            for fn, raw_p in base_cache.items()
        }
        _, sum_v = evaluate_detections_one_to_one(preds_val, val_gt, brands, iou_threshold=0.5)
        thresh_rows.append(
            {
                "threshold": th,
                "nms_type": best_nms_type,
                "nms_iou": best_nms_iou,
                "num_detections": sum(len(v) for v in preds_val.values()),
                **sum_v,
            }
        )
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(out_dir / "tables" / "threshold_sweep.csv", index=False)

    # Phase D: Prompt Engineering Ablation on Validation
    prompt_rows: List[Dict[str, Any]] = []
    for pset_name, cache in raw_val_by_prompt.items():
        for th in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
            preds_val = {
                fn: apply_nms_variant(
                    raw_p, brands, score_threshold=th, nms_type=best_nms_type, nms_iou_threshold=best_nms_iou
                )[0]
                for fn, raw_p in cache.items()
            }
            _, sum_v = evaluate_detections_one_to_one(preds_val, val_gt, brands, iou_threshold=0.5)
            prompt_rows.append(
                {
                    "prompt_set": pset_name,
                    "prompts": " | ".join(PROMPT_SETS[pset_name]),
                    "threshold": th,
                    "nms_type": best_nms_type,
                    "nms_iou": best_nms_iou,
                    "num_detections": sum(len(v) for v in preds_val.values()),
                    "infer_ms_per_img": round(prompt_infer_ms[pset_name], 2),
                    **sum_v,
                }
            )
    prompt_exp_df = pd.DataFrame(prompt_rows).sort_values(
        by=["macro_f1", "micro_f1", "macro_precision"], ascending=False
    )
    prompt_exp_df.to_csv(out_dir / "prompts" / "prompt_experiments.csv", index=False)
    prompt_comp_df = (
        prompt_exp_df.groupby("prompt_set", as_index=False)
        .first()
        .sort_values(by=["macro_f1", "micro_f1"], ascending=False)
    )
    prompt_comp_df.to_csv(out_dir / "tables" / "prompt_comparison.csv", index=False)

    # Phase F: Select and Freeze Best Validation Configuration
    best_combined = prompt_exp_df.iloc[0]
    best_base_row = prompt_exp_df[
        (prompt_exp_df["prompt_set"] == "Prompt_Set_A_Baseline") & (prompt_exp_df["threshold"] == 0.30)
    ].iloc[0]
    best_thresh_only = thresh_df.sort_values(by=["macro_f1", "micro_f1"], ascending=False).iloc[0]
    best_prompt_only = prompt_exp_df[prompt_exp_df["threshold"] == 0.30].sort_values(
        by=["macro_f1", "micro_f1"], ascending=False
    ).iloc[0]

    val_comp_df = pd.DataFrame(
        [
            {"variant": "Task09_Baseline_Val (A, t=0.30, global_0.45)", "macro_f1": float(nms_df[(nms_df["nms_type"] == "baseline") & (nms_df["nms_iou"] == 0.45)].iloc[0]["macro_f1"]), "micro_f1": float(nms_df[(nms_df["nms_type"] == "baseline") & (nms_df["nms_iou"] == 0.45)].iloc[0]["micro_f1"]), "macro_precision": float(nms_df[(nms_df["nms_type"] == "baseline") & (nms_df["nms_iou"] == 0.45)].iloc[0]["macro_precision"]), "macro_recall": float(nms_df[(nms_df["nms_type"] == "baseline") & (nms_df["nms_iou"] == 0.45)].iloc[0]["macro_recall"])},
            {"variant": f"Best_NMS_Only ({best_nms_type}, iou={best_nms_iou})", "macro_f1": float(best_nms_row["macro_f1"]), "micro_f1": float(best_nms_row["micro_f1"]), "macro_precision": float(best_nms_row["macro_precision"]), "macro_recall": float(best_nms_row["macro_recall"])},
            {"variant": f"Best_Threshold_Only (t={best_thresh_only['threshold']})", "macro_f1": float(best_thresh_only["macro_f1"]), "micro_f1": float(best_thresh_only["micro_f1"]), "macro_precision": float(best_thresh_only["macro_precision"]), "macro_recall": float(best_thresh_only["macro_recall"])},
            {"variant": f"Best_Prompt_Only ({best_prompt_only['prompt_set']}, t=0.30)", "macro_f1": float(best_prompt_only["macro_f1"]), "micro_f1": float(best_prompt_only["micro_f1"]), "macro_precision": float(best_prompt_only["macro_precision"]), "macro_recall": float(best_prompt_only["macro_recall"])},
            {"variant": f"Best_Combined ({best_combined['prompt_set']}, t={best_combined['threshold']}, {best_nms_type}_{best_nms_iou})", "macro_f1": float(best_combined["macro_f1"]), "micro_f1": float(best_combined["micro_f1"]), "macro_precision": float(best_combined["macro_precision"]), "macro_recall": float(best_combined["macro_recall"])},
        ]
    )
    val_comp_df.to_csv(out_dir / "tables" / "validation_comparison.csv", index=False)

    frozen_pset = str(best_combined["prompt_set"])
    frozen_thresh = float(best_combined["threshold"])
    frozen_cfg = {
        "model_id": DEFAULT_MODEL_ID,
        "prompt_set": frozen_pset,
        "prompts": PROMPT_SETS[frozen_pset],
        "score_threshold": frozen_thresh,
        "nms_type": best_nms_type,
        "nms_iou_threshold": best_nms_iou,
        "containment_threshold": 0.70,
        "validation_metrics": {
            "macro_f1": float(best_combined["macro_f1"]),
            "micro_f1": float(best_combined["micro_f1"]),
            "macro_precision": float(best_combined["macro_precision"]),
            "macro_recall": float(best_combined["macro_recall"]),
        },
        "selection_rationale": "Selected highest Validation Macro F1, breaking ties by Micro F1 and Macro Precision.",
    }
    with (PROJECT_ROOT / "configs" / "owlv2_task11.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(frozen_cfg, f, sort_keys=False, allow_unicode=True)

    # Phase G: Single Frozen Test Evaluation (strictly once after freezing config)
    test_scenes = _load_split(PROJECT_ROOT, ds_cfg, "test", brands_map, excluded)
    test_gt = {s["filename"]: s["gt_list"] for s in test_scenes}
    preds_test: Dict[str, List[Dict[str, Any]]] = {}
    test_times: List[float] = []
    for sc in test_scenes:
        raw_p, inf_ms = predict_owlv2_raw(
            sc["pil_rgb"], PROMPT_SETS[frozen_pset], processor, model, device, min_score=frozen_thresh
        )
        kept, _ = apply_nms_variant(
            raw_p, brands, score_threshold=frozen_thresh, nms_type=best_nms_type, nms_iou_threshold=best_nms_iou
        )
        preds_test[sc["filename"]] = kept
        test_times.append(inf_ms)

    pred_flat = [{"filename": fn, **p} for fn, plist in sorted(preds_test.items()) for p in plist]
    pd.DataFrame(pred_flat).to_csv(out_dir / "predictions" / "test_predictions_task11.csv", index=False)
    pb_test, sum_test = evaluate_detections_one_to_one(preds_test, test_gt, brands, iou_threshold=0.5)
    pb_test.to_csv(out_dir / "tables" / "test_per_brand_task11.csv", index=False)

    t09_sum = pd.read_csv(PROJECT_ROOT / "outputs" / "experiments" / "task09" / "tables" / "overall_detection_metrics.csv")
    t09_all = t09_sum[t09_sum["subset"] == "all_test"].iloc[0].to_dict()
    test_comp_df = pd.DataFrame(
        [
            {"method": "Task09_Baseline_Test", **{k: t09_all[k] for k in sum_test}, "mean_ms": 437.62},
            {"method": "Task11_Frozen_Test", **sum_test, "mean_ms": round(float(np.mean(test_times)), 2)},
        ]
    )
    test_comp_df.to_csv(out_dir / "tables" / "test_comparison_task09_vs_task11.csv", index=False)

    # Figures
    fig_dir = out_dir / "figures"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(thresh_df["threshold"], thresh_df["macro_precision"], marker="o", label="Macro Precision")
    ax.plot(thresh_df["threshold"], thresh_df["macro_recall"], marker="s", label="Macro Recall")
    ax.set_xlabel("Score Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Validation Precision & Recall vs Score Threshold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "precision_recall_threshold.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(thresh_df["threshold"], thresh_df["micro_f1"], marker="o", label="Micro F1")
    ax.plot(thresh_df["threshold"], thresh_df["macro_f1"], marker="s", label="Macro F1")
    ax.set_xlabel("Score Threshold")
    ax.set_ylabel("F1 Score")
    ax.set_title("Validation Micro & Macro F1 vs Score Threshold")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "f1_threshold.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(prompt_comp_df["prompt_set"], prompt_comp_df["macro_f1"], color="#2b8cbe")
    ax.set_ylabel("Best Validation Macro F1")
    ax.set_title("Validation Prompt Set Comparison")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "prompt_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    labels = [f"{r['nms_type']}\n({r['nms_iou']})" for _, r in nms_df.iterrows()]
    ax.bar(labels, nms_df["macro_f1"], color="#e34a33")
    ax.set_ylabel("Validation Macro F1")
    ax.set_title("Validation NMS Variant Comparison (t=0.30)")
    ax.tick_params(axis="x", rotation=30, labelsize=7.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "nms_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # Task 11 Report
    report_lines = [
        "# SSPiano — Task 11: OWLv2 Error Diagnosis & Validation Optimization Report",
        "",
        "## 1. Validation Comparison Summary",
        "",
        _df_to_markdown(val_comp_df),
        "",
        "## 2. Single Frozen Test Evaluation (Task 09 Baseline vs Task 11)",
        "",
        _df_to_markdown(test_comp_df),
        "",
        "## 3. Per-Brand Test Metrics (Task 11 Frozen Config)",
        "",
        _df_to_markdown(pb_test),
        "",
        "## 4. NMS Ablation on Validation",
        "",
        _df_to_markdown(nms_df[["nms_type", "nms_iou", "kept_detections", "suppressed_detections", "macro_precision", "macro_recall", "macro_f1", "micro_f1"]]),
        "",
    ]
    (out_dir / "task11_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 11. Report saved to %s", out_dir / "task11_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
