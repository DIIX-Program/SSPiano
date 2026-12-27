"""CLI entry point for Task 12: Supervised YOLO Logo Detection."""

from __future__ import annotations

import argparse
import logging
import shutil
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
import torch
import ultralytics
import yaml
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.evaluation.runtime import summarize_runtime_series
from sspiano.models.yolo_detector import (
    YOLOTrainConfig,
    file_sha256,
    predict_yolo_images,
)

CONF_GRID = [0.15, 0.25, 0.35, 0.45, 0.55]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Task 12 Supervised YOLO Logo Detection.")
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--experiment-config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task12_yolo",
    )
    return parser.parse_args()


def _prepare_audit_and_manifests(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    brands_map: Dict[int, str],
    excluded: set[str],
    out_dir: Path,
) -> Dict[str, Any]:
    """Audit canonical dataset and create derived read-only training manifests."""
    audit_dir = out_dir / "data_audit"
    man_dir = out_dir / "manifests"
    audit_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = (project_root / ds_cfg["dataset"]["root"]).resolve()
    ann_df = pd.read_csv(
        dataset_root / ds_cfg["dataset"]["metadata"]["annotation_report"],
        keep_default_na=False,
    )
    ai_df = pd.read_csv(
        dataset_root / ds_cfg["dataset"]["metadata"]["ai_generated_report"],
        keep_default_na=False,
    )
    stype_map = {str(r["filename"]).strip(): str(r["source_type"]).strip() for _, r in ann_df.iterrows()}
    sgroup_set = {str(r["filename"]).strip() for _, r in ai_df.iterrows()}

    audit_rows: List[Dict[str, Any]] = []
    class_rows: List[Dict[str, Any]] = []
    split_paths: Dict[str, List[Path]] = {"train_full": [], "train_real_only": [], "val": [], "test": []}
    gt_by_split: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"val": {}, "test": {}}
    img_paths_by_split: Dict[str, List[Path]] = {"val": [], "test": []}

    for split in ("train", "val", "test"):
        img_dir = dataset_root / ds_cfg["dataset"][f"{split}_images"]
        lbl_dir = dataset_root / ds_cfg["dataset"][f"{split}_labels"]
        for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
            fname = img_path.name
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            is_excluded = fname in excluded
            stype = stype_map.get(fname, "unknown")
            is_real = stype in ("real_photo_cleaned", "real_photo_web", "real_photo")

            with Image.open(img_path) as im:
                w, h = im.size
            boxes = parse_yolo_label_file(lbl_path)
            min_dim = min(
                [min(b.width * w, b.height * h) for b in boxes],
                default=0.0,
            )

            audit_rows.append(
                {
                    "filename": fname,
                    "split": split,
                    "source_type": stype,
                    "has_source_group": fname in sgroup_set,
                    "is_real_photo": is_real,
                    "box_count": len(boxes),
                    "min_box_dim_px": round(min_dim, 2),
                    "excluded": is_excluded,
                }
            )
            if is_excluded:
                continue

            for b in boxes:
                class_rows.append(
                    {"split": split, "class_id": b.class_id, "brand": brands_map[b.class_id], "source_type": stype}
                )

            if split == "train":
                split_paths["train_full"].append(img_path.resolve())
                if is_real:
                    split_paths["train_real_only"].append(img_path.resolve())
            else:
                split_paths[split].append(img_path.resolve())
                img_paths_by_split[split].append(img_path.resolve())
                gt_by_split[split][fname] = [
                    {
                        "brand": brands_map[b.class_id],
                        "class_id": b.class_id,
                        "bbox_xyxy": yolo_to_pixel_bbox(b.x_center, b.y_center, b.width, b.height, w, h),
                    }
                    for b in boxes
                    if b.class_id in brands_map
                ]

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(audit_dir / "dataset_audit.csv", index=False)

    excl_df = pd.DataFrame(
        [
            {"filename": "negative_020.jpg", "split": "train", "reason": "Contains visible Bosendorfer logo with empty label (Task 02.5)."},
            {"filename": "negative_006.jpg", "split": "train", "reason": "Ambiguous blurred text under plastic wrap (Task 02.5)."},
            {"filename": "negative_058.jpg", "split": "test", "reason": "Contains visible Yamaha logo with empty label (Task 02.5)."},
        ]
    )
    excl_df.to_csv(audit_dir / "exclusion_manifest.csv", index=False)

    cls_df = pd.DataFrame(class_rows)
    cls_dist = cls_df.groupby(["split", "class_id", "brand"], as_index=False).size().rename(columns={"size": "box_count"})
    cls_dist.to_csv(audit_dir / "class_distribution.csv", index=False)

    # Write Ultralytics .txt manifests & data.yaml files
    for key, plist in split_paths.items():
        (man_dir / f"{key}.txt").write_text("\n".join(str(p) for p in plist) + "\n", encoding="utf-8")

    names_dict = {int(k): str(v) for k, v in sorted(brands_map.items())}
    full_yaml = {
        "path": str(dataset_root),
        "train": str((man_dir / "train_full.txt").resolve()),
        "val": str((man_dir / "val.txt").resolve()),
        "test": str((man_dir / "test.txt").resolve()),
        "names": names_dict,
    }
    real_yaml = {
        "path": str(dataset_root),
        "train": str((man_dir / "train_real_only.txt").resolve()),
        "val": str((man_dir / "val.txt").resolve()),
        "test": str((man_dir / "test.txt").resolve()),
        "names": names_dict,
    }
    full_yaml_path = man_dir / "yolo_data_full.yaml"
    real_yaml_path = man_dir / "yolo_data_real_only.yaml"
    full_yaml_path.write_text(yaml.safe_dump(full_yaml, sort_keys=False), encoding="utf-8")
    real_yaml_path.write_text(yaml.safe_dump(real_yaml, sort_keys=False), encoding="utf-8")

    report_lines = [
        "# SSPiano — Task 12 Training Data Audit Report",
        "",
        f"- **Canonical Root**: `{dataset_root}` (unmodified)",
        f"- **Train (Full Valid)**: {len(split_paths['train_full'])} images",
        f"- **Train (Real-Only Valid)**: {len(split_paths['train_real_only'])} images (`real_photo_cleaned`, `real_photo_web`, valid `real_photo`)",
        f"- **Validation**: {len(split_paths['val'])} images",
        f"- **Test (Valid Held-Out)**: {len(split_paths['test'])} images",
        f"- **Excluded Pending Negatives**: {len(excl_df)} (`negative_020.jpg`, `negative_006.jpg`, `negative_058.jpg`)",
        f"- **Explicit `source_group` Coverage**: {int(audit_df['has_source_group'].sum())} / {len(audit_df)} images",
        "",
        "## Class Distribution (Boxes per Split)",
        "",
        _df_to_markdown(cls_dist),
        "",
    ]
    (audit_dir / "training_data_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "full_yaml": full_yaml_path,
        "real_yaml": real_yaml_path,
        "val_paths": img_paths_by_split["val"],
        "test_paths": img_paths_by_split["test"],
        "val_gt": gt_by_split["val"],
        "test_gt": gt_by_split["test"],
        "manifest_sha256": file_sha256(man_dir / "train_full.txt"),
    }


def _train_variant(
    name: str,
    data_yaml: Path,
    cfg: YOLOTrainConfig,
    logs_dir: Path,
    ckpt_dir: Path,
) -> Tuple[Path, float, float, float]:
    """Train one YOLO variant and return (best_ckpt_path, train_sec, map50, map50_95)."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = YOLO(cfg.model_weights)
    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml),
        epochs=cfg.epochs,
        patience=cfg.patience,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        seed=cfg.seed,
        deterministic=True,
        fliplr=cfg.fliplr,
        degrees=cfg.degrees,
        hsv_h=cfg.hsv_h,
        hsv_s=cfg.hsv_s,
        hsv_v=cfg.hsv_v,
        scale=cfg.scale,
        mosaic=cfg.mosaic,
        mixup=cfg.mixup,
        amp=True,
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(logs_dir),
        name=name,
        exist_ok=True,
        verbose=False,
    )
    train_sec = time.perf_counter() - t0
    src_best = logs_dir / name / "weights" / "best.pt"
    dst_best = ckpt_dir / f"{name}_best.pt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_best, dst_best)

    best_model = YOLO(str(dst_best))
    val_metrics = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=cfg.imgsz,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )
    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)
    return dst_best, train_sec, map50, map50_95


def _render_yolo_vs_owlv2(
    test_paths: List[Path],
    test_gt: Dict[str, List[Dict[str, Any]]],
    yolo_preds: Dict[str, List[Dict[str, Any]]],
    owl_preds_csv: Path,
    fig_dir: Path,
) -> None:
    """Render side-by-side comparison of OWLv2 (Task 11) vs YOLO (Task 12) on 6 Test images."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    owl_df = pd.read_csv(owl_preds_csv) if owl_preds_csv.is_file() else pd.DataFrame()
    owl_by_img: Dict[str, List[Dict[str, Any]]] = {}
    for _, r in owl_df.iterrows():
        b = tuple(float(x.strip()) for x in str(r["bbox_xyxy"]).strip("()[]").split(","))
        owl_by_img.setdefault(str(r["filename"]), []).append(
            {"brand": str(r["brand"]), "bbox_xyxy": b, "score": float(r["score"])}
        )

    # Pick diverse test cases: small Casio/Roland, Bosendorfer15, Yamaha4, Kawai1, and 1 negative
    targets = [
        "bosendorfer15_clean.jpg",
        "casio11_clean.jpg",
        "roland20_clean.jpg",
        "yamaha4_clean.jpg",
        "kawai1_clean.jpg",
        "fazioli08_clean.jpg",
    ]
    path_map = {p.name: p for p in test_paths}
    chosen = [path_map[t] for t in targets if t in path_map][:6]

    for idx, img_path in enumerate(chosen, start=1):
        fn = img_path.name
        bgr = read_image_bgr_unicode(img_path)
        base_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gts = test_gt.get(fn, [])

        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        for ax, label, p_map in (
            (axes[0], "OWLv2 Task 11", owl_by_img),
            (axes[1], "YOLO Task 12", yolo_preds),
        ):
            vis = base_rgb.copy()
            for g in gts:
                x1, y1, x2, y2 = [int(round(v)) for v in g["bbox_xyxy"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 3)
                cv2.putText(vis, f"GT:{g['brand']}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
            for p in p_map.get(fn, []):
                x1, y1, x2, y2 = [int(round(v)) for v in p["bbox_xyxy"]]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 40, 40), 2)
                cv2.putText(vis, f"{p['brand']} {p['score']:.2f}", (x1, min(vis.shape[0] - 8, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 40, 40), 2)
            ax.imshow(vis)
            ax.set_title(f"{label} — {fn} (preds={len(p_map.get(fn, []))})", fontsize=9.5)
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(fig_dir / f"yolo_vs_owlv2_{idx:02d}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def main() -> int:
    """Execute Task 12 data audit, YOLO variants, Val selection, and single Test eval."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    out_dir: Path = args.output_dir
    for sub in ("data_audit", "manifests", "checkpoints", "training_logs", "predictions", "tables", "figures"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    ds_cfg = load_dataset_config(args.dataset_config)
    with args.experiment_config.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    brands_map = {int(k): str(v) for k, v in ds_cfg["brands"].items()}
    brands = [brands_map[i] for i in sorted(brands_map)]
    excluded = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))

    prep = _prepare_audit_and_manifests(PROJECT_ROOT, ds_cfg, brands_map, excluded, out_dir)

    variants = [
        ("yolo_a_640_full", prep["full_yaml"], YOLOTrainConfig(imgsz=640, batch=16, epochs=60, patience=15)),
        ("yolo_b_1024_full", prep["full_yaml"], YOLOTrainConfig(imgsz=1024, batch=8, epochs=60, patience=15)),
        ("yolo_c_640_real", prep["real_yaml"], YOLOTrainConfig(imgsz=640, batch=16, epochs=60, patience=15)),
    ]

    val_rows: List[Dict[str, Any]] = []
    trained_info: Dict[str, Dict[str, Any]] = {}
    device_arg = 0 if torch.cuda.is_available() else "cpu"

    for vname, data_y, ycfg in variants:
        logging.info("Training %s (imgsz=%d, batch=%d)...", vname, ycfg.imgsz, ycfg.batch)
        ckpt_path, train_sec, map50, map50_95 = _train_variant(
            vname, data_y, ycfg, out_dir / "training_logs", out_dir / "checkpoints"
        )
        trained_info[vname] = {
            "ckpt_path": ckpt_path,
            "cfg": ycfg,
            "data_yaml": data_y,
            "train_sec": round(train_sec, 2),
            "val_map50": round(map50, 4),
            "val_map50_95": round(map50_95, 4),
            "ckpt_sha256": file_sha256(ckpt_path),
        }

        model = YOLO(str(ckpt_path))
        raw_val_preds, val_lat = predict_yolo_images(
            model, prep["val_paths"], brands, imgsz=ycfg.imgsz, conf_threshold=min(CONF_GRID), device=device_arg
        )
        for conf_t in CONF_GRID:
            filtered = {
                fn: [p for p in plist if p["score"] >= conf_t]
                for fn, plist in raw_val_preds.items()
            }
            _, sum_v = evaluate_detections_one_to_one(filtered, prep["val_gt"], brands, iou_threshold=0.5)
            val_rows.append(
                {
                    "variant": vname,
                    "imgsz": ycfg.imgsz,
                    "conf_threshold": conf_t,
                    "val_map50": round(map50, 4),
                    "val_map50_95": round(map50_95, 4),
                    "mean_val_ms": round(float(np.mean(val_lat)), 2),
                    **sum_v,
                }
            )

    val_df = pd.DataFrame(val_rows).sort_values(
        by=["macro_f1", "micro_f1", "macro_precision"], ascending=False
    )
    val_df.to_csv(out_dir / "tables" / "validation_selection.csv", index=False)

    best_row = val_df.iloc[0]
    best_variant = str(best_row["variant"])
    best_conf = float(best_row["conf_threshold"])
    best_info = trained_info[best_variant]
    best_cfg: YOLOTrainConfig = best_info["cfg"]
    logging.info("Frozen YOLO config: variant=%s, conf=%.2f, val_macro_f1=%.4f", best_variant, best_conf, float(best_row["macro_f1"]))

    # Freeze configuration to configs/yolo_task12.yaml
    frozen_yaml = {
        "framework": f"ultralytics=={ultralytics.__version__}",
        "pretrained_weights": best_cfg.model_weights,
        "selected_variant": best_variant,
        "checkpoint_path": str(best_info["ckpt_path"]),
        "checkpoint_sha256": best_info["ckpt_sha256"],
        "dataset_manifest_sha256": prep["manifest_sha256"],
        "imgsz": best_cfg.imgsz,
        "conf_threshold": best_conf,
        "iou_nms": 0.45,
        "seed": best_cfg.seed,
        "classes": {int(k): str(v) for k, v in sorted(brands_map.items())},
        "validation_metrics": {
            "macro_f1": float(best_row["macro_f1"]),
            "micro_f1": float(best_row["micro_f1"]),
            "val_map50": best_info["val_map50"],
            "val_map50_95": best_info["val_map50_95"],
        },
    }
    (PROJECT_ROOT / "configs" / "yolo_task12.yaml").write_text(
        yaml.safe_dump(frozen_yaml, sort_keys=False), encoding="utf-8"
    )

    # Single Held-Out Test Evaluation
    best_model = YOLO(str(best_info["ckpt_path"]))
    test_metrics_native = best_model.val(
        data=str(best_info["data_yaml"]),
        split="test",
        imgsz=best_cfg.imgsz,
        conf=best_conf,
        iou=0.45,
        device=device_arg,
        verbose=False,
    )
    test_map50 = round(float(test_metrics_native.box.map50), 4)
    test_map50_95 = round(float(test_metrics_native.box.map), 4)

    test_preds, test_lat = predict_yolo_images(
        best_model, prep["test_paths"], brands, imgsz=best_cfg.imgsz, conf_threshold=best_conf, device=device_arg
    )
    pred_flat = [{"filename": fn, **p} for fn, plist in sorted(test_preds.items()) for p in plist]
    pd.DataFrame(pred_flat).to_csv(out_dir / "predictions" / "test_predictions_yolo.csv", index=False)

    pb_test, sum_test = evaluate_detections_one_to_one(test_preds, prep["test_gt"], brands, iou_threshold=0.5)
    pb_test.to_csv(out_dir / "tables" / "test_per_brand_yolo.csv", index=False)

    neg_files = [fn for fn, gts in prep["test_gt"].items() if not gts]
    neg_fp = sum(len(test_preds.get(fn, [])) for fn in neg_files)
    rt_sum = summarize_runtime_series(pd.Series(test_lat), f"YOLO ({best_variant})", "inference")

    # Consolidated Comparison Table
    t07 = pd.read_csv(PROJECT_ROOT / "outputs" / "experiments" / "task07" / "tables" / "detection_comparison.csv")
    t11 = pd.read_csv(PROJECT_ROOT / "outputs" / "experiments" / "task11_owlv2_optimization" / "tables" / "test_comparison_task09_vs_task11.csv")
    comp_rows = [
        {"method": "ORB Full Image (Task 05)", "input": "Full scene", "micro_precision": 0.0, "micro_recall": 0.0, "micro_f1": 0.0, "macro_f1": 0.0, "mAP50": "N/A", "mean_ms": 43.41},
        {"method": "Backprojection + ORB (Task 06, PROVISIONAL)", "input": "Full scene / ROI", "micro_precision": 0.0, "micro_recall": 0.0, "micro_f1": 0.0, "macro_f1": 0.0, "mAP50": "N/A", "mean_ms": 494.61},
        {"method": "OWLv2 Zero-Shot (Task 09)", "input": "Full scene", "micro_precision": float(t11.iloc[0]["micro_precision"]), "micro_recall": float(t11.iloc[0]["micro_recall"]), "micro_f1": float(t11.iloc[0]["micro_f1"]), "macro_f1": float(t11.iloc[0]["macro_f1"]), "mAP50": "N/A", "mean_ms": float(t11.iloc[0]["mean_ms"])},
        {"method": "OWLv2 Optimized (Task 11)", "input": "Full scene", "micro_precision": float(t11.iloc[1]["micro_precision"]), "micro_recall": float(t11.iloc[1]["micro_recall"]), "micro_f1": float(t11.iloc[1]["micro_f1"]), "macro_f1": float(t11.iloc[1]["macro_f1"]), "mAP50": "N/A", "mean_ms": float(t11.iloc[1]["mean_ms"])},
        {"method": f"Supervised YOLO ({best_variant})", "input": "Full scene", "micro_precision": sum_test["micro_precision"], "micro_recall": sum_test["micro_recall"], "micro_f1": sum_test["micro_f1"], "macro_f1": sum_test["macro_f1"], "mAP50": test_map50, "mean_ms": rt_sum["mean_ms"]},
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "tables" / "cross_method_comparison.csv", index=False)
    pd.DataFrame([rt_sum]).to_csv(out_dir / "tables" / "inference_runtime.csv", index=False)

    _render_yolo_vs_owlv2(
        prep["test_paths"],
        prep["test_gt"],
        test_preds,
        PROJECT_ROOT / "outputs" / "experiments" / "task11_owlv2_optimization" / "predictions" / "test_predictions_task11.csv",
        out_dir / "figures",
    )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    report_lines = [
        "# SSPiano — Task 12: Supervised YOLO Logo Detection Report",
        "",
        f"- **Framework & Model**: `ultralytics=={ultralytics.__version__}` (`{best_cfg.model_weights}`) | **GPU**: `{gpu_name}`",
        f"- **Frozen Config**: `variant={best_variant}`, `imgsz={best_cfg.imgsz}`, `conf={best_conf}`, `iou_nms=0.45`, `seed={best_cfg.seed}`",
        f"- **Held-Out Test Set**: `46` valid images (`38` GT boxes, `8` valid negatives; `negative_058.jpg` excluded) | Negative FPs: `{neg_fp}`",
        f"- **Native YOLO Test Metrics**: `mAP50={test_map50}`, `mAP50-95={test_map50_95}`",
        "",
        "## 1. Validation Model Selection (Best per Variant)",
        "",
        _df_to_markdown(val_df.groupby("variant", as_index=False).first().sort_values("macro_f1", ascending=False)),
        "",
        "## 2. Cross-Method Full-Scene Detection Comparison (Held-Out Test)",
        "",
        _df_to_markdown(comp_df),
        "",
        "## 3. Per-Brand Held-Out Test Metrics (YOLO)",
        "",
        _df_to_markdown(pb_test),
        "",
    ]
    (out_dir / "task12_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 12. Report saved to %s", out_dir / "task12_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
