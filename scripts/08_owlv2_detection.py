"""CLI entry point for Task 09: Open-Vocabulary Logo Detection (OWLv2)."""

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
import pandas as pd
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox
from sspiano.evaluation.detection_metrics import evaluate_detections_one_to_one
from sspiano.evaluation.runtime import summarize_runtime_series
from sspiano.models.owlv2_detector import (
    DEFAULT_MODEL_ID,
    filter_and_nms_owlv2,
    load_owlv2,
    predict_owlv2_raw,
)

PROMPT_SETS: Dict[str, List[str]] = {
    "simple_logo": [
        "Yamaha logo",
        "Roland logo",
        "Kawai logo",
        "Casio logo",
        "Bosendorfer logo",
        "Fazioli logo",
    ],
    "piano_logo": [
        "Yamaha piano logo",
        "Roland piano manufacturer logo",
        "Kawai piano logo",
        "Casio brand logo on a piano",
        "Bosendorfer piano logo",
        "Fazioli piano manufacturer logo",
    ],
    "photo_wordmark": [
        "a photo of a Yamaha brand logo",
        "a photo of a Roland brand logo",
        "a photo of a Kawai brand logo",
        "a photo of a Casio brand logo",
        "a photo of a Bosendorfer brand logo",
        "a photo of a Fazioli brand logo",
    ],
}

THRESHOLD_GRID = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Task 09 OWLv2 Zero-Shot Logo Detection (Val prompt tuning + Test eval)."
    )
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--experiment-config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "experiments" / "task09")
    return parser.parse_args()


def _load_split_scenes(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    split: str,
    brands_map: Dict[int, str],
    excluded_files: set[str],
) -> List[Dict[str, Any]]:
    """Load PIL RGB images, GT boxes, and source_type for a split."""
    dataset_root = (project_root / ds_cfg["dataset"]["root"]).resolve()
    ann_df = pd.read_csv(
        dataset_root / ds_cfg["dataset"]["metadata"]["annotation_report"],
        keep_default_na=False,
    )
    stype_map = {str(r["filename"]).strip(): str(r["source_type"]).strip() for _, r in ann_df.iterrows()}
    img_dir = dataset_root / ds_cfg["dataset"][f"{split}_images"]
    lbl_dir = dataset_root / ds_cfg["dataset"][f"{split}_labels"]

    scenes: List[Dict[str, Any]] = []
    for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
        if img_path.name in excluded_files:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        img_w, img_h = rgb.size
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
                "path": img_path,
                "pil_rgb": rgb,
                "source_type": stype,
                "is_real_photo": stype in ("real_photo_cleaned", "real_photo_web", "real_photo"),
                "is_negative": len(gt_list) == 0,
                "gt_list": gt_list,
            }
        )
    return scenes


def _render_detection_examples(
    scenes: List[Dict[str, Any]],
    preds_by_img: Dict[str, List[Dict[str, Any]]],
    fig_dir: Path,
) -> None:
    """Render at least 5 representative Test examples (TPs, FPs, and missed detections)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    pos_with_preds = [s for s in scenes if not s["is_negative"] and preds_by_img.get(s["filename"])]
    pos_missed = [s for s in scenes if not s["is_negative"] and not preds_by_img.get(s["filename"])]
    neg_fp = [s for s in scenes if s["is_negative"] and preds_by_img.get(s["filename"])]

    selected: List[Dict[str, Any]] = []
    for pool in (pos_with_preds[:3], pos_missed[:2], neg_fp[:1]):
        for s in pool:
            if s not in selected:
                selected.append(s)
    for s in scenes:
        if len(selected) >= 6:
            break
        if s not in selected:
            selected.append(s)

    for idx, sc in enumerate(selected[:6], start=1):
        bgr = read_image_bgr_unicode(sc["path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
        for gt in sc["gt_list"]:
            x1, y1, x2, y2 = [int(round(v)) for v in gt["bbox_xyxy"]]
            cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 220, 0), 3)
            cv2.putText(rgb, f"GT:{gt['brand']}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
        for pr in preds_by_img.get(sc["filename"], []):
            x1, y1, x2, y2 = [int(round(v)) for v in pr["bbox_xyxy"]]
            cv2.rectangle(rgb, (x1, y1), (x2, y2), (255, 50, 50), 2)
            cv2.putText(
                rgb,
                f"{pr['brand']} {pr['score']:.2f}",
                (x1, min(rgb.shape[0] - 8, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 50, 50),
                2,
            )

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(rgb)
        ax.set_title(
            f"OWLv2 Example {idx:02d}: {sc['filename']} "
            f"(GT={len(sc['gt_list'])}, Pred={len(preds_by_img.get(sc['filename'], []))})",
            fontsize=9.5,
        )
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / f"owlv2_example_{idx:02d}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def main() -> int:
    """Execute Task 09 OWLv2 Validation tuning and frozen Test evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    out_dir: Path = args.output_dir
    for sub in ("model", "prompts", "predictions", "tables", "figures"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    ds_cfg = load_dataset_config(args.dataset_config)
    with args.experiment_config.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    brands_map = {int(k): str(v) for k, v in ds_cfg["brands"].items()}
    brands = [brands_map[i] for i in sorted(brands_map)]
    excluded = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    processor, model, device, init_ms = load_owlv2(DEFAULT_MODEL_ID)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    logging.info("Loaded %s on %s in %.1f ms", DEFAULT_MODEL_ID, gpu_name, init_ms)

    # Validation prompt & threshold tuning (NEVER touch Test here)
    val_scenes = _load_split_scenes(PROJECT_ROOT, ds_cfg, "val", brands_map, excluded)
    val_gt = {s["filename"]: s["gt_list"] for s in val_scenes}

    prompt_rows: List[Dict[str, Any]] = []
    for pset_name, prompts in PROMPT_SETS.items():
        raw_val_cache: Dict[str, List[Dict[str, object]]] = {}
        for sc in val_scenes:
            raw_preds, _ = predict_owlv2_raw(
                sc["pil_rgb"], prompts, processor, model, device, min_score=min(THRESHOLD_GRID)
            )
            raw_val_cache[sc["filename"]] = raw_preds

        for th in THRESHOLD_GRID:
            preds_val = {
                fn: filter_and_nms_owlv2(raw_p, brands, score_threshold=th, nms_iou_threshold=0.45)
                for fn, raw_p in raw_val_cache.items()
            }
            _, sum_val = evaluate_detections_one_to_one(preds_val, val_gt, brands, iou_threshold=0.5)
            num_dets = sum(len(v) for v in preds_val.values())
            prompt_rows.append(
                {
                    "prompt_set": pset_name,
                    "prompts": " | ".join(prompts),
                    "score_threshold": th,
                    "num_detections": num_dets,
                    **sum_val,
                }
            )

    prompt_df = pd.DataFrame(prompt_rows).sort_values(
        by=["macro_f1", "micro_f1", "macro_recall"], ascending=False
    )
    prompt_df.to_csv(out_dir / "prompts" / "prompt_validation.csv", index=False)

    best = prompt_df.iloc[0]
    frozen_pset = str(best["prompt_set"])
    frozen_prompts = PROMPT_SETS[frozen_pset]
    frozen_thresh = float(best["score_threshold"])
    logging.info("Frozen Val OWLv2 config: prompt_set=%s, threshold=%.2f (val_macro_f1=%.4f)", frozen_pset, frozen_thresh, float(best["macro_f1"]))

    # Frozen Test Evaluation
    test_scenes = _load_split_scenes(PROJECT_ROOT, ds_cfg, "test", brands_map, excluded)
    preds_test: Dict[str, List[Dict[str, Any]]] = {}
    runtime_rows: List[Dict[str, Any]] = []

    for sc in test_scenes:
        raw_p, infer_ms = predict_owlv2_raw(
            sc["pil_rgb"], frozen_prompts, processor, model, device, min_score=frozen_thresh
        )
        kept = filter_and_nms_owlv2(raw_p, brands, score_threshold=frozen_thresh, nms_iou_threshold=0.45)
        preds_test[sc["filename"]] = kept
        runtime_rows.append({"filename": sc["filename"], "inference_ms": round(infer_ms, 3)})

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else 0.0
    )
    pd.DataFrame(
        [
            {
                "model_id": DEFAULT_MODEL_ID,
                "device": str(device),
                "gpu_name": gpu_name,
                "init_ms": round(init_ms, 2),
                "peak_vram_mb": peak_vram_mb,
                "frozen_prompt_set": frozen_pset,
                "frozen_threshold": frozen_thresh,
            }
        ]
    ).to_csv(out_dir / "model" / "model_info.csv", index=False)

    pred_flat = [
        {"filename": fn, **p}
        for fn, plist in sorted(preds_test.items())
        for p in plist
    ]
    pd.DataFrame(pred_flat).to_csv(out_dir / "predictions" / "test_predictions.csv", index=False)

    gt_all = {s["filename"]: s["gt_list"] for s in test_scenes}
    gt_real = {s["filename"]: s["gt_list"] for s in test_scenes if s["is_real_photo"]}
    gt_aug = {s["filename"]: s["gt_list"] for s in test_scenes if not s["is_real_photo"]}

    pb_all, sum_all = evaluate_detections_one_to_one(preds_test, gt_all, brands, iou_threshold=0.5)
    pb_real, sum_real = evaluate_detections_one_to_one(
        {k: preds_test.get(k, []) for k in gt_real}, gt_real, brands, iou_threshold=0.5
    )
    pb_aug, sum_aug = evaluate_detections_one_to_one(
        {k: preds_test.get(k, []) for k in gt_aug}, gt_aug, brands, iou_threshold=0.5
    )

    overall_df = pd.DataFrame(
        [
            {"subset": "all_test", **sum_all},
            {"subset": "real_only", **sum_real},
            {"subset": "aug_ai_supplementary", **sum_aug},
        ]
    )
    overall_df.to_csv(out_dir / "tables" / "overall_detection_metrics.csv", index=False)

    pb_all["subset"] = "all_test"
    pb_real["subset"] = "real_only"
    pb_aug["subset"] = "aug_ai_supplementary"
    pd.concat([pb_all, pb_real, pb_aug], ignore_index=True).to_csv(
        out_dir / "tables" / "per_brand_metrics.csv", index=False
    )

    rt_df = pd.DataFrame([summarize_runtime_series(pd.Series([r["inference_ms"] for r in runtime_rows]), "OWLv2", "inference")])
    rt_df.to_csv(out_dir / "tables" / "inference_runtime.csv", index=False)

    _render_detection_examples(test_scenes, preds_test, out_dir / "figures")

    report_lines = [
        "# SSPiano — Task 09: Open-Vocabulary Zero-Shot Logo Detection Report (OWLv2)",
        "",
        f"- **Model**: `{DEFAULT_MODEL_ID}` (official pretrained HuggingFace weights, no fine-tuning)",
        f"- **Hardware**: `{device}` ({gpu_name}) | **Peak VRAM**: `{peak_vram_mb} MiB` | **Model Init**: `{init_ms:.1f} ms`",
        f"- **Frozen Validation Config**: `prompt_set={frozen_pset}`, `score_threshold={frozen_thresh}`, `nms_iou=0.45`",
        f"- **Prompts**: `{' | '.join(frozen_prompts)}`",
        "",
        "## 1. Overall Test Detection Metrics (46 Valid Test Images, 38 GT Boxes)",
        "",
        _df_to_markdown(overall_df),
        "",
        "## 2. Per-Brand Test Metrics (All Test)",
        "",
        _df_to_markdown(pb_all),
        "",
        "## 3. Inference Runtime (ms per image)",
        "",
        _df_to_markdown(rt_df),
        "",
        "## 4. Top 6 Validation Prompt Configurations",
        "",
        _df_to_markdown(prompt_df.head(6)[["prompt_set", "score_threshold", "num_detections", "total_tp", "total_fp", "macro_precision", "macro_recall", "macro_f1"]]),
        "",
    ]
    (out_dir / "task09_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 09. Report saved to %s", out_dir / "task09_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
