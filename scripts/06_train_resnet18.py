"""CLI entry point for Task 08: ResNet18 Supplementary Classification Experiment."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.logo_cropper import _crop_from_yolo, _save_image_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file
from sspiano.evaluation.classification_metrics import compute_classification_metrics
from sspiano.models.resnet18_classifier import (
    LogoCropDataset,
    ResNet18Config,
    build_resnet18,
    build_transforms,
    count_parameters,
    measure_model_inference_ms,
    set_deterministic_seed,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train & evaluate ResNet18 on GT logo crops (Task 08)."
    )
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--experiment-config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "experiments" / "task08")
    return parser.parse_args()


def _extract_all_split_crops(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    brands_map: Dict[int, str],
    excluded: set[str],
    crops_root: Path,
) -> pd.DataFrame:
    """Extract GT logo crops for train, val, and test preserving split & source_type."""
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
    sgroup_map = {str(r["filename"]).strip(): str(r.get("source_group", "")).strip() for _, r in ai_df.iterrows()}

    rows: List[Dict[str, Any]] = []
    for split in ("train", "val", "test"):
        img_dir = dataset_root / ds_cfg["dataset"][f"{split}_images"]
        lbl_dir = dataset_root / ds_cfg["dataset"][f"{split}_labels"]
        split_crop_dir = crops_root / split
        split_crop_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
            fname = img_path.name
            if fname in excluded:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            boxes = parse_yolo_label_file(lbl_path)
            if not boxes:
                continue

            bgr = read_image_bgr_unicode(img_path)
            stype = stype_map.get(fname, "unknown")
            sgroup = sgroup_map.get(fname, "")

            for box_idx, b in enumerate(boxes):
                if b.class_id not in brands_map:
                    continue
                crop_bgr, _ = _crop_from_yolo(bgr, b.x_center, b.y_center, b.width, b.height)
                ch, cw = crop_bgr.shape[:2]
                if cw < 4 or ch < 4:
                    continue
                crop_path = split_crop_dir / f"{img_path.stem}_box{box_idx}.png"
                _save_image_unicode(crop_path, crop_bgr)

                rows.append(
                    {
                        "crop_id": f"{img_path.stem}_box{box_idx}",
                        "filename": fname,
                        "split": split,
                        "class_id": int(b.class_id),
                        "brand": brands_map[b.class_id],
                        "source_type": stype,
                        "source_group": sgroup,
                        "is_real_photo": stype in ("real_photo_cleaned", "real_photo_web"),
                        "crop_width": cw,
                        "crop_height": ch,
                        "crop_path": str(crop_path),
                    }
                )

    df = pd.DataFrame(rows)
    # Verify zero split leakage across filenames and non-empty source_groups
    tr_f = set(df[df["split"] == "train"]["filename"])
    va_f = set(df[df["split"] == "val"]["filename"])
    te_f = set(df[df["split"] == "test"]["filename"])
    assert not (tr_f & va_f) and not (tr_f & te_f) and not (va_f & te_f), "Filename split leakage!"
    for sg, grp in df[df["source_group"] != ""].groupby("source_group"):
        assert grp["split"].nunique() == 1, f"source_group leakage for {sg}"
    return df


@torch.no_grad()
def _eval_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, List[int], List[int]]:
    """Evaluate loss, y_true, y_pred on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_n = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        total_n += y.size(0)
        preds = logits.argmax(dim=1)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    return (total_loss / max(1, total_n)), y_true, y_pred


def _plot_training_curves(hist_df: pd.DataFrame, title: str, out_path: Path) -> None:
    """Plot Train/Val loss and Val Macro F1 curves."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(hist_df["epoch"], hist_df["train_acc"], label="Train Acc")
    axes[1].plot(hist_df["epoch"], hist_df["val_acc"], label="Val Acc")
    axes[1].plot(hist_df["epoch"], hist_df["val_macro_f1"], label="Val Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Accuracy & Macro F1")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(cm_df: pd.DataFrame, title: str, out_path: Path) -> None:
    """Render confusion matrix heatmap."""
    mat = cm_df.to_numpy()
    brands = list(cm_df.columns)
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(brands)))
    ax.set_yticks(range(len(brands)))
    ax.set_xticklabels(brands, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(brands, fontsize=9)
    ax.set_xlabel("Predicted Brand")
    ax.set_ylabel("Ground Truth Brand")
    thresh = mat.max() / 2.0 if mat.size else 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j, i, str(mat[i, j]),
                ha="center", va="center",
                color="white" if mat[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _run_experiment(
    exp_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    brands: List[str],
    cfg: ResNet18Config,
    device: torch.device,
    exp_dir: Path,
    ckpt_copy_path: Path,
) -> Dict[str, Any]:
    """Train ResNet18 on train_df, select best checkpoint on val_df, evaluate test_df."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    set_deterministic_seed(cfg.random_seed)
    train_tf, eval_tf = build_transforms(cfg.image_size)

    train_ds = LogoCropDataset(train_df.to_dict(orient="records"), train_tf)
    val_ds = LogoCropDataset(val_df.to_dict(orient="records"), eval_tf)
    test_ds = LogoCropDataset(test_df.to_dict(orient="records"), eval_tf)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = build_resnet18(num_classes=cfg.num_classes, pretrained=True).to(device)
    total_params, trainable_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_ckpt_path = exp_dir / "resnet18_best.pth"
    history_rows: List[Dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * y.size(0)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += y.size(0)

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)

        val_loss, vy_true, vy_pred = _eval_loader(model, val_loader, criterion, device)
        _, _, val_sum = compute_classification_metrics(vy_true, vy_pred, brands)

        history_rows.append(
            {
                "experiment": exp_name,
                "epoch": epoch,
                "train_loss": round(tr_loss, 4),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": val_sum["accuracy"],
                "val_macro_f1": val_sum["macro_f1"],
            }
        )

        improved = (val_sum["macro_f1"] > best_f1) or (
            val_sum["macro_f1"] == best_f1 and val_loss < best_val_loss
        )
        if improved:
            best_f1 = val_sum["macro_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_ckpt_path)
            ckpt_copy_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_copy_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                logging.info("[%s] Early stopping at epoch %d (best epoch %d)", exp_name, epoch, best_epoch)
                break

    hist_df = pd.DataFrame(history_rows)
    hist_df.to_csv(exp_dir / "training_history.csv", index=False)
    _plot_training_curves(hist_df, f"ResNet18 Training Curves ({exp_name})", exp_dir / "training_curves.png")

    # Load best Validation checkpoint for Test evaluation
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    _, ty_true, ty_pred = _eval_loader(model, test_loader, criterion, device)
    pb_df, cm_df, test_sum = compute_classification_metrics(ty_true, ty_pred, brands)
    pb_df["experiment"] = exp_name
    pb_df["subset"] = "all_test"

    pb_df.to_csv(exp_dir / "per_brand_metrics.csv", index=False)
    cm_df.to_csv(exp_dir / "confusion_matrix.csv")
    _plot_confusion_matrix(cm_df, f"ResNet18 Test Confusion Matrix ({exp_name})", exp_dir / "confusion_matrix.png")

    # Separate real-only vs aug/AI breakdown on Test if full_data
    subset_summaries: List[Dict[str, Any]] = [
        {
            "experiment": exp_name,
            "test_subset": "all_test",
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            **test_sum,
        }
    ]
    if exp_name == "full_data":
        for sub_name, mask in (
            ("real_only", test_df["is_real_photo"] == True),  # noqa: E712
            ("aug_ai_supplementary", test_df["is_real_photo"] == False),  # noqa: E712
        ):
            sub_indices = [i for i, m in enumerate(mask.tolist()) if m]
            sub_true = [ty_true[i] for i in sub_indices]
            sub_pred = [ty_pred[i] for i in sub_indices]
            _, _, s_sum = compute_classification_metrics(sub_true, sub_pred, brands)
            subset_summaries.append(
                {
                    "experiment": exp_name,
                    "test_subset": sub_name,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_f1,
                    **s_sum,
                }
            )

    # Model-only inference time per crop on GPU & CPU
    preloaded_tensors = [test_ds[i][0] for i in range(len(test_ds))]
    cpu_ms = measure_model_inference_ms(model, preloaded_tensors, torch.device("cpu"))
    gpu_ms = (
        measure_model_inference_ms(model, preloaded_tensors, device)
        if device.type == "cuda"
        else np.nan
    )

    return {
        "exp_name": exp_name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "hist_df": hist_df,
        "pb_df": pb_df,
        "cm_df": cm_df,
        "subset_summaries": subset_summaries,
        "cpu_ms": round(cpu_ms, 3),
        "gpu_ms": round(gpu_ms, 3) if not np.isnan(gpu_ms) else np.nan,
    }


def main() -> int:
    """Execute Task 08 Experiment A (real_only) and Experiment B (full_data)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    out_dir: Path = args.output_dir
    tables_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    ckpt_dir = out_dir / "checkpoints"
    tables_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = load_dataset_config(args.dataset_config)
    with args.experiment_config.open("r", encoding="utf-8") as f:
        exp_cfg = yaml.safe_load(f)

    brands_map = {int(k): str(v) for k, v in ds_cfg["brands"].items()}
    brands = [brands_map[i] for i in sorted(brands_map)]
    excluded = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))

    crops_df = _extract_all_split_crops(
        PROJECT_ROOT, ds_cfg, brands_map, excluded, out_dir / "crops"
    )
    crop_counts = (
        crops_df.groupby(["split", "brand", "is_real_photo"], as_index=False)
        .size()
        .rename(columns={"size": "crop_count"})
    )
    crop_counts.to_csv(tables_dir / "crop_counts.csv", index=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    logging.info("Using device: %s (%s)", device, gpu_name)

    cfg = ResNet18Config(random_seed=int(exp_cfg["experiment"]["random_seed"]))

    # Experiment A: Real-Only
    real_df = crops_df[crops_df["is_real_photo"] == True]  # noqa: E712
    res_a = _run_experiment(
        "real_only",
        real_df[real_df["split"] == "train"],
        real_df[real_df["split"] == "val"],
        real_df[real_df["split"] == "test"],
        brands,
        cfg,
        device,
        out_dir / "real_only",
        ckpt_dir / "resnet18_real_only_best.pth",
    )

    # Experiment B: Full-Data Supplementary
    res_b = _run_experiment(
        "full_data",
        crops_df[crops_df["split"] == "train"],
        crops_df[crops_df["split"] == "val"],
        crops_df[crops_df["split"] == "test"],
        brands,
        cfg,
        device,
        out_dir / "full_data",
        ckpt_dir / "resnet18_full_data_best.pth",
    )

    # Consolidate tables & top-level figures
    metrics_df = pd.DataFrame(res_a["subset_summaries"] + res_b["subset_summaries"])
    metrics_df.to_csv(tables_dir / "resnet18_metrics.csv", index=False)
    pd.concat([res_a["pb_df"], res_b["pb_df"]], ignore_index=True).to_csv(
        tables_dir / "per_brand_metrics.csv", index=False
    )
    res_a["cm_df"].to_csv(tables_dir / "confusion_matrix.csv")
    pd.concat([res_a["hist_df"], res_b["hist_df"]], ignore_index=True).to_csv(
        tables_dir / "training_history.csv", index=False
    )
    rt_df = pd.DataFrame(
        [
            {"experiment": "real_only", "gpu_name": gpu_name, "gpu_ms_per_crop": res_a["gpu_ms"], "cpu_ms_per_crop": res_a["cpu_ms"], "total_params": res_a["total_params"]},
            {"experiment": "full_data", "gpu_name": gpu_name, "gpu_ms_per_crop": res_b["gpu_ms"], "cpu_ms_per_crop": res_b["cpu_ms"], "total_params": res_b["total_params"]},
        ]
    )
    rt_df.to_csv(tables_dir / "inference_runtime.csv", index=False)

    _plot_confusion_matrix(res_a["cm_df"], "ResNet18 Test Confusion Matrix (Primary: Real-Only)", fig_dir / "confusion_matrix.png")
    _plot_training_curves(res_a["hist_df"], "ResNet18 Training Curves (Primary: Real-Only)", fig_dir / "training_curves.png")

    report_lines = [
        "# SSPiano — Task 08: ResNet18 Supplementary Classification Report",
        "",
        "> **Scope Note**: ResNet18 classifies pre-cropped Ground Truth logo regions. It is a supplementary classification experiment and is **NOT** an object detection or localization pipeline.",
        "",
        f"- **Device**: `{device}` ({gpu_name}) | **Parameters**: `{res_a['total_params']:,}`",
        "- **Data Leakage Check**: Verified disjoint filenames across Train/Val/Test and zero cross-split `source_group` leakage.",
        "",
        "## 1. Test Classification Summary (Real-Only vs Full-Data)",
        "",
        _df_to_markdown(metrics_df),
        "",
        "## 2. Per-Brand Test Metrics (Real-Only Primary)",
        "",
        _df_to_markdown(res_a["pb_df"]),
        "",
        "## 3. Per-Brand Test Metrics (Full-Data Supplementary)",
        "",
        _df_to_markdown(res_b["pb_df"]),
        "",
        "## 4. Model-Only Inference Latency (ms per crop)",
        "",
        _df_to_markdown(rt_df),
        "",
    ]
    (out_dir / "task08_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 08. Report saved to %s", out_dir / "task08_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
