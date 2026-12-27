"""CLI entry point for Task 03: Color Histogram & Bhattacharyya Analysis."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.color.bhattacharyya import compute_pairwise_brand_analysis
from sspiano.color.histogram import extract_hs_and_sv
from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.logo_cropper import extract_train_logo_crops, prepare_template_crops
from sspiano.visualization.plot_results import (
    plot_distance_heatmap,
    plot_histogram_examples,
    plot_hs_vs_sv_comparison,
    plot_intra_vs_inter_distribution,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Task 03 H-S / S-V Color Histogram & Bhattacharyya Analysis."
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
        "--template-selection",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "audit" / "v4" / "adjudication" / "template_selection.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task03",
    )
    return parser.parse_args()


def _extract_group_histograms(
    df: pd.DataFrame,
    hs_bins: tuple[int, int],
    sv_bins: tuple[int, int],
    normalization: str,
    hist_hs_dir: Path,
    hist_sv_dir: Path,
    prefix: str,
) -> List[Dict[str, Any]]:
    """Extract H-S and S-V histograms for each usable crop row and save .npy files."""
    hist_hs_dir.mkdir(parents=True, exist_ok=True)
    hist_sv_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        crop_path_str = str(row.get("crop_path", "")).strip()
        if not crop_path_str:
            continue
        crop_path = Path(crop_path_str)
        if not crop_path.is_file():
            continue
        bgr = read_image_bgr_unicode(crop_path)
        hs, sv = extract_hs_and_sv(
            bgr,
            hs_bins=hs_bins,
            sv_bins=sv_bins,
            input_color_space="BGR",
            normalization=normalization,
        )
        sample_id = str(row.get("crop_id", Path(row["filename"]).stem))
        np.save(hist_hs_dir / f"{prefix}_{sample_id}_hs.npy", hs)
        np.save(hist_sv_dir / f"{prefix}_{sample_id}_sv.npy", sv)
        records.append(
            {
                "sample_id": sample_id,
                "filename": row["filename"],
                "brand": row["brand"],
                "class_id": int(row["class_id"]),
                "hs": hs,
                "sv": sv,
            }
        )
    return records


def _mean_brand_histograms(
    samples: List[Dict[str, Any]],
    hist_key: str,
    brands: List[str],
) -> Dict[str, np.ndarray]:
    """Compute per-brand mean histogram for visualization."""
    out: Dict[str, np.ndarray] = {}
    for b in brands:
        arrs = [s[hist_key] for s in samples if s["brand"] == b]
        if arrs:
            out[b] = np.mean(arrs, axis=0)
    return out


def main() -> int:
    """Execute Task 03 end-to-end."""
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

    hist_cfg = exp_cfg["histogram"]
    hs_bins = (int(hist_cfg["hs_bins"][0]), int(hist_cfg["hs_bins"][1]))
    sv_bins = (int(hist_cfg["sv_bins"][0]), int(hist_cfg["sv_bins"][1]))
    norm_method = str(hist_cfg["normalization"])
    excluded_files = set(exp_cfg.get("exclusions", {}).get("pending_negatives", []))

    # Subtask 03.1: Template Preparation
    tpl_dir = out_dir / "templates"
    tpl_quality_df, tpl_selected_df, tpl_excluded_df = prepare_template_crops(
        project_root=PROJECT_ROOT,
        dataset_config_path=args.dataset_config,
        template_selection_csv=args.template_selection,
        output_dir=tpl_dir,
        primary_per_brand=3,
    )
    logging.info(
        "Subtask 03.1: %d unique templates (%d primary selected, %d duplicate excluded)",
        len(tpl_quality_df),
        len(tpl_selected_df),
        len(tpl_excluded_df),
    )

    # Subtask 03.2: Train Logo Crop Extraction
    crops_dir = out_dir / "train_crops"
    train_crops_df = extract_train_logo_crops(
        project_root=PROJECT_ROOT,
        dataset_config_path=args.dataset_config,
        output_dir=crops_dir,
        excluded_filenames=excluded_files,
    )
    real_train_df = train_crops_df[
        (train_crops_df["usable"] == True) & (train_crops_df["is_real_photo"] == True)  # noqa: E712
    ]
    aug_ai_train_df = train_crops_df[
        (train_crops_df["usable"] == True) & (train_crops_df["is_real_photo"] == False)  # noqa: E712
    ]
    logging.info(
        "Subtask 03.2: %d usable Train crops (%d real-photo, %d aug/AI)",
        int(train_crops_df["usable"].sum()),
        len(real_train_df),
        len(aug_ai_train_df),
    )

    # Subtask 03.3: Extract H-S and S-V Histograms
    hist_hs_dir = out_dir / "histograms" / "hs"
    hist_sv_dir = out_dir / "histograms" / "sv"

    tpl_samples = _extract_group_histograms(
        tpl_quality_df, hs_bins, sv_bins, norm_method, hist_hs_dir, hist_sv_dir, "tpl"
    )
    real_samples = _extract_group_histograms(
        real_train_df, hs_bins, sv_bins, norm_method, hist_hs_dir, hist_sv_dir, "real"
    )
    aug_ai_samples = _extract_group_histograms(
        aug_ai_train_df, hs_bins, sv_bins, norm_method, hist_hs_dir, hist_sv_dir, "augai"
    )

    # Subtask 03.4 & 03.5: Bhattacharyya Pairwise & Intra/Inter-Class Analysis
    groups = [
        ("real_train_crops", real_samples),
        ("unique_templates", tpl_samples),
        ("augmented_ai_train_crops", aug_ai_samples),
    ]

    hs_pairwise_list, sv_pairwise_list = [], []
    hs_intra_list, sv_intra_list = [], []
    hs_inter_list, sv_inter_list = [], []
    summary_rows: List[Dict[str, Any]] = []

    real_hs_intra_df = real_hs_inter_df = None
    real_sv_intra_df = real_sv_inter_df = None

    for gname, gsamples in groups:
        pw_hs, intra_hs, inter_hs, sum_hs = compute_pairwise_brand_analysis(
            gsamples, "hs", brands, gname, "HS"
        )
        pw_sv, intra_sv, inter_sv, sum_sv = compute_pairwise_brand_analysis(
            gsamples, "sv", brands, gname, "SV"
        )
        hs_pairwise_list.append(pw_hs)
        sv_pairwise_list.append(pw_sv)
        hs_intra_list.append(intra_hs)
        sv_intra_list.append(intra_sv)
        hs_inter_list.append(inter_hs)
        sv_inter_list.append(inter_sv)
        summary_rows.extend([sum_hs, sum_sv])

        if gname == "real_train_crops":
            real_hs_intra_df, real_hs_inter_df = intra_hs, inter_hs
            real_sv_intra_df, real_sv_inter_df = intra_sv, inter_sv

    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(hs_pairwise_list, ignore_index=True).to_csv(tables_dir / "hs_pairwise_distances.csv", index=False)
    pd.concat(sv_pairwise_list, ignore_index=True).to_csv(tables_dir / "sv_pairwise_distances.csv", index=False)
    pd.concat(hs_intra_list, ignore_index=True).to_csv(tables_dir / "hs_intra_class.csv", index=False)
    pd.concat(sv_intra_list, ignore_index=True).to_csv(tables_dir / "sv_intra_class.csv", index=False)
    pd.concat(hs_inter_list, ignore_index=True).to_csv(tables_dir / "hs_inter_class.csv", index=False)
    pd.concat(sv_inter_list, ignore_index=True).to_csv(tables_dir / "sv_inter_class.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(tables_dir / "color_separation_summary.csv", index=False)

    # Subtask 03.6 & 03.7: Figures (focused on primary Real Train crops)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_histogram_examples(
        _mean_brand_histograms(real_samples, "hs", brands),
        brands,
        "Mean H-S Histograms per Brand (Real Train Crops)",
        "Saturation (32 bins)",
        "Hue (30 bins)",
        fig_dir / "hs_histogram_examples.png",
    )
    plot_histogram_examples(
        _mean_brand_histograms(real_samples, "sv", brands),
        brands,
        "Mean S-V Histograms per Brand (Real Train Crops)",
        "Value (32 bins)",
        "Saturation (32 bins)",
        fig_dir / "sv_histogram_examples.png",
    )
    plot_distance_heatmap(
        real_hs_inter_df,
        real_hs_intra_df,
        brands,
        "H-S Mean Bhattacharyya Distance (Real Train Crops)",
        fig_dir / "hs_distance_heatmap.png",
    )
    plot_distance_heatmap(
        real_sv_inter_df,
        real_sv_intra_df,
        brands,
        "S-V Mean Bhattacharyya Distance (Real Train Crops)",
        fig_dir / "sv_distance_heatmap.png",
    )
    plot_intra_vs_inter_distribution(
        real_samples,
        "hs",
        brands,
        "Intra-Class vs Inter-Class H-S Bhattacharyya Distance (Real Train)",
        fig_dir / "intra_inter_hs.png",
    )
    plot_intra_vs_inter_distribution(
        real_samples,
        "sv",
        brands,
        "Intra-Class vs Inter-Class S-V Bhattacharyya Distance (Real Train)",
        fig_dir / "intra_inter_sv.png",
    )
    plot_hs_vs_sv_comparison(summary_df, fig_dir / "hs_vs_sv_comparison.png")

    # Task 03 Report
    report_lines = [
        "# SSPiano — Task 03: Color Histogram & Bhattacharyya Analysis Report",
        "",
        "## 1. Experimental Setup",
        "",
        f"- **H-S Bins**: `{hs_bins}` | **S-V Bins**: `{sv_bins}` | **Normalization**: `{norm_method}` (OpenCV HSV)",
        f"- **Unique Reference Templates**: {len(tpl_samples)} (primary selected: {len(tpl_selected_df)}, exact duplicates excluded: {len(tpl_excluded_df)})",
        f"- **Real Train Logo Crops**: {len(real_samples)} (`real_photo_cleaned` + `real_photo_web`, excluding pending negatives)",
        f"- **Augmented/AI Train Crops (Supplementary)**: {len(aug_ai_samples)}",
        "",
        "## 2. Color Separation Summary (Intra-Class vs Inter-Class)",
        "",
        _df_to_markdown(summary_df),
        "",
        "## 3. Real Train Crops — Intra-Class Distances (H-S vs S-V)",
        "",
        "### H-S Intra-Class",
        "",
        _df_to_markdown(real_hs_intra_df),
        "",
        "### S-V Intra-Class",
        "",
        _df_to_markdown(real_sv_intra_df),
        "",
        "## 4. Real Train Crops — 15 Inter-Brand Pairs",
        "",
        "### H-S Inter-Class",
        "",
        _df_to_markdown(real_hs_inter_df),
        "",
        "### S-V Inter-Class",
        "",
        _df_to_markdown(real_sv_inter_df),
        "",
    ]
    (out_dir / "task03_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 03. Report and outputs saved to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
