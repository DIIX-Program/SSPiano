"""CLI entry point for Task 04: Backprojection Implementation & Evaluation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    compute_mask_coverage_and_area_ratio,
    extract_masked_histogram,
    segment_uniform_border_foreground,
)
from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Task 04 Backprojection parameter selection (Val) & evaluation (Test)."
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
        "--train-crops",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task03" / "train_crops" / "train_logo_crops.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "experiments" / "task04",
    )
    return parser.parse_args()


def _build_reference_histograms(
    selected_tpl_df: pd.DataFrame,
    train_crops_df: pd.DataFrame,
    brands: List[str],
    hs_bins: Tuple[int, int],
    sv_bins: Tuple[int, int],
    border_dist: float,
    ref_out_dir: Path,
) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """Build per-brand HS and SV reference histograms for 3 reference sources."""
    ref_out_dir.mkdir(parents=True, exist_ok=True)
    quality_rows: List[Dict[str, Any]] = []
    meta_rows: List[Dict[str, Any]] = []

    refs: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        "raw_templates": {"HS": {}, "SV": {}},
        "masked_templates": {"HS": {}, "SV": {}},
        "train_real_crops": {"HS": {}, "SV": {}},
    }

    # 1. Raw & Masked Primary Templates
    for brand in brands:
        sub = selected_tpl_df[selected_tpl_df["brand"] == brand]
        raw_hs_list, raw_sv_list = [], []
        msk_hs_list, msk_sv_list = [], []
        for _, r in sub.iterrows():
            bgr = read_image_bgr_unicode(Path(str(r["crop_path"])))
            fg_mask, fg_ratio = segment_uniform_border_foreground(bgr, color_dist_thresh=border_dist)
            usable_mask = 0.02 <= fg_ratio <= 0.95
            quality_rows.append(
                {
                    "source": "primary_template",
                    "brand": brand,
                    "filename": r["filename"],
                    "variant": r["variant"],
                    "fg_pixel_ratio": round(fg_ratio, 4),
                    "mask_reliable": usable_mask,
                }
            )
            raw_hs_list.append(extract_masked_histogram(bgr, None, "HS", hs_bins))
            raw_sv_list.append(extract_masked_histogram(bgr, None, "SV", sv_bins))
            use_m = fg_mask if usable_mask else None
            msk_hs_list.append(extract_masked_histogram(bgr, use_m, "HS", hs_bins))
            msk_sv_list.append(extract_masked_histogram(bgr, use_m, "SV", sv_bins))

        for src_name, hs_l, sv_l in (
            ("raw_templates", raw_hs_list, raw_sv_list),
            ("masked_templates", msk_hs_list, msk_sv_list),
        ):
            m_hs = np.mean(hs_l, axis=0).astype(np.float32)
            m_hs /= max(float(m_hs.sum()), 1e-12)
            m_sv = np.mean(sv_l, axis=0).astype(np.float32)
            m_sv /= max(float(m_sv.sum()), 1e-12)
            refs[src_name]["HS"][brand] = m_hs
            refs[src_name]["SV"][brand] = m_sv
            meta_rows.append({"reference_source": src_name, "brand": brand, "num_samples": len(hs_l)})

    # 2. Real Train Logo Crops
    real_crops = train_crops_df[
        (train_crops_df["usable"] == True) & (train_crops_df["is_real_photo"] == True)  # noqa: E712
    ]
    for brand in brands:
        sub = real_crops[real_crops["brand"] == brand]
        hs_l, sv_l = [], []
        for _, r in sub.iterrows():
            bgr = read_image_bgr_unicode(Path(str(r["crop_path"])))
            hs_l.append(extract_masked_histogram(bgr, None, "HS", hs_bins))
            sv_l.append(extract_masked_histogram(bgr, None, "SV", sv_bins))
        m_hs = np.mean(hs_l, axis=0).astype(np.float32)
        m_hs /= max(float(m_hs.sum()), 1e-12)
        m_sv = np.mean(sv_l, axis=0).astype(np.float32)
        m_sv /= max(float(m_sv.sum()), 1e-12)
        refs["train_real_crops"]["HS"][brand] = m_hs
        refs["train_real_crops"]["SV"][brand] = m_sv
        meta_rows.append({"reference_source": "train_real_crops", "brand": brand, "num_samples": len(hs_l)})

    pd.DataFrame(quality_rows).to_csv(ref_out_dir / "reference_quality.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(ref_out_dir / "reference_histograms.csv", index=False)
    return refs


def _load_split_scenes(
    project_root: Path,
    ds_cfg: Dict[str, Any],
    split: str,
    brands_map: Dict[int, str],
    excluded_files: set[str],
) -> List[Dict[str, Any]]:
    """Load scene images, GT boxes, and source_type for a split (Val or Test)."""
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
        img_h, img_w = bgr.shape[:2]
        boxes = parse_yolo_label_file(lbl_path)
        gt_by_brand: Dict[str, List[Tuple[float, float, float, float]]] = {}
        for b in boxes:
            brand = brands_map.get(b.class_id)
            if brand is None:
                continue
            px_box = yolo_to_pixel_bbox(
                b.x_center, b.y_center, b.width, b.height, img_w, img_h
            )
            gt_by_brand.setdefault(brand, []).append(px_box)

        stype = stype_map.get(img_path.name, "unknown")
        scenes.append(
            {
                "filename": img_path.name,
                "split": split,
                "path": img_path,
                "bgr": bgr,
                "source_type": stype,
                "is_real_photo": stype in ("real_photo_cleaned", "real_photo_web", "real_photo"),
                "is_negative": len(boxes) == 0,
                "gt_by_brand": gt_by_brand,
            }
        )
    return scenes


def _evaluate_scenes(
    scenes: List[Dict[str, Any]],
    model_hists: Dict[str, np.ndarray],
    mode: str,
    cfg: BackprojectionConfig,
    brands: List[str],
) -> pd.DataFrame:
    """Evaluate Backprojection on positive (matching brand) and negative scenes."""
    rows: List[Dict[str, Any]] = []
    for sc in scenes:
        if sc["is_negative"]:
            # Evaluate negative activation against primary brand 0 (Yamaha) or mean across brands?
            # Evaluate against each brand and record mean/max activation on negative image
            neg_areas, neg_counts = [], []
            for brand in brands:
                res = apply_backprojection(sc["bgr"], model_hists[brand], mode=mode, cfg=cfg)
                _, ar = compute_mask_coverage_and_area_ratio([], res.filtered_mask)
                neg_areas.append(ar)
                neg_counts.append(len(res.candidate_boxes))
            rows.append(
                {
                    "filename": sc["filename"],
                    "split": sc["split"],
                    "source_type": sc["source_type"],
                    "is_real_photo": sc["is_real_photo"],
                    "is_negative": True,
                    "brand": "NEGATIVE",
                    "coverage_pct": 0.0,
                    "area_ratio_pct": round(float(np.mean(neg_areas)), 4),
                    "num_candidates": int(np.mean(neg_counts)),
                    "any_candidate": any(c > 0 for c in neg_counts),
                }
            )
        else:
            for brand, gt_boxes in sc["gt_by_brand"].items():
                res = apply_backprojection(sc["bgr"], model_hists[brand], mode=mode, cfg=cfg)
                cov, ar = compute_mask_coverage_and_area_ratio(gt_boxes, res.filtered_mask)
                rows.append(
                    {
                        "filename": sc["filename"],
                        "split": sc["split"],
                        "source_type": sc["source_type"],
                        "is_real_photo": sc["is_real_photo"],
                        "is_negative": False,
                        "brand": brand,
                        "coverage_pct": round(cov, 4),
                        "area_ratio_pct": round(ar, 4),
                        "num_candidates": len(res.candidate_boxes),
                        "any_candidate": len(res.candidate_boxes) > 0,
                    }
                )
    return pd.DataFrame(rows)


def _render_bp_examples(
    scenes: List[Dict[str, Any]],
    model_hists: Dict[str, np.ndarray],
    mode: str,
    cfg: BackprojectionConfig,
    output_path: Path,
    title: str,
    save_dir: Optional[Path] = None,
    max_examples: int = 5,
) -> None:
    """Render 7-step visual pipeline for representative positive scenes."""
    pos_scenes = [s for s in scenes if not s["is_negative"] and s["is_real_photo"]][:max_examples]
    if not pos_scenes:
        pos_scenes = [s for s in scenes if not s["is_negative"]][:max_examples]
    n = len(pos_scenes)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 5, figsize=(18, 3.4 * n))
    if n == 1:
        axes = [axes]

    for row_idx, sc in enumerate(pos_scenes):
        brand = next(iter(sc["gt_by_brand"].keys()))
        gt_boxes = sc["gt_by_brand"][brand]
        res = apply_backprojection(sc["bgr"], model_hists[brand], mode=mode, cfg=cfg)
        cov, ar = compute_mask_coverage_and_area_ratio(gt_boxes, res.filtered_mask)

        rgb = cv2.cvtColor(sc["bgr"], cv2.COLOR_BGR2RGB)
        gt_vis = rgb.copy()
        for x1, y1, x2, y2 in gt_boxes:
            cv2.rectangle(gt_vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)

        cand_vis = gt_vis.copy()
        for x1, y1, x2, y2 in res.candidate_boxes:
            cv2.rectangle(cand_vis, (x1, y1), (x2, y2), (255, 60, 0), 2)

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", res.filtered_mask)
            if ok:
                buf.tofile(str(save_dir / f"{Path(sc['filename']).stem}_mask.png"))

        axes[row_idx][0].imshow(gt_vis)
        axes[row_idx][0].set_title(f"{sc['filename']} ({brand})\nGT (green)", fontsize=8)
        axes[row_idx][1].imshow(res.raw_prob_map, cmap="hot", vmin=0, vmax=1)
        axes[row_idx][1].set_title("Raw Backprojection", fontsize=8)
        axes[row_idx][2].imshow(res.smoothed_map, cmap="hot", vmin=0, vmax=1)
        axes[row_idx][2].set_title(f"Smoothed (k={cfg.blur_kernel})", fontsize=8)
        axes[row_idx][3].imshow(res.filtered_mask, cmap="gray")
        axes[row_idx][3].set_title(f"Mask (t={cfg.threshold})\nCov={cov:.1f}% Area={ar:.1f}%", fontsize=8)
        axes[row_idx][4].imshow(cand_vis)
        axes[row_idx][4].set_title(f"Candidates (n={len(res.candidate_boxes)})", fontsize=8)
        for ax in axes[row_idx]:
            ax.axis("off")

    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    """Execute Task 04 Backprojection development, Val tuning, and frozen Test eval."""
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

    hist_cfg = exp_cfg["histogram"]
    hs_bins = (int(hist_cfg["hs_bins"][0]), int(hist_cfg["hs_bins"][1]))
    sv_bins = (int(hist_cfg["sv_bins"][0]), int(hist_cfg["sv_bins"][1]))
    bp_yaml = exp_cfg["backprojection"]

    selected_tpl_df = pd.read_csv(args.selected_templates)
    train_crops_df = pd.read_csv(args.train_crops)

    # Subtask 04.1: Prepare Reference Histograms
    refs = _build_reference_histograms(
        selected_tpl_df=selected_tpl_df,
        train_crops_df=train_crops_df,
        brands=brands,
        hs_bins=hs_bins,
        sv_bins=sv_bins,
        border_dist=float(bp_yaml["border_bg_color_dist"]),
        ref_out_dir=out_dir / "references",
    )

    # Subtask 04.5: Validation Parameter Tuning (NEVER touch Test here)
    val_scenes = _load_split_scenes(PROJECT_ROOT, ds_cfg, "val", brands_map, excluded)
    tuning_rows: List[Dict[str, Any]] = []
    for ref_src in ("raw_templates", "masked_templates", "train_real_crops"):
        for mode in ("HS", "SV"):
            for k in bp_yaml["tuning_grid"]["blur_kernels"]:
                for th in bp_yaml["tuning_grid"]["thresholds"]:
                    cfg_try = BackprojectionConfig(
                        hs_bins=hs_bins,
                        sv_bins=sv_bins,
                        ratio_epsilon=float(bp_yaml["ratio_epsilon"]),
                        blur_kernel=int(k),
                        threshold=float(th),
                        morph_kernel=int(bp_yaml["morph_kernel"]),
                        morph_iterations=int(bp_yaml["morph_iterations"]),
                        min_candidate_area_px=int(bp_yaml["min_candidate_area_px"]),
                        max_candidate_area_ratio=float(bp_yaml["max_candidate_area_ratio"]),
                        min_aspect_ratio=float(bp_yaml["min_aspect_ratio"]),
                        max_aspect_ratio=float(bp_yaml["max_aspect_ratio"]),
                    )
                    df_val = _evaluate_scenes(val_scenes, refs[ref_src][mode], mode, cfg_try, brands)
                    pos_real = df_val[(df_val["is_negative"] == False) & (df_val["is_real_photo"] == True)]  # noqa: E712
                    cov = float(pos_real["coverage_pct"].mean())
                    ar = float(pos_real["area_ratio_pct"].mean())
                    # Balanced score: reward high coverage while penalizing large retained area
                    score = cov * (1.0 - ar / 100.0)
                    tuning_rows.append(
                        {
                            "reference_source": ref_src,
                            "mode": mode,
                            "blur_kernel": k,
                            "threshold": th,
                            "val_real_coverage_pct": round(cov, 2),
                            "val_real_area_ratio_pct": round(ar, 2),
                            "balanced_score": round(score, 2),
                        }
                    )

    tuning_df = pd.DataFrame(tuning_rows)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    tuning_df.to_csv(tables_dir / "val_parameter_tuning.csv", index=False)

    best_hs_row = tuning_df[tuning_df["mode"] == "HS"].sort_values("balanced_score", ascending=False).iloc[0]
    best_sv_row = tuning_df[tuning_df["mode"] == "SV"].sort_values("balanced_score", ascending=False).iloc[0]
    logging.info("Frozen Val HS config: %s", dict(best_hs_row))
    logging.info("Frozen Val SV config: %s", dict(best_sv_row))

    # Subtask 04.4: Frozen Test Evaluation
    test_scenes = _load_split_scenes(PROJECT_ROOT, ds_cfg, "test", brands_map, excluded)

    def _make_frozen_cfg(row: pd.Series) -> BackprojectionConfig:
        return BackprojectionConfig(
            hs_bins=hs_bins,
            sv_bins=sv_bins,
            ratio_epsilon=float(bp_yaml["ratio_epsilon"]),
            blur_kernel=int(row["blur_kernel"]),
            threshold=float(row["threshold"]),
            morph_kernel=int(bp_yaml["morph_kernel"]),
            morph_iterations=int(bp_yaml["morph_iterations"]),
            min_candidate_area_px=int(bp_yaml["min_candidate_area_px"]),
            max_candidate_area_ratio=float(bp_yaml["max_candidate_area_ratio"]),
            min_aspect_ratio=float(bp_yaml["min_aspect_ratio"]),
            max_aspect_ratio=float(bp_yaml["max_aspect_ratio"]),
        )

    hs_cfg = _make_frozen_cfg(best_hs_row)
    sv_cfg = _make_frozen_cfg(best_sv_row)

    df_test_hs = _evaluate_scenes(test_scenes, refs[str(best_hs_row["reference_source"])]["HS"], "HS", hs_cfg, brands)
    df_test_sv = _evaluate_scenes(test_scenes, refs[str(best_sv_row["reference_source"])]["SV"], "SV", sv_cfg, brands)

    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    df_test_hs.to_csv(cand_dir / "hs_candidates.csv", index=False)
    df_test_sv.to_csv(cand_dir / "sv_candidates.csv", index=False)

    # Tables
    cov_rows, area_rows, brand_rows, comp_rows = [], [], [], []
    for mode, df_t, best_r in (("HS", df_test_hs, best_hs_row), ("SV", df_test_sv, best_sv_row)):
        pos_all = df_t[df_t["is_negative"] == False]  # noqa: E712
        pos_real = pos_all[pos_all["is_real_photo"] == True]  # noqa: E712
        pos_aug = pos_all[pos_all["is_real_photo"] == False]  # noqa: E712
        neg_all = df_t[df_t["is_negative"] == True]  # noqa: E712

        for subset_name, sub_df in (
            ("real_only", pos_real),
            ("aug_ai_supplementary", pos_aug),
            ("all_positive", pos_all),
        ):
            cov_rows.append(
                {
                    "mode": mode,
                    "reference_source": best_r["reference_source"],
                    "subset": subset_name,
                    "count": len(sub_df),
                    "mean_coverage_pct": round(float(sub_df["coverage_pct"].mean()), 2) if len(sub_df) else 0.0,
                    "median_coverage_pct": round(float(sub_df["coverage_pct"].median()), 2) if len(sub_df) else 0.0,
                }
            )
            area_rows.append(
                {
                    "mode": mode,
                    "reference_source": best_r["reference_source"],
                    "subset": subset_name,
                    "count": len(sub_df),
                    "mean_area_ratio_pct": round(float(sub_df["area_ratio_pct"].mean()), 2) if len(sub_df) else 0.0,
                    "median_area_ratio_pct": round(float(sub_df["area_ratio_pct"].median()), 2) if len(sub_df) else 0.0,
                }
            )

        for brand in brands:
            b_sub = pos_all[pos_all["brand"] == brand]
            brand_rows.append(
                {
                    "mode": mode,
                    "brand": brand,
                    "test_box_count": len(b_sub),
                    "mean_coverage_pct": round(float(b_sub["coverage_pct"].mean()), 2) if len(b_sub) else 0.0,
                    "mean_area_ratio_pct": round(float(b_sub["area_ratio_pct"].mean()), 2) if len(b_sub) else 0.0,
                }
            )

        comp_rows.append(
            {
                "mode": mode,
                "frozen_reference_source": best_r["reference_source"],
                "frozen_blur_kernel": int(best_r["blur_kernel"]),
                "frozen_threshold": float(best_r["threshold"]),
                "test_real_coverage_pct": round(float(pos_real["coverage_pct"].mean()), 2),
                "test_real_area_ratio_pct": round(float(pos_real["area_ratio_pct"].mean()), 2),
                "test_all_pos_coverage_pct": round(float(pos_all["coverage_pct"].mean()), 2),
                "test_all_pos_area_ratio_pct": round(float(pos_all["area_ratio_pct"].mean()), 2),
                "test_neg_area_ratio_pct": round(float(neg_all["area_ratio_pct"].mean()), 2) if len(neg_all) else 0.0,
                "test_neg_activation_rate_pct": round(100.0 * float(neg_all["any_candidate"].mean()), 2) if len(neg_all) else 0.0,
            }
        )

    cov_df = pd.DataFrame(cov_rows)
    area_df = pd.DataFrame(area_rows)
    brand_df = pd.DataFrame(brand_rows)
    comp_df = pd.DataFrame(comp_rows)

    cov_df.to_csv(tables_dir / "candidate_coverage.csv", index=False)
    area_df.to_csv(tables_dir / "candidate_area_ratio.csv", index=False)
    brand_df.to_csv(tables_dir / "per_brand_results.csv", index=False)
    comp_df.to_csv(tables_dir / "hs_sv_comparison.csv", index=False)

    # Subtask 04.6: Visualizations
    fig_dir = out_dir / "figures"
    _render_bp_examples(
        test_scenes,
        refs[str(best_hs_row["reference_source"])]["HS"],
        "HS",
        hs_cfg,
        fig_dir / "hs_backprojection_examples.png",
        "H-S Backprojection Pipeline Examples (Test Set — PROVISIONAL)",
        save_dir=out_dir / "backprojection" / "hs",
    )
    _render_bp_examples(
        test_scenes,
        refs[str(best_sv_row["reference_source"])]["SV"],
        "SV",
        sv_cfg,
        fig_dir / "sv_backprojection_examples.png",
        "S-V Backprojection Pipeline Examples (Test Set — PROVISIONAL)",
        save_dir=out_dir / "backprojection" / "sv",
    )

    # Candidate mask examples & coverage/area comparison chart
    _render_bp_examples(
        [s for s in test_scenes if not s["is_negative"]][5:10],
        refs[str(best_sv_row["reference_source"])]["SV"],
        "SV",
        sv_cfg,
        fig_dir / "candidate_mask_examples.png",
        "Additional Candidate Mask Examples (S-V Backprojection — PROVISIONAL)",
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b_hs = brand_df[brand_df["mode"] == "HS"]
    b_sv = brand_df[brand_df["mode"] == "SV"]
    x = np.arange(len(brands))
    w = 0.35
    ax.bar(x - w / 2, b_hs["mean_coverage_pct"], w, label="H-S Coverage (%)", color="#2b8cbe")
    ax.bar(x + w / 2, b_sv["mean_coverage_pct"], w, label="S-V Coverage (%)", color="#e34a33")
    ax.set_xticks(x)
    ax.set_xticklabels(brands, rotation=20, ha="right")
    ax.set_ylabel("Mean Candidate Coverage (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Test Candidate Coverage per Brand: H-S vs S-V (PROVISIONAL)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "coverage_area_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Report
    report_lines = [
        "# SSPiano — Task 04: Backprojection Implementation & Evaluation Report",
        "",
        "> **PROVISIONAL STATUS**: The instructor's original Lab 3 source code was not found in the workspace. This implementation uses the standard Swain & Ballard (1991) histogram ratio $R_i = \\min(M_i / (I_i + \\epsilon), 1)$, where $M$ is the normalized foreground/logo reference histogram and $I$ is the normalized scene image histogram. Also note that YOLO Ground Truth provides rectangular bounding boxes rather than pixel segmentation masks, so Candidate Coverage approximates logo coverage over the GT box.",
        "",
        "## 1. Validation Parameter Selection Summary (Top 6 Configurations)",
        "",
        _df_to_markdown(tuning_df.sort_values("balanced_score", ascending=False).head(6)),
        "",
        "## 2. Frozen Test Set Comparison (H-S vs S-V)",
        "",
        _df_to_markdown(comp_df),
        "",
        "## 3. Test Per-Brand Results",
        "",
        _df_to_markdown(brand_df),
        "",
        "## 4. Test Coverage & Area Ratio by Data Subset",
        "",
        _df_to_markdown(cov_df),
        "",
        _df_to_markdown(area_df),
        "",
    ]
    (out_dir / "task04_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logging.info("Completed Task 04. Report and outputs saved to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
