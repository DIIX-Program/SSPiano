"""Reference logo template audit for SSPiano Dataset V4 (Subtask 02.V4.5)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import (
    compute_dhash,
    compute_phash,
    compute_sha256,
    hamming_distance_int,
    read_image_bgr_unicode,
)
from sspiano.data.yolo_annotations import validate_yolo_label_file, yolo_to_pixel_bbox

logger = logging.getLogger(__name__)

PRIMARY_VARIANTS = ("official_on_white", "black_on_white", "gold_on_black", "white_on_black")


@dataclass
class TemplateAuditResult:
    """Outputs of Subtask 02.V4.5 template audit."""

    template_inventory: pd.DataFrame
    template_brand_summary: pd.DataFrame
    template_test_leakage: pd.DataFrame
    template_recommendations: pd.DataFrame
    contact_sheets: List[Path]
    report_markdown: str


def _render_brand_template_sheet(
    brand: str,
    rows: List[Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render all 12 templates of one brand onto a 3x4 contact sheet."""
    cols = 4
    n = len(rows)
    grid_rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(grid_rows, cols, figsize=(15, 3.6 * grid_rows))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, ax in enumerate(axes_flat):
        if idx >= n:
            ax.axis("off")
            continue
        rec = rows[idx]
        bgr = read_image_bgr_unicode(Path(rec["image_path"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(
            f"{rec['filename']}\n"
            f"var={rec['variant']} | {rec['image_width']}x{rec['image_height']}\n"
            f"logo_area={rec['logo_area_ratio']:.3f} | valid={rec['label_valid']}",
            fontsize=7.5,
        )
        ax.axis("off")

    fig.suptitle(f"Logo Reference Templates — {brand} ({n} variants)", fontsize=11, y=0.995)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_template_audit(
    project_root: Path,
    config_path: Path,
    output_dir: Optional[Path] = None,
) -> TemplateAuditResult:
    """Audit all 72 logo templates and check independence from Test scene images."""
    cfg = load_dataset_config(config_path)
    ds_cfg = cfg["dataset"]
    tpl_cfg = cfg["templates"]
    dataset_root = (project_root / ds_cfg["root"]).resolve()
    brands_cfg: Dict[int, str] = {int(k): str(v) for k, v in cfg["brands"].items()}
    valid_class_ids = set(brands_cfg.keys())

    tpl_img_dir = dataset_root / tpl_cfg["images"]
    tpl_lbl_dir = dataset_root / tpl_cfg["labels"]
    tpl_rep_df = pd.read_csv(dataset_root / tpl_cfg["report"], keep_default_na=False)
    rep_map = {str(r["filename"]).strip(): r for _, r in tpl_rep_df.iterrows()}

    # Precompute hashes of all Test scene images for template-vs-test leakage check
    test_img_dir = dataset_root / ds_cfg["test_images"]
    test_sigs = []
    for p in sorted(x for x in test_img_dir.iterdir() if x.is_file()):
        bgr = read_image_bgr_unicode(p)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        test_sigs.append(
            {
                "filename": p.name,
                "sha256": compute_sha256(p),
                "dhash": compute_dhash(gray),
                "phash": compute_phash(gray),
            }
        )

    inv_rows: List[Dict[str, Any]] = []
    leak_rows: List[Dict[str, Any]] = []
    tpl_sigs = []

    for img_path in sorted(p for p in tpl_img_dir.iterdir() if p.is_file()):
        fname = img_path.name
        meta = rep_map.get(fname, {})
        bgr = read_image_bgr_unicode(img_path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        img_h, img_w = bgr.shape[:2]
        sha = compute_sha256(img_path)
        dh = compute_dhash(gray)
        ph = compute_phash(gray)

        lbl_path = tpl_lbl_dir / f"{img_path.stem}.txt"
        label_exists = lbl_path.is_file()
        label_valid = False
        box_cid = -1
        area_ratio = 0.0
        if label_exists:
            parsed = validate_yolo_label_file(lbl_path, valid_class_ids=valid_class_ids)
            if len(parsed) == 1 and parsed[0].box is not None and not parsed[0].error:
                b = parsed[0].box
                box_cid = b.class_id
                x1, y1, x2, y2 = yolo_to_pixel_bbox(
                    b.x_center, b.y_center, b.width, b.height, img_w, img_h
                )
                w_px, h_px = x2 - x1, y2 - y1
                label_valid = (
                    x1 >= -1e-6 and y1 >= -1e-6 and x2 <= img_w + 1e-6 and y2 <= img_h + 1e-6
                    and w_px > 0 and h_px > 0
                )
                area_ratio = (w_px * h_px) / float(img_w * img_h)

        rep_cid = int(meta["class_id"]) if str(meta.get("class_id", "")).strip() != "" else -1
        brand_match = (box_cid == rep_cid) and (box_cid in brands_cfg)
        brand_name = brands_cfg.get(box_cid, str(meta.get("brand", "UNKNOWN")))
        variant = str(meta.get("variant", ""))

        tpl_sigs.append({"filename": fname, "brand": brand_name, "sha256": sha, "dhash": dh, "phash": ph})

        # Check against Test scene images
        for ts in test_sigs:
            d_dist = hamming_distance_int(dh, ts["dhash"])
            p_dist = hamming_distance_int(ph, ts["phash"])
            if sha == ts["sha256"] or (d_dist <= 8 and p_dist <= 8):
                leak_rows.append(
                    {
                        "template_filename": fname,
                        "test_filename": ts["filename"],
                        "exact_sha256": sha == ts["sha256"],
                        "dhash_distance": d_dist,
                        "phash_distance": p_dist,
                    }
                )

        inv_rows.append(
            {
                "filename": fname,
                "brand": brand_name,
                "class_id": box_cid,
                "variant": variant,
                "image_width": img_w,
                "image_height": img_h,
                "label_exists": label_exists,
                "label_valid": label_valid,
                "brand_match": brand_match,
                "logo_area_ratio": round(area_ratio, 4),
                "background_dominated": area_ratio < 0.25,
                "sha256": sha[:16],
                "image_path": str(img_path),
            }
        )

    inv_df = pd.DataFrame(inv_rows)
    leak_df = pd.DataFrame(
        leak_rows,
        columns=["template_filename", "test_filename", "exact_sha256", "dhash_distance", "phash_distance"],
    )

    # Within-template exact duplicates
    exact_tpl_dups = int(inv_df.duplicated("sha256", keep=False).sum())

    # Brand summary & primary template recommendations (1-3 per brand)
    summary_rows: List[Dict[str, Any]] = []
    rec_rows: List[Dict[str, Any]] = []
    contact_sheets: List[Path] = []

    for cid in sorted(brands_cfg):
        brand = brands_cfg[cid]
        sub = inv_df[inv_df["class_id"] == cid]
        summary_rows.append(
            {
                "class_id": cid,
                "brand": brand,
                "template_count": len(sub),
                "valid_labels": int(sub["label_valid"].sum()),
                "brand_matches": int(sub["brand_match"].sum()),
                "min_logo_area_ratio": round(float(sub["logo_area_ratio"].min()), 4) if len(sub) else 0.0,
                "median_logo_area_ratio": round(float(sub["logo_area_ratio"].median()), 4) if len(sub) else 0.0,
                "max_logo_area_ratio": round(float(sub["logo_area_ratio"].max()), 4) if len(sub) else 0.0,
            }
        )

        # Recommend up to 3 high-contrast primary variants (official_on_white, black_on_white, gold_on_black)
        primary = sub[sub["variant"].isin(PRIMARY_VARIANTS[:3])]
        if primary.empty:
            primary = sub.head(3)
        for _, prow in primary.iterrows():
            rec_rows.append(
                {
                    "class_id": cid,
                    "brand": brand,
                    "recommended_template": prow["filename"],
                    "variant": prow["variant"],
                    "logo_area_ratio": prow["logo_area_ratio"],
                    "role": "primary_reference",
                }
            )

        if output_dir is not None and not sub.empty:
            cs_path = output_dir / "template_contact_sheets" / f"templates_{brand.lower()}.png"
            contact_sheets.append(_render_brand_template_sheet(brand, sub.to_dict(orient="records"), cs_path))

    summary_df = pd.DataFrame(summary_rows)
    rec_df = pd.DataFrame(rec_rows)

    report_md = "\n".join(
        [
            "# SSPiano — Reference Logo Templates Audit Report (Subtask 02.V4.5)",
            "",
            f"- **Total Templates Inspected**: {len(inv_df)} (expected 72, 12 per brand)",
            f"- **Valid Template Labels**: {int(inv_df['label_valid'].sum())} / {len(inv_df)}",
            f"- **Brand & Class ID Matches**: {int(inv_df['brand_match'].sum())} / {len(inv_df)}",
            f"- **Within-Template Exact SHA-256 Duplicates**: {exact_tpl_dups}",
            f"- **Template-vs-Test Leakage Candidates**: {len(leak_df)}",
            "",
            "## 1. Per-Brand Template Summary",
            "",
            _df_to_markdown(summary_df),
            "",
            "## 2. Recommended Primary Templates (1–3 per Brand)",
            "",
            _df_to_markdown(rec_df),
            "",
            "> **Histogram Note**: Because templates are rendered on solid plain backgrounds (`official_on_white`, `black_on_white`, `gold_on_black`, etc.) with `logo_area_ratio` covering the cropped logo region, Task 03 should extract HSV histograms **inside the template's YOLO bounding box** (and/or mask out pure white/black background pixels) so background color does not dominate the logo histogram.",
            "",
        ]
    )

    return TemplateAuditResult(
        template_inventory=inv_df.drop(columns=["image_path"]),
        template_brand_summary=summary_df,
        template_test_leakage=leak_df,
        template_recommendations=rec_df,
        contact_sheets=contact_sheets,
        report_markdown=report_md,
    )
