"""Logo crop extraction for reference templates (Task 03.1) and Train scenes (Task 03.2)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config
from sspiano.data.duplicate_detection import read_image_bgr_unicode
from sspiano.data.yolo_annotations import parse_yolo_label_file, yolo_to_pixel_bbox

logger = logging.getLogger(__name__)

PRIMARY_VARIANT_PRIORITY = (
    "official_on_white",
    "gold_on_black",
    "black_on_white",
    "white_on_black",
)


def _save_image_unicode(path: Path, bgr_img: np.ndarray) -> None:
    """Write an image safely on Windows Unicode paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, bgr_img)
    if not ok:
        raise RuntimeError(f"Failed to encode image for {path}")
    buf.tofile(str(path))


def _crop_from_yolo(
    bgr_img: np.ndarray,
    x_center: float,
    y_center: float,
    width: float,
    height: float,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop a BGR image using normalized YOLO box coordinates."""
    img_h, img_w = bgr_img.shape[:2]
    x1_f, y1_f, x2_f, y2_f = yolo_to_pixel_bbox(
        x_center, y_center, width, height, img_w, img_h
    )
    x1 = max(0, min(img_w - 1, int(round(x1_f))))
    y1 = max(0, min(img_h - 1, int(round(y1_f))))
    x2 = max(x1 + 1, min(img_w, int(round(x2_f))))
    y2 = max(y1 + 1, min(img_h, int(round(y2_f))))
    return bgr_img[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def prepare_template_crops(
    project_root: Path,
    dataset_config_path: Path,
    template_selection_csv: Path,
    output_dir: Path,
    primary_per_brand: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare unique cropped logo templates and primary brand references (Task 03.1)."""
    cfg = load_dataset_config(dataset_config_path)
    ds_cfg = cfg["dataset"]
    tpl_cfg = cfg["templates"]
    dataset_root = (project_root / ds_cfg["root"]).resolve()

    sel_df = pd.read_csv(template_selection_csv, keep_default_na=False)
    cropped_dir = output_dir / "cropped_templates"
    cropped_dir.mkdir(parents=True, exist_ok=True)

    excluded_rows: List[Dict[str, Any]] = []
    quality_rows: List[Dict[str, Any]] = []
    unique_records: List[Dict[str, Any]] = []

    for _, row in sel_df.iterrows():
        fname = str(row["filename"])
        is_dup = bool(row["is_exact_duplicate"])
        if is_dup:
            excluded_rows.append(
                {
                    "filename": fname,
                    "brand": row["brand"],
                    "class_id": int(row["class_id"]),
                    "variant": row["variant"],
                    "reason": f"Exact SHA-256 duplicate of {row['representative_template']}",
                    "representative_template": row["representative_template"],
                }
            )
            continue

        img_path = dataset_root / tpl_cfg["images"] / fname
        lbl_path = dataset_root / tpl_cfg["labels"] / f"{Path(fname).stem}.txt"
        boxes = parse_yolo_label_file(lbl_path)
        if len(boxes) != 1:
            raise ValueError(f"Expected 1 box in template {lbl_path}, got {len(boxes)}")

        box = boxes[0]
        bgr = read_image_bgr_unicode(img_path)
        crop_bgr, (x1, y1, x2, y2) = _crop_from_yolo(
            bgr, box.x_center, box.y_center, box.width, box.height
        )
        ch, cw = crop_bgr.shape[:2]
        gray_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        std_val = float(np.std(gray_crop))

        # Estimate extreme white/black background fraction inside the tight crop
        bg_mask = (gray_crop >= 245) | (gray_crop <= 10)
        extreme_bg_frac = float(np.mean(bg_mask))
        usable = cw >= 16 and ch >= 8 and std_val > 5.0
        flag = "excessive_uniform_bg" if extreme_bg_frac > 0.70 else ""

        crop_out_path = cropped_dir / f"{Path(fname).stem}_crop.png"
        _save_image_unicode(crop_out_path, crop_bgr)

        rec = {
            "filename": fname,
            "brand": row["brand"],
            "class_id": int(box.class_id),
            "variant": row["variant"],
            "crop_width": cw,
            "crop_height": ch,
            "aspect_ratio": round(cw / ch, 4) if ch > 0 else 0.0,
            "intensity_std": round(std_val, 2),
            "extreme_bg_fraction": round(extreme_bg_frac, 4),
            "usable_logo_content": usable,
            "quality_flag": flag,
            "crop_path": str(crop_out_path),
            "is_primary": False,
        }
        quality_rows.append(rec)
        unique_records.append(rec)

    quality_df = pd.DataFrame(quality_rows)

    # Select 1-3 primary unique templates per brand by variant priority
    for cid, grp in quality_df.groupby("class_id"):
        chosen: List[str] = []
        for var in PRIMARY_VARIANT_PRIORITY:
            matches = grp[grp["variant"] == var]["filename"].tolist()
            for m in matches:
                if m not in chosen and len(chosen) < primary_per_brand:
                    chosen.append(m)
        if len(chosen) < primary_per_brand:
            for m in grp["filename"].tolist():
                if m not in chosen and len(chosen) < primary_per_brand:
                    chosen.append(m)
        quality_df.loc[quality_df["filename"].isin(chosen), "is_primary"] = True

    selected_df = quality_df[quality_df["is_primary"] == True].copy()  # noqa: E712
    excluded_df = pd.DataFrame(excluded_rows)

    selected_df.to_csv(output_dir / "selected_templates.csv", index=False)
    excluded_df.to_csv(output_dir / "excluded_duplicates.csv", index=False)
    quality_df.to_csv(output_dir / "template_quality.csv", index=False)

    return quality_df, selected_df, excluded_df


def extract_train_logo_crops(
    project_root: Path,
    dataset_config_path: Path,
    output_dir: Path,
    excluded_filenames: Optional[Set[str]] = None,
) -> pd.DataFrame:
    """Extract Ground Truth logo crops from Train images only (Task 03.2)."""
    if excluded_filenames is None:
        excluded_filenames = set()

    cfg = load_dataset_config(dataset_config_path)
    ds_cfg = cfg["dataset"]
    dataset_root = (project_root / ds_cfg["root"]).resolve()
    brands_cfg: Dict[int, str] = {int(k): str(v) for k, v in cfg["brands"].items()}

    # Load provenance / annotation metadata for source_type & source_group
    ann_df = pd.read_csv(
        dataset_root / ds_cfg["metadata"]["annotation_report"], keep_default_na=False
    )
    ai_df = pd.read_csv(
        dataset_root / ds_cfg["metadata"]["ai_generated_report"], keep_default_na=False
    )
    stype_map = {
        str(r["filename"]).strip(): str(r["source_type"]).strip()
        for _, r in ann_df.iterrows()
    }
    sgroup_map = {
        str(r["filename"]).strip(): str(r.get("source_group", "")).strip()
        for _, r in ai_df.iterrows()
    }

    train_img_dir = dataset_root / ds_cfg["train_images"]
    train_lbl_dir = dataset_root / ds_cfg["train_labels"]
    crops_dir = output_dir / "crops"
    previews_dir = output_dir / "crop_previews"
    crops_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for img_path in sorted(p for p in train_img_dir.iterdir() if p.is_file()):
        fname = img_path.name
        if fname in excluded_filenames:
            logger.info("Skipping excluded pending image in Train: %s", fname)
            continue

        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        boxes = parse_yolo_label_file(lbl_path)
        if not boxes:
            continue

        bgr = read_image_bgr_unicode(img_path)
        stype = stype_map.get(fname, "unknown")
        sgroup = sgroup_map.get(fname, "")

        for box_idx, box in enumerate(boxes):
            if box.class_id not in brands_cfg:
                continue
            crop_bgr, (x1, y1, x2, y2) = _crop_from_yolo(
                bgr, box.x_center, box.y_center, box.width, box.height
            )
            ch, cw = crop_bgr.shape[:2]
            usable = cw >= 8 and ch >= 8 and crop_bgr.size > 0
            crop_name = f"{img_path.stem}_box{box_idx}.png"
            crop_path = crops_dir / crop_name
            if usable:
                _save_image_unicode(crop_path, crop_bgr)

            rows.append(
                {
                    "crop_id": f"{img_path.stem}_box{box_idx}",
                    "filename": fname,
                    "split": "train",
                    "box_index": box_idx,
                    "class_id": int(box.class_id),
                    "brand": brands_cfg[box.class_id],
                    "source_type": stype,
                    "source_group": sgroup,
                    "is_real_photo": stype in ("real_photo_cleaned", "real_photo_web"),
                    "crop_width": cw,
                    "crop_height": ch,
                    "aspect_ratio": round(cw / ch, 4) if ch > 0 else 0.0,
                    "usable": usable,
                    "crop_path": str(crop_path) if usable else "",
                }
            )

    crops_df = pd.DataFrame(rows)
    crops_df.to_csv(output_dir / "train_logo_crops.csv", index=False)

    # Render crop preview contact sheets per brand (up to 12 real crops per brand)
    for cid in sorted(brands_cfg):
        brand = brands_cfg[cid]
        sub = crops_df[(crops_df["class_id"] == cid) & (crops_df["usable"])]
        real_sub = sub[sub["is_real_photo"] == True].head(12)  # noqa: E712
        if real_sub.empty:
            continue
        _render_crop_preview_sheet(
            brand=brand,
            records=real_sub.to_dict(orient="records"),
            output_path=previews_dir / f"train_real_crops_{brand.lower()}.png",
        )

    # Quality report markdown
    by_st = (
        crops_df.groupby(["brand", "source_type"], as_index=False)
        .size()
        .rename(columns={"size": "crop_count"})
    )
    report_lines = [
        "# SSPiano — Train Logo Crop Extraction Report (Task 03.2)",
        "",
        f"- **Total Train Crops Extracted**: {len(crops_df)}",
        f"- **Usable Crops**: {int(crops_df['usable'].sum())}",
        f"- **Real-Photo Crops (`real_photo_cleaned` + `real_photo_web`)**: {int(crops_df['is_real_photo'].sum())}",
        f"- **Excluded Pending Filenames**: {sorted(excluded_filenames)}",
        "",
        "## Crops by Brand & Source Type",
        "",
        _df_to_markdown(by_st),
        "",
    ]
    (output_dir / "crop_quality_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    return crops_df


def _render_crop_preview_sheet(
    brand: str,
    records: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Render up to 12 extracted logo crops onto a 3x4 contact sheet."""
    n = len(records)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.0 * rows))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for idx, ax in enumerate(axes_flat):
        if idx >= n:
            ax.axis("off")
            continue
        rec = records[idx]
        bgr = read_image_bgr_unicode(Path(rec["crop_path"]))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(
            f"{rec['filename']}\n{rec['source_type']} ({rec['crop_width']}x{rec['crop_height']})",
            fontsize=7.5,
        )
        ax.axis("off")
    fig.suptitle(f"Train Real-Photo Logo Crops — {brand}", fontsize=11, y=0.995)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
