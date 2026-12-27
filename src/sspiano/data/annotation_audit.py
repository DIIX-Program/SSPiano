"""Read-only YOLO annotation geometry & quality audit for SSPiano (Task 02.2)."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

from sspiano.data.dataset_audit import SPLITS, _df_to_markdown, load_dataset_config
from sspiano.data.yolo_annotations import (
    compute_bbox_iou,
    load_classes,
    validate_yolo_label_file,
    yolo_to_pixel_bbox,
)
from sspiano.visualization.draw_boxes import render_audit_overlay

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnnotationAuditConfig:
    """Configurable thresholds for Task 02.2 geometry and anomaly checks."""

    boundary_eps: float = 1e-6
    small_area_ratio: float = 0.002
    small_min_dim_px: float = 16.0
    large_area_ratio: float = 0.25
    min_aspect_ratio: float = 1.0
    max_aspect_ratio: float = 12.0
    high_overlap_iou: float = 0.5
    random_seed: int = 42


@dataclass
class AnnotationAuditResult:
    """Container for all Task 02.2 DataFrames, visual review paths, and report."""

    label_structure_errors: pd.DataFrame
    geometry_validation: pd.DataFrame
    box_statistics: pd.DataFrame
    anomaly_candidates: pd.DataFrame
    visual_review_files: List[Path]
    report_markdown: str


def _validate_box_geometry(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    img_w: int,
    img_h: int,
    eps: float,
) -> Tuple[bool, List[str], Tuple[float, float, float, float]]:
    """Validate normalized and pixel-space bounding box geometry without clipping."""
    errors: List[str] = []

    if not (0.0 - eps <= x_center <= 1.0 + eps):
        errors.append(f"x_center out of [0,1]: {x_center}")
    if not (0.0 - eps <= y_center <= 1.0 + eps):
        errors.append(f"y_center out of [0,1]: {y_center}")
    if not (width > 0.0 and width <= 1.0 + eps):
        errors.append(f"width out of (0,1]: {width}")
    if not (height > 0.0 and height <= 1.0 + eps):
        errors.append(f"height out of (0,1]: {height}")

    x_min, y_min, x_max, y_max = yolo_to_pixel_bbox(
        x_center, y_center, width, height, img_w, img_h
    )
    if x_min < -eps:
        errors.append(f"x_min < 0: {x_min:.3f}")
    if y_min < -eps:
        errors.append(f"y_min < 0: {y_min:.3f}")
    if x_max > img_w + eps:
        errors.append(f"x_max > img_w ({img_w}): {x_max:.3f}")
    if y_max > img_h + eps:
        errors.append(f"y_max > img_h ({img_h}): {y_max:.3f}")

    w_px = x_max - x_min
    h_px = y_max - y_min
    if w_px <= 0.0 or h_px <= 0.0 or (w_px * h_px) <= 0.0:
        errors.append(f"non-positive pixel box size/area: {w_px:.3f}x{h_px:.3f}")

    return len(errors) == 0, errors, (x_min, y_min, x_max, y_max)


def run_annotation_audit(
    project_root: Path,
    config_path: Path,
    visual_output_dir: Optional[Path] = None,
    audit_cfg: Optional[AnnotationAuditConfig] = None,
) -> AnnotationAuditResult:
    """Execute Task 02.2 YOLO label structure, geometry, anomaly, and visual audit."""
    if audit_cfg is None:
        audit_cfg = AnnotationAuditConfig()

    cfg = load_dataset_config(config_path)
    ds_cfg = cfg["dataset"]
    dataset_root = (project_root / ds_cfg["root"]).resolve()
    brands_cfg: Dict[int, str] = {int(k): str(v) for k, v in cfg["brands"].items()}
    valid_class_ids = set(brands_cfg.keys())

    # Check classes.txt consistency
    classes_list = load_classes(dataset_root / ds_cfg["classes_file"])
    expected_brands = [brands_cfg[i] for i in sorted(brands_cfg)]
    if classes_list != expected_brands:
        logger.warning("classes.txt %s differs from config %s", classes_list, expected_brands)

    # Load annotation_report.csv to retrieve flagged notes
    ann_df = pd.read_csv(
        dataset_root / ds_cfg["metadata"]["annotation_report"],
        keep_default_na=False,
    )
    notes_by_file: Dict[str, List[str]] = {}
    for _, row in ann_df.iterrows():
        note = str(row.get("note", "")).strip()
        if note:
            fname = str(row["filename"]).strip()
            notes_by_file.setdefault(fname, []).append(note)

    structure_errors: List[Dict[str, Any]] = []
    geometry_rows: List[Dict[str, Any]] = []
    stats_rows: List[Dict[str, Any]] = []
    boxes_by_image: Dict[str, List[Dict[str, Any]]] = {}

    for split in SPLITS:
        img_dir = dataset_root / ds_cfg[f"{split}_images"]
        lbl_dir = dataset_root / ds_cfg[f"{split}_labels"]

        for img_path in sorted(p for p in img_dir.iterdir() if p.is_file()):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                structure_errors.append(
                    {
                        "filename": img_path.name,
                        "split": split,
                        "line_no": 0,
                        "raw_line": "",
                        "error": "Missing corresponding label file",
                    }
                )
                continue

            with Image.open(img_path) as im:
                img_w, img_h = im.size

            parse_results = validate_yolo_label_file(
                lbl_path, valid_class_ids=valid_class_ids
            )
            if not parse_results:
                continue  # Negative image (empty label file)

            img_boxes: List[Dict[str, Any]] = []
            for box_idx, res in enumerate(parse_results):
                if res.error or res.box is None:
                    structure_errors.append(
                        {
                            "filename": img_path.name,
                            "split": split,
                            "line_no": res.line_no,
                            "raw_line": res.raw_line,
                            "error": res.error,
                        }
                    )
                    continue

                b = res.box
                geom_ok, geom_errors, (x_min, y_min, x_max, y_max) = _validate_box_geometry(
                    b.x_center,
                    b.y_center,
                    b.width,
                    b.height,
                    img_w,
                    img_h,
                    audit_cfg.boundary_eps,
                )

                w_px = x_max - x_min
                h_px = y_max - y_min
                area_px = w_px * h_px
                img_area = float(img_w * img_h)
                area_ratio = area_px / img_area if img_area > 0 else 0.0
                aspect_ratio = w_px / h_px if h_px > 0 else 0.0
                brand = brands_cfg.get(b.class_id, f"unknown_{b.class_id}")

                geometry_rows.append(
                    {
                        "filename": img_path.name,
                        "split": split,
                        "box_index": box_idx,
                        "class_id": b.class_id,
                        "brand": brand,
                        "image_width": img_w,
                        "image_height": img_h,
                        "x_center": b.x_center,
                        "y_center": b.y_center,
                        "width": b.width,
                        "height": b.height,
                        "x_min": round(x_min, 3),
                        "y_min": round(y_min, 3),
                        "x_max": round(x_max, 3),
                        "y_max": round(y_max, 3),
                        "is_valid": geom_ok,
                        "errors": "; ".join(geom_errors),
                    }
                )

                box_record = {
                    "filename": img_path.name,
                    "image_path": str(img_path),
                    "split": split,
                    "box_index": box_idx,
                    "class_id": b.class_id,
                    "brand": brand,
                    "image_width": img_w,
                    "image_height": img_h,
                    "x_center": b.x_center,
                    "y_center": b.y_center,
                    "width": b.width,
                    "height": b.height,
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max,
                    "width_px": round(w_px, 2),
                    "height_px": round(h_px, 2),
                    "area_px": round(area_px, 2),
                    "area_ratio": round(area_ratio, 6),
                    "aspect_ratio": round(aspect_ratio, 4),
                    "is_geometrically_valid": geom_ok,
                }
                img_boxes.append(box_record)

            boxes_by_image[img_path.name] = img_boxes

    # Compute intra-image IoU and class conflicts
    anomaly_rows: List[Dict[str, Any]] = []
    for fname, img_boxes in boxes_by_image.items():
        n_boxes = len(img_boxes)
        unique_classes = {bx["class_id"] for bx in img_boxes}
        has_class_conflict = len(unique_classes) > 1
        img_notes = "; ".join(notes_by_file.get(fname, []))

        for i, bx in enumerate(img_boxes):
            max_iou = 0.0
            box_i = (bx["x_min"], bx["y_min"], bx["x_max"], bx["y_max"])
            for j, other in enumerate(img_boxes):
                if i == j:
                    continue
                box_j = (other["x_min"], other["y_min"], other["x_max"], other["y_max"])
                max_iou = max(max_iou, compute_bbox_iou(box_i, box_j))

            stat_row = {
                "filename": bx["filename"],
                "split": bx["split"],
                "box_index": bx["box_index"],
                "class_id": bx["class_id"],
                "brand": bx["brand"],
                "image_width": bx["image_width"],
                "image_height": bx["image_height"],
                "width_px": bx["width_px"],
                "height_px": bx["height_px"],
                "area_px": bx["area_px"],
                "area_ratio": bx["area_ratio"],
                "aspect_ratio": bx["aspect_ratio"],
                "boxes_in_image": n_boxes,
                "max_same_image_iou": round(max_iou, 4),
                "same_image_class_conflict": has_class_conflict,
                "is_geometrically_valid": bx["is_geometrically_valid"],
                "annotation_report_note": img_notes,
            }
            stats_rows.append(stat_row)

            flags: List[str] = []
            if not bx["is_geometrically_valid"]:
                flags.append("geometrically_invalid")
            if (
                bx["area_ratio"] < audit_cfg.small_area_ratio
                or min(bx["width_px"], bx["height_px"]) < audit_cfg.small_min_dim_px
            ):
                flags.append("extremely_small_box")
            if bx["area_ratio"] > audit_cfg.large_area_ratio:
                flags.append("extremely_large_box")
            if (
                bx["aspect_ratio"] < audit_cfg.min_aspect_ratio
                or bx["aspect_ratio"] > audit_cfg.max_aspect_ratio
            ):
                flags.append("unusual_aspect_ratio")
            if max_iou >= audit_cfg.high_overlap_iou:
                flags.append("high_overlap_or_duplicate")
            if has_class_conflict:
                flags.append("multi_class_conflict")
            if img_notes:
                flags.append("flagged_in_annotation_report")

            if flags:
                anomaly_rows.append(
                    {
                        **stat_row,
                        "anomaly_flags": ";".join(flags),
                    }
                )

    structure_df = pd.DataFrame(
        structure_errors,
        columns=["filename", "split", "line_no", "raw_line", "error"],
    )
    geometry_df = pd.DataFrame(geometry_rows)
    stats_df = pd.DataFrame(stats_rows)
    anomaly_df = pd.DataFrame(
        anomaly_rows,
        columns=list(stats_df.columns) + ["anomaly_flags"] if not stats_df.empty else ["anomaly_flags"],
    )

    visual_files: List[Path] = []
    if visual_output_dir is not None:
        visual_files = _generate_visual_review(
            boxes_by_image=boxes_by_image,
            anomaly_df=anomaly_df,
            output_dir=visual_output_dir,
            brands_cfg=brands_cfg,
            seed=audit_cfg.random_seed,
        )

    report_md = _build_annotation_report_markdown(
        dataset_root=dataset_root,
        structure_df=structure_df,
        geometry_df=geometry_df,
        stats_df=stats_df,
        anomaly_df=anomaly_df,
        visual_files=visual_files,
        audit_cfg=audit_cfg,
    )

    return AnnotationAuditResult(
        label_structure_errors=structure_df,
        geometry_validation=geometry_df,
        box_statistics=stats_df,
        anomaly_candidates=anomaly_df,
        visual_review_files=visual_files,
        report_markdown=report_md,
    )


def _generate_visual_review(
    boxes_by_image: Dict[str, List[Dict[str, Any]]],
    anomaly_df: pd.DataFrame,
    output_dir: Path,
    brands_cfg: Dict[int, str],
    seed: int,
) -> List[Path]:
    """Generate separate audit overlays for flagged, anomalous, and representative samples."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected: Dict[str, str] = {}

    if not anomaly_df.empty:
        for _, row in anomaly_df.iterrows():
            fname = str(row["filename"])
            flags = str(row["anomaly_flags"])
            if fname in selected:
                selected[fname] = f"{selected[fname]}|{flags}"
            else:
                selected[fname] = flags

    # Add deterministic representative samples: 1 per brand across splits
    rng = random.Random(seed)
    for cid in sorted(brands_cfg):
        brand_files = sorted(
            [
                fname
                for fname, bxs in boxes_by_image.items()
                if any(b["class_id"] == cid for b in bxs) and fname not in selected
            ]
        )
        if brand_files:
            pick = rng.choice(brand_files)
            selected[pick] = f"representative_{brands_cfg[cid]}"

    # Ensure all 3 splits are represented
    for split in SPLITS:
        split_selected = [
            f for f in selected if boxes_by_image.get(f, [{}])[0].get("split") == split
        ]
        if not split_selected:
            pool = sorted(
                [f for f, bxs in boxes_by_image.items() if bxs and bxs[0]["split"] == split]
            )
            if pool:
                selected[rng.choice(pool)] = f"representative_{split}"

    saved_paths: List[Path] = []
    for fname, reason in sorted(selected.items()):
        bxs = boxes_by_image.get(fname, [])
        if not bxs:
            continue
        img_path = Path(bxs[0]["image_path"])
        split = bxs[0]["split"]
        out_path = output_dir / f"{split}_{Path(fname).stem}_review.png"
        render_audit_overlay(
            image_path=img_path,
            boxes_info=bxs,
            output_path=out_path,
            reason_tag=reason,
        )
        saved_paths.append(out_path)

    return saved_paths


def _build_annotation_report_markdown(
    dataset_root: Path,
    structure_df: pd.DataFrame,
    geometry_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    visual_files: List[Path],
    audit_cfg: AnnotationAuditConfig,
) -> str:
    """Build a factual Markdown summary for Task 02.2."""
    total_boxes = len(geometry_df)
    valid_boxes = int(geometry_df["is_valid"].sum()) if total_boxes else 0
    invalid_boxes = total_boxes - valid_boxes
    struct_err_count = len(structure_df)
    suspicious_images = int(anomaly_df["filename"].nunique()) if not anomaly_df.empty else 0
    suspicious_boxes = len(anomaly_df)

    # Per-brand statistics
    brand_summary = (
        stats_df.groupby(["class_id", "brand"], as_index=False)
        .agg(
            box_count=("area_px", "count"),
            min_area_ratio=("area_ratio", "min"),
            median_area_ratio=("area_ratio", "median"),
            max_area_ratio=("area_ratio", "max"),
            median_aspect_ratio=("aspect_ratio", "median"),
        )
        .round(5)
    )

    # Per-split statistics
    split_summary = (
        stats_df.groupby("split", as_index=False)
        .agg(
            box_count=("area_px", "count"),
            min_area_ratio=("area_ratio", "min"),
            median_area_ratio=("area_ratio", "median"),
            max_area_ratio=("area_ratio", "max"),
        )
        .round(5)
    )

    # Distribution summary
    dist_df = pd.DataFrame(
        [
            {
                "metric": "width_px",
                "min": round(float(stats_df["width_px"].min()), 2),
                "p05": round(float(stats_df["width_px"].quantile(0.05)), 2),
                "median": round(float(stats_df["width_px"].median()), 2),
                "p95": round(float(stats_df["width_px"].quantile(0.95)), 2),
                "max": round(float(stats_df["width_px"].max()), 2),
            },
            {
                "metric": "height_px",
                "min": round(float(stats_df["height_px"].min()), 2),
                "p05": round(float(stats_df["height_px"].quantile(0.05)), 2),
                "median": round(float(stats_df["height_px"].median()), 2),
                "p95": round(float(stats_df["height_px"].quantile(0.95)), 2),
                "max": round(float(stats_df["height_px"].max()), 2),
            },
            {
                "metric": "area_ratio",
                "min": round(float(stats_df["area_ratio"].min()), 6),
                "p05": round(float(stats_df["area_ratio"].quantile(0.05)), 6),
                "median": round(float(stats_df["area_ratio"].median()), 6),
                "p95": round(float(stats_df["area_ratio"].quantile(0.95)), 6),
                "max": round(float(stats_df["area_ratio"].max()), 6),
            },
            {
                "metric": "aspect_ratio",
                "min": round(float(stats_df["aspect_ratio"].min()), 3),
                "p05": round(float(stats_df["aspect_ratio"].quantile(0.05)), 3),
                "median": round(float(stats_df["aspect_ratio"].median()), 3),
                "p95": round(float(stats_df["aspect_ratio"].quantile(0.95)), 3),
                "max": round(float(stats_df["aspect_ratio"].max()), 3),
            },
        ]
    )

    lines = [
        "# SSPiano — YOLO Annotation Geometry & Quality Audit Report (Task 02.2)",
        "",
        f"- **Dataset Root**: `{dataset_root}`",
        f"- **Total Annotations Inspected**: {total_boxes}",
        f"- **Label Structure Errors**: {struct_err_count}",
        f"- **Geometrically Valid Boxes**: {valid_boxes}",
        f"- **Geometrically Invalid Boxes**: {invalid_boxes}",
        f"- **Statistically / Visually Flagged Boxes**: {suspicious_boxes} (across {suspicious_images} images)",
        f"- **Visual Review Overlays Generated**: {len(visual_files)}",
        "",
        "## 1. Configurable Anomaly Thresholds Used",
        "",
        f"- `small_area_ratio < {audit_cfg.small_area_ratio}` or `min(width_px, height_px) < {audit_cfg.small_min_dim_px}`",
        f"- `large_area_ratio > {audit_cfg.large_area_ratio}`",
        f"- `aspect_ratio < {audit_cfg.min_aspect_ratio}` or `aspect_ratio > {audit_cfg.max_aspect_ratio}`",
        f"- `max_same_image_iou >= {audit_cfg.high_overlap_iou}`",
        "",
        "## 2. Bounding Box Size & Aspect-Ratio Distributions",
        "",
        _df_to_markdown(dist_df),
        "",
        "## 3. Per-Brand Annotation Statistics",
        "",
        _df_to_markdown(brand_summary),
        "",
        "## 4. Per-Split Annotation Statistics",
        "",
        _df_to_markdown(split_summary),
        "",
        "## 5. Flagged Anomaly Candidates",
        "",
        _df_to_markdown(
            anomaly_df[
                [
                    "filename",
                    "split",
                    "brand",
                    "width_px",
                    "height_px",
                    "area_ratio",
                    "aspect_ratio",
                    "max_same_image_iou",
                    "anomaly_flags",
                    "annotation_report_note",
                ]
            ]
        )
        if not anomaly_df.empty
        else "No anomaly candidates flagged.",
        "",
    ]
    return "\n".join(lines)
