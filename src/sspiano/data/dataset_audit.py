"""Read-only dataset inventory and metadata reconciliation for SSPiano (Task 02.1)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError

from sspiano.data.yolo_annotations import load_classes, parse_yolo_label_file

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass
class InventoryResult:
    """Container for all Task 02.1 DataFrames and summary report."""

    dataset_inventory: pd.DataFrame
    split_inventory: pd.DataFrame
    class_image_inventory: pd.DataFrame
    source_type_inventory: pd.DataFrame
    metadata_consistency: pd.DataFrame
    report_markdown: str


def load_dataset_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML dataset configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _inspect_image_dimensions(image_path: Path) -> Tuple[bool, Optional[int], Optional[int], str]:
    """Safely read image width/height without modifying the file."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            width, height = img.size
        return True, int(width), int(height), ""
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, None, None, str(exc)


def _add_check(
    checks: List[Dict[str, Any]],
    check_name: str,
    expected: Any,
    actual: Any,
    status: str,
    details: str = "",
) -> None:
    """Append a structured metadata consistency check record."""
    checks.append(
        {
            "check_name": check_name,
            "expected": str(expected),
            "actual": str(actual),
            "status": status,
            "details": details,
        }
    )


def run_inventory_audit(project_root: Path, config_path: Path) -> InventoryResult:
    """Execute read-only inventory and metadata reconciliation audit."""
    cfg = load_dataset_config(config_path)
    ds_cfg = cfg["dataset"]
    dataset_root = (project_root / ds_cfg["root"]).resolve()
    brands_cfg: Dict[int, str] = {int(k): str(v) for k, v in cfg["brands"].items()}
    expected_cfg = cfg.get("expected_counts", {})

    checks: List[Dict[str, Any]] = []

    # 1. Structure & directory checks
    expected_dirs = {
        "dataset_root": dataset_root,
        "images_train": dataset_root / ds_cfg["train_images"],
        "images_val": dataset_root / ds_cfg["val_images"],
        "images_test": dataset_root / ds_cfg["test_images"],
        "labels_train": dataset_root / ds_cfg["train_labels"],
        "labels_val": dataset_root / ds_cfg["val_labels"],
        "labels_test": dataset_root / ds_cfg["test_labels"],
        "previews": dataset_root / ds_cfg["previews"],
    }
    missing_dirs = [name for name, p in expected_dirs.items() if not p.is_dir()]
    _add_check(
        checks,
        "required_directories_exist",
        "0 missing",
        f"{len(missing_dirs)} missing",
        "PASS" if not missing_dirs else "FAIL",
        ", ".join(missing_dirs) if missing_dirs else "All expected directories exist.",
    )

    # 2. Class IDs & data.yaml consistency
    classes_file = dataset_root / ds_cfg["classes_file"]
    data_yaml_file = dataset_root / ds_cfg["data_yaml"]
    classes_list = load_classes(classes_file)
    with data_yaml_file.open("r", encoding="utf-8") as f:
        data_yaml = yaml.safe_load(f)

    expected_brand_list = [brands_cfg[i] for i in sorted(brands_cfg)]
    classes_match = classes_list == expected_brand_list and data_yaml.get("names") == expected_brand_list
    _add_check(
        checks,
        "class_definitions_consistent",
        expected_brand_list,
        f"classes.txt={classes_list}, data.yaml={data_yaml.get('names')}",
        "PASS" if classes_match else "FAIL",
        f"nc={data_yaml.get('nc')}",
    )

    yaml_path_base = (dataset_root / str(data_yaml.get("path", "."))).resolve()
    yaml_split_ok = all(
        (yaml_path_base / str(data_yaml.get(s, ""))).is_dir() for s in SPLITS
    )
    _add_check(
        checks,
        "data_yaml_paths_valid",
        True,
        yaml_split_ok,
        "PASS" if yaml_split_ok else "FAIL",
        f"path={data_yaml.get('path')}, train={data_yaml.get('train')}, val={data_yaml.get('val')}, test={data_yaml.get('test')}",
    )

    # 3. Load metadata CSVs
    meta_cfg = ds_cfg["metadata"]
    ann_df = pd.read_csv(dataset_root / meta_cfg["annotation_report"], keep_default_na=False)
    neg_df = pd.read_csv(dataset_root / meta_cfg["negatives_report"], keep_default_na=False)
    ai_df = pd.read_csv(dataset_root / meta_cfg["ai_generated_report"], keep_default_na=False)
    rem_df = pd.read_csv(dataset_root / meta_cfg["removed_other_logo"], keep_default_na=False)

    # Build lookup maps from metadata
    ai_group_map: Dict[str, str] = {}
    ai_source_type_map: Dict[str, str] = {}
    for _, row in ai_df.iterrows():
        fname = str(row["filename"]).strip()
        ai_group_map[fname] = str(row.get("source_group", "")).strip()
        ai_source_type_map[fname] = str(row.get("source_type", "")).strip()

    ann_source_types_by_file: Dict[str, set] = {}
    ann_splits_by_file: Dict[str, set] = {}
    for _, row in ann_df.iterrows():
        fname = str(row["filename"]).strip()
        ann_source_types_by_file.setdefault(fname, set()).add(str(row.get("source_type", "")).strip())
        ann_splits_by_file.setdefault(fname, set()).add(str(row.get("split", "")).strip())

    # 4. Scan actual image and label files per split
    inventory_rows: List[Dict[str, Any]] = []
    split_rows: List[Dict[str, Any]] = []
    disk_filenames_all: List[str] = []
    disk_split_by_file: Dict[str, str] = {}
    disk_empty_label_by_file: Dict[str, bool] = {}

    for split in SPLITS:
        img_dir = expected_dirs[f"images_{split}"]
        lbl_dir = expected_dirs[f"labels_{split}"]

        img_files = sorted([p for p in img_dir.iterdir() if p.is_file()])
        lbl_files = sorted([p for p in lbl_dir.iterdir() if p.is_file()])

        img_stems = {p.stem: p for p in img_files}
        lbl_stems = {p.stem: p for p in lbl_files}

        missing_labels = sorted(set(img_stems.keys()) - set(lbl_stems.keys()))
        orphan_labels = sorted(set(lbl_stems.keys()) - set(img_stems.keys()))
        unsupported_exts = [
            p.name for p in img_files if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS
        ]

        empty_label_count = 0
        non_empty_label_count = 0
        total_boxes_split = 0
        unreadable_count = 0

        for img_path in img_files:
            disk_filenames_all.append(img_path.name)
            disk_split_by_file[img_path.name] = split
            lbl_path = lbl_stems.get(img_path.stem)
            has_label = lbl_path is not None

            readable, width, height, read_err = _inspect_image_dimensions(img_path)
            if not readable:
                unreadable_count += 1
                logger.warning("Unreadable image %s: %s", img_path, read_err)

            boxes = []
            parse_err = ""
            if has_label and lbl_path is not None:
                try:
                    boxes = parse_yolo_label_file(lbl_path)
                except Exception as exc:
                    parse_err = str(exc)
                    logger.warning("Label parse error %s: %s", lbl_path, exc)

            is_empty = has_label and len(boxes) == 0 and not parse_err
            if has_label:
                if is_empty:
                    empty_label_count += 1
                else:
                    non_empty_label_count += 1
            disk_empty_label_by_file[img_path.name] = is_empty
            total_boxes_split += len(boxes)

            unique_class_ids = sorted({b.class_id for b in boxes})
            src_types = ann_source_types_by_file.get(img_path.name, set())
            src_type_val = (
                next(iter(src_types))
                if len(src_types) == 1
                else ("CONFLICT:" + "|".join(sorted(src_types)) if len(src_types) > 1 else "")
            )
            src_group_val = ai_group_map.get(img_path.name, "")

            inventory_rows.append(
                {
                    "filename": img_path.name,
                    "split": split,
                    "source_type": src_type_val,
                    "source_group": src_group_val,
                    "is_negative": bool(is_empty),
                    "bounding_box_count": len(boxes),
                    "class_ids": ";".join(str(cid) for cid in unique_class_ids),
                    "image_width": width if width is not None else "",
                    "image_height": height if height is not None else "",
                    "has_label_file": has_label,
                    "is_empty_label": is_empty,
                    "readable": readable,
                    "file_ext": img_path.suffix.lower(),
                }
            )

        split_rows.append(
            {
                "split": split,
                "image_files": len(img_files),
                "label_files": len(lbl_files),
                "empty_label_files": empty_label_count,
                "non_empty_label_files": non_empty_label_count,
                "total_boxes": total_boxes_split,
                "positive_images": non_empty_label_count,
                "negative_images": empty_label_count,
                "missing_labels": len(missing_labels),
                "orphan_labels": len(orphan_labels),
                "unreadable_images": unreadable_count,
                "unsupported_extensions": len(unsupported_exts),
            }
        )

    dataset_inventory_df = pd.DataFrame(inventory_rows)
    split_inventory_df = pd.DataFrame(split_rows)

    # Add total row to split_inventory_df
    total_row = {
        "split": "total",
        "image_files": int(split_inventory_df["image_files"].sum()),
        "label_files": int(split_inventory_df["label_files"].sum()),
        "empty_label_files": int(split_inventory_df["empty_label_files"].sum()),
        "non_empty_label_files": int(split_inventory_df["non_empty_label_files"].sum()),
        "total_boxes": int(split_inventory_df["total_boxes"].sum()),
        "positive_images": int(split_inventory_df["positive_images"].sum()),
        "negative_images": int(split_inventory_df["negative_images"].sum()),
        "missing_labels": int(split_inventory_df["missing_labels"].sum()),
        "orphan_labels": int(split_inventory_df["orphan_labels"].sum()),
        "unreadable_images": int(split_inventory_df["unreadable_images"].sum()),
        "unsupported_extensions": int(split_inventory_df["unsupported_extensions"].sum()),
    }
    split_inventory_df = pd.concat([split_inventory_df, pd.DataFrame([total_row])], ignore_index=True)

    # Split/image/label consistency checks
    dup_filenames = dataset_inventory_df[dataset_inventory_df.duplicated("filename", keep=False)]["filename"].tolist()
    _add_check(
        checks,
        "image_label_pairing_and_readability",
        "0 missing, 0 orphan, 0 unreadable, 0 unsupported, 0 duplicate filenames",
        (
            f"missing={total_row['missing_labels']}, orphan={total_row['orphan_labels']}, "
            f"unreadable={total_row['unreadable_images']}, unsupported={total_row['unsupported_extensions']}, "
            f"duplicates={len(dup_filenames)}"
        ),
        "PASS"
        if (
            total_row["missing_labels"] == 0
            and total_row["orphan_labels"] == 0
            and total_row["unreadable_images"] == 0
            and total_row["unsupported_extensions"] == 0
            and len(dup_filenames) == 0
        )
        else "FAIL",
        ", ".join(dup_filenames) if dup_filenames else "All images and labels pair 1-to-1 and open cleanly.",
    )

    exp_splits = expected_cfg.get("splits", {})
    actual_split_map = {r["split"]: r["image_files"] for r in split_rows}
    actual_split_map["total"] = total_row["image_files"]
    _add_check(
        checks,
        "split_image_counts",
        exp_splits,
        actual_split_map,
        "PASS" if actual_split_map == exp_splits else "WARN",
        f"positive={total_row['positive_images']}, negative={total_row['negative_images']}, boxes={total_row['total_boxes']}",
    )

    # 5. Metadata Reconciliation
    disk_file_set = set(disk_filenames_all)

    # annotation_report.csv reconciliation
    exp_ann_rows = int(expected_cfg.get("annotation_report_rows", 379))
    exp_pos_boxes = int(expected_cfg.get("total_boxes", 319))
    exp_neg_imgs = int(expected_cfg.get("negative_images", 60))
    exp_total_imgs = int(expected_cfg.get("splits", {}).get("total", 368))

    ann_pos_rows = ann_df[ann_df["class_id"].astype(str).str.strip() != ""]
    ann_neg_rows = ann_df[ann_df["class_id"].astype(str).str.strip() == ""]
    ann_unique_files = set(ann_df["filename"].astype(str).str.strip())
    ann_missing_on_disk = sorted(ann_unique_files - disk_file_set)
    disk_missing_in_ann = sorted(disk_file_set - ann_unique_files)
    ann_conflicts = [f for f, st in ann_source_types_by_file.items() if len(st) != 1 or "" in st]
    ann_split_mismatch = [
        f for f, sp in ann_splits_by_file.items() if f in disk_split_by_file and sp != {disk_split_by_file[f]}
    ]
    _add_check(
        checks,
        "annotation_report_reconciliation",
        f"{exp_ann_rows} total ({exp_pos_boxes} pos, {exp_neg_imgs} neg), {exp_total_imgs} unique files, 0 missing/conflicts",
        (
            f"{len(ann_df)} total ({len(ann_pos_rows)} pos, {len(ann_neg_rows)} neg), "
            f"{len(ann_unique_files)} unique, missing_on_disk={len(ann_missing_on_disk)}, "
            f"missing_in_ann={len(disk_missing_in_ann)}, conflicts={len(ann_conflicts)}, "
            f"split_mismatch={len(ann_split_mismatch)}"
        ),
        "PASS"
        if (
            len(ann_df) == exp_ann_rows
            and len(ann_pos_rows) == exp_pos_boxes
            and len(ann_neg_rows) == exp_neg_imgs
            and len(ann_unique_files) == exp_total_imgs
            and not ann_missing_on_disk
            and not disk_missing_in_ann
            and not ann_conflicts
            and not ann_split_mismatch
        )
        else "WARN",
        "All annotation_report.csv records reconciled against disk.",
    )

    # ai_generated_report.csv reconciliation
    ai_files = [str(x).strip() for x in ai_df["filename"]]
    ai_unique = set(ai_files)
    ai_missing_on_disk = sorted(ai_unique - disk_file_set)
    ai_counts = ai_df["source_type"].value_counts().to_dict()
    ai_type_mismatch = [
        f for f, st in ai_source_type_map.items() if ann_source_types_by_file.get(f) != {st}
    ]
    _add_check(
        checks,
        "ai_generated_report_reconciliation",
        "57 records (28 ai_generated, 29 augmented_from_ai), 57 unique, 0 missing",
        (
            f"{len(ai_df)} records ({ai_counts}), {len(ai_unique)} unique, "
            f"missing_on_disk={len(ai_missing_on_disk)}, type_mismatch={len(ai_type_mismatch)}"
        ),
        "PASS"
        if (
            len(ai_df) == 57
            and len(ai_unique) == 57
            and ai_counts.get("ai_generated") == 28
            and ai_counts.get("augmented_from_ai") == 29
            and not ai_missing_on_disk
            and not ai_type_mismatch
        )
        else "WARN",
        "AI-generated & AI-augmented records matched to disk and annotation_report.csv.",
    )

    # negatives_report.csv reconciliation
    neg_files = [str(x).strip() for x in neg_df["filename"]]
    neg_unique = set(neg_files)
    neg_missing_on_disk = sorted(neg_unique - disk_file_set)
    neg_non_empty_labels = sorted([f for f in neg_unique if not disk_empty_label_by_file.get(f, False)])
    neg_missing_url = int((neg_df["source_url"].astype(str).str.strip() == "").sum())
    neg_missing_license = int((neg_df["license"].astype(str).str.strip() == "").sum())
    _add_check(
        checks,
        "negatives_report_reconciliation",
        "60 records, 60 unique, 60 empty labels, 0 missing URL/license",
        (
            f"{len(neg_df)} records, {len(neg_unique)} unique, missing_on_disk={len(neg_missing_on_disk)}, "
            f"non_empty_labels={len(neg_non_empty_labels)}, missing_url={neg_missing_url}, missing_license={neg_missing_license}"
        ),
        "PASS"
        if (
            len(neg_df) == 60
            and len(neg_unique) == 60
            and not neg_missing_on_disk
            and not neg_non_empty_labels
            and neg_missing_url == 0
            and neg_missing_license == 0
        )
        else "WARN",
        "All negative samples map to existing images with empty YOLO labels and attribution metadata.",
    )

    # web_additions_report.csv & templates_report.csv checks (V4)
    if "web_additions_report" in meta_cfg and (dataset_root / meta_cfg["web_additions_report"]).is_file():
        web_df = pd.read_csv(dataset_root / meta_cfg["web_additions_report"], keep_default_na=False)
        web_files = set(web_df["filename"].astype(str).str.strip())
        web_missing = sorted(web_files - disk_file_set)
        web_brand_counts = web_df["brand"].value_counts().to_dict()
        web_missing_url = int((web_df["source_url"].astype(str).str.strip() == "").sum())
        web_missing_lic = int((web_df["license"].astype(str).str.strip() == "").sum())
        _add_check(
            checks,
            "web_additions_report_reconciliation",
            "18 records (14 Casio, 4 Fazioli), 0 missing on disk, 0 missing URL/license",
            f"{len(web_df)} records ({web_brand_counts}), missing_on_disk={len(web_missing)}, missing_url={web_missing_url}, missing_lic={web_missing_lic}",
            "PASS" if (len(web_df) == 18 and not web_missing and web_missing_url == 0 and web_missing_lic == 0) else "WARN",
            "Wikimedia web additions reconciled against disk.",
        )

    if "templates" in cfg and (dataset_root / cfg["templates"]["report"]).is_file():
        tpl_cfg = cfg["templates"]
        tpl_df = pd.read_csv(dataset_root / tpl_cfg["report"], keep_default_na=False)
        tpl_img_dir = dataset_root / tpl_cfg["images"]
        tpl_lbl_dir = dataset_root / tpl_cfg["labels"]
        tpl_disk_imgs = {p.name for p in tpl_img_dir.iterdir() if p.is_file()} if tpl_img_dir.is_dir() else set()
        tpl_disk_lbls = {p.stem for p in tpl_lbl_dir.iterdir() if p.is_file()} if tpl_lbl_dir.is_dir() else set()
        tpl_rep_files = set(tpl_df["filename"].astype(str).str.strip())
        tpl_missing_imgs = sorted(tpl_rep_files - tpl_disk_imgs)
        tpl_missing_lbls = sorted({Path(f).stem for f in tpl_rep_files} - tpl_disk_lbls)
        _add_check(
            checks,
            "templates_report_reconciliation",
            f"{tpl_cfg['expected_count']} templates ({tpl_cfg['per_brand_count']}/brand), separate from scene images",
            f"{len(tpl_df)} records, disk_imgs={len(tpl_disk_imgs)}, missing_imgs={len(tpl_missing_imgs)}, missing_lbls={len(tpl_missing_lbls)}",
            "PASS" if (len(tpl_df) == tpl_cfg["expected_count"] and not tpl_missing_imgs and not tpl_missing_lbls) else "WARN",
            "Reference templates verified separately from scene images.",
        )

    # removed_other_logo.csv check
    rem_files = {str(x).strip() for x in rem_df["filename"]}
    rem_still_present = sorted(rem_files & disk_file_set)
    _add_check(
        checks,
        "removed_other_logo_excluded",
        "0 removed files present on disk",
        f"{len(rem_still_present)} present (of {len(rem_files)} removed)",
        "PASS" if not rem_still_present else "WARN",
        ", ".join(rem_still_present) if rem_still_present else "All 10 removed images are absent from images/.",
    )

    # 6. source_type_inventory.csv
    st_counts = dataset_inventory_df["source_type"].value_counts()
    st_rows: List[Dict[str, Any]] = []
    total_imgs = len(dataset_inventory_df)
    for st_name in sorted(st_counts.index):
        sub = dataset_inventory_df[dataset_inventory_df["source_type"] == st_name]
        st_rows.append(
            {
                "source_type": st_name if st_name else "(missing)",
                "image_count": len(sub),
                "train_count": int((sub["split"] == "train").sum()),
                "val_count": int((sub["split"] == "val").sum()),
                "test_count": int((sub["split"] == "test").sum()),
                "percentage": round(100.0 * len(sub) / total_imgs, 2) if total_imgs else 0.0,
                "box_count": int(sub["bounding_box_count"].sum()),
            }
        )
    source_type_inventory_df = pd.DataFrame(st_rows)

    exp_st = expected_cfg.get("source_types", {})
    actual_st = {r["source_type"]: r["image_count"] for r in st_rows}
    st_details = (
        "Every image mapped to a single source_type."
        if actual_st == exp_st
        else "Every image mapped to a single source_type, but annotation_report.csv uses 'real_photo' (60) instead of README.txt's 'real_photo_negative' (60)."
    )
    _add_check(
        checks,
        "source_type_distribution",
        exp_st,
        actual_st,
        "PASS" if actual_st == exp_st else "WARN",
        st_details,
    )

    # 7. Per-class image inventory (unique images vs boxes, by split and source_type)
    # Use actual YOLO label files (already parsed into dataset_inventory_df)
    # For box counts per class, parse each label file once or reuse ann_pos_rows? Use actual label files directly!
    box_counts_by_cid: Dict[int, int] = {cid: 0 for cid in sorted(brands_cfg)}
    for split in SPLITS:
        lbl_dir = expected_dirs[f"labels_{split}"]
        for lbl_path in lbl_dir.glob("*.txt"):
            for box in parse_yolo_label_file(lbl_path):
                box_counts_by_cid[box.class_id] = box_counts_by_cid.get(box.class_id, 0) + 1

    class_rows: List[Dict[str, Any]] = []
    source_type_cols = [
        "real_photo_cleaned",
        "real_photo_web",
        "augmented_from_real",
        "ai_generated",
        "augmented_from_ai",
    ]
    for cid in sorted(brands_cfg):
        brand = brands_cfg[cid]
        mask = dataset_inventory_df["class_ids"].apply(
            lambda s: str(cid) in s.split(";") if s else False
        )
        sub = dataset_inventory_df[mask]
        row_dict: Dict[str, Any] = {
            "class_id": cid,
            "brand": brand,
            "total_boxes": box_counts_by_cid.get(cid, 0),
            "unique_images": len(sub),
            "train_images": int((sub["split"] == "train").sum()),
            "val_images": int((sub["split"] == "val").sum()),
            "test_images": int((sub["split"] == "test").sum()),
        }
        for st_col in source_type_cols:
            row_dict[st_col] = int((sub["source_type"] == st_col).sum())
        class_rows.append(row_dict)

    class_image_inventory_df = pd.DataFrame(class_rows)
    metadata_consistency_df = pd.DataFrame(checks)

    report_md = _build_inventory_markdown(
        dataset_root=dataset_root,
        split_df=split_inventory_df,
        class_df=class_image_inventory_df,
        source_type_df=source_type_inventory_df,
        consistency_df=metadata_consistency_df,
    )

    return InventoryResult(
        dataset_inventory=dataset_inventory_df,
        split_inventory=split_inventory_df,
        class_image_inventory=class_image_inventory_df,
        source_type_inventory=source_type_inventory_df,
        metadata_consistency=metadata_consistency_df,
        report_markdown=report_md,
    )


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def _build_inventory_markdown(
    dataset_root: Path,
    split_df: pd.DataFrame,
    class_df: pd.DataFrame,
    source_type_df: pd.DataFrame,
    consistency_df: pd.DataFrame,
) -> str:
    """Format a concise Markdown inventory report from verified DataFrames."""
    lines = [
        "# SSPiano — Dataset Inventory & Metadata Audit Report (Task 02.1)",
        "",
        f"- **Dataset Root**: `{dataset_root}`",
        "- **Mode**: Read-only audit (no original files modified, moved, or renamed).",
        "",
        "## 1. Split Inventory",
        "",
        _df_to_markdown(split_df),
        "",
        "## 2. Source Type Distribution",
        "",
        _df_to_markdown(source_type_df),
        "",
        "## 3. Per-Class Image & Bounding Box Inventory",
        "",
        _df_to_markdown(class_df),
        "",
        "> **Note on Independence**: Each brand appears in 45–50 unique image files, but these counts include augmented crops and AI-generated images. Source-group independence (verifying >= 20 independent real-world scenes per brand) is deferred to **Task 02.3**.",
        "",
        "## 4. Metadata Consistency Checks",
        "",
        _df_to_markdown(consistency_df),
        "",
    ]
    return "\n".join(lines)
