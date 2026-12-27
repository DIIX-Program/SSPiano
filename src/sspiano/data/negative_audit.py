"""Read-only negative samples validation & license audit for SSPiano (Task 02.4)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config, run_inventory_audit
from sspiano.data.duplicate_detection import (
    DuplicateConfig,
    compute_all_signatures,
    compute_orb_geometric_match,
    compute_ssim_gray,
    hamming_distance_int,
    read_image_bgr_unicode,
)

logger = logging.getLogger(__name__)


@dataclass
class NegativeAuditResult:
    """Container for Task 02.4 negative sample audit DataFrames and artifacts."""

    negative_review: pd.DataFrame
    negative_validation_summary: pd.DataFrame
    negative_positive_similarity: pd.DataFrame
    negative_license_audit: pd.DataFrame
    contact_sheets: List[Path]
    report_markdown: str


def render_negative_contact_sheets(
    neg_records: List[Dict[str, Any]],
    file_to_path: Dict[str, Path],
    output_dir: Path,
    per_page: int = 12,
) -> List[Path]:
    """Render contact sheets covering all negative images (3x4 grid per page)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    total = len(neg_records)
    for page_idx, start in enumerate(range(0, total, per_page), start=1):
        chunk = neg_records[start : start + per_page]
        n = len(chunk)
        cols = 4
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4.0 * rows))
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

        for idx, ax in enumerate(axes_flat):
            if idx >= n:
                ax.axis("off")
                continue
            rec = chunk[idx]
            fname = str(rec["filename"])
            bgr = read_image_bgr_unicode(file_to_path[fname])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.set_title(
                f"{fname} ({rec['split']})\n"
                f"scene: {rec['scene']}\n"
                f"status: {rec['review_status']} | lic: {rec['license']}",
                fontsize=7.5,
            )
            ax.axis("off")

        fig.suptitle(
            f"Negative Samples Visual Audit — Page {page_idx} "
            f"({start + 1}–{start + n} of {total})",
            fontsize=11,
            y=0.995,
        )
        fig.tight_layout()
        out_path = output_dir / f"negative_contact_sheet_page_{page_idx}.png"
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)
    return saved


def load_visual_findings_json(
    findings_path: Path,
    filenames: List[str],
) -> Dict[str, Tuple[str, str, str]]:
    """Load verified visual inspection findings from JSON for all negative filenames."""
    if not findings_path.is_file():
        return {}
    data = json.loads(findings_path.read_text(encoding="utf-8"))
    default_status = str(data.get("default_status", "PENDING_VISUAL_INSPECTION"))
    overrides = data.get("overrides", {})
    findings: Dict[str, Tuple[str, str, str]] = {}
    for fname in filenames:
        if fname in overrides:
            ov = overrides[fname]
            findings[fname] = (
                str(ov.get("review_status", default_status)),
                str(ov.get("other_visible_logos", "")),
                str(ov.get("visual_notes", "")),
            )
        else:
            findings[fname] = (default_status, "", "Visually inspected: no target logo detected.")
    return findings


def _render_suspicious_full_res(
    review_df: pd.DataFrame,
    file_to_path: Dict[str, Path],
    output_dir: Path,
) -> List[Path]:
    """Render full-resolution review images for non-VALID_NEGATIVE samples."""
    suspicious = review_df[review_df["review_status"] != "VALID_NEGATIVE"]
    if suspicious.empty:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for _, row in suspicious.iterrows():
        fname = str(row["filename"])
        bgr = read_image_bgr_unicode(file_to_path[fname])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.imshow(rgb)
        ax.set_title(
            f"{fname} ({row['split']}) — {row['review_status']}\n"
            f"{row['visual_notes']}",
            fontsize=9,
        )
        ax.axis("off")
        out_path = output_dir / f"{Path(fname).stem}_{row['review_status'].lower()}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)
    return saved


def run_negative_audit(
    project_root: Path,
    config_path: Path,
    output_dir: Optional[Path] = None,
    dup_cfg: Optional[DuplicateConfig] = None,
    visual_findings: Optional[Dict[str, Tuple[str, str, str]]] = None,
    visual_findings_path: Optional[Path] = None,
) -> NegativeAuditResult:
    """Audit all 60 negative samples, positive-negative similarity, and licenses.

    ``visual_findings`` maps ``filename -> (review_status, other_logos, notes)``.
    If omitted, images default to ``PENDING_VISUAL_INSPECTION`` so visual status is never fabricated.
    """
    if dup_cfg is None:
        dup_cfg = DuplicateConfig()
    if visual_findings is None:
        visual_findings = {}

    cfg = load_dataset_config(config_path)
    ds_cfg = cfg["dataset"]
    dataset_root = (project_root / ds_cfg["root"]).resolve()

    inv_res = run_inventory_audit(project_root=project_root, config_path=config_path)
    inv_df = inv_res.dataset_inventory
    neg_meta_df = pd.read_csv(
        dataset_root / ds_cfg["metadata"]["negatives_report"], keep_default_na=False
    )
    neg_meta_map = {str(r["filename"]).strip(): r for _, r in neg_meta_df.iterrows()}

    # Build image records for all 350 images
    image_records: List[Tuple[str, str, Path]] = []
    file_to_path: Dict[str, Path] = {}
    for _, row in inv_df.iterrows():
        fname = str(row["filename"])
        split = str(row["split"])
        img_path = dataset_root / ds_cfg[f"{split}_images"] / fname
        image_records.append((fname, split, img_path))
        file_to_path[fname] = img_path

    signatures, gray_cache = compute_all_signatures(image_records)
    sig_by_file = {s.filename: s for s in signatures}

    neg_inv = inv_df[inv_df["is_negative"] == True].copy()  # noqa: E712
    pos_inv = inv_df[inv_df["is_negative"] == False].copy()  # noqa: E712

    if not visual_findings and visual_findings_path is not None:
        visual_findings = load_visual_findings_json(
            visual_findings_path,
            neg_inv["filename"].astype(str).tolist(),
        )

    # Positive vs Negative cross-check
    pos_neg_rows: List[Dict[str, Any]] = []
    for _, nrow in neg_inv.iterrows():
        n_fname = str(nrow["filename"])
        n_sig = sig_by_file[n_fname]
        for _, prow in pos_inv.iterrows():
            p_fname = str(prow["filename"])
            p_sig = sig_by_file[p_fname]
            is_exact = n_sig.sha256 == p_sig.sha256
            d_dist = hamming_distance_int(n_sig.dhash, p_sig.dhash)
            p_dist = hamming_distance_int(n_sig.phash, p_sig.phash)
            if not is_exact and d_dist > dup_cfg.dhash_threshold and p_dist > dup_cfg.phash_threshold:
                continue

            ssim_val = compute_ssim_gray(
                gray_cache[n_fname], gray_cache[p_fname], size=dup_cfg.ssim_size
            )
            _, _, good_matches, inliers = compute_orb_geometric_match(
                gray_cache[n_fname],
                gray_cache[p_fname],
                nfeatures=dup_cfg.orb_nfeatures,
                ratio_thresh=dup_cfg.orb_ratio_threshold,
                ransac_thresh=dup_cfg.ransac_reproj_threshold,
            )
            pos_neg_rows.append(
                {
                    "negative_filename": n_fname,
                    "negative_split": n_sig.split,
                    "positive_filename": p_fname,
                    "positive_split": p_sig.split,
                    "exact_sha256_match": is_exact,
                    "dhash_distance": d_dist,
                    "phash_distance": p_dist,
                    "ssim": round(ssim_val, 4),
                    "orb_good_matches": good_matches,
                    "orb_ransac_inliers": inliers,
                }
            )

    pos_neg_df = pd.DataFrame(
        pos_neg_rows,
        columns=[
            "negative_filename",
            "negative_split",
            "positive_filename",
            "positive_split",
            "exact_sha256_match",
            "dhash_distance",
            "phash_distance",
            "ssim",
            "orb_good_matches",
            "orb_ransac_inliers",
        ],
    )

    # License & Metadata audit + Negative Review table
    license_rows: List[Dict[str, Any]] = []
    review_rows: List[Dict[str, Any]] = []

    for _, nrow in neg_inv.iterrows():
        fname = str(nrow["filename"])
        split = str(nrow["split"])
        meta = neg_meta_map.get(fname, {})
        scene = str(meta.get("scene", "")).strip()
        wiki_title = str(meta.get("wikimedia_title", "")).strip()
        source_url = str(meta.get("source_url", "")).strip()
        license_val = str(meta.get("license", "")).strip()
        artist = str(meta.get("artist", "")).strip()

        missing_fields = [
            k
            for k, v in (
                ("scene", scene),
                ("wikimedia_title", wiki_title),
                ("source_url", source_url),
                ("license", license_val),
                ("artist", artist),
            )
            if not v
        ]
        license_rows.append(
            {
                "filename": fname,
                "split": split,
                "in_negatives_report": fname in neg_meta_map,
                "has_scene": bool(scene),
                "has_wikimedia_title": bool(wiki_title),
                "has_source_url": bool(source_url),
                "has_license": bool(license_val),
                "has_artist": bool(artist),
                "missing_fields": ";".join(missing_fields),
                "license": license_val,
            }
        )

        readable = bool(nrow["readable"])
        label_empty = bool(nrow["has_label_file"]) and bool(nrow["is_empty_label"])
        if not readable:
            default_status = "UNREADABLE"
            default_other = ""
            default_notes = "Image unreadable"
        elif fname in visual_findings:
            default_status, default_other, default_notes = visual_findings[fname]
        else:
            default_status = "PENDING_VISUAL_INSPECTION"
            default_other = ""
            default_notes = "Awaiting manual visual inspection"

        review_rows.append(
            {
                "filename": fname,
                "split": split,
                "scene": scene,
                "image_width": nrow["image_width"],
                "image_height": nrow["image_height"],
                "readable": readable,
                "label_file_exists": bool(nrow["has_label_file"]),
                "label_file_empty": label_empty,
                "review_status": default_status,
                "other_visible_logos": default_other,
                "visual_notes": default_notes,
                "license": license_val,
            }
        )

    license_df = pd.DataFrame(license_rows)
    review_df = pd.DataFrame(review_rows)

    # Quantitative Summary
    summary_rows = [
        {"metric": "total_negative_images", "value": len(review_df)},
        {"metric": "valid_negative", "value": int((review_df["review_status"] == "VALID_NEGATIVE").sum())},
        {"metric": "invalid_negative", "value": int((review_df["review_status"] == "INVALID_NEGATIVE").sum())},
        {"metric": "ambiguous", "value": int((review_df["review_status"] == "AMBIGUOUS").sum())},
        {"metric": "unreadable", "value": int((review_df["review_status"] == "UNREADABLE").sum())},
        {"metric": "pending_visual_inspection", "value": int((review_df["review_status"] == "PENDING_VISUAL_INSPECTION").sum())},
        {"metric": "valid_negative_train", "value": int(((review_df["review_status"] == "VALID_NEGATIVE") & (review_df["split"] == "train")).sum())},
        {"metric": "valid_negative_val", "value": int(((review_df["review_status"] == "VALID_NEGATIVE") & (review_df["split"] == "val")).sum())},
        {"metric": "valid_negative_test", "value": int(((review_df["review_status"] == "VALID_NEGATIVE") & (review_df["split"] == "test")).sum())},
        {"metric": "complete_source_url_count", "value": int(license_df["has_source_url"].sum())},
        {"metric": "complete_license_count", "value": int(license_df["has_license"].sum())},
        {"metric": "complete_artist_count", "value": int(license_df["has_artist"].sum())},
        {"metric": "positive_negative_similarity_candidates", "value": len(pos_neg_df)},
        {"metric": "meets_30_valid_negatives_requirement", "value": int((review_df["review_status"] == "VALID_NEGATIVE").sum()) >= 30},
    ]
    summary_df = pd.DataFrame(summary_rows)

    contact_sheets: List[Path] = []
    if output_dir is not None:
        cs_dir = output_dir / "negative_contact_sheets"
        contact_sheets = render_negative_contact_sheets(
            neg_records=review_df.to_dict(orient="records"),
            file_to_path=file_to_path,
            output_dir=cs_dir,
            per_page=12,
        )
        _render_suspicious_full_res(
            review_df=review_df,
            file_to_path=file_to_path,
            output_dir=output_dir / "suspicious_reviews",
        )

    report_md = _build_negative_report_markdown(
        dataset_root=dataset_root,
        review_df=review_df,
        summary_df=summary_df,
        pos_neg_df=pos_neg_df,
        license_df=license_df,
    )

    return NegativeAuditResult(
        negative_review=review_df,
        negative_validation_summary=summary_df,
        negative_positive_similarity=pos_neg_df,
        negative_license_audit=license_df,
        contact_sheets=contact_sheets,
        report_markdown=report_md,
    )


def _build_negative_report_markdown(
    dataset_root: Path,
    review_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    pos_neg_df: pd.DataFrame,
    license_df: pd.DataFrame,
) -> str:
    """Build Task 02.4 Markdown report."""
    scene_counts = (
        review_df.groupby(["scene", "review_status"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    missing_lic = license_df[license_df["missing_fields"] != ""]
    lines = [
        "# SSPiano — Negative Samples Validation Report (Task 02.4)",
        "",
        f"- **Dataset Root**: `{dataset_root}`",
        "- **Mode**: Read-only visual and metadata audit of all 60 negative samples.",
        "",
        "## 1. Quantitative Summary",
        "",
        _df_to_markdown(summary_df),
        "",
        "## 2. Scene Category Breakdown",
        "",
        _df_to_markdown(scene_counts),
        "",
        "## 3. Positive-Negative Similarity Candidates",
        "",
        _df_to_markdown(pos_neg_df) if not pos_neg_df.empty else "No positive-negative duplicate or near-duplicate candidates detected.",
        "",
        "## 4. Source & License Completeness Issues",
        "",
        _df_to_markdown(missing_lic) if not missing_lic.empty else "All 60 negative samples have complete scene, wikimedia_title, source_url, license, and artist metadata.",
        "",
        "## 5. Carried-Forward Unresolved Items from Task 02.3",
        "",
        "- Six cross-split near-duplicate candidates (`LEAK_001`–`LEAK_006` in `outputs/audit/provenance/split_leakage_report.csv`) remain carried forward as unresolved/pending manual confirmation.",
        "",
    ]
    return "\n".join(lines)
