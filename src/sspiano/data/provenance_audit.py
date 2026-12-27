"""Source provenance and augmentation lineage audit for SSPiano (Task 02.3.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sspiano.data.duplicate_detection import (
    DuplicateConfig,
    compute_orb_geometric_match,
    compute_ssim_gray,
)

AUG_SUFFIX_RE = re.compile(r"_aug\d*$", re.IGNORECASE)


@dataclass
class ProvenanceAuditResult:
    """Outputs of Task 02.3.1 provenance and lineage analysis."""

    source_inventory: pd.DataFrame
    source_lineage_candidates: pd.DataFrame


def infer_base_stem(filename: str) -> str:
    """Strip ``_clean`` or ``_aug[N]`` suffix from a filename stem."""
    stem = Path(filename).stem
    stem = AUG_SUFFIX_RE.sub("", stem)
    if stem.lower().endswith("_clean"):
        stem = stem[:-6]
    return stem


def build_source_provenance(
    inventory_df: pd.DataFrame,
    ai_report_df: pd.DataFrame,
    negatives_report_df: pd.DataFrame,
    gray_cache: Dict[str, np.ndarray],
    dup_cfg: Optional[DuplicateConfig] = None,
    web_additions_df: Optional[pd.DataFrame] = None,
) -> ProvenanceAuditResult:
    """Build per-image provenance inventory and augmentation lineage table."""
    if dup_cfg is None:
        dup_cfg = DuplicateConfig()

    file_to_split = dict(zip(inventory_df["filename"], inventory_df["split"]))
    file_to_type = dict(zip(inventory_df["filename"], inventory_df["source_type"]))
    all_files = set(file_to_split.keys())
    stem_to_file = {Path(f).stem: f for f in all_files}

    # Lookup maps from ai_generated_report.csv
    ai_map: Dict[str, Dict[str, str]] = {}
    for _, row in ai_report_df.iterrows():
        fname = str(row["filename"]).strip()
        ai_map[fname] = {
            "source_group": str(row.get("source_group", "")).strip(),
            "source_detail": str(row.get("source_detail", "")).strip(),
            "source_type": str(row.get("source_type", "")).strip(),
        }

    # Lookup maps from negatives_report.csv
    neg_map: Dict[str, Dict[str, str]] = {}
    for _, row in negatives_report_df.iterrows():
        fname = str(row["filename"]).strip()
        neg_map[fname] = {
            "scene": str(row.get("scene", "")).strip(),
            "license": str(row.get("license", "")).strip(),
            "source_url": str(row.get("source_url", "")).strip(),
        }

    # Lookup maps from web_additions_report.csv (V3/V4)
    web_map: Dict[str, Dict[str, str]] = {}
    if web_additions_df is not None:
        for _, row in web_additions_df.iterrows():
            fname = str(row["filename"]).strip()
            web_map[fname] = {
                "brand": str(row.get("brand", "")).strip(),
                "license": str(row.get("license", "")).strip(),
                "source_url": str(row.get("source_url", "")).strip(),
                "artist": str(row.get("artist", "")).strip(),
            }

    # Index clean real photos by base stem
    clean_by_base: Dict[str, str] = {}
    for fname, stype in file_to_type.items():
        if stype == "real_photo_cleaned":
            clean_by_base[infer_base_stem(fname)] = fname

    source_rows: List[Dict[str, Any]] = []
    lineage_rows: List[Dict[str, Any]] = []

    for _, row in inventory_df.iterrows():
        fname = str(row["filename"])
        split = str(row["split"])
        stype = str(row["source_type"])
        sgroup = str(row["source_group"]) if pd.notna(row["source_group"]) else ""

        inferred_orig = ""
        status = "UNKNOWN"
        evidence = ""
        confidence = "LOW"

        if stype == "ai_generated":
            ai_info = ai_map.get(fname, {})
            sgroup = ai_info.get("source_group", sgroup)
            inferred_orig = fname
            status = "CONFIRMED" if sgroup else "PROBABLE"
            evidence = f"ai_generated_report.csv (source_group={sgroup})"
            confidence = "HIGH" if sgroup else "MEDIUM"

        elif stype == "augmented_from_ai":
            ai_info = ai_map.get(fname, {})
            sgroup = ai_info.get("source_group", sgroup)
            detail = ai_info.get("source_detail", "")
            candidate = detail if detail in all_files else stem_to_file.get(Path(detail).stem, "")
            inferred_orig = candidate
            if candidate:
                status = "CONFIRMED"
                confidence = "HIGH"
                evidence = f"ai_generated_report.csv source_detail='{detail}' -> {candidate}"
                lineage_rows.append(
                    _evaluate_lineage_pair(
                        derived_file=fname,
                        derived_split=split,
                        derived_type=stype,
                        origin_file=candidate,
                        origin_split=file_to_split[candidate],
                        origin_type=file_to_type[candidate],
                        lineage_method="metadata_source_detail",
                        gray_cache=gray_cache,
                        dup_cfg=dup_cfg,
                    )
                )
            elif sgroup:
                status = "PROBABLE"
                confidence = "MEDIUM"
                evidence = f"ai_generated_report.csv source_group='{sgroup}' (origin file not matched)"
            else:
                status = "UNKNOWN"
                confidence = "LOW"
                evidence = "No source_detail or source_group in ai_generated_report.csv"

        elif stype == "real_photo_cleaned":
            inferred_orig = fname
            status = "CONFIRMED"
            confidence = "HIGH"
            evidence = "Original cleaned real photograph (annotation_report.csv)"

        elif stype == "real_photo_web":
            web_info = web_map.get(fname, {})
            if web_info.get("source_url") and web_info.get("license"):
                inferred_orig = fname
                status = "CONFIRMED"
                confidence = "HIGH"
                evidence = (
                    f"web_additions_report.csv (brand='{web_info.get('brand', '')}', "
                    f"license='{web_info.get('license', '')}')"
                )
            else:
                status = "UNKNOWN"
                confidence = "LOW"
                evidence = "Missing attribution in web_additions_report.csv"

        elif stype == "augmented_from_real":
            base = infer_base_stem(fname)
            candidate = clean_by_base.get(base, "")
            if candidate:
                inferred_orig = candidate
                lin = _evaluate_lineage_pair(
                    derived_file=fname,
                    derived_split=split,
                    derived_type=stype,
                    origin_file=candidate,
                    origin_split=file_to_split[candidate],
                    origin_type=file_to_type[candidate],
                    lineage_method="filename_stem_match",
                    gray_cache=gray_cache,
                    dup_cfg=dup_cfg,
                )
                lineage_rows.append(lin)
                if lin["orb_ransac_inliers"] >= dup_cfg.min_orb_inliers or lin["ssim"] >= dup_cfg.ssim_candidate_threshold:
                    status = "CONFIRMED"
                    confidence = "HIGH"
                    evidence = (
                        f"Filename stem '{base}' -> {candidate} "
                        f"(SSIM={lin['ssim']}, ORB_inliers={lin['orb_ransac_inliers']})"
                    )
                else:
                    status = "PROBABLE"
                    confidence = "MEDIUM"
                    evidence = (
                        f"Filename stem '{base}' -> {candidate} "
                        f"(weak/transformed visual match: SSIM={lin['ssim']}, ORB_inliers={lin['orb_ransac_inliers']})"
                    )
            else:
                status = "UNKNOWN"
                confidence = "LOW"
                evidence = f"Augmented filename stem '{base}' has no matching *_clean file on disk"

        elif stype == "real_photo":
            neg_info = neg_map.get(fname, {})
            if neg_info.get("source_url") and neg_info.get("license"):
                inferred_orig = fname
                status = "CONFIRMED"
                confidence = "HIGH"
                evidence = f"negatives_report.csv (scene='{neg_info.get('scene', '')}', license='{neg_info.get('license', '')}')"
            else:
                status = "UNKNOWN"
                confidence = "LOW"
                evidence = "Missing attribution in negatives_report.csv"

        source_rows.append(
            {
                "filename": fname,
                "split": split,
                "source_type": stype,
                "source_group": sgroup,
                "inferred_original_candidate": inferred_orig,
                "provenance_status": status,
                "evidence": evidence,
                "confidence_level": confidence,
            }
        )

    return ProvenanceAuditResult(
        source_inventory=pd.DataFrame(source_rows),
        source_lineage_candidates=pd.DataFrame(lineage_rows),
    )


def _evaluate_lineage_pair(
    derived_file: str,
    derived_split: str,
    derived_type: str,
    origin_file: str,
    origin_split: str,
    origin_type: str,
    lineage_method: str,
    gray_cache: Dict[str, np.ndarray],
    dup_cfg: DuplicateConfig,
) -> Dict[str, Any]:
    """Compute SSIM and ORB+RANSAC metrics for an inferred origin->augmented pair."""
    gray_a = gray_cache[origin_file]
    gray_b = gray_cache[derived_file]
    ssim_val = compute_ssim_gray(gray_a, gray_b, size=dup_cfg.ssim_size)
    _, _, good_matches, inliers = compute_orb_geometric_match(
        gray_a,
        gray_b,
        nfeatures=dup_cfg.orb_nfeatures,
        ratio_thresh=dup_cfg.orb_ratio_threshold,
        ransac_thresh=dup_cfg.ransac_reproj_threshold,
    )
    return {
        "origin_filename": origin_file,
        "origin_split": origin_split,
        "origin_source_type": origin_type,
        "derived_filename": derived_file,
        "derived_split": derived_split,
        "derived_source_type": derived_type,
        "cross_split": origin_split != derived_split,
        "lineage_method": lineage_method,
        "ssim": round(ssim_val, 4),
        "orb_good_matches": good_matches,
        "orb_ransac_inliers": inliers,
    }
