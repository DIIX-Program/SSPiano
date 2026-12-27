"""Bhattacharyya distance & intra/inter-class color analysis utilities (Task 03.4–03.5)."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd


def bhattacharyya_distance(hist_p: np.ndarray, hist_q: np.ndarray) -> float:
    """Compute Bhattacharyya distance: sqrt(1 - sum(sqrt(P_i * Q_i))).

    Inputs are L1-normalized to probability distributions if not already summing to 1.
    """
    p = np.asarray(hist_p, dtype=np.float64).ravel()
    q = np.asarray(hist_q, dtype=np.float64).ravel()
    if p.shape != q.shape:
        raise ValueError(f"Histogram shape mismatch: {p.shape} vs {q.shape}")
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("Histograms must be non-negative.")

    sum_p = float(p.sum())
    sum_q = float(q.sum())
    if sum_p <= 0.0 or sum_q <= 0.0:
        return 1.0
    p = p / sum_p
    q = q / sum_q

    bc = float(np.sum(np.sqrt(p * q)))
    # Clamp numerical drift slightly outside [0, 1]
    val = max(0.0, min(1.0, 1.0 - bc))
    return float(np.sqrt(val))


def opencv_bhattacharyya_distance(hist_p: np.ndarray, hist_q: np.ndarray) -> float:
    """Compute Bhattacharyya distance using OpenCV ``cv2.HISTCMP_BHATTACHARYYA``."""
    p = np.asarray(hist_p, dtype=np.float32)
    q = np.asarray(hist_q, dtype=np.float32)
    return float(cv2.compareHist(p, q, cv2.HISTCMP_BHATTACHARYYA))


def compute_pairwise_brand_analysis(
    samples: Sequence[Dict[str, Any]],
    hist_key: str,
    brands: Sequence[str],
    group_name: str,
    hist_mode: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compute intra-class, 15-pair inter-class, and summary statistics for one sample group.

    ``samples`` is a sequence of dicts containing ``brand``, ``sample_id``, and ``hist_key``.
    """
    by_brand: Dict[str, List[Dict[str, Any]]] = {b: [] for b in brands}
    for s in samples:
        b = str(s["brand"])
        if b in by_brand:
            by_brand[b].append(s)

    # Intra-class distances (within each brand, excluding self-pairs)
    intra_rows: List[Dict[str, Any]] = []
    all_intra_vals: List[float] = []
    for b in brands:
        items = by_brand[b]
        dists: List[float] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                d = bhattacharyya_distance(items[i][hist_key], items[j][hist_key])
                dists.append(d)
                all_intra_vals.append(d)
        intra_rows.append(
            {
                "data_group": group_name,
                "hist_mode": hist_mode,
                "brand": b,
                "sample_count": len(items),
                "pair_count": len(dists),
                "mean_distance": round(float(np.mean(dists)), 4) if dists else np.nan,
                "median_distance": round(float(np.median(dists)), 4) if dists else np.nan,
                "std_distance": round(float(np.std(dists)), 4) if dists else np.nan,
                "min_distance": round(float(np.min(dists)), 4) if dists else np.nan,
                "max_distance": round(float(np.max(dists)), 4) if dists else np.nan,
            }
        )

    # Inter-class distances (15 unique brand pairs)
    inter_rows: List[Dict[str, Any]] = []
    pairwise_matrix_rows: List[Dict[str, Any]] = []
    all_inter_vals: List[float] = []
    for b1, b2 in combinations(brands, 2):
        items1 = by_brand[b1]
        items2 = by_brand[b2]
        dists = [
            bhattacharyya_distance(x[hist_key], y[hist_key])
            for x in items1
            for y in items2
        ]
        all_inter_vals.extend(dists)
        row = {
            "data_group": group_name,
            "hist_mode": hist_mode,
            "brand_a": b1,
            "brand_b": b2,
            "pair_count": len(dists),
            "mean_distance": round(float(np.mean(dists)), 4) if dists else np.nan,
            "median_distance": round(float(np.median(dists)), 4) if dists else np.nan,
            "std_distance": round(float(np.std(dists)), 4) if dists else np.nan,
            "min_distance": round(float(np.min(dists)), 4) if dists else np.nan,
            "max_distance": round(float(np.max(dists)), 4) if dists else np.nan,
        }
        inter_rows.append(row)
        pairwise_matrix_rows.append(row)

    intra_mean = float(np.mean(all_intra_vals)) if all_intra_vals else np.nan
    intra_std = float(np.std(all_intra_vals)) if all_intra_vals else np.nan
    inter_mean = float(np.mean(all_inter_vals)) if all_inter_vals else np.nan
    inter_std = float(np.std(all_inter_vals)) if all_inter_vals else np.nan
    margin = (inter_mean - intra_mean) if (all_intra_vals and all_inter_vals) else np.nan
    pooled_std = (
        float(np.sqrt(0.5 * (intra_std ** 2 + inter_std ** 2)))
        if (all_intra_vals and all_inter_vals)
        else np.nan
    )
    cohens_d = (margin / pooled_std) if (pooled_std and pooled_std > 0) else np.nan

    summary = {
        "data_group": group_name,
        "hist_mode": hist_mode,
        "intra_pairs": len(all_intra_vals),
        "intra_mean": round(intra_mean, 4) if not np.isnan(intra_mean) else np.nan,
        "intra_std": round(intra_std, 4) if not np.isnan(intra_std) else np.nan,
        "inter_pairs": len(all_inter_vals),
        "inter_mean": round(inter_mean, 4) if not np.isnan(inter_mean) else np.nan,
        "inter_std": round(inter_std, 4) if not np.isnan(inter_std) else np.nan,
        "inter_minus_intra": round(margin, 4) if not np.isnan(margin) else np.nan,
        "cohens_d": round(cohens_d, 4) if not np.isnan(cohens_d) else np.nan,
    }

    return (
        pd.DataFrame(pairwise_matrix_rows),
        pd.DataFrame(intra_rows),
        pd.DataFrame(inter_rows),
        summary,
    )
