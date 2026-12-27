"""Split leakage, independent scene count, and contact-sheet audit (Task 02.3.3 & 02.3.4)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sspiano.data.dataset_audit import _df_to_markdown, load_dataset_config, run_inventory_audit
from sspiano.data.duplicate_detection import (
    DuplicateConfig,
    compute_all_signatures,
    find_exact_duplicates,
    find_near_duplicate_candidates,
    read_image_bgr_unicode,
)
from sspiano.data.provenance_audit import build_source_provenance

logger = logging.getLogger(__name__)


@dataclass
class FullProvenanceResult:
    """Container for all Task 02.3 outputs."""

    source_inventory: pd.DataFrame
    exact_duplicates: pd.DataFrame
    near_duplicate_candidates: pd.DataFrame
    cross_split_matches: pd.DataFrame
    source_lineage_candidates: pd.DataFrame
    split_leakage_report: pd.DataFrame
    leakage_summary: pd.DataFrame
    independent_scenes_per_brand: pd.DataFrame
    contact_sheets: List[Path]
    leakage_contact_sheets: List[Path]
    report_markdown: str


def _render_pair_contact_sheet(
    pairs: List[Dict[str, Any]],
    file_to_path: Dict[str, Path],
    file_to_meta: Dict[str, Dict[str, str]],
    output_path: Path,
    title: str,
    max_pairs: int = 6,
) -> Optional[Path]:
    """Render up to ``max_pairs`` image pairs onto a single contact sheet PNG."""
    if not pairs:
        return None
    subset = pairs[:max_pairs]
    n = len(subset)
    fig, axes = plt.subplots(n, 2, figsize=(10, 4.2 * n))
    if n == 1:
        axes = [axes]

    for row_idx, pair in enumerate(subset):
        fa = str(pair["image_a"])
        fb = str(pair["image_b"])
        grp_id = str(pair.get("group_id", "CAND"))
        sim_str = str(pair.get("similarity_label", ""))
        review_tag = str(pair.get("review_status", ""))

        for col_idx, fname in enumerate((fa, fb)):
            ax = axes[row_idx][col_idx]
            bgr = read_image_bgr_unicode(file_to_path[fname])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            meta = file_to_meta.get(fname, {})
            ax.imshow(rgb)
            ax.set_title(
                f"[{grp_id}] {fname}\n"
                f"split={meta.get('split', '?')} | type={meta.get('source_type', '?')}\n"
                f"{sim_str} {review_tag}".strip(),
                fontsize=8,
            )
            ax.axis("off")

    fig.suptitle(title, fontsize=11, y=0.995)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _connected_components(nodes: List[str], edges: List[Tuple[str, str]]) -> List[Set[str]]:
    """Compute undirected connected components for independent scene grouping."""
    adj: Dict[str, Set[str]] = {n: set() for n in nodes}
    for u, v in edges:
        if u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)

    visited: Set[str] = set()
    components: List[Set[str]] = []
    for node in nodes:
        if node in visited:
            continue
        comp: Set[str] = set()
        stack = [node]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            comp.add(curr)
            stack.extend(adj[curr] - visited)
        components.append(comp)
    return components


def run_full_provenance_audit(
    project_root: Path,
    config_path: Path,
    output_dir: Optional[Path] = None,
    dup_cfg: Optional[DuplicateConfig] = None,
) -> FullProvenanceResult:
    """Run complete Task 02.3 provenance, duplicate, leakage, and scene independence audit."""
    if dup_cfg is None:
        dup_cfg = DuplicateConfig()

    cfg = load_dataset_config(config_path)
    ds_cfg = cfg["dataset"]
    dataset_root = (project_root / ds_cfg["root"]).resolve()
    brands_cfg: Dict[int, str] = {int(k): str(v) for k, v in cfg["brands"].items()}

    inv_res = run_inventory_audit(project_root=project_root, config_path=config_path)
    inv_df = inv_res.dataset_inventory

    ai_df = pd.read_csv(
        dataset_root / ds_cfg["metadata"]["ai_generated_report"], keep_default_na=False
    )
    neg_df = pd.read_csv(
        dataset_root / ds_cfg["metadata"]["negatives_report"], keep_default_na=False
    )
    web_path = dataset_root / ds_cfg["metadata"].get("web_additions_report", "")
    web_df = pd.read_csv(web_path, keep_default_na=False) if web_path.is_file() else None

    # Build path & metadata maps
    image_records: List[Tuple[str, str, Path]] = []
    file_to_path: Dict[str, Path] = {}
    file_to_meta: Dict[str, Dict[str, str]] = {}
    for _, row in inv_df.iterrows():
        fname = str(row["filename"])
        split = str(row["split"])
        img_path = dataset_root / ds_cfg[f"{split}_images"] / fname
        image_records.append((fname, split, img_path))
        file_to_path[fname] = img_path
        file_to_meta[fname] = {
            "split": split,
            "source_type": str(row["source_type"]),
            "source_group": str(row["source_group"]) if pd.notna(row["source_group"]) else "",
            "class_ids": str(row["class_ids"]) if pd.notna(row["class_ids"]) else "",
        }

    # Stage A–D: Exact & Near-Duplicate Detection
    signatures, gray_cache = compute_all_signatures(image_records)
    exact_rows = find_exact_duplicates(signatures)
    near_rows = find_near_duplicate_candidates(signatures, gray_cache, cfg=dup_cfg)

    exact_df = pd.DataFrame(
        exact_rows,
        columns=["exact_group_id", "sha256", "image_a", "split_a", "image_b", "split_b", "cross_split"],
    )
    near_df = pd.DataFrame(
        near_rows,
        columns=[
            "image_a",
            "split_a",
            "image_b",
            "split_b",
            "cross_split",
            "exact_sha256_match",
            "dhash_distance",
            "phash_distance",
            "ssim",
            "orb_good_matches",
            "orb_ransac_inliers",
            "strong_visual_match",
        ],
    )
    cross_split_df = (
        near_df[near_df["cross_split"] == True].copy()  # noqa: E712
        if not near_df.empty
        else near_df.copy()
    )

    # Subtask 02.3.1: Provenance & Lineage
    prov_res = build_source_provenance(
        inventory_df=inv_df,
        ai_report_df=ai_df,
        negatives_report_df=neg_df,
        gray_cache=gray_cache,
        dup_cfg=dup_cfg,
        web_additions_df=web_df,
    )
    source_inv_df = prov_res.source_inventory
    lineage_df = prov_res.source_lineage_candidates

    # Subtask 02.3.3: Split Leakage Investigation
    leakage_rows: List[Dict[str, Any]] = []
    leak_idx = 0

    # 1. Exact duplicates across splits
    for _, r in exact_df[exact_df["cross_split"] == True].iterrows():  # noqa: E712
        leak_idx += 1
        leakage_rows.append(
            {
                "leakage_id": f"LEAK_{leak_idx:03d}",
                "leakage_category": "exact_duplicate_cross_split",
                "image_a": r["image_a"],
                "split_a": r["split_a"],
                "source_type_a": file_to_meta[r["image_a"]]["source_type"],
                "image_b": r["image_b"],
                "split_b": r["split_b"],
                "source_type_b": file_to_meta[r["image_b"]]["source_type"],
                "evidence": f"Identical SHA-256 ({str(r['sha256'])[:12]}...)",
                "relationship_status": "CONFIRMED",
            }
        )

    # 2. Lineage cross-split
    if not lineage_df.empty:
        for _, r in lineage_df[lineage_df["cross_split"] == True].iterrows():  # noqa: E712
            leak_idx += 1
            leakage_rows.append(
                {
                    "leakage_id": f"LEAK_{leak_idx:03d}",
                    "leakage_category": "augmentation_lineage_cross_split",
                    "image_a": r["origin_filename"],
                    "split_a": r["origin_split"],
                    "source_type_a": r["origin_source_type"],
                    "image_b": r["derived_filename"],
                    "split_b": r["derived_split"],
                    "source_type_b": r["derived_source_type"],
                    "evidence": (
                        f"{r['lineage_method']} (SSIM={r['ssim']}, "
                        f"ORB_inliers={r['orb_ransac_inliers']})"
                    ),
                    "relationship_status": "CONFIRMED",
                }
            )

    # 3. Source group cross-split (from ai_generated_report.csv)
    if "source_group" in ai_df.columns:
        for sgroup, grp in ai_df.groupby("source_group"):
            splits_in_grp = sorted(grp["split"].unique())
            if len(splits_in_grp) > 1:
                files = sorted(grp["filename"].tolist())
                for i in range(len(files)):
                    for j in range(i + 1, len(files)):
                        fa, fb = files[i], files[j]
                        if file_to_meta[fa]["split"] != file_to_meta[fb]["split"]:
                            leak_idx += 1
                            leakage_rows.append(
                                {
                                    "leakage_id": f"LEAK_{leak_idx:03d}",
                                    "leakage_category": "source_group_cross_split",
                                    "image_a": fa,
                                    "split_a": file_to_meta[fa]["split"],
                                    "source_type_a": file_to_meta[fa]["source_type"],
                                    "image_b": fb,
                                    "split_b": file_to_meta[fb]["split"],
                                    "source_type_b": file_to_meta[fb]["source_type"],
                                    "evidence": f"Shared source_group='{sgroup}'",
                                    "relationship_status": "CONFIRMED",
                                }
                            )

    # 4. Near-duplicate candidates across splits (including negatives)
    for _, r in cross_split_df.iterrows():
        leak_idx += 1
        fa, fb = str(r["image_a"]), str(r["image_b"])
        is_neg_pair = (
            file_to_meta[fa]["source_type"] == "real_photo"
            or file_to_meta[fb]["source_type"] == "real_photo"
        )
        cat = "negative_near_duplicate_cross_split" if is_neg_pair else "near_duplicate_cross_split"
        status = "PROBABLE" if bool(r["strong_visual_match"]) else "UNCERTAIN"
        leakage_rows.append(
            {
                "leakage_id": f"LEAK_{leak_idx:03d}",
                "leakage_category": cat,
                "image_a": fa,
                "split_a": r["split_a"],
                "source_type_a": file_to_meta[fa]["source_type"],
                "image_b": fb,
                "split_b": r["split_b"],
                "source_type_b": file_to_meta[fb]["source_type"],
                "evidence": (
                    f"dHash={r['dhash_distance']}, pHash={r['phash_distance']}, "
                    f"SSIM={r['ssim']}, ORB_inliers={r['orb_ransac_inliers']}"
                ),
                "relationship_status": status,
            }
        )

    split_leakage_df = pd.DataFrame(
        leakage_rows,
        columns=[
            "leakage_id",
            "leakage_category",
            "image_a",
            "split_a",
            "source_type_a",
            "image_b",
            "split_b",
            "source_type_b",
            "evidence",
            "relationship_status",
        ],
    )

    leakage_summary_rows = [
        {
            "category": "exact_duplicate_cross_split",
            "count": int((split_leakage_df["leakage_category"] == "exact_duplicate_cross_split").sum()),
            "confirmed": int(
                (
                    (split_leakage_df["leakage_category"] == "exact_duplicate_cross_split")
                    & (split_leakage_df["relationship_status"] == "CONFIRMED")
                ).sum()
            ),
            "probable_or_uncertain": 0,
        },
        {
            "category": "augmentation_lineage_cross_split",
            "count": int((split_leakage_df["leakage_category"] == "augmentation_lineage_cross_split").sum()),
            "confirmed": int(
                (
                    (split_leakage_df["leakage_category"] == "augmentation_lineage_cross_split")
                    & (split_leakage_df["relationship_status"] == "CONFIRMED")
                ).sum()
            ),
            "probable_or_uncertain": 0,
        },
        {
            "category": "source_group_cross_split",
            "count": int((split_leakage_df["leakage_category"] == "source_group_cross_split").sum()),
            "confirmed": int(
                (
                    (split_leakage_df["leakage_category"] == "source_group_cross_split")
                    & (split_leakage_df["relationship_status"] == "CONFIRMED")
                ).sum()
            ),
            "probable_or_uncertain": 0,
        },
        {
            "category": "near_duplicate_cross_split",
            "count": int((split_leakage_df["leakage_category"] == "near_duplicate_cross_split").sum()),
            "confirmed": 0,
            "probable_or_uncertain": int(
                (split_leakage_df["leakage_category"] == "near_duplicate_cross_split").sum()
            ),
        },
        {
            "category": "negative_near_duplicate_cross_split",
            "count": int((split_leakage_df["leakage_category"] == "negative_near_duplicate_cross_split").sum()),
            "confirmed": 0,
            "probable_or_uncertain": int(
                (split_leakage_df["leakage_category"] == "negative_near_duplicate_cross_split").sum()
            ),
        },
    ]
    leakage_summary_df = pd.DataFrame(leakage_summary_rows)

    # Subtask 02.3.4: Independent Real-World Scene Count per Brand
    strong_near_edges: List[Tuple[str, str]] = []
    if not near_df.empty:
        for _, r in near_df[near_df["strong_visual_match"] == True].iterrows():  # noqa: E712
            strong_near_edges.append((str(r["image_a"]), str(r["image_b"])))

    prov_status_map = dict(zip(source_inv_df["filename"], source_inv_df["provenance_status"]))

    brand_scene_rows: List[Dict[str, Any]] = []
    for cid in sorted(brands_cfg):
        brand = brands_cfg[cid]
        brand_files = [
            f for f, m in file_to_meta.items() if str(cid) in (m["class_ids"].split(";") if m["class_ids"] else [])
        ]
        real_cleaned = [f for f in brand_files if file_to_meta[f]["source_type"] == "real_photo_cleaned"]
        real_web = [f for f in brand_files if file_to_meta[f]["source_type"] == "real_photo_web"]
        real_orig = real_cleaned + real_web
        aug_real = [f for f in brand_files if file_to_meta[f]["source_type"] == "augmented_from_real"]
        ai_gen = [f for f in brand_files if file_to_meta[f]["source_type"] == "ai_generated"]
        aug_ai = [f for f in brand_files if file_to_meta[f]["source_type"] == "augmented_from_ai"]

        # Connected components among real_orig using strong visual similarity edges
        real_set = set(real_orig)
        real_edges = [(u, v) for u, v in strong_near_edges if u in real_set and v in real_set]
        real_components = _connected_components(real_orig, real_edges)

        # Also count augmented_from_real images whose origin is UNKNOWN (could be unlinked scenes or orphaned augs)
        unknown_prov = sum(1 for f in brand_files if prov_status_map.get(f) == "UNKNOWN")
        probable_prov = sum(1 for f in brand_files if prov_status_map.get(f) == "PROBABLE")

        brand_scene_rows.append(
            {
                "class_id": cid,
                "brand": brand,
                "total_image_files": len(brand_files),
                "real_photo_cleaned": len(real_cleaned),
                "real_photo_web": len(real_web),
                "unique_real_original_photos": len(real_orig),
                "augmented_from_real": len(aug_real),
                "ai_generated": len(ai_gen),
                "augmented_from_ai": len(aug_ai),
                "confirmed_independent_real_groups": len(real_components),
                "probable_provenance_count": probable_prov,
                "unknown_provenance_count": unknown_prov,
                "meets_20_independent_real_scenes": len(real_components) >= 20,
            }
        )
    independent_scenes_df = pd.DataFrame(brand_scene_rows)

    # Visual Contact Sheets
    contact_sheets: List[Path] = []
    leakage_contact_sheets: List[Path] = []
    if output_dir is not None:
        cs_dir = output_dir / "contact_sheets"
        lcs_dir = output_dir / "leakage_contact_sheets"
        cs_dir.mkdir(parents=True, exist_ok=True)
        lcs_dir.mkdir(parents=True, exist_ok=True)

        # Exact duplicates contact sheet
        if not exact_df.empty:
            p = _render_pair_contact_sheet(
                [
                    {
                        "image_a": r["image_a"],
                        "image_b": r["image_b"],
                        "group_id": r["exact_group_id"],
                        "similarity_label": "SHA256=EXACT",
                        "review_status": "",
                    }
                    for _, r in exact_df.iterrows()
                ],
                file_to_path,
                file_to_meta,
                cs_dir / "exact_duplicates.png",
                "Exact Duplicate Candidates (SHA-256)",
            )
            if p:
                contact_sheets.append(p)

        # Near-duplicate candidates (within-split & cross-split)
        if not near_df.empty:
            sorted_near = near_df.sort_values(
                by=["cross_split", "ssim", "orb_ransac_inliers"], ascending=[False, False, False]
            )
            for chunk_idx in range(0, min(len(sorted_near), 18), 6):
                chunk = sorted_near.iloc[chunk_idx : chunk_idx + 6]
                p = _render_pair_contact_sheet(
                    [
                        {
                            "image_a": r["image_a"],
                            "image_b": r["image_b"],
                            "group_id": f"NEAR_{chunk_idx + k + 1:02d}",
                            "similarity_label": f"dH={r['dhash_distance']} pH={r['phash_distance']} SSIM={r['ssim']} ORB={r['orb_ransac_inliers']}",
                            "review_status": "PENDING_REVIEW",
                        }
                        for k, (_, r) in enumerate(chunk.iterrows())
                    ],
                    file_to_path,
                    file_to_meta,
                    cs_dir / f"near_duplicates_page_{(chunk_idx // 6) + 1}.png",
                    "Near-Duplicate Candidates (Multi-Stage Similarity)",
                )
                if p:
                    contact_sheets.append(p)

        # Augmentation lineage sample contact sheet
        if not lineage_df.empty:
            lin_sample = lineage_df.head(6)
            p = _render_pair_contact_sheet(
                [
                    {
                        "image_a": r["origin_filename"],
                        "image_b": r["derived_filename"],
                        "group_id": f"LIN_{k + 1:02d}",
                        "similarity_label": f"SSIM={r['ssim']} ORB={r['orb_ransac_inliers']}",
                        "review_status": "",
                    }
                    for k, (_, r) in enumerate(lin_sample.iterrows())
                ],
                file_to_path,
                file_to_meta,
                cs_dir / "augmentation_lineage_sample.png",
                "Augmentation Lineage Sample (Origin vs Derived)",
            )
            if p:
                contact_sheets.append(p)

        # Leakage contact sheets
        if not split_leakage_df.empty:
            for chunk_idx in range(0, min(len(split_leakage_df), 18), 6):
                chunk = split_leakage_df.iloc[chunk_idx : chunk_idx + 6]
                p = _render_pair_contact_sheet(
                    [
                        {
                            "image_a": r["image_a"],
                            "image_b": r["image_b"],
                            "group_id": r["leakage_id"],
                            "similarity_label": r["evidence"],
                            "review_status": "PENDING_REVIEW" if r["relationship_status"] != "CONFIRMED" else "CONFIRMED",
                        }
                        for _, r in chunk.iterrows()
                    ],
                    file_to_path,
                    file_to_meta,
                    lcs_dir / f"leakage_candidates_page_{(chunk_idx // 6) + 1}.png",
                    "Cross-Split Leakage Candidates",
                )
                if p:
                    leakage_contact_sheets.append(p)

    report_md = _build_provenance_markdown(
        dataset_root=dataset_root,
        source_inv_df=source_inv_df,
        exact_df=exact_df,
        near_df=near_df,
        cross_split_df=cross_split_df,
        lineage_df=lineage_df,
        leakage_summary_df=leakage_summary_df,
        independent_scenes_df=independent_scenes_df,
        dup_cfg=dup_cfg,
    )

    return FullProvenanceResult(
        source_inventory=source_inv_df,
        exact_duplicates=exact_df,
        near_duplicate_candidates=near_df,
        cross_split_matches=cross_split_df,
        source_lineage_candidates=lineage_df,
        split_leakage_report=split_leakage_df,
        leakage_summary=leakage_summary_df,
        independent_scenes_per_brand=independent_scenes_df,
        contact_sheets=contact_sheets,
        leakage_contact_sheets=leakage_contact_sheets,
        report_markdown=report_md,
    )


def _build_provenance_markdown(
    dataset_root: Path,
    source_inv_df: pd.DataFrame,
    exact_df: pd.DataFrame,
    near_df: pd.DataFrame,
    cross_split_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
    leakage_summary_df: pd.DataFrame,
    independent_scenes_df: pd.DataFrame,
    dup_cfg: DuplicateConfig,
) -> str:
    """Build Task 02.3 Markdown report distinguishing confirmed vs probable/pending findings."""
    prov_counts = source_inv_df["provenance_status"].value_counts().to_dict()
    lines = [
        "# SSPiano — Source Provenance, Duplicate Detection & Split Leakage Report (Task 02.3)",
        "",
        f"- **Dataset Root**: `{dataset_root}`",
        f"- **Total Images Audited**: {len(source_inv_df)}",
        f"- **Provenance Status Breakdown**: {prov_counts}",
        f"- **Exact SHA-256 Duplicate Pairs**: {len(exact_df)}",
        f"- **Near-Duplicate Candidate Pairs** (`dHash <= {dup_cfg.dhash_threshold}` or `pHash <= {dup_cfg.phash_threshold}`): {len(near_df)}",
        f"- **Cross-Split Candidate Pairs**: {len(cross_split_df)}",
        f"- **Tracked Lineage Pairs**: {len(lineage_df)}",
        "",
        "## 1. Independent Real-World Scenes per Brand",
        "",
        _df_to_markdown(independent_scenes_df),
        "",
        "## 2. Split Leakage Summary",
        "",
        _df_to_markdown(leakage_summary_df),
        "",
        "> **Note**: `CONFIRMED` indicates exact SHA-256 matches, tracked metadata `source_group` splits, or filename-matched augmentation pairs. `PROBABLE` / `UNCERTAIN` near-duplicate pairs are flagged as `PENDING_REVIEW` in `contact_sheets/` and `leakage_contact_sheets/`.",
        "",
    ]
    return "\n".join(lines)
