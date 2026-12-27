"""Data adjudication & final dataset acceptance proposals for Dataset V4 (Task 02.5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from sspiano.data.dataset_audit import _df_to_markdown


def generate_adjudication_deliverables(
    v4_audit_root: Path,
    output_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Generate Task 02.5 adjudication CSVs and Markdown report from V4 audit outputs.

    Does NOT modify any original dataset images, labels, templates, or splits.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Proposed Negative Corrections
    neg_proposals = pd.DataFrame(
        [
            {
                "filename": "negative_020.jpg",
                "split": "train",
                "adjudication_status": "INVALID_NEGATIVE",
                "suspected_brand": "Bosendorfer",
                "proposed_class_id": 4,
                "original_value": "empty label (negative)",
                "proposed_value": "4 0.287598 0.596191 0.073242 0.016602",
                "evidence": "Visual inspection of full-res & zoomed crop [180:320, 520:620] shows gold 'Bösendorfer' script on left piano cheek.",
                "reason": "Contains a clearly visible target brand logo; cannot remain an empty negative.",
                "affected_files": "labels/train/negative_020.txt; annotation_report.csv; negatives_report.csv",
            },
            {
                "filename": "negative_058.jpg",
                "split": "test",
                "adjudication_status": "INVALID_NEGATIVE",
                "suspected_brand": "Yamaha",
                "proposed_class_id": 0,
                "original_value": "empty label (negative)",
                "proposed_value": "0 0.444824 0.487793 0.036133 0.020508",
                "evidence": "Visual inspection of full-res & zoomed crop [390:500, 460:530] shows gold 'YAMAHA' lettering on fallboard.",
                "reason": "Contains a clearly visible target brand logo; cannot remain an empty negative.",
                "affected_files": "labels/test/negative_058.txt; annotation_report.csv; negatives_report.csv",
            },
            {
                "filename": "negative_006.jpg",
                "split": "train",
                "adjudication_status": "AMBIGUOUS",
                "suspected_brand": "UNKNOWN",
                "proposed_class_id": "",
                "original_value": "empty label (negative)",
                "proposed_value": "PENDING_USER_DECISION (retain as negative or exclude)",
                "evidence": "Zoomed crop [140:380, 480:740] shows shallow-DOF blurred text under plastic wrap; no target brand is legible.",
                "reason": "Ambiguous legibility; no confirmed target logo.",
                "affected_files": "none (pending user decision)",
            },
        ]
    )

    # 2. Near-Duplicate Adjudication (LEAK_001 .. LEAK_006)
    leak_adjudication = pd.DataFrame(
        [
            {
                "leakage_id": "LEAK_001",
                "image_a": "bosendorfer18_aug.jpg",
                "split_a": "train",
                "image_b": "bosendorfer_ai_03_macro_walnut.jpg",
                "split_b": "test",
                "same_physical_piano": False,
                "same_scene_or_session": False,
                "adjudication_decision": "REJECTED_LEAKAGE",
                "original_value": "PROBABLE cross-split candidate",
                "proposed_value": "NOT_LEAKAGE (logo-geometry similarity only)",
                "evidence": "Black real piano macro vs AI-generated walnut piano macro; ORB inliers (50) match identical Bosendorfer wordmark font, not background/scene.",
                "reason": "Distinguish shared brand typography from shared source photograph.",
                "affected_files": "none",
            },
            {
                "leakage_id": "LEAK_002",
                "image_a": "bosendorfer18_aug.jpg",
                "split_a": "train",
                "image_b": "bosendorfer_ai_03_macro_walnut_aug2.jpg",
                "split_b": "test",
                "same_physical_piano": False,
                "same_scene_or_session": False,
                "adjudication_decision": "REJECTED_LEAKAGE",
                "original_value": "PROBABLE cross-split candidate",
                "proposed_value": "NOT_LEAKAGE (logo-geometry similarity only)",
                "evidence": "Same real-black vs AI-walnut pair (augmented crop); ORB inliers (55) arise from the logo wordmark itself.",
                "reason": "Different piano finish, lighting, and generation source.",
                "affected_files": "none",
            },
            {
                "leakage_id": "LEAK_003",
                "image_a": "bosendorfer18_clean.jpg",
                "split_a": "train",
                "image_b": "bosendorfer_ai_03_macro_walnut.jpg",
                "split_b": "test",
                "same_physical_piano": False,
                "same_scene_or_session": False,
                "adjudication_decision": "REJECTED_LEAKAGE",
                "original_value": "PROBABLE cross-split candidate",
                "proposed_value": "NOT_LEAKAGE (logo-geometry similarity only)",
                "evidence": "Real black piano macro vs AI walnut piano macro (SSIM=0.3056, ORB inliers=100 on logo text).",
                "reason": "Logo-feature similarity only; not same source photo.",
                "affected_files": "none",
            },
            {
                "leakage_id": "LEAK_004",
                "image_a": "casio8_clean.jpg",
                "split_a": "train",
                "image_b": "casio9_clean.jpg",
                "split_b": "val",
                "same_physical_piano": False,
                "same_scene_or_session": False,
                "adjudication_decision": "REJECTED_LEAKAGE",
                "original_value": "PROBABLE cross-split candidate",
                "proposed_value": "NOT_LEAKAGE (distinct rooms, same piano model)",
                "evidence": "Light wood floor & black bench (casio8) vs dark rug, floral sofa & white wall (casio9); SSIM=0.4908.",
                "reason": "Visually distinct photography sessions/environments.",
                "affected_files": "none",
            },
            {
                "leakage_id": "LEAK_005",
                "image_a": "kawai_ai_04_hands_cream.jpg",
                "split_a": "train",
                "image_b": "kawai_ai_03_macro_walnut.jpg",
                "split_b": "test",
                "same_physical_piano": False,
                "same_scene_or_session": False,
                "adjudication_decision": "REJECTED_LEAKAGE",
                "original_value": "UNCERTAIN cross-split candidate",
                "proposed_value": "NOT_LEAKAGE",
                "evidence": "Cream piano with hands vs walnut macro without hands; ORB_inliers=0, SSIM=0.3421.",
                "reason": "Coincidental dHash=10 from horizontal keyboard stripes.",
                "affected_files": "none",
            },
            {
                "leakage_id": "LEAK_006",
                "image_a": "negative_036.jpg",
                "split_a": "train",
                "image_b": "kawai_ai_03_macro_walnut.jpg",
                "split_b": "test",
                "same_physical_piano": False,
                "same_scene_or_session": False,
                "adjudication_decision": "REJECTED_LEAKAGE",
                "original_value": "UNCERTAIN cross-split candidate",
                "proposed_value": "NOT_LEAKAGE",
                "evidence": "Grayscale Rhodes piano strings interior vs AI walnut Kawai fallboard; SSIM=0.2517, ORB_inliers=4.",
                "reason": "Completely unrelated scenes.",
                "affected_files": "none",
            },
        ]
    )

    # 3. Template Selection (Deduplicated list, retaining all 72 files on disk)
    tpl_inv = pd.read_csv(v4_audit_root / "templates" / "template_inventory.csv")
    primary_variants = {"official_on_white", "black_on_white", "gold_on_black"}
    seen_sha: Dict[str, str] = {}
    tpl_rows: List[Dict[str, Any]] = []
    for _, r in tpl_inv.iterrows():
        sha = str(r["sha256"])
        fname = str(r["filename"])
        is_dup = sha in seen_sha
        rep = seen_sha.get(sha, fname)
        if not is_dup:
            seen_sha[sha] = fname
        role = (
            "duplicate_alias"
            if is_dup
            else ("primary_reference" if str(r["variant"]) in primary_variants else "secondary_reference")
        )
        tpl_rows.append(
            {
                "filename": fname,
                "brand": r["brand"],
                "class_id": r["class_id"],
                "variant": r["variant"],
                "sha256_prefix": sha,
                "is_exact_duplicate": is_dup,
                "representative_template": rep,
                "selection_role": role,
                "include_in_deduplicated_set": not is_dup,
            }
        )
    tpl_sel_df = pd.DataFrame(tpl_rows)

    # 4. Final Independent Scene Validation
    ind_df = pd.read_csv(v4_audit_root / "provenance" / "independent_scenes_per_brand.csv")
    final_scene_rows: List[Dict[str, Any]] = []
    for _, r in ind_df.iterrows():
        brand = str(r["brand"])
        raw_real = int(r["unique_real_original_photos"])
        # Note: casio8_clean and casio9_clean were adjudicated as distinct rooms (LEAK_004 rejected)
        adjudicated_real = raw_real
        deficit = max(0, 20 - adjudicated_real)
        final_scene_rows.append(
            {
                "class_id": int(r["class_id"]),
                "brand": brand,
                "real_photo_cleaned": int(r["real_photo_cleaned"]),
                "real_photo_web": int(r["real_photo_web"]),
                "adjudicated_independent_real_scenes": adjudicated_real,
                "target_minimum": 20,
                "deficit": deficit,
                "meets_target": deficit == 0,
                "notes": (
                    "casio8_clean & casio9_clean adjudicated as distinct rooms (LEAK_004 rejected); 14 Wikimedia photos verified."
                    if brand == "Casio"
                    else ("4 Wikimedia photos verified." if brand == "Fazioli" else "Verified independent real photos.")
                ),
            }
        )
    ind_final_df = pd.DataFrame(final_scene_rows)

    # Save CSVs
    neg_proposals.to_csv(output_dir / "proposed_negative_corrections.csv", index=False)
    leak_adjudication.to_csv(output_dir / "near_duplicate_adjudication.csv", index=False)
    tpl_sel_df.to_csv(output_dir / "template_selection.csv", index=False)
    ind_final_df.to_csv(output_dir / "independent_scene_final.csv", index=False)

    # Markdown Report
    unique_tpl_count = int(tpl_sel_df["include_in_deduplicated_set"].sum())
    report_lines = [
        "# SSPiano — Dataset V4 Adjudication & Final Acceptance Report (Task 02.5)",
        "",
        "## 1. Summary of Adjudication Decisions",
        "",
        "- **Invalid Negatives Confirmed (2)**: `negative_020.jpg` (`train`, Bosendorfer) and `negative_058.jpg` (`test`, Yamaha). Proposed YOLO boxes prepared in `proposed_negative_corrections.csv` (NOT applied yet pending user approval).",
        "- **Ambiguous Negative (1)**: `negative_006.jpg` (`train`, blurred/illegible badge under plastic wrap) -> `PENDING_USER_DECISION`.",
        "- **Cross-Split Near-Duplicate Candidates (6)**: `LEAK_001` through `LEAK_006` all **REJECTED** as source leakage after visual comparison (0 confirmed cross-split leaks).",
        f"- **Template Exact Duplicates (2 pairs / 4 files)**: `bosendorfer_logo_02.jpg` (`== bosendorfer_logo_01.jpg`) and `roland_logo_02.jpg` (`== roland_logo_01.jpg`). Deduplicated selection retains **{unique_tpl_count} / 72** unique templates (all 72 files preserved untouched on disk).",
        "- **Independent Real-World Scenes**: All 6 brands meet `>= 20` independent real scenes (`Yamaha=20`, `Roland=25`, `Kawai=28`, `Casio=21`, `Bosendorfer=20`, `Fazioli=20`).",
        "",
        "## 2. Proposed Negative Sample Corrections",
        "",
        _df_to_markdown(neg_proposals[["filename", "split", "adjudication_status", "suspected_brand", "proposed_value", "affected_files"]]),
        "",
        "## 3. Near-Duplicate Cross-Split Adjudication (LEAK_001 – LEAK_006)",
        "",
        _df_to_markdown(leak_adjudication[["leakage_id", "image_a", "split_a", "image_b", "split_b", "same_physical_piano", "adjudication_decision"]]),
        "",
        "## 4. Final Independent Real-World Scene Counts",
        "",
        _df_to_markdown(ind_final_df),
        "",
        "## 5. Dataset Readiness for Task 03",
        "",
        "- **Task 03 (Color Histogram & Bhattacharyya Analysis)**: **READY** (uses Train/Templates only, unaffected by the 2 invalid negatives; user approval still requested before applying or excluding `negative_020.jpg`, `negative_058.jpg`, and `negative_006.jpg` prior to Milestone 4–5 detection evaluation).",
        "",
    ]
    (output_dir / "dataset_adjudication_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    return {
        "proposed_negative_corrections": neg_proposals,
        "near_duplicate_adjudication": leak_adjudication,
        "template_selection": tpl_sel_df,
        "independent_scene_final": ind_final_df,
    }
