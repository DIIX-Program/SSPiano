# SSPiano — Source Provenance, Duplicate Detection & Split Leakage Report (Task 02.3)

- **Dataset Root**: `D:\HocTap\HocThacSy\Môn Hệ thống thị giác máy tính_TS. Võ Thị Tường Vi\SSPiano\piano-logo-dataset\piano-logo-dataset`
- **Total Images Audited**: 368
- **Provenance Status Breakdown**: {'CONFIRMED': 367, 'PROBABLE': 1}
- **Exact SHA-256 Duplicate Pairs**: 0
- **Near-Duplicate Candidate Pairs** (`dHash <= 10` or `pHash <= 10`): 16
- **Cross-Split Candidate Pairs**: 6
- **Tracked Lineage Pairs**: 146

## 1. Independent Real-World Scenes per Brand

| class_id | brand | total_image_files | real_photo_cleaned | real_photo_web | unique_real_original_photos | augmented_from_real | ai_generated | augmented_from_ai | confirmed_independent_real_groups | probable_provenance_count | unknown_provenance_count | meets_20_independent_real_scenes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 47 | 20 | 0 | 20 | 19 | 4 | 4 | 20 | 0 | 0 | True |
| 1 | Roland | 49 | 25 | 0 | 25 | 16 | 8 | 0 | 25 | 0 | 0 | True |
| 2 | Kawai | 49 | 28 | 0 | 28 | 17 | 4 | 0 | 28 | 0 | 0 | True |
| 3 | Casio | 59 | 7 | 14 | 21 | 21 | 4 | 13 | 20 | 1 | 0 | True |
| 4 | Bosendorfer | 50 | 20 | 0 | 20 | 21 | 4 | 5 | 20 | 0 | 0 | True |
| 5 | Fazioli | 54 | 16 | 4 | 20 | 23 | 4 | 7 | 20 | 0 | 0 | True |

## 2. Split Leakage Summary

| category | count | confirmed | probable_or_uncertain |
| --- | --- | --- | --- |
| exact_duplicate_cross_split | 0 | 0 | 0 |
| augmentation_lineage_cross_split | 0 | 0 | 0 |
| source_group_cross_split | 0 | 0 | 0 |
| near_duplicate_cross_split | 5 | 0 | 5 |
| negative_near_duplicate_cross_split | 1 | 0 | 1 |

> **Note**: `CONFIRMED` indicates exact SHA-256 matches, tracked metadata `source_group` splits, or filename-matched augmentation pairs. `PROBABLE` / `UNCERTAIN` near-duplicate pairs are flagged as `PENDING_REVIEW` in `contact_sheets/` and `leakage_contact_sheets/`.
