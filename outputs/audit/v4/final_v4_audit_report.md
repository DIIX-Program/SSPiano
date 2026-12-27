# SSPiano — Dataset V4 Migration & Re-Audit Final Report

## 1. Executive Summary

- **Scene Images**: 368 (`train=246`, `val=75`, `test=47`)
- **Total Bounding Boxes**: 319 (geometrically valid: 319/319, structure errors: 0)
- **Negative Samples**: 60 total — `VALID_NEGATIVE=57`, `INVALID_NEGATIVE=2`, `AMBIGUOUS=1`
- **Reference Templates**: 72 (12 per brand, valid labels: 72/72, test leakage candidates: 0)
- **All 6 Brands Meet >=20 Independent Real Scenes**: True

## 2. Per-Brand Scene & Independent Real-World Scene Counts

| class_id | brand | total_image_files | real_photo_cleaned | real_photo_web | unique_real_original_photos | augmented_from_real | ai_generated | augmented_from_ai | confirmed_independent_real_groups | probable_provenance_count | unknown_provenance_count | meets_20_independent_real_scenes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 47 | 20 | 0 | 20 | 19 | 4 | 4 | 20 | 0 | 0 | True |
| 1 | Roland | 49 | 25 | 0 | 25 | 16 | 8 | 0 | 25 | 0 | 0 | True |
| 2 | Kawai | 49 | 28 | 0 | 28 | 17 | 4 | 0 | 28 | 0 | 0 | True |
| 3 | Casio | 59 | 7 | 14 | 21 | 21 | 4 | 13 | 20 | 1 | 0 | True |
| 4 | Bosendorfer | 50 | 20 | 0 | 20 | 21 | 4 | 5 | 20 | 0 | 0 | True |
| 5 | Fazioli | 54 | 16 | 4 | 20 | 23 | 4 | 7 | 20 | 0 | 0 | True |

## 3. Cross-Split Leakage Summary

| category | count | confirmed | probable_or_uncertain |
| --- | --- | --- | --- |
| exact_duplicate_cross_split | 0 | 0 | 0 |
| augmentation_lineage_cross_split | 0 | 0 | 0 |
| source_group_cross_split | 0 | 0 | 0 |
| near_duplicate_cross_split | 5 | 0 | 5 |
| negative_near_duplicate_cross_split | 1 | 0 | 1 |

## 4. Template Brand Summary

| class_id | brand | template_count | valid_labels | brand_matches | min_logo_area_ratio | median_logo_area_ratio | max_logo_area_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 12 | 12 | 12 | 0.0381 | 0.1324 | 0.1464 |
| 1 | Roland | 12 | 12 | 12 | 0.0381 | 0.1317 | 0.1456 |
| 2 | Kawai | 12 | 12 | 12 | 0.0349 | 0.121 | 0.1336 |
| 3 | Casio | 12 | 12 | 12 | 0.0332 | 0.1142 | 0.1264 |
| 4 | Bosendorfer | 12 | 12 | 12 | 0.0373 | 0.1286 | 0.1424 |
| 5 | Fazioli | 12 | 12 | 12 | 0.0476 | 0.1644 | 0.1816 |

## 5. Unresolved Manual-Review Cases & Readiness for Task 03

- **Invalid/Ambiguous Negative Samples Carried Forward**: `negative_020.jpg` (train, Bosendorfer visible), `negative_058.jpg` (test, Yamaha visible), `negative_006.jpg` (train, blurred synthesizer badge).
- **Cross-Split Near-Duplicate Candidates**: 6 candidate pairs in `provenance/split_leakage_report.csv` (`PENDING_REVIEW`, 0 confirmed exact/lineage/source_group leakage).
- **Task 03 Readiness**: **READY** (all 6 brands now have >= 20 independent real scenes, 72 clean reference templates are verified and isolated from Test, and all 319 ground-truth bounding boxes are geometrically valid).
