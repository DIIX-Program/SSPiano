# SSPiano — Dataset V4 Adjudication & Final Acceptance Report (Task 02.5)

## 1. Summary of Adjudication Decisions

- **Invalid Negatives Confirmed (2)**: `negative_020.jpg` (`train`, Bosendorfer) and `negative_058.jpg` (`test`, Yamaha). Proposed YOLO boxes prepared in `proposed_negative_corrections.csv` (NOT applied yet pending user approval).
- **Ambiguous Negative (1)**: `negative_006.jpg` (`train`, blurred/illegible badge under plastic wrap) -> `PENDING_USER_DECISION`.
- **Cross-Split Near-Duplicate Candidates (6)**: `LEAK_001` through `LEAK_006` all **REJECTED** as source leakage after visual comparison (0 confirmed cross-split leaks).
- **Template Exact Duplicates (2 pairs / 4 files)**: `bosendorfer_logo_02.jpg` (`== bosendorfer_logo_01.jpg`) and `roland_logo_02.jpg` (`== roland_logo_01.jpg`). Deduplicated selection retains **70 / 72** unique templates (all 72 files preserved untouched on disk).
- **Independent Real-World Scenes**: All 6 brands meet `>= 20` independent real scenes (`Yamaha=20`, `Roland=25`, `Kawai=28`, `Casio=21`, `Bosendorfer=20`, `Fazioli=20`).

## 2. Proposed Negative Sample Corrections

| filename | split | adjudication_status | suspected_brand | proposed_value | affected_files |
| --- | --- | --- | --- | --- | --- |
| negative_020.jpg | train | INVALID_NEGATIVE | Bosendorfer | 4 0.287598 0.596191 0.073242 0.016602 | labels/train/negative_020.txt; annotation_report.csv; negatives_report.csv |
| negative_058.jpg | test | INVALID_NEGATIVE | Yamaha | 0 0.444824 0.487793 0.036133 0.020508 | labels/test/negative_058.txt; annotation_report.csv; negatives_report.csv |
| negative_006.jpg | train | AMBIGUOUS | UNKNOWN | PENDING_USER_DECISION (retain as negative or exclude) | none (pending user decision) |

## 3. Near-Duplicate Cross-Split Adjudication (LEAK_001 – LEAK_006)

| leakage_id | image_a | split_a | image_b | split_b | same_physical_piano | adjudication_decision |
| --- | --- | --- | --- | --- | --- | --- |
| LEAK_001 | bosendorfer18_aug.jpg | train | bosendorfer_ai_03_macro_walnut.jpg | test | False | REJECTED_LEAKAGE |
| LEAK_002 | bosendorfer18_aug.jpg | train | bosendorfer_ai_03_macro_walnut_aug2.jpg | test | False | REJECTED_LEAKAGE |
| LEAK_003 | bosendorfer18_clean.jpg | train | bosendorfer_ai_03_macro_walnut.jpg | test | False | REJECTED_LEAKAGE |
| LEAK_004 | casio8_clean.jpg | train | casio9_clean.jpg | val | False | REJECTED_LEAKAGE |
| LEAK_005 | kawai_ai_04_hands_cream.jpg | train | kawai_ai_03_macro_walnut.jpg | test | False | REJECTED_LEAKAGE |
| LEAK_006 | negative_036.jpg | train | kawai_ai_03_macro_walnut.jpg | test | False | REJECTED_LEAKAGE |

## 4. Final Independent Real-World Scene Counts

| class_id | brand | real_photo_cleaned | real_photo_web | adjudicated_independent_real_scenes | target_minimum | deficit | meets_target | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 20 | 0 | 20 | 20 | 0 | True | Verified independent real photos. |
| 1 | Roland | 25 | 0 | 25 | 20 | 0 | True | Verified independent real photos. |
| 2 | Kawai | 28 | 0 | 28 | 20 | 0 | True | Verified independent real photos. |
| 3 | Casio | 7 | 14 | 21 | 20 | 0 | True | casio8_clean & casio9_clean adjudicated as distinct rooms (LEAK_004 rejected); 14 Wikimedia photos verified. |
| 4 | Bosendorfer | 20 | 0 | 20 | 20 | 0 | True | Verified independent real photos. |
| 5 | Fazioli | 16 | 4 | 20 | 20 | 0 | True | 4 Wikimedia photos verified. |

## 5. Dataset Readiness for Task 03

- **Task 03 (Color Histogram & Bhattacharyya Analysis)**: **READY** (uses Train/Templates only, unaffected by the 2 invalid negatives; user approval still requested before applying or excluding `negative_020.jpg`, `negative_058.jpg`, and `negative_006.jpg` prior to Milestone 4–5 detection evaluation).
