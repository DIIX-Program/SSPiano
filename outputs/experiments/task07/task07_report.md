# SSPiano — Task 07: Final Classical Detection Evaluation Report

> **PROVISIONAL NOTE**: All Backprojection-dependent results (A2) remain PROVISIONAL until the instructor's Lab 3 histogram ratio ($M, I$) definition is confirmed.

## 1. Ground Truth Consistency

- **Valid Test Images**: 46 (`38` positive GT boxes, `8` valid negative images; `negative_058.jpg` excluded).
- **IoU Threshold**: `>= 0.5` with strict one-to-one matching.

## 2. Controlled Detection Comparison (A1 vs A2)

| method | test_images | gt_boxes | tp | fp | fn | precision_status | precision_display | recall | f1_display | macro_precision_display | macro_recall | macro_f1_display |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_orb_full_image | 46 | 38 | 0 | 0 | 38 | UNDEFINED_NO_PREDICTIONS | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| A2_backprojection_orb_PROVISIONAL | 46 | 38 | 0 | 0 | 38 | UNDEFINED_NO_PREDICTIONS | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

> Note: When `TP + FP = 0`, Precision is mathematically undefined (`UNDEFINED_NO_PREDICTIONS`); `0.0` is displayed under `zero_division=0` and must not be interpreted as zero-error precision.

## 3. Per-Brand Diagnostic Comparison

| brand | gt_count | a1_tp | a1_fp | a1_fn | a1_recall | a1_mean_full_kp | a1_max_ratio_matches | a1_max_inliers | a2_tp | a2_fp | a2_fn | a2_recall | a2_mean_roi_kp | a2_max_ratio_matches | a2_max_inliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Yamaha | 6 | 0 | 0 | 6 | 0.0 | 1429.1 | 0 | 0 | 0 | 0 | 6 | 0.0 | 91.0 | 1 | 0 |
| Roland | 4 | 0 | 0 | 4 | 0.0 | 1429.1 | 0 | 0 | 0 | 0 | 4 | 0.0 | 86.0 | 45 | 0 |
| Kawai | 7 | 0 | 0 | 7 | 0.0 | 1429.1 | 0 | 0 | 0 | 0 | 7 | 0.0 | 87.4 | 1 | 0 |
| Casio | 6 | 0 | 0 | 6 | 0.0 | 1429.1 | 0 | 0 | 0 | 0 | 6 | 0.0 | 79.3 | 62 | 0 |
| Bosendorfer | 9 | 0 | 0 | 9 | 0.0 | 1429.1 | 0 | 0 | 0 | 0 | 9 | 0.0 | 71.8 | 32 | 0 |
| Fazioli | 6 | 0 | 0 | 6 | 0.0 | 1429.1 | 0 | 0 | 0 | 0 | 6 | 0.0 | 78.8 | 1 | 0 |

## 4. Runtime Analysis (ms per image)

| method | stage | count | mean_ms | median_ms | std_ms | min_ms | max_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1_orb_full_image | orb_extraction | 46 | 20.113 | 20.836 | 4.227 | 7.707 | 29.858 |
| A1_orb_full_image | total_pipeline | 46 | 43.413 | 43.745 | 7.526 | 13.217 | 55.439 |
| A2_bp_orb_PROVISIONAL | backprojection_6brands | 46 | 250.259 | 233.151 | 93.97 | 104.939 | 612.858 |
| A2_bp_orb_PROVISIONAL | roi_orb_extraction | 46 | 158.395 | 156.464 | 64.555 | 0.0 | 368.81 |
| A2_bp_orb_PROVISIONAL | total_pipeline | 46 | 494.614 | 465.769 | 209.939 | 104.987 | 1351.198 |

- **Why A2 is slower**: Evaluating `46` images across `6` brands x multiple Backprojection candidate ROIs x `3` primary templates/brand yielded **23397** ROI-template matching pairs (`494.61 ms` vs `43.41 ms` for A1).

## 5. Representative Failure Cases

| case_id | filename | brand | gt_size_px | a1_ratio_max | a2_ratio_max | a2_inliers_max | explanation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FAIL_01 | bosendorfer15_clean.jpg | Bosendorfer | 451x102 | 0 | 0 | 0 | BP missed logo (piano body >60% merged/filtered); scale mismatch 839px tpl vs scene |
| FAIL_02 | casio11_clean.jpg | Casio | 67x16 | 0 | 0 | 0 | Tiny distant logo (66x16 px) + keyboard clutter; insufficient distinctive ORB corners |
| FAIL_03 | roland20_clean.jpg | Roland | 56x14 | 0 | 0 | 0 | Tiny distant logo (56x14 px) + severe scale mismatch vs 839px template |
| FAIL_04 | yamaha4_clean.jpg | Yamaha | 184x137 | 0 | 0 | 0 | Metallic gold logo on dark lacquer with reflective/keyboard clutter |
| FAIL_05 | kawai1_clean.jpg | Kawai | 87x20 | 0 | 0 | 0 | Small low-contrast logo (87x20 px); Ratio Test matches fail RANSAC (0 inliers) |

## 6. Conclusions

1. **Did Backprojection improve Precision, Recall, or F1?** No (`TP=0, FP=0, FN=38` for both A1 and A2).
2. **Did Backprojection reduce runtime?** No (`494.61 ms` vs `43.41 ms`, ~11.4x slower).
3. **Did Ratio Test matches increase?** Yes (up to `62` in A2 vs `0` in A1), but Hamming distances remained near-random (`mean_d1 ≈ 111.9`, `mean_ratio ≈ 0.973`), so all matches failed RANSAC (`0` inliers).
4. **Overall Conclusion**: Under the tested configuration, Backprojection did not improve ORB detection performance. Full-image ORB is simpler and ~11.4x faster, though both classical pipelines failed to localize real-world piano logos due to severe template-to-scene scale mismatch, low-texture tiny logos, and background clutter.
