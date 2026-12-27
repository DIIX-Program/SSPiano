# SSPiano — Task 04: Backprojection Implementation & Evaluation Report

> **PROVISIONAL STATUS**: The instructor's original Lab 3 source code was not found in the workspace. This implementation uses the standard Swain & Ballard (1991) histogram ratio $R_i = \min(M_i / (I_i + \epsilon), 1)$, where $M$ is the normalized foreground/logo reference histogram and $I$ is the normalized scene image histogram. Also note that YOLO Ground Truth provides rectangular bounding boxes rather than pixel segmentation masks, so Candidate Coverage approximates logo coverage over the GT box.

## 1. Validation Parameter Selection Summary (Top 6 Configurations)

| reference_source | mode | blur_kernel | threshold | val_real_coverage_pct | val_real_area_ratio_pct | balanced_score |
| --- | --- | --- | --- | --- | --- | --- |
| train_real_crops | HS | 5 | 0.15 | 74.64 | 34.18 | 49.13 |
| train_real_crops | HS | 9 | 0.2 | 73.06 | 32.83 | 49.07 |
| train_real_crops | HS | 5 | 0.2 | 73.29 | 33.09 | 49.04 |
| train_real_crops | HS | 5 | 0.3 | 69.56 | 30.41 | 48.41 |
| train_real_crops | HS | 9 | 0.15 | 71.81 | 32.59 | 48.41 |
| train_real_crops | HS | 9 | 0.3 | 68.64 | 29.71 | 48.25 |

## 2. Frozen Test Set Comparison (H-S vs S-V)

| mode | frozen_reference_source | frozen_blur_kernel | frozen_threshold | test_real_coverage_pct | test_real_area_ratio_pct | test_all_pos_coverage_pct | test_all_pos_area_ratio_pct | test_neg_area_ratio_pct | test_neg_activation_rate_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HS | train_real_crops | 5 | 0.15 | 71.95 | 36.63 | 60.15 | 33.3 | 20.59 | 75.0 |
| SV | train_real_crops | 5 | 0.1 | 70.08 | 35.59 | 61.39 | 34.49 | 24.32 | 100.0 |

## 3. Test Per-Brand Results

| mode | brand | test_box_count | mean_coverage_pct | mean_area_ratio_pct |
| --- | --- | --- | --- | --- |
| HS | Yamaha | 6 | 45.01 | 31.53 |
| HS | Roland | 4 | 78.31 | 36.34 |
| HS | Kawai | 7 | 60.33 | 36.18 |
| HS | Casio | 6 | 96.16 | 38.69 |
| HS | Bosendorfer | 9 | 31.35 | 25.34 |
| HS | Fazioli | 6 | 70.17 | 36.24 |
| SV | Yamaha | 6 | 0.0 | 2.82 |
| SV | Roland | 4 | 83.09 | 38.6 |
| SV | Kawai | 7 | 82.98 | 46.91 |
| SV | Casio | 6 | 98.64 | 37.8 |
| SV | Bosendorfer | 9 | 47.64 | 39.55 |
| SV | Fazioli | 6 | 66.48 | 38.0 |

## 4. Test Coverage & Area Ratio by Data Subset

| mode | reference_source | subset | count | mean_coverage_pct | median_coverage_pct |
| --- | --- | --- | --- | --- | --- |
| HS | train_real_crops | real_only | 18 | 71.95 | 79.78 |
| HS | train_real_crops | aug_ai_supplementary | 20 | 49.53 | 47.93 |
| HS | train_real_crops | all_positive | 38 | 60.15 | 68.4 |
| SV | train_real_crops | real_only | 18 | 70.08 | 80.87 |
| SV | train_real_crops | aug_ai_supplementary | 20 | 53.56 | 55.77 |
| SV | train_real_crops | all_positive | 38 | 61.39 | 66.67 |

| mode | reference_source | subset | count | mean_area_ratio_pct | median_area_ratio_pct |
| --- | --- | --- | --- | --- | --- |
| HS | train_real_crops | real_only | 18 | 36.63 | 38.31 |
| HS | train_real_crops | aug_ai_supplementary | 20 | 30.31 | 34.3 |
| HS | train_real_crops | all_positive | 38 | 33.3 | 35.71 |
| SV | train_real_crops | real_only | 18 | 35.59 | 41.74 |
| SV | train_real_crops | aug_ai_supplementary | 20 | 33.5 | 36.88 |
| SV | train_real_crops | all_positive | 38 | 34.49 | 37.31 |
