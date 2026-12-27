# SSPiano — Task 08: ResNet18 Supplementary Classification Report

> **Scope Note**: ResNet18 classifies pre-cropped Ground Truth logo regions. It is a supplementary classification experiment and is **NOT** an object detection or localization pipeline.

- **Device**: `cuda:0` (NVIDIA GeForce RTX 3050 6GB Laptop GPU) | **Parameters**: `11,179,590`
- **Data Leakage Check**: Verified disjoint filenames across Train/Val/Test and zero cross-split `source_group` leakage.

## 1. Test Classification Summary (Real-Only vs Full-Data)

| experiment | test_subset | best_epoch | best_val_macro_f1 | count | accuracy | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_only | all_test | 6 | 0.8473 | 18 | 0.8889 | 0.9167 | 0.9167 | 0.8968 |
| full_data | all_test | 20 | 0.9518 | 38 | 0.9737 | 0.9762 | 0.9583 | 0.9634 |
| full_data | real_only | 20 | 0.9518 | 18 | 0.9444 | 0.9583 | 0.9444 | 0.9429 |
| full_data | aug_ai_supplementary | 20 | 0.9518 | 20 | 1.0 | 1.0 | 1.0 | 1.0 |

## 2. Per-Brand Test Metrics (Real-Only Primary)

| class_id | brand | support | precision | recall | f1 | experiment | subset |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 3 | 0.75 | 1.0 | 0.8571 | real_only | all_test |
| 1 | Roland | 3 | 0.75 | 1.0 | 0.8571 | real_only | all_test |
| 2 | Kawai | 4 | 1.0 | 0.5 | 0.6667 | real_only | all_test |
| 3 | Casio | 3 | 1.0 | 1.0 | 1.0 | real_only | all_test |
| 4 | Bosendorfer | 2 | 1.0 | 1.0 | 1.0 | real_only | all_test |
| 5 | Fazioli | 3 | 1.0 | 1.0 | 1.0 | real_only | all_test |

## 3. Per-Brand Test Metrics (Full-Data Supplementary)

| class_id | brand | support | precision | recall | f1 | experiment | subset |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 6 | 1.0 | 1.0 | 1.0 | full_data | all_test |
| 1 | Roland | 4 | 1.0 | 0.75 | 0.8571 | full_data | all_test |
| 2 | Kawai | 7 | 1.0 | 1.0 | 1.0 | full_data | all_test |
| 3 | Casio | 6 | 0.8571 | 1.0 | 0.9231 | full_data | all_test |
| 4 | Bosendorfer | 9 | 1.0 | 1.0 | 1.0 | full_data | all_test |
| 5 | Fazioli | 6 | 1.0 | 1.0 | 1.0 | full_data | all_test |

## 4. Model-Only Inference Latency (ms per crop)

| experiment | gpu_name | gpu_ms_per_crop | cpu_ms_per_crop | total_params |
| --- | --- | --- | --- | --- |
| real_only | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 2.645 | 19.781 | 11179590 |
| full_data | NVIDIA GeForce RTX 3050 6GB Laptop GPU | 4.423 | 20.737 | 11179590 |
