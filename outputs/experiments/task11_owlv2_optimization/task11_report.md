# SSPiano — Task 11: OWLv2 Error Diagnosis & Validation Optimization Report

## 1. Validation Comparison Summary

| variant | macro_f1 | micro_f1 | macro_precision | macro_recall |
| --- | --- | --- | --- | --- |
| Task09_Baseline_Val (A, t=0.30, global_0.45) | 0.1925 | 0.3068 | 0.1359 | 0.3424 |
| Best_NMS_Only (region_arbitration, iou=0.3) | 0.1984 | 0.3176 | 0.1415 | 0.3424 |
| Best_Threshold_Only (t=0.45) | 0.2556 | 0.3824 | 0.2098 | 0.3319 |
| Best_Prompt_Only (Prompt_Set_A_Baseline, t=0.30) | 0.1984 | 0.3176 | 0.1415 | 0.3424 |
| Best_Combined (Prompt_Set_A_Baseline, t=0.45, region_arbitration_0.3) | 0.2556 | 0.3824 | 0.2098 | 0.3319 |

## 2. Single Frozen Test Evaluation (Task 09 Baseline vs Task 11)

| method | total_tp | total_fp | total_fn | micro_precision | micro_recall | micro_f1 | macro_precision | macro_recall | macro_f1 | mean_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Task09_Baseline_Test | 16 | 37 | 22 | 0.3019 | 0.4211 | 0.3516 | 0.1433 | 0.4028 | 0.2105 | 437.62 |
| Task11_Frozen_Test | 14 | 13 | 24 | 0.5185 | 0.3684 | 0.4308 | 0.2381 | 0.3333 | 0.2753 | 441.63 |

## 3. Per-Brand Test Metrics (Task 11 Frozen Config)

| brand | tp | fp | fn | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| Yamaha | 0 | 0 | 6 | 0.0 | 0.0 | 0.0 |
| Roland | 2 | 6 | 2 | 0.25 | 0.5 | 0.3333 |
| Kawai | 0 | 0 | 7 | 0.0 | 0.0 | 0.0 |
| Casio | 0 | 0 | 6 | 0.0 | 0.0 | 0.0 |
| Bosendorfer | 9 | 3 | 0 | 0.75 | 1.0 | 0.8571 |
| Fazioli | 3 | 4 | 3 | 0.4286 | 0.5 | 0.4615 |

## 4. NMS Ablation on Validation

| nms_type | nms_iou | kept_detections | suppressed_detections | macro_precision | macro_recall | macro_f1 | micro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| region_arbitration | 0.3 | 96 | 6 | 0.1415 | 0.3424 | 0.1984 | 0.3176 |
| region_arbitration | 0.45 | 96 | 6 | 0.1415 | 0.3424 | 0.1984 | 0.3176 |
| region_arbitration | 0.6 | 96 | 6 | 0.1415 | 0.3424 | 0.1984 | 0.3176 |
| baseline | 0.3 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| baseline | 0.45 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| baseline | 0.6 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| global | 0.3 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| global | 0.45 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| global | 0.6 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| class_aware | 0.3 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| class_aware | 0.45 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
| class_aware | 0.6 | 102 | 0 | 0.1359 | 0.3424 | 0.1925 | 0.3068 |
