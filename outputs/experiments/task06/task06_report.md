# SSPiano — Task 06: Backprojection + ORB Report (PROVISIONAL)

> **PROVISIONAL**: Uses the Task 04 provisional Backprojection formulation ($R = \min(M/I, 1)$).

## 1. Experiment A — Controlled Comparison (A1 Full-Image ORB vs A2 BP+ORB)

| method | subset | mean_ms | total_tp | total_fp | total_fn | micro_precision | micro_recall | micro_f1 | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1_orb_full_image | all_test | 43.41 | 0 | 0 | 38 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| A1_orb_full_image | real_only | 43.41 | 0 | 0 | 18 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| A2_bp_orb_controlled_PROVISIONAL | all_test | 494.61 | 0 | 0 | 38 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| A2_bp_orb_controlled_PROVISIONAL | real_only | 494.61 | 0 | 0 | 18 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 2. Experiment B — Diagnostic Ablation (Scale & Domain Mismatch)

| method | subset | mean_ms | total_tp | total_fp | total_fn | micro_precision | micro_recall | micro_f1 | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1_bp_orb_multiscale_tpl_PROVISIONAL | all_test | 514.33 | 0 | 0 | 38 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| B1_bp_orb_multiscale_tpl_PROVISIONAL | real_only | 514.33 | 0 | 0 | 18 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| B2_bp_orb_train_real_crops_PROVISIONAL | all_test | 698.07 | 0 | 0 | 38 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| B2_bp_orb_train_real_crops_PROVISIONAL | real_only | 698.07 | 0 | 0 | 18 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 3. Key Descriptor & Matching Diagnostics

| experiment | roi_eval_pairs | mean_roi_kp | max_knn_matches | max_ratio_matches | mean_d1 | mean_d2 | mean_ratio | max_inliers | accepted_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A2_controlled | 23397 | 82.3 | 903 | 62 | 111.9 | 115.09 | 0.9733 | 0 | 0 |
| B1_multiscale_tpl | 70191 | 82.3 | 501 | 46 | 111.58 | 114.74 | 0.9733 | 0 | 0 |
| B2_train_real_crops | 62392 | 82.3 | 1000 | 21 | 111.69 | 114.85 | 0.9734 | 0 | 0 |
