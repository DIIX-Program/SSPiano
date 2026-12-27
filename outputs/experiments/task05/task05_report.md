# SSPiano — Task 05: ORB Full-Image Detection Baseline Report

- **Usable Primary Templates**: 18 / 18
- **Frozen Validation Config**: `nfeatures=1500`, `ratio_threshold=0.75`, `min_matches=6`, `min_inliers=5`, `min_inlier_ratio=0.2`
- **Mean Test Runtime per Image**: 43.41 ms

## 1. Test Detection Summary (IoU >= 0.5, One-to-One Matching)

| subset | total_tp | total_fp | total_fn | micro_precision | micro_recall | micro_f1 | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_test | 0 | 0 | 38 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| real_only | 0 | 0 | 18 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| aug_ai_supplementary | 0 | 0 | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 2. Test Per-Brand Metrics (All Test)

| brand | tp | fp | fn | precision | recall | f1 | subset |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Yamaha | 0 | 0 | 6 | 0.0 | 0.0 | 0.0 | all_test |
| Roland | 0 | 0 | 4 | 0.0 | 0.0 | 0.0 | all_test |
| Kawai | 0 | 0 | 7 | 0.0 | 0.0 | 0.0 | all_test |
| Casio | 0 | 0 | 6 | 0.0 | 0.0 | 0.0 | all_test |
| Bosendorfer | 0 | 0 | 9 | 0.0 | 0.0 | 0.0 | all_test |
| Fazioli | 0 | 0 | 6 | 0.0 | 0.0 | 0.0 | all_test |
