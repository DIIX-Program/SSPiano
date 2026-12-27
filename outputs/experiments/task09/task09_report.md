# SSPiano — Task 09: Open-Vocabulary Zero-Shot Logo Detection Report (OWLv2)

- **Model**: `google/owlv2-base-patch16-ensemble` (official pretrained HuggingFace weights, no fine-tuning)
- **Hardware**: `cuda:0` (NVIDIA GeForce RTX 3050 6GB Laptop GPU) | **Peak VRAM**: `780.41 MiB` | **Model Init**: `3541.8 ms`
- **Frozen Validation Config**: `prompt_set=simple_logo`, `score_threshold=0.3`, `nms_iou=0.45`
- **Prompts**: `Yamaha logo | Roland logo | Kawai logo | Casio logo | Bosendorfer logo | Fazioli logo`

## 1. Overall Test Detection Metrics (46 Valid Test Images, 38 GT Boxes)

| subset | total_tp | total_fp | total_fn | micro_precision | micro_recall | micro_f1 | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_test | 16 | 37 | 22 | 0.3019 | 0.4211 | 0.3516 | 0.1433 | 0.4028 | 0.2105 |
| real_only | 7 | 17 | 11 | 0.2917 | 0.3889 | 0.3333 | 0.1537 | 0.4445 | 0.2277 |
| aug_ai_supplementary | 9 | 20 | 11 | 0.3103 | 0.45 | 0.3673 | 0.1333 | 0.3889 | 0.1896 |

## 2. Per-Brand Test Metrics (All Test)

| brand | tp | fp | fn | precision | recall | f1 | subset |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Yamaha | 0 | 0 | 6 | 0.0 | 0.0 | 0.0 | all_test |
| Roland | 3 | 11 | 1 | 0.2143 | 0.75 | 0.3333 | all_test |
| Kawai | 0 | 0 | 7 | 0.0 | 0.0 | 0.0 | all_test |
| Casio | 0 | 0 | 6 | 0.0 | 0.0 | 0.0 | all_test |
| Bosendorfer | 9 | 16 | 0 | 0.36 | 1.0 | 0.5294 | all_test |
| Fazioli | 4 | 10 | 2 | 0.2857 | 0.6667 | 0.4 | all_test |

## 3. Inference Runtime (ms per image)

| method | stage | count | mean_ms | median_ms | std_ms | min_ms | max_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OWLv2 | inference | 46 | 437.618 | 437.853 | 3.815 | 430.51 | 447.678 |

## 4. Top 6 Validation Prompt Configurations

| prompt_set | score_threshold | num_detections | total_tp | total_fp | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| simple_logo | 0.3 | 102 | 27 | 75 | 0.1359 | 0.3424 | 0.1925 |
| photo_wordmark | 0.3 | 101 | 22 | 79 | 0.1419 | 0.2727 | 0.1828 |
| simple_logo | 0.25 | 131 | 27 | 104 | 0.1077 | 0.3424 | 0.161 |
| photo_wordmark | 0.25 | 127 | 22 | 105 | 0.1114 | 0.2727 | 0.1561 |
| photo_wordmark | 0.2 | 170 | 22 | 148 | 0.0872 | 0.2727 | 0.1302 |
| simple_logo | 0.2 | 190 | 27 | 163 | 0.079 | 0.3424 | 0.1259 |
