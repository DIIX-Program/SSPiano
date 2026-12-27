# SSPiano — Task 10: Reproducibility & Integrity Verification Report

## 1. Environment & Dependency Verification

- **Python**: `3.12.10` inside `.venv` (`environment_report.txt`: PASS)
- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, CUDA smoke test PASS)
- **OpenCV**: `5.1.0.95` (single distribution, all classical CV APIs + synthetic ORB smoke test PASS)
- **Transformers**: `5.27.1` (`google/owlv2-base-patch16-ensemble` load smoke test PASS)
- **Dependency Consistency**: `pip check` -> `No broken requirements found.` (`dependency_report.txt`)
- **Test Suite**: `pytest -v` -> **`24 passed`** (`test_report.txt`)

## 2. Reproducibility Summary (`reproducibility_summary.csv`)

| Task | Status | Details |
|---|---|---|
| Task 03 (`02_color_analysis.py`) | `EXACT_REPRODUCED` | Regenerated `color_separation_summary.csv` (`6` rows) matches original identically. |
| Task 04 (`03_backprojection_eval.py`) | `VERIFIED_ARTIFACTS` | Verified via existing outputs & `tests/test_backprojection.py` (7-min Val grid not rerun to preserve runtime). |
| Task 05 (`04_orb_full_image.py`) | `VERIFIED_ARTIFACTS` | Verified via existing outputs & `tests/test_orb_detection.py`. |
| Task 06 (`05_backprojection_orb.py`) | `EXACT_REPRODUCED` | Regenerated `experiment_a_controlled.csv` metrics match original identically (`TP=0, FP=0, FN=38`); runtime varies by run. |
| Task 07 (`07_evaluate.py`) | `EXACT_REPRODUCED` | Regenerated `detection_comparison.csv` (`2` rows) matches original identically. |
| Task 08 (`06_train_resnet18.py`) | `VERIFIED_ARTIFACTS` | Verified via existing checkpoints/metrics & `tests/test_resnet18_classifier.py` (not retrained). |
| Task 09 (`08_owlv2_detection.py`) | `VERIFIED_ARTIFACTS` | Verified via existing predictions/metrics, `tests/test_owlv2_detector.py`, and OWLv2 load smoke test. |

## 3. Post-Verification File Integrity (`file_integrity_report.txt`)

- **Canonical Dataset (`piano-logo-dataset/piano-logo-dataset/`)**: `1,329` files verified against SHA-256 baseline manifest — **`0` changed, `0` missing**.
- **Previous Experiment Outputs (`task03`–`task09`)**: **`0` issues**.
- **Status**: **`INTEGRITY STATUS: PASS`**.
