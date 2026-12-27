# SSPiano — Piano Brand Logo Detection & Localization

Academic Computer Vision research project investigating classical Computer Vision (`Backprojection`, `ORB`, `Lowe's Ratio Test`, `RANSAC Homography`), supplementary crop classification (`ResNet18`), and zero-shot open-vocabulary detection (`OWLv2`) for localizing six piano manufacturer logos.

> **Status**: Academic experimental prototype (not a production-ready detector). Backprojection-dependent results (Tasks 04 & 06) are marked **PROVISIONAL** pending confirmation of the instructor's Lab 3 histogram ratio definition.

---

## A. Project Overview

- **Task**: Detect and localize piano brand logos (`Yamaha`, `Roland`, `Kawai`, `Casio`, `Bosendorfer`, `Fazioli`) in full-scene photographs.
- **Fixed Class IDs**: `0: Yamaha`, `1: Roland`, `2: Kawai`, `3: Casio`, `4: Bosendorfer`, `5: Fazioli`.
- **Input / Output**: Full-scene piano photograph -> predicted brand name, bounding box `(x1, y1, x2, y2)`, and confidence/inlier score.

## B. Method Overview

1. **Color Histogram & Bhattacharyya (Task 03)**: 2D `H-S` (`[30, 32]`) and `S-V` (`[32, 32]`) histograms in OpenCV HSV space.
2. **Backprojection (Task 04, PROVISIONAL)**: Histogram ratio $R_i = \min(M_i / (I_i + \epsilon), 1)$ -> `cv2.calcBackProject` -> Gaussian blur -> thresholding -> morphological closing -> connected components.
3. **ORB Full-Image Baseline (Task 05)**: `ORB -> BFMatcher (Hamming) -> KNN (k=2) -> Lowe's Ratio Test -> RANSAC Homography -> NMS`.
4. **Backprojection + ORB (Task 06, PROVISIONAL)**: Expands Backprojection candidate regions `1.5x`, runs ORB inside ROIs, and transforms local detections back to global coordinates.
5. **ResNet18 Supplementary Classifier (Task 08)**: Pretrained `ResNet18` classifying **pre-cropped Ground Truth logo regions** (not a full-scene detector).
6. **OWLv2 Zero-Shot Detector (Task 09)**: Pretrained `google/owlv2-base-patch16-ensemble` prompted with brand text queries on full scenes.

## C. Architecture and Directory Structure

```text
SSPiano/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── check_environment.py
├── configs/
│   ├── dataset.yaml
│   ├── experiment.yaml
│   └── negative_visual_findings.json
├── docs/
│   └── final_scientific_analysis.md
├── src/sspiano/
│   ├── color/           # histogram.py, bhattacharyya.py, backprojection.py
│   ├── data/            # yolo_annotations.py, dataset_audit.py, annotation_audit.py,
│   │                    # duplicate_detection.py, provenance_audit.py, scene_independence.py,
│   │                    # negative_audit.py, template_audit.py, adjudication.py, logo_cropper.py
│   ├── matching/        # orb_detector.py, feature_matcher.py, ratio_test.py, homography.py
│   ├── models/          # resnet18_classifier.py, owlv2_detector.py
│   ├── evaluation/      # detection_metrics.py, classification_metrics.py, runtime.py
│   └── visualization/   # draw_boxes.py, plot_results.py
├── scripts/
│   ├── 01_audit_dataset.py
│   ├── 02_color_analysis.py
│   ├── 03_backprojection_eval.py
│   ├── 04_orb_full_image.py
│   ├── 05_backprojection_orb.py
│   ├── 06_train_resnet18.py
│   ├── 07_evaluate.py
│   └── 08_owlv2_detection.py
├── tests/               # 24 unit & integration tests
├── piano-logo-dataset/piano-logo-dataset/   # Canonical V4 dataset (READ-ONLY)
└── outputs/             # Audit reports, tables, figures, predictions, checkpoints
```

## D. Dataset (Canonical V4)

- **Canonical Root**: `piano-logo-dataset/piano-logo-dataset/` (read-only; `piano-logo-dataset-v4/` is an inactive staging copy).
- **Scene Dataset**: `368` images (`train: 246`, `val: 75`, `test: 47`), `319` YOLO Ground Truth boxes across `308` positive images, `60` nominal negative images with empty `.txt` labels.
- **Reference Templates**: `72` plain logo renders (`12` per brand; `70` unique after excluding 2 exact SHA-256 duplicates).
- **Known Limitations**: Visual adjudication flagged `negative_020.jpg` (`train`, visible Bosendorfer), `negative_058.jpg` (`test`, visible Yamaha), and `negative_006.jpg` (`train`, illegible blurred text); all Task 03–09 evaluations exclude these 3 files without altering original dataset files.

## E. Verified Environment

- **OS**: Windows 11 (`10.0.26300`)
- **Python**: `3.12.10` (`.venv`)
- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.00 GiB` VRAM, CUDA build `12.8`)
- **Core Packages**: `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `opencv-python 5.1.0.95`, `transformers 5.27.1`, `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `matplotlib 3.11.2`, `pillow 13.0.0`, `PyYAML 6.0.5`, `pytest 9.2.0`.

## F. Installation (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python check_environment.py
```

- **CPU Fallback**: If no NVIDIA GPU is available, omit `--index-url` when installing `torch`/`torchvision` (Task 08 and Task 09 automatically fall back to CPU, though OWLv2 inference will be slower).
- **Model Downloads**: Task 08 downloads `ResNet18_Weights.DEFAULT` (torchvision cache) and Task 09 downloads `google/owlv2-base-patch16-ensemble` (Hugging Face cache, ~610 MB) on first run.

## G. Running Experiments (In Order)

All tuning is performed strictly on `train`/`val`; `test` parameters remain frozen.

| Command | Purpose | Splits Used | Output Directory |
|---|---|---|---|
| `python scripts/01_audit_dataset.py --stage v4` | Full V4 inventory, geometry, provenance, negative & template audit | `train`, `val`, `test`, `templates` | `outputs/audit/v4/` |
| `python scripts/02_color_analysis.py` | H-S & S-V histogram extraction and Bhattacharyya analysis | `train`, `templates` | `outputs/experiments/task03/` |
| `python scripts/03_backprojection_eval.py` | Tune Backprojection on `val`; evaluate frozen config on `test` | `train`, `val`, `test`, `templates` | `outputs/experiments/task04/` |
| `python scripts/04_orb_full_image.py` | Tune full-image ORB on `val`; evaluate frozen config on `test` | `val`, `test`, `templates` | `outputs/experiments/task05/` |
| `python scripts/05_backprojection_orb.py` | Controlled BP+ORB (A2) & scale/domain ablations (B1, B2) | `train`, `test`, `templates` | `outputs/experiments/task06/` |
| `python scripts/07_evaluate.py` | Consolidate Task 05 vs Task 06 metrics, runtime & failure cases | `test` | `outputs/experiments/task07/` |
| `python scripts/06_train_resnet18.py` | Train & evaluate ResNet18 crop classifier (`real_only` & `full_data`) | `train`, `val`, `test` (crops) | `outputs/experiments/task08/` |
| `python scripts/08_owlv2_detection.py` | Tune OWLv2 prompts on `val`; evaluate frozen config on `test` | `val`, `test` | `outputs/experiments/task09/` |

## H. Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Verified result: **`24 passed`** (`outputs/experiments/task10_reproducibility/test_report.txt`).

## I. Summary of Results

### Full-Scene Object Detection (`46` Valid Test Images, `38` GT Boxes)

| Method | TP | FP | FN | Precision | Recall | F1 (Micro / Macro) | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| ORB Full Image (Task 05) | 0 | 0 | 38 | `UNDEFINED` (0.0) | 0.0000 | 0.0000 / 0.0000 | 43.41 ms |
| Backprojection + ORB (Task 06, PROVISIONAL) | 0 | 0 | 38 | `UNDEFINED` (0.0) | 0.0000 | 0.0000 / 0.0000 | 494.61 ms |
| OWLv2 Zero-Shot (Task 09) | 16 | 37 | 22 | 0.3019 | 0.4211 | 0.3516 / 0.2105 | 437.62 ms |

### Supplementary Cropped-Logo Classification (Task 08 ResNet18 — NOT a Detector)

| Regime | Test Subset | Accuracy | Macro F1 | Latency (GPU / CPU) |
|---|---|---:|---:|---|
| `real_only` | `real_only` (18 crops) | 88.89% | 0.8968 | 2.65 ms / 19.78 ms |
| `full_data` | `all_test` (38 crops) | 97.37% | 0.9634 | 4.42 ms / 20.74 ms |

See [docs/final_scientific_analysis.md](docs/final_scientific_analysis.md) for the complete scientific report.
