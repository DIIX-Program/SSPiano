# SSPiano — Task 12: Supervised YOLO Logo Detection Analysis

## 1. Overview & Training Regimes

To benchmark supervised object detection against classical ORB pipelines (Tasks 05–07) and zero-shot OWLv2 (Tasks 09 & 11), we fine-tuned pretrained `yolov8n.pt` (`ultralytics==8.4.259`) on `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`seed=42`, `fliplr=0.0` to preserve brand typography, conservative rotation/HSV/scale augmentations).

Original dataset files (`piano-logo-dataset/piano-logo-dataset/`) were kept strictly read-only; derived manifests under `outputs/experiments/task12_yolo/manifests/` excluded the three unresolved negative images (`negative_020.jpg`, `negative_006.jpg`, `negative_058.jpg`).

## 2. Validation Ablation (YOLO-A vs YOLO-B vs YOLO-C)

| Variant | Training Data | Resolution | Best Val Conf | Val mAP50 | Val mAP50-95 | Val Macro F1 | Val Micro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **YOLO-A (`yolo_a_640_full`)** | Full Train (`244` imgs) | `640` | `0.25` | **0.7990** | **0.4921** | **0.7789** | **0.7704** |
| **YOLO-B (`yolo_b_1024_full`)** | Full Train (`244` imgs) | `1024` | `0.45` | 0.7731 | 0.4713 | 0.7677 | 0.7656 |
| **YOLO-C (`yolo_c_640_real`)** | Real-Only (`174` imgs) | `640` | `0.15` | 0.6643 | 0.3878 | 0.5917 | 0.5735 |

- **Resolution Ablation**: `imgsz=640` (`YOLO-A`) outperformed `imgsz=1024` (`YOLO-B`) on Validation Macro F1 (`0.7789` vs `0.7677`) and `mAP50` (`0.7990` vs `0.7731`).
- **Training-Data Ablation**: Removing augmented and AI-generated training samples (`YOLO-C`) dropped Validation Macro F1 by `-0.1872` (`0.7789 -> 0.5917`), confirming that the supplementary training samples substantially improve detector generalization on this small dataset.

## 3. Held-Out Test Evaluation & Cross-Method Comparison

Evaluated once on the frozen Test subset (`46` valid images, `38` GT boxes, `8` valid negatives; `negative_058.jpg` excluded). Note that this Test set was previously inspected during earlier tasks and serves as a held-out comparison benchmark.

| Method | Training Regime | Input | Micro Precision | Micro Recall | Micro F1 | Macro F1 | mAP50 | Runtime (ms/img) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ORB Full Image (Task 05) | Hand-crafted | Full scene | 0.0000* | 0.0000 | 0.0000 | 0.0000 | N/A | 43.41 |
| Backprojection + ORB (Task 06, PROVISIONAL) | Hand-crafted + Hist | Full scene / ROI | 0.0000* | 0.0000 | 0.0000 | 0.0000 | N/A | 494.61 |
| OWLv2 Zero-Shot (Task 09) | Pretrained zero-shot | Full scene | 0.3019 | 0.4211 | 0.3516 | 0.2105 | N/A | 437.62 |
| OWLv2 Optimized (Task 11) | Pretrained zero-shot + Val NMS/Thresh | Full scene | 0.5185 | 0.3684 | 0.4308 | 0.2753 | N/A | 441.63 |
| **Supervised YOLO (`yolo_a_640_full`)** | **Supervised fine-tuning** | **Full scene** | **0.7667** | **0.6053** | **0.6765** | **0.6621** | **0.6266** | **19.40** |

*\*Display value `0.0000` under `zero_division=0` (`TP + FP = 0`, mathematically undefined).*

### Separate Supplementary Crop-Classification Reference (Task 08 ResNet18 — NOT a Detector)

| Model | Task | Test Subset | Accuracy | Macro F1 | Latency (GPU) |
|---|---|---|---:|---:|---:|
| ResNet18 (`real_only`) | GT crop classification | `18` real crops | 88.89% | 0.8968 | 2.65 ms/crop |
| ResNet18 (`full_data`) | GT crop classification | `38` all crops | 97.37% | 0.9634 | 4.42 ms/crop |

## 4. Per-Brand YOLO Test Performance & Error Analysis

- **Per-Brand Test**: `Yamaha` (`TP=6, FP=2, FN=0, F1=0.8571`), `Kawai` (`TP=4, FP=1, FN=3, F1=0.6667`), `Casio` (`TP=3, FP=0, FN=3, F1=0.6667`), `Fazioli` (`TP=4, FP=2, FN=2, F1=0.6667`), `Bosendorfer` (`TP=4, FP=0, FN=5, F1=0.6154`), `Roland` (`TP=2, FP=2, FN=2, F1=0.5000`). Negative image false positives: **`0 / 8`**.
- **YOLO vs. OWLv2 Error Comparison** (`outputs/experiments/task12_yolo/figures/yolo_vs_owlv2_01.png`–`06.png`):
  - **`casio11_clean.jpg` (Small logo + model-name FP)**: Both YOLO and OWLv2 missed the tiny `CASIO` (`67x16 px`) and falsely fired on the `"Privia"` model badge (`Roland` for YOLO, `Fazioli` for OWLv2).
  - **`bosendorfer15_clean.jpg` (Large gothic logo)**: OWLv2 localized `Bosendorfer` (`IoU=0.6641`), whereas YOLO missed it (`FN`).
  - **`yamaha4_clean.jpg` & `kawai1_clean.jpg`**: YOLO successfully detected `Yamaha` and `Kawai`, whereas zero-shot OWLv2 had `0%` Recall on both brands.
