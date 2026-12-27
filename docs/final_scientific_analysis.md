# SSPiano: Piano Brand Logo Detection and Localization — Final Scientific Analysis

## 1. Abstract

SSPiano investigates classical and modern Computer Vision methods for detecting and localizing six piano manufacturer logos (`Yamaha`, `Roland`, `Kawai`, `Casio`, `Bosendorfer`, `Fazioli`) in full-scene photographs. On Dataset V4 (`368` scene images, `319` YOLO Ground Truth boxes, `72` reference templates), we systematically evaluate: (1) 2D HSV color histograms (`H-S` and `S-V`) with Bhattacharyya distance, (2) histogram-ratio Backprojection (provisional Swain & Ballard interpretation), (3) full-image `ORB -> BFMatcher (Hamming) -> KNN (k=2) -> Lowe's Ratio Test -> RANSAC Homography`, (4) Backprojection ROI + ORB, (5) a supplementary ResNet18 classifier on Ground Truth logo crops, and (6) zero-shot open-vocabulary detection with `google/owlv2-base-patch16-ensemble`. Experimental measurements on the frozen Test set (`46` valid images, `38` GT boxes, `8` valid negatives) show that color histograms alone provide negligible brand separability (`Cohen's d = 0.0608` H-S; `0.0624` S-V), both full-image ORB and Backprojection + ORB achieve `0` detections (`TP=0, FP=0, FN=38`) with Backprojection + ORB incurring `11.4x` higher runtime (`494.61 ms` vs `43.41 ms`), OWLv2 achieves `Micro F1 = 0.3516` (`TP=16, FP=37, FN=22`) at `437.62 ms/image`, and ResNet18 classifies pre-cropped GT logos at `88.89%` accuracy (`Real-Only`) and `97.37%` (`Full-Data`).

## 2. Introduction and Problem Statement

Detecting manufacturer logos on pianos is a fine-grained object localization task. Unlike whole-piano classification, the target region occupies a small fraction of the scene (median `1.77%` of image area, down to `41 x 14 px`), frequently exhibits metallic reflections (gold/silver lettering on black lacquer or walnut), perspective foreshortening, and low-contrast edges.

## 3. Research Objectives

This study addresses three core research questions:
1. Can 2D color histograms (`H-S`, `S-V`) distinguish the six piano manufacturer logos?
2. Can Backprojection localize candidate regions containing the actual logos?
3. Does Backprojection improve ORB accuracy, recall, or processing time compared with full-image ORB?

In addition, we benchmark a supplementary ResNet18 crop classifier (Task 08) and a zero-shot OWLv2 open-vocabulary detector (Task 09) on the same canonical Test split.

## 4. Dataset and Annotation Methodology

- **Canonical Dataset Root**: `piano-logo-dataset/piano-logo-dataset/` (treated strictly as read-only).
- **Fixed Class Mapping**: `0: Yamaha`, `1: Roland`, `2: Kawai`, `3: Casio`, `4: Bosendorfer`, `5: Fazioli`.
- **Bounding Box Format**: Normalized YOLO `(class_id, x_center, y_center, width, height)` used as Ground Truth; no YOLO detector was trained.
- **Pending Negative Exclusions**: Visual adjudication (Task 02.4 & Task 02.5) identified two invalid negatives containing visible target logos (`negative_020.jpg` in `train` with Bosendorfer; `negative_058.jpg` in `test` with Yamaha) and one ambiguous sample (`negative_006.jpg` in `train` with illegible blurred text). Without modifying original files, all Task 03–09 experiments exclude these three images.

## 5. Dataset Statistics and Provenance

From the V4 audit (`outputs/audit/v4/`):
- **Scene Splits**: `368` total images (`train=246`, `val=75`, `test=47`), `308` positive images (`319` GT boxes, `319/319` geometrically valid, `0` structure errors), `60` nominal negative images (`57` `VALID_NEGATIVE`, `2` `INVALID_NEGATIVE`, `1` `AMBIGUOUS`).
- **Source Provenance**: `367` `CONFIRMED`, `1` `PROBABLE`, `0` `UNKNOWN`. Explicit `source_group` metadata covers `57 / 368` images (`ai_generated=28`, `augmented_from_ai=29`); the remaining `311` images were audited via filename lineage and multi-stage SHA-256, dHash, pHash, SSIM, and ORB+RANSAC checks.
- **Cross-Split Leakage**: `0` confirmed exact SHA-256, augmentation lineage, or `source_group` leaks across splits. Six cross-split near-duplicate candidates (`LEAK_001`–`LEAK_006`) were visually adjudicated as `NOT_LEAKAGE`.
- **Independent Real-World Scenes per Brand**: `Yamaha: 20`, `Roland: 25`, `Kawai: 28`, `Casio: 21`, `Bosendorfer: 20`, `Fazioli: 20` (all `>= 20`, with `Yamaha`, `Bosendorfer`, and `Fazioli` at the exact minimum of `20` and `Casio` at `21`).
- **Reference Templates**: `72` files (`12` per brand), `0` template-vs-test leaks, `70` unique after excluding `2` exact SHA-256 duplicates (`bosendorfer_logo_02.jpg`, `roland_logo_02.jpg`).

## 6. Experimental Environment

Verified active `.venv` environment (`outputs/experiments/task10_reproducibility/environment_report.txt`):
- **OS**: Windows 11 (`Windows-11-10.0.26300-SP0`)
- **Python**: `3.12.10`
- **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.00 GiB` VRAM)
- **Key Libraries**: `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `opencv-python 5.1.0.95`, `transformers 5.27.1`, `numpy 2.5.5`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `matplotlib 3.11.2`, `pillow 13.0.0`, `PyYAML 6.0.5`, `pytest 9.2.0`.

## 7. Methodology

1. **Color Analysis (Task 03)**: OpenCV HSV 2D histograms (`H-S: [30, 32]`, `S-V: [32, 32]`, L1-normalized) compared with Bhattacharyya distance $D_B(P, Q) = \sqrt{1 - \sum_i \sqrt{P_i Q_i}}$, cross-checked against `cv2.compareHist(..., cv2.HISTCMP_BHATTACHARYYA)`.
2. **Backprojection (Task 04 — PROVISIONAL)**: Because the instructor's original Lab 3 source code was unavailable in the workspace, Task 04 implemented Swain & Ballard's (1991) histogram ratio $R_i = \min(M_i / (I_i + \epsilon), 1.0)$ ($\epsilon = 10^{-8}$), where $M$ is the normalized logo reference histogram and $I$ is the normalized scene histogram, followed by `cv2.calcBackProject`, Gaussian blur, thresholding, morphological closing, and 8-connected component filtering. All Backprojection-dependent results are marked **PROVISIONAL**.
3. **Full-Image ORB Baseline (Task 05)**: `cv2.ORB_create` -> `cv2.BFMatcher(cv2.NORM_HAMMING)` -> `knnMatch(k=2)` -> Lowe's Ratio Test -> `cv2.findHomography(..., cv2.RANSAC)` -> polygon convexity/area/aspect-ratio validation -> class-agnostic NMS.
4. **Backprojection + ORB (Task 06 — PROVISIONAL)**: Task 04 H-S Backprojection -> connected components expanded `1.5x` around center and clipped -> identical ORB/Hamming/Ratio Test/RANSAC/NMS inside ROIs -> local-to-global box mapping.
5. **ResNet18 Crop Classifier (Task 08 — Supplementary)**: Pretrained `torchvision.models.resnet18` (`11,179,590` params) with 6-class linear head on `224x224` letterbox-padded GT crops (`RandomRotation(8)`, mild `ColorJitter`, no horizontal flip).
6. **OWLv2 Zero-Shot Detector (Task 09)**: Pretrained `google/owlv2-base-patch16-ensemble` on full scenes with brand text prompts and class-agnostic NMS (`iou=0.45`).

## 8. Experimental Setup

- **Validation-Only Tuning**: All parameters (`Backprojection` reference source, blur kernel, threshold; `ORB` `nfeatures`, `ratio_threshold`, `min_matches`, `min_inliers`, `min_inlier_ratio`; `OWLv2` prompt set & score threshold; `ResNet18` best checkpoint) were selected strictly on `val` (`75` images).
- **Frozen Test Evaluation**: Evaluated on `46` valid Test images (`38` GT boxes across `38` positive images? Note: `38` GT boxes across `38` positive scenes/boxes after excluding `negative_058.jpg`, plus `8` valid negative images).
- **One-to-One Detection Matching**: `TP` requires `pred_brand == gt_brand`, `IoU >= 0.5`, and one-to-one GT assignment; duplicate detections count as `FP`. When `TP + FP = 0`, Precision is mathematically undefined (`UNDEFINED_NO_PREDICTIONS`; `0.0` shown under `zero_division=0`).

## 9. Results for Tasks 03–09

### 9.1 Task 03 — Color Histogram & Bhattacharyya Separation

| Data Group | Mode | Intra Pairs | Intra Mean ± Std | Inter Pairs | Inter Mean ± Std | Margin | Cohen's d |
|---|---|---:|---:|---:|---:|---:|---:|
| `real_train_crops` (`n=92`) | H-S | 674 | 0.7557 ± 0.1502 | 3512 | 0.7646 ± 0.1412 | +0.0089 | 0.0608 |
| `real_train_crops` (`n=92`) | S-V | 674 | 0.7925 ± 0.1378 | 3512 | 0.8008 ± 0.1297 | +0.0083 | 0.0624 |
| `unique_templates` (`n=70`) | H-S | 374 | 0.6528 ± 0.2447 | 2041 | 0.6348 ± 0.2603 | -0.0180 | -0.0712 |
| `unique_templates` (`n=70`) | S-V | 374 | 0.7805 ± 0.2226 | 2041 | 0.7506 ± 0.2559 | -0.0299 | -0.1248 |
| `augmented_ai_train_crops` (`n=115`) | H-S | 1086 | 0.6803 ± 0.1662 | 5469 | 0.7446 ± 0.1321 | +0.0643 | 0.4281 |

### 9.2 Task 04 — Backprojection (PROVISIONAL)

Frozen Val configs (`train_real_crops` outperformed raw/masked templates):
- **H-S** (`k=5, thresh=0.15`): Test `real_only` Coverage `71.95%` (Area Ratio `36.63%`); `all_positive` Coverage `60.15%` (Area Ratio `33.30%`); Negative activation `75.0%` (`20.59%` mean area).
- **S-V** (`k=5, thresh=0.10`): Test `real_only` Coverage `70.08%` (Area Ratio `35.59%`); `all_positive` Coverage `61.39%` (Area Ratio `34.49%`); Negative activation `100.0%` (`24.32%` mean area).

### 9.3 Tasks 05–07 — Classical ORB vs. Backprojection + ORB

- **Task 05 (A1 Full-Image ORB)**: `nfeatures=1500, ratio=0.75, min_matches=6, min_inliers=5, min_inlier_ratio=0.20` -> `TP=0, FP=0, FN=38` (`828/828` pairs rejected at `insufficient_matches`; `max_good_matches=0`); mean runtime `43.413 ms/image`.
- **Task 06 (A2 BP+ORB, PROVISIONAL)**: `TP=0, FP=0, FN=38` across `23,397` ROI-template pairs; `max_ratio_matches=62` but `mean_d1=111.9`, `mean_ratio=0.9733`, `max_inliers=0`; mean runtime `494.614 ms/image` (`11.4x` slower). Diagnostic ablations **B1** (multi-scale `[120, 220, 360]` px) and **B2** (real Train crops) also yielded `TP=0, FP=0, FN=38`.

### 9.4 Task 08 — ResNet18 Supplementary Classification (Cropped Logos Only)

*(See Section 10.2 for full Regime A vs Regime B table.)*

### 9.5 Task 09 — OWLv2 Zero-Shot Full-Scene Detection

Frozen Val config: `simple_logo` (`Yamaha logo | ... | Fazioli logo`), `score_threshold=0.30` (`val_macro_f1=0.1925`).
- `all_test` (`38` GT boxes): `TP=16, FP=37, FN=22` (`Micro Precision=0.3019, Micro Recall=0.4211, Micro F1=0.3516, Macro F1=0.2105`).
- `real_only` (`18` GT boxes): `TP=7, FP=17, FN=11` (`Micro Precision=0.2917, Micro Recall=0.3889, Micro F1=0.3333`).
- `aug_ai_supplementary` (`20` GT boxes): `TP=9, FP=20, FN=11` (`Micro Precision=0.3103, Micro Recall=0.4500, Micro F1=0.3673`).
- Per-brand (`all_test`): `Bosendorfer` (`TP=9, FP=16, FN=0, P=0.3600, R=1.0000, F1=0.5294`), `Fazioli` (`TP=4, FP=10, FN=2, P=0.2857, R=0.6667, F1=0.4000`), `Roland` (`TP=3, FP=11, FN=1, P=0.2143, R=0.7500, F1=0.3333`), `Yamaha` (`0/6`), `Kawai` (`0/7`), `Casio` (`0/6`).

## 10. Cross-Method Comparison

### 10.1 Full-Scene Object Detection Methods (Test: 46 Images, 38 GT Boxes)

| Method | Input | TP | FP | FN | Precision | Recall | F1 (Micro / Macro) | Runtime (ms/img) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ORB full image (Task 05, A1) | Full scene | 0 | 0 | 38 | `UNDEFINED_NO_PREDICTIONS` (0.0*) | 0.0000 | 0.0000 / 0.0000 | 43.41 |
| Backprojection + ORB (Task 06, A2, PROVISIONAL) | Full scene / 1.5x ROI | 0 | 0 | 38 | `UNDEFINED_NO_PREDICTIONS` (0.0*) | 0.0000 | 0.0000 / 0.0000 | 494.61 |
| OWLv2 zero-shot (Task 09) | Full scene | 16 | 37 | 22 | 0.3019 (Macro 0.1433) | 0.4211 (Macro 0.4028) | 0.3516 / 0.2105 | 437.62 |

*\*Display value `0.0` under `zero_division=0` convention; mathematically undefined when `TP + FP = 0`.*

### 10.2 Supplementary Logo-Crop Classification (Task 08 ResNet18 — NOT a Detector)

| Training Regime | Test Subset | Crops | Accuracy | Macro Precision | Macro Recall | Macro F1 | Model-Only Latency (GPU / CPU) |
|---|---|---:|---:|---:|---:|---:|---|
| Regime A: `real_only` | `real_only` | 18 | 88.89% (16/18) | 0.9167 | 0.9167 | 0.8968 | 2.645 ms / 19.781 ms |
| Regime B: `full_data` | `all_test` | 38 | 97.37% (37/38) | 0.9762 | 0.9583 | 0.9634 | 4.423 ms / 20.737 ms |
| Regime B: `full_data` | `real_only` subset | 18 | 94.44% (17/18) | 0.9583 | 0.9444 | 0.9429 | — |
| Regime B: `full_data` | `aug_ai_supplementary` | 20 | 100.00% (20/20) | 1.0000 | 1.0000 | 1.0000 | — |

## 11. Failure-Case Analysis

Observed Test failure cases from `outputs/experiments/task07/figures/failure_case_01.png`–`05.png` and `outputs/experiments/task09/figures/owlv2_example_01.png`–`06.png`:
1. **`bosendorfer15_clean.jpg` / `_aug.jpg` (`Bosendorfer`, GT `451x102 px`)**: In Task 06 A2, Backprojection merged the piano interior above `max_candidate_area_ratio=0.60` and filtered it out, missing the logo. In Task 09, OWLv2 detected `Bosendorfer` (`TP`) **and** produced two FPs: `Roland 0.35–0.37` on a brass maker plaque above the fallboard and `Fazioli 0.34` on the ornate `B` glyph.
2. **`casio11_clean.jpg` (`Casio`, GT `67x16 px`)**: Tiny distant white/silver wordmark next to keyboard keys; yields insufficient distinctive ORB corners (`A1/A2: 0 inliers`) and `0` OWLv2 detections.
3. **`roland20_clean.jpg` (`Roland`, GT `56x14 px`)**: Severe scale mismatch (`56 px` vs `839 px` template) and low resolution; fails ORB Ratio Test/RANSAC.
4. **`yamaha4_clean.jpg` (`Yamaha`, GT `184x137 px`)**: Metallic gold logo on dark reflective lacquer; specular highlights and keyboard clutter prevent repeatable ORB matching (`0 inliers`), and OWLv2 misses `Yamaha`.
5. **`kawai1_clean.jpg` (`Kawai`, GT `87x20 px`) & `roland3_clean.jpg`**: Low-contrast logos on light/white fallboards; ORB fails RANSAC (`0 inliers`) and OWLv2 misses `roland3_clean.jpg` (`Pred=0`).

## 12. Scientific Discussion

1. **Color Histograms**: *Observed*: `d = 0.0608` (H-S), `0.0624` (S-V) on real crops. *Interpretation*: Metallic/achromatic logo colors on black/wood/white pianos overlap heavily across brands.
2. **Backprojection Candidate Regions**: *Observed*: `71.95%` H-S real-only Test coverage at `36.63%` area ratio, but `75%–100%` negative activation. *Interpretation*: Color backprojection highlights piano fallboards/wood rather than isolating logos specifically.
3. **Backprojection + ORB**: *Observed*: `TP=0` for both A1 and A2; A2 is `11.4x` slower (`494.61 ms` vs `43.41 ms`). *Interpretation*: Backprojection did not improve ORB in the tested configuration and added heavy ROI-matching overhead.
4. **Why Classical ORB Fails**: Template-to-scene scale gap (`798–839 px` vs `41–215 px`), background key/string clutter consuming `nfeatures=1500`, and low-texture metallic/tiny logos causing near-random Hamming distances (`mean_d1 ≈ 111.9`, `mean_ratio ≈ 0.973`).
5. **ResNet18 Crop Classification**: *Observed*: `88.89%` (`real_only`, `n=18`) and `97.37%` (`full_data`, `n=38`). *Limitations*: Requires pre-cropped GT boxes; small real-only test set (`n=18`, `2–4` per brand) and observed validation overfitting after epoch 6 (`real_only`).
6. **OWLv2 Zero-Shot Detection**: *Observed*: `Micro F1 = 0.3516` (`TP=16, FP=37, FN=22`). *Interpretation*: Provides a non-zero full-scene baseline (`Bosendorfer` `100%` recall but `36%` precision), yet `37` FPs and `0%` recall on `Yamaha/Kawai/Casio` make it unsuitable for deployment without fine-tuning.
7. **Deployment Readiness**: Not ready for real-world deployment; SSPiano is an academic research prototype.

## 13. Limitations and Threats to Validity

- **Provisional Backprojection**: Lab 3 `M`/`I` definition unconfirmed.
- **Small Test Sample**: `46` valid Test images (`18` real-only, `20` aug/AI, `8` negatives).
- **Partial `source_group` Coverage**: Explicit for `57/368` AI images; `311` rely on automated similarity + filename lineage.
- **Unresolved Negative Files**: `negative_020.jpg`, `negative_058.jpg`, `negative_006.jpg` remain untouched on disk and excluded from evaluation.

## 14. Conclusion

Under controlled evaluation on SSPiano Dataset V4, color histograms alone cannot separate the six piano brands, and Swain & Ballard Backprojection did not improve ORB localization (`0` detections for both A1 and A2, with A2 `11.4x` slower). Zero-shot OWLv2 achieves `0.4211` Recall (`0.3516` Micro F1) directly on full scenes with substantial false positives, while ResNet18 achieves `88.89%–97.37%` accuracy only when given pre-cropped Ground Truth boxes.

## 15. Future Work

1. Confirm the instructor's Lab 3 `M`/`I` Backprojection definition and re-verify Task 04/06 if different.
2. Fine-tune a lightweight dedicated detector (e.g., YOLOv8/RT-DETR) or fine-tune OWLv2/Grounding DINO on `train` + `val` to resolve `Yamaha`/`Kawai`/`Casio` zero-shot misses.
3. Apply the adjudicated corrections for `negative_020.jpg` and `negative_058.jpg` upon instructor/user approval.

## 16. References

1. Swain, M. J., & Ballard, D. H. (1991). Color indexing. *International Journal of Computer Vision*, 7(1), 11–32. https://doi.org/10.1007/BF00130487
2. Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). ORB: An efficient alternative to SIFT or SURF. *IEEE International Conference on Computer Vision (ICCV)*, 2564–2571. https://doi.org/10.1109/ICCV.2011.6126544
3. Lowe, D. G. (2004). Distinctive image features from scale-invariant keypoints. *International Journal of Computer Vision*, 60(2), 91–110. https://doi.org/10.1023/B:VISI.0000029664.99615.94
4. Fischler, M. A., & Bolles, R. C. (1981). Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM*, 24(6), 381–395. https://doi.org/10.1145/358669.358692
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90
6. Minderer, M., Gritsenko, A., & Houlsby, N. (2023). Scaling open-vocabulary object detection. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. (Model: `google/owlv2-base-patch16-ensemble`, Hugging Face Hub).
7. Bhattacharyya, A. (1943). On a measure of divergence between two statistical populations defined by their probability distributions. *Bulletin of the Calcutta Mathematical Society*, 35, 99–109.
