# SSPiano — Task 11: OWLv2 Error Diagnosis & Validation Optimization Analysis

## 1. Background

In Task 09, `google/owlv2-base-patch16-ensemble` was evaluated zero-shot on full-scene piano photographs without fine-tuning. While it outperformed classical ORB baselines (`TP=0`), it produced `37` false positives alongside `16` true positives on Test (`46` images, `38` GT boxes), motivating a systematic error diagnosis and Validation-only optimization.

## 2. Task 09 Baseline (Immutable Reference)

- **Config**: `simple_logo` (`"<Brand> logo"`), `score_threshold=0.30`, global class-agnostic NMS (`IoU=0.45`).
- **Test Results**: `TP=16, FP=37, FN=22`, `Micro Precision=0.3019`, `Micro Recall=0.4211`, `Micro F1=0.3516`, `Macro F1=0.2105`, mean runtime `437.62 ms/image`.

## 3. Bösendorfer Failure Case (`bosendorfer15_aug.jpg` & `bosendorfer15_clean.jpg`)

![Bösendorfer Diagnostic Visualization](../outputs/experiments/task11_owlv2_optimization/diagnostics/failure_visualization.png)

Measured coordinates and IoUs from `outputs/experiments/task11_owlv2_optimization/diagnostics/bosendorfer_failure_diagnostics.csv`:

| Image | Prediction | Score | Box `(x1, y1, x2, y2)` | GT IoU | Max Pairwise IoU | Error Type |
|---|---|---:|---|---:|---:|---|
| `bosendorfer15_aug.jpg` | `Bosendorfer` | 0.5375 | `(249.3, 608.1, 569.4, 698.2)` | 0.5552 | 0.2156 | `PARTIAL_LOCALIZATION_TP` |
| `bosendorfer15_aug.jpg` | `Roland` | 0.3652 | `(329.2, 382.6, 553.1, 403.3)` | 0.0000 | 0.0000 | `FALSE_POSITIVE_PLAQUE` |
| `bosendorfer15_aug.jpg` | `Fazioli` | 0.3436 | `(252.1, 616.2, 329.8, 707.3)` | 0.1530 | 0.2156 | `NESTED_CROSS_BRAND_CONFUSION` |
| `bosendorfer15_clean.jpg` | `Bosendorfer` | 0.5395 | `(277.5, 645.7, 663.0, 725.2)` | 0.6641 | 0.1764 | `PARTIAL_LOCALIZATION_TP` |
| `bosendorfer15_clean.jpg` | `Roland` | 0.3475 | `(349.5, 433.9, 558.3, 452.7)` | 0.0000 | 0.0000 | `FALSE_POSITIVE_PLAQUE` |
| `bosendorfer15_clean.jpg` | `Fazioli` | 0.3470 | `(277.3, 649.0, 350.2, 734.9)` | 0.1356 | 0.1764 | `NESTED_CROSS_BRAND_CONFUSION` |

## 4. Partial Localization Analysis (Case A)

The `Bosendorfer` prediction on `bosendorfer15_aug.jpg` covers `x=249.3..569.4` out of GT `x=245.8..737.3`, truncating the trailing `"er"`/`"rfer"` characters. Despite partial text coverage, its GT IoU is `0.5552` (`0.6641` on `clean`), so it passes the `IoU >= 0.50` True Positive criterion.

## 5. False Roland Detection (Case B)

The `Roland` prediction (`score=0.3652` on `aug`, `0.3475` on `clean`) encloses the horizontal brass/gold hinge plate above the fallboard (`gt_iou=0.0`). It passes `score >= 0.30` under `"Roland logo"` and is a genuine False Positive; raising the score threshold above `0.37` eliminates it.

## 6. Bösendorfer / Fazioli Nested Confusion (Case C)

The `Fazioli` prediction (`score=0.3436`) tightly boxes only the ornate gothic `"B"` glyph (`77.7 x 91.1 px`) inside the `Bosendorfer` box (`320.1 x 90.1 px`). Because it is completely nested, their mutual IoU is only `0.2156` (`0.1764` on `clean`), well below the `0.45` NMS threshold.

## 7. NMS Implementation Audit & Ablation

Auditing `src/sspiano/models/owlv2_detector.py` confirmed that Task 09's `filter_and_nms_owlv2` **already** applied global class-agnostic NMS (`IoU >= 0.45`). It did not lack NMS; rather, standard IoU fails to suppress small nested sub-boxes. Adding `region_arbitration` (`IoU >= nms_iou` OR `IoMin >= 0.70`) in `apply_nms_variant` suppressed `6` nested duplicates on Validation (`102 -> 96` detections), raising Validation Macro F1 from `0.1925` to `0.1984` (`Micro F1: 0.3068 -> 0.3176`) with zero Recall loss (`0.3424`).

## 8. Threshold Ablation (Validation)

Sweeping `[0.20..0.60]` with `region_arbitration` (`nms_iou=0.30`) showed `score_threshold=0.45` maximized Validation Macro F1 at **`0.2556`** (`Micro F1=0.3824`, `TP=26, FP=36, FN=48`), cutting Validation FPs from `69` (`t=0.30`) to `36`.

## 9. Prompt Engineering Ablation (Validation)

Evaluating four prompt sets on Validation (`tables/prompt_comparison.csv`) showed that `Prompt_Set_A_Baseline` (`"<Brand> logo"`, best Macro F1 `0.2556`) outperformed `Prompt_Set_B_BrandDesc` (`0.1217`), `Prompt_Set_D_Typography` (`0.1074`), and `Prompt_Set_C_VisualDesc` (`0.1021`). Longer descriptive phrases diluted CLIP text-embedding alignment for brand names.

## 10. ROI Feasibility

No automated, GT-free piano/fallboard detector exists in the workspace, and Task 04 Backprojection missed `bosendorfer15_clean.jpg` while activating on `75%–100%` of negatives. Automated ROI cropping is therefore deferred to future work to avoid GT leakage.

## 11. Best Validation Configuration & Single Frozen Test Evaluation

Frozen config (`configs/owlv2_task11.yaml`): `Prompt_Set_A_Baseline`, `score_threshold=0.45`, `nms_type=region_arbitration`, `nms_iou_threshold=0.30`, `containment_threshold=0.70`.

Single frozen Test evaluation (`46` images, `38` GT boxes):
- **Task 09 Baseline**: `TP=16, FP=37, FN=22` (`Micro P=0.3019, R=0.4211, F1=0.3516; Macro F1=0.2105`).
- **Task 11 Frozen**: `TP=14, FP=13, FN=24` (`Micro P=0.5185, R=0.3684, F1=0.4308; Macro F1=0.2753`, `441.63 ms/img`).

## 12. Remaining Limitations

`Yamaha` (`0/6`), `Kawai` (`0/7`), and `Casio` (`0/6`) still have `0%` Recall zero-shot, and `13` FPs remain (`3` Bosendorfer, `4` Fazioli, `6` Roland).

## 13. Future Work

Fine-tuning OWLv2 or training a dedicated detector (e.g., YOLOv8/RT-DETR) on `train` + `val` is required to detect `Yamaha`, `Kawai`, and `Casio` reliably.
