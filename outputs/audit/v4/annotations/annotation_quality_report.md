# SSPiano — YOLO Annotation Geometry & Quality Audit Report (Task 02.2)

- **Dataset Root**: `D:\HocTap\HocThacSy\Môn Hệ thống thị giác máy tính_TS. Võ Thị Tường Vi\SSPiano\piano-logo-dataset\piano-logo-dataset`
- **Total Annotations Inspected**: 319
- **Label Structure Errors**: 0
- **Geometrically Valid Boxes**: 319
- **Geometrically Invalid Boxes**: 0
- **Statistically / Visually Flagged Boxes**: 63 (across 58 images)
- **Visual Review Overlays Generated**: 64

## 1. Configurable Anomaly Thresholds Used

- `small_area_ratio < 0.002` or `min(width_px, height_px) < 16.0`
- `large_area_ratio > 0.25`
- `aspect_ratio < 1.0` or `aspect_ratio > 12.0`
- `max_same_image_iou >= 0.5`

## 2. Bounding Box Size & Aspect-Ratio Distributions

| metric | min | p05 | median | p95 | max |
| --- | --- | --- | --- | --- | --- |
| width_px | 33.79 | 61.44 | 199.68 | 660.48 | 947.2 |
| height_px | 12.29 | 20.48 | 77.82 | 266.65 | 598.02 |
| area_ratio | 0.00042 | 0.001163 | 0.01485 | 0.15789 | 0.40128 |
| aspect_ratio | 0.929 | 1.358 | 2.667 | 5.919 | 6.929 |

## 3. Per-Brand Annotation Statistics

| class_id | brand | box_count | min_area_ratio | median_area_ratio | max_area_ratio | median_aspect_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 47 | 0.00209 | 0.0213 | 0.3116 | 2.2778 |
| 1 | Roland | 49 | 0.00077 | 0.00738 | 0.065 | 2.6471 |
| 2 | Kawai | 49 | 0.0017 | 0.01872 | 0.30956 | 3.1395 |
| 3 | Casio | 61 | 0.00042 | 0.00304 | 0.0649 | 3.0 |
| 4 | Bosendorfer | 56 | 0.0028 | 0.07067 | 0.3942 | 2.64285 |
| 5 | Fazioli | 57 | 0.00064 | 0.02438 | 0.40128 | 2.0703 |

## 4. Per-Split Annotation Statistics

| split | box_count | min_area_ratio | median_area_ratio | max_area_ratio |
| --- | --- | --- | --- | --- |
| test | 38 | 0.00059 | 0.0206 | 0.40128 |
| train | 207 | 0.00042 | 0.01736 | 0.3942 |
| val | 74 | 0.0005 | 0.01034 | 0.31089 |

## 5. Flagged Anomaly Candidates

| filename | split | brand | width_px | height_px | area_ratio | aspect_ratio | max_same_image_iou | anomaly_flags | annotation_report_note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bosendorfer05_aug.jpg | train | Bosendorfer | 691.2 | 598.02 | 0.3942 | 1.1558 | 0.0 | extremely_large_box |  |
| bosendorfer05_clean.jpg | train | Bosendorfer | 609.28 | 548.86 | 0.31892 | 1.1101 | 0.0 | extremely_large_box |  |
| casio1_clean.jpg | train | Casio | 61.44 | 20.48 | 0.0012 | 3.0 | 0.0 | extremely_small_box |  |
| casio2_clean.jpg | train | Casio | 56.32 | 16.38 | 0.00088 | 3.4375 | 0.0 | extremely_small_box |  |
| casio6_aug1.jpg | train | Casio | 66.56 | 24.58 | 0.00156 | 2.7083 | 0.0 | extremely_small_box |  |
| casio6_clean.jpg | train | Casio | 61.44 | 18.43 | 0.00108 | 3.3333 | 0.0 | extremely_small_box |  |
| casio8_aug1.jpg | train | Casio | 81.92 | 24.58 | 0.00192 | 3.3333 | 0.0 | extremely_small_box |  |
| casio8_clean.jpg | train | Casio | 56.32 | 16.38 | 0.00088 | 3.4375 | 0.0 | extremely_small_box |  |
| casio_ai_01_front_white.jpg | train | Casio | 61.44 | 14.34 | 0.00084 | 4.2857 | 0.0 | extremely_small_box |  |
| casio_ai_01_front_white_aug1.jpg | train | Casio | 81.92 | 20.48 | 0.0016 | 4.0 | 0.0 | extremely_small_box |  |
| casio_ai_04_hands_cream.jpg | train | Casio | 81.92 | 22.53 | 0.00176 | 3.6364 | 0.0 | extremely_small_box |  |
| casio_web_02.jpg | train | Casio | 33.79 | 14.34 | 0.000462 | 2.3571 | 0.0 | extremely_small_box;flagged_in_annotation_report | web addition v3; tiny logo |
| casio_web_03.jpg | train | Casio | 35.84 | 12.29 | 0.00042 | 2.9167 | 0.0 | extremely_small_box;flagged_in_annotation_report | web addition v3; tiny logo |
| casio_web_04.jpg | train | Casio | 87.04 | 51.2 | 0.00425 | 1.7 | 0.0 | flagged_in_annotation_report | web addition v3 |
| casio_web_06.jpg | train | Casio | 112.64 | 36.86 | 0.00396 | 3.0556 | 0.0 | flagged_in_annotation_report | web addition v3 |
| casio_web_07.jpg | train | Casio | 194.56 | 67.58 | 0.01254 | 2.8788 | 0.0 | flagged_in_annotation_report | web addition v3; web addition v3 |
| casio_web_07.jpg | train | Casio | 112.64 | 39.94 | 0.00429 | 2.8205 | 0.0 | flagged_in_annotation_report | web addition v3; web addition v3 |
| casio_web_08.jpg | train | Casio | 71.68 | 27.65 | 0.00189 | 2.5926 | 0.0 | extremely_small_box;flagged_in_annotation_report | web addition v3 |
| casio_web_09.jpg | train | Casio | 87.04 | 36.86 | 0.00306 | 2.3611 | 0.0 | flagged_in_annotation_report | web addition v3; web addition v3 |
| casio_web_09.jpg | train | Casio | 138.24 | 52.22 | 0.006885 | 2.6471 | 0.0 | flagged_in_annotation_report | web addition v3; web addition v3 |
| casio_web_10.jpg | train | Casio | 66.56 | 24.58 | 0.00156 | 2.7083 | 0.0 | extremely_small_box;flagged_in_annotation_report | web addition v3 |
| casio_web_12.jpg | train | Casio | 112.64 | 36.86 | 0.00396 | 3.0556 | 0.0 | flagged_in_annotation_report | web addition v3 |
| casio_web_14.jpg | train | Casio | 102.4 | 33.79 | 0.0033 | 3.0303 | 0.0 | flagged_in_annotation_report | web addition v3 |
| fazioli_ai_01_grand_stage.jpg | train | Fazioli | 46.08 | 20.48 | 0.0009 | 2.25 | 0.0 | extremely_small_box;flagged_in_annotation_report | tiny logo |
| fazioli_web_01.jpg | train | Fazioli | 135.17 | 55.3 | 0.007128 | 2.4444 | 0.0 | flagged_in_annotation_report | web addition v3 |
| fazioli_web_03.jpg | train | Fazioli | 67.58 | 30.72 | 0.00198 | 2.2 | 0.0 | extremely_small_box;flagged_in_annotation_report | web addition v3 |
| kawai12_clean.jpg | train | Kawai | 117.76 | 28.67 | 0.00322 | 4.1071 | 0.0 | flagged_in_annotation_report | tiny low-contrast logo on white fallboard, side view |
| kawai16_aug.jpg | train | Kawai | 727.04 | 446.46 | 0.30956 | 1.6284 | 0.0 | extremely_large_box |  |
| kawai_clean.jpg | train | Kawai | 92.16 | 22.53 | 0.00198 | 4.0909 | 0.0 | extremely_small_box |  |
| roland5_clean.jpg | train | Roland | 56.32 | 20.48 | 0.0011 | 2.75 | 0.0 | extremely_small_box |  |
| roland6_clean.jpg | train | Roland | 61.44 | 22.53 | 0.00132 | 2.7273 | 0.0 | extremely_small_box |  |
| roland_ai_01_front_black.jpg | train | Roland | 76.8 | 24.58 | 0.0018 | 3.125 | 0.0 | extremely_small_box |  |
| roland_ai_04_grand_black.jpg | train | Roland | 51.2 | 41.98 | 0.00205 | 1.2195 | 0.0 | flagged_in_annotation_report | tiny logo |
| yamaha17_aug.jpg | train | Yamaha | 839.68 | 389.12 | 0.3116 | 2.1579 | 0.0 | extremely_large_box |  |
| yamaha24_clean.jpg | train | Yamaha | 65.54 | 34.82 | 0.002176 | 1.8824 | 0.0 | flagged_in_annotation_report | logo faint/damaged from earlier watermark removal; box is best-estimate |
| bosendorfer09_aug.jpg | val | Bosendorfer | 56.32 | 59.39 | 0.00319 | 0.9483 | 0.0 | unusual_aspect_ratio |  |
| bosendorfer20_aug.jpg | val | Bosendorfer | 240.64 | 73.73 | 0.01692 | 3.2639 | 0.0 | flagged_in_annotation_report | second side logo clipped at right edge; visible fragment boxed; second side logo clipped at right edge; visible fragment boxed |
| bosendorfer20_aug.jpg | val | Bosendorfer | 66.56 | 71.68 | 0.00455 | 0.9286 | 0.0 | unusual_aspect_ratio;flagged_in_annotation_report | second side logo clipped at right edge; visible fragment boxed; second side logo clipped at right edge; visible fragment boxed |
| casio7_aug1.jpg | val | Casio | 66.56 | 22.53 | 0.00143 | 2.9545 | 0.0 | extremely_small_box |  |
| casio7_clean.jpg | val | Casio | 56.32 | 16.38 | 0.00088 | 3.4375 | 0.0 | extremely_small_box |  |
| casio9_aug1.jpg | val | Casio | 66.56 | 18.43 | 0.00117 | 3.6111 | 0.0 | extremely_small_box |  |
| casio9_aug2.jpg | val | Casio | 71.68 | 22.53 | 0.00154 | 3.1818 | 0.0 | extremely_small_box |  |
| casio9_clean.jpg | val | Casio | 56.32 | 16.38 | 0.00088 | 3.4375 | 0.0 | extremely_small_box |  |
| casio_ai_02_left_walnut.jpg | val | Casio | 56.32 | 16.38 | 0.00088 | 3.4375 | 0.0 | extremely_small_box |  |
| casio_ai_02_left_walnut_aug1.jpg | val | Casio | 71.68 | 24.58 | 0.00168 | 2.9167 | 0.0 | extremely_small_box |  |
| casio_ai_02_left_walnut_aug2.jpg | val | Casio | 71.68 | 26.62 | 0.00182 | 2.6923 | 0.0 | extremely_small_box |  |
| casio_web_01.jpg | val | Casio | 33.79 | 15.36 | 0.000495 | 2.2 | 0.0 | extremely_small_box;flagged_in_annotation_report | web addition v3; tiny logo |
| casio_web_13.jpg | val | Casio | 122.88 | 46.08 | 0.0054 | 2.6667 | 0.0 | flagged_in_annotation_report | web addition v3 |
| fazioli09_aug2.jpg | val | Fazioli | 660.48 | 493.57 | 0.31089 | 1.3382 | 0.0 | extremely_large_box |  |
| fazioli20_clean.jpg | val | Fazioli | 40.96 | 16.38 | 0.00064 | 2.5 | 0.0 | extremely_small_box;flagged_in_annotation_report | tiny logo |
| fazioli20_clean.jpg | val | Fazioli | 61.44 | 24.58 | 0.00144 | 2.5 | 0.0 | extremely_small_box;flagged_in_annotation_report | tiny logo |
| fazioli_web_02.jpg | val | Fazioli | 114.69 | 86.02 | 0.009408 | 1.3333 | 0.0 | flagged_in_annotation_report | web addition v3; web addition v3 |
| fazioli_web_02.jpg | val | Fazioli | 122.88 | 81.92 | 0.0096 | 1.5 | 0.0 | flagged_in_annotation_report | web addition v3; web addition v3 |
| roland_ai_03_right_walnut.jpg | val | Roland | 61.44 | 28.67 | 0.00168 | 2.1429 | 0.0 | extremely_small_box |  |
| casio11_clean.jpg | test | Casio | 66.56 | 16.38 | 0.00104 | 4.0625 | 0.0 | extremely_small_box |  |
| casio_web_05.jpg | test | Casio | 33.79 | 18.43 | 0.000594 | 1.8333 | 0.0 | extremely_small_box;flagged_in_annotation_report | web addition v3; tiny logo |
| casio_web_11.jpg | test | Casio | 128.0 | 46.08 | 0.005625 | 2.7778 | 0.0 | flagged_in_annotation_report | web addition v3 |
| fazioli07_aug.jpg | test | Fazioli | 870.4 | 409.6 | 0.34 | 2.125 | 0.0 | extremely_large_box |  |
| fazioli07_aug2.jpg | test | Fazioli | 901.12 | 466.94 | 0.40128 | 1.9298 | 0.0 | extremely_large_box |  |
| fazioli_web_04.jpg | test | Fazioli | 96.26 | 43.01 | 0.003948 | 2.2381 | 0.0 | flagged_in_annotation_report | web addition v3 |
| kawai1_clean.jpg | test | Kawai | 87.04 | 20.48 | 0.0017 | 4.25 | 0.0 | extremely_small_box |  |
| roland20_clean.jpg | test | Roland | 56.32 | 14.34 | 0.00077 | 3.9286 | 0.0 | extremely_small_box |  |
| roland24_clean.jpg | test | Roland | 81.92 | 24.58 | 0.00192 | 3.3333 | 0.0 | extremely_small_box |  |
