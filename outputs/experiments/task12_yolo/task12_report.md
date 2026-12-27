# SSPiano — Task 12: Supervised YOLO Logo Detection Report

- **Framework & Model**: `ultralytics==8.4.259` (`yolov8n.pt`) | **GPU**: `NVIDIA GeForce RTX 3050 6GB Laptop GPU`
- **Frozen Config**: `variant=yolo_a_640_full`, `imgsz=640`, `conf=0.25`, `iou_nms=0.45`, `seed=42`
- **Held-Out Test Set**: `46` valid images (`38` GT boxes, `8` valid negatives; `negative_058.jpg` excluded) | Negative FPs: `0`
- **Native YOLO Test Metrics**: `mAP50=0.6266`, `mAP50-95=0.3759`

## 1. Validation Model Selection (Best per Variant)

| variant | imgsz | conf_threshold | val_map50 | val_map50_95 | mean_val_ms | total_tp | total_fp | total_fn | micro_precision | micro_recall | micro_f1 | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo_a_640_full | 640 | 0.25 | 0.799 | 0.4921 | 20.7 | 52 | 9 | 22 | 0.8525 | 0.7027 | 0.7704 | 0.8591 | 0.7276 | 0.7789 |
| yolo_b_1024_full | 1024 | 0.45 | 0.7731 | 0.4713 | 16.16 | 49 | 5 | 25 | 0.9074 | 0.6622 | 0.7656 | 0.9111 | 0.6835 | 0.7677 |
| yolo_c_640_real | 640 | 0.15 | 0.6643 | 0.3878 | 20.79 | 39 | 23 | 35 | 0.629 | 0.527 | 0.5735 | 0.6815 | 0.5738 | 0.5917 |

## 2. Cross-Method Full-Scene Detection Comparison (Held-Out Test)

| method | input | micro_precision | micro_recall | micro_f1 | macro_f1 | mAP50 | mean_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ORB Full Image (Task 05) | Full scene | 0.0 | 0.0 | 0.0 | 0.0 | N/A | 43.41 |
| Backprojection + ORB (Task 06, PROVISIONAL) | Full scene / ROI | 0.0 | 0.0 | 0.0 | 0.0 | N/A | 494.61 |
| OWLv2 Zero-Shot (Task 09) | Full scene | 0.3019 | 0.4211 | 0.3516 | 0.2105 | N/A | 437.62 |
| OWLv2 Optimized (Task 11) | Full scene | 0.5185 | 0.3684 | 0.4308 | 0.2753 | N/A | 441.63 |
| Supervised YOLO (yolo_a_640_full) | Full scene | 0.7667 | 0.6053 | 0.6765 | 0.6621 | 0.6266 | 19.404 |

## 3. Per-Brand Held-Out Test Metrics (YOLO)

| brand | tp | fp | fn | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| Yamaha | 6 | 2 | 0 | 0.75 | 1.0 | 0.8571 |
| Roland | 2 | 2 | 2 | 0.5 | 0.5 | 0.5 |
| Kawai | 4 | 1 | 3 | 0.8 | 0.5714 | 0.6667 |
| Casio | 3 | 0 | 3 | 1.0 | 0.5 | 0.6667 |
| Bosendorfer | 4 | 0 | 5 | 1.0 | 0.4444 | 0.6154 |
| Fazioli | 4 | 2 | 2 | 0.6667 | 0.6667 | 0.6667 |
