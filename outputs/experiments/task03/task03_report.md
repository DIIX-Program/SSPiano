# SSPiano — Task 03: Color Histogram & Bhattacharyya Analysis Report

## 1. Experimental Setup

- **H-S Bins**: `(30, 32)` | **S-V Bins**: `(32, 32)` | **Normalization**: `prob` (OpenCV HSV)
- **Unique Reference Templates**: 70 (primary selected: 18, exact duplicates excluded: 2)
- **Real Train Logo Crops**: 92 (`real_photo_cleaned` + `real_photo_web`, excluding pending negatives)
- **Augmented/AI Train Crops (Supplementary)**: 115

## 2. Color Separation Summary (Intra-Class vs Inter-Class)

| data_group | hist_mode | intra_pairs | intra_mean | intra_std | inter_pairs | inter_mean | inter_std | inter_minus_intra | cohens_d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_train_crops | HS | 674 | 0.7557 | 0.1502 | 3512 | 0.7646 | 0.1412 | 0.0089 | 0.0608 |
| real_train_crops | SV | 674 | 0.7925 | 0.1378 | 3512 | 0.8008 | 0.1297 | 0.0083 | 0.0624 |
| unique_templates | HS | 374 | 0.6528 | 0.2447 | 2041 | 0.6348 | 0.2603 | -0.018 | -0.0712 |
| unique_templates | SV | 374 | 0.7805 | 0.2226 | 2041 | 0.7506 | 0.2559 | -0.0299 | -0.1248 |
| augmented_ai_train_crops | HS | 1086 | 0.6803 | 0.1662 | 5469 | 0.7446 | 0.1321 | 0.0643 | 0.4281 |
| augmented_ai_train_crops | SV | 1086 | 0.759 | 0.1656 | 5469 | 0.8123 | 0.1248 | 0.0533 | 0.3635 |

## 3. Real Train Crops — Intra-Class Distances (H-S vs S-V)

### H-S Intra-Class

| data_group | hist_mode | brand | sample_count | pair_count | mean_distance | median_distance | std_distance | min_distance | max_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_train_crops | HS | Yamaha | 13 | 78 | 0.6808 | 0.6769 | 0.1102 | 0.3989 | 0.9068 |
| real_train_crops | HS | Roland | 17 | 136 | 0.7134 | 0.7276 | 0.1254 | 0.392 | 0.9522 |
| real_train_crops | HS | Kawai | 19 | 171 | 0.7964 | 0.8243 | 0.1277 | 0.3958 | 0.9914 |
| real_train_crops | HS | Casio | 16 | 120 | 0.8952 | 0.924 | 0.1039 | 0.5114 | 1.0 |
| real_train_crops | HS | Bosendorfer | 14 | 91 | 0.6632 | 0.6623 | 0.1375 | 0.3289 | 0.9414 |
| real_train_crops | HS | Fazioli | 13 | 78 | 0.7084 | 0.7132 | 0.1629 | 0.3642 | 0.9961 |

### S-V Intra-Class

| data_group | hist_mode | brand | sample_count | pair_count | mean_distance | median_distance | std_distance | min_distance | max_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_train_crops | SV | Yamaha | 13 | 78 | 0.7566 | 0.7724 | 0.1064 | 0.4062 | 0.911 |
| real_train_crops | SV | Roland | 17 | 136 | 0.7695 | 0.8049 | 0.1389 | 0.4218 | 0.9781 |
| real_train_crops | SV | Kawai | 19 | 171 | 0.8596 | 0.8935 | 0.124 | 0.4228 | 1.0 |
| real_train_crops | SV | Casio | 16 | 120 | 0.8631 | 0.8784 | 0.0996 | 0.5308 | 1.0 |
| real_train_crops | SV | Bosendorfer | 14 | 91 | 0.7094 | 0.703 | 0.1078 | 0.4557 | 0.9418 |
| real_train_crops | SV | Fazioli | 13 | 78 | 0.7096 | 0.7084 | 0.1476 | 0.3926 | 1.0 |

## 4. Real Train Crops — 15 Inter-Brand Pairs

### H-S Inter-Class

| data_group | hist_mode | brand_a | brand_b | pair_count | mean_distance | median_distance | std_distance | min_distance | max_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_train_crops | HS | Yamaha | Roland | 221 | 0.7112 | 0.7186 | 0.1205 | 0.4138 | 0.9472 |
| real_train_crops | HS | Yamaha | Kawai | 247 | 0.7408 | 0.7563 | 0.1344 | 0.3528 | 0.9892 |
| real_train_crops | HS | Yamaha | Casio | 208 | 0.8205 | 0.8495 | 0.1271 | 0.4485 | 0.998 |
| real_train_crops | HS | Yamaha | Bosendorfer | 182 | 0.6892 | 0.6847 | 0.1275 | 0.3854 | 0.967 |
| real_train_crops | HS | Yamaha | Fazioli | 169 | 0.7147 | 0.7207 | 0.1365 | 0.403 | 0.9946 |
| real_train_crops | HS | Roland | Kawai | 323 | 0.7678 | 0.783 | 0.1289 | 0.3325 | 0.9952 |
| real_train_crops | HS | Roland | Casio | 272 | 0.8278 | 0.8536 | 0.129 | 0.4161 | 1.0 |
| real_train_crops | HS | Roland | Bosendorfer | 238 | 0.7287 | 0.7378 | 0.1224 | 0.3818 | 0.9686 |
| real_train_crops | HS | Roland | Fazioli | 221 | 0.7111 | 0.7231 | 0.1491 | 0.3341 | 0.9986 |
| real_train_crops | HS | Kawai | Casio | 304 | 0.8488 | 0.8748 | 0.117 | 0.4101 | 0.9993 |
| real_train_crops | HS | Kawai | Bosendorfer | 266 | 0.7445 | 0.7576 | 0.1301 | 0.3409 | 0.9836 |
| real_train_crops | HS | Kawai | Fazioli | 247 | 0.7545 | 0.7716 | 0.1459 | 0.3099 | 0.9986 |
| real_train_crops | HS | Casio | Bosendorfer | 224 | 0.8226 | 0.8483 | 0.1227 | 0.4198 | 0.99 |
| real_train_crops | HS | Casio | Fazioli | 208 | 0.8232 | 0.8458 | 0.1346 | 0.3659 | 0.9998 |
| real_train_crops | HS | Bosendorfer | Fazioli | 182 | 0.6948 | 0.7092 | 0.1468 | 0.291 | 0.9799 |

### S-V Inter-Class

| data_group | hist_mode | brand_a | brand_b | pair_count | mean_distance | median_distance | std_distance | min_distance | max_distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_train_crops | SV | Yamaha | Roland | 221 | 0.7736 | 0.7877 | 0.1274 | 0.4334 | 0.9775 |
| real_train_crops | SV | Yamaha | Kawai | 247 | 0.8197 | 0.8434 | 0.1243 | 0.3912 | 0.9996 |
| real_train_crops | SV | Yamaha | Casio | 208 | 0.832 | 0.8471 | 0.1114 | 0.4674 | 1.0 |
| real_train_crops | SV | Yamaha | Bosendorfer | 182 | 0.7437 | 0.765 | 0.1129 | 0.4198 | 0.9621 |
| real_train_crops | SV | Yamaha | Fazioli | 169 | 0.7576 | 0.7614 | 0.1185 | 0.4067 | 0.9999 |
| real_train_crops | SV | Roland | Kawai | 323 | 0.8285 | 0.845 | 0.1228 | 0.4214 | 1.0 |
| real_train_crops | SV | Roland | Casio | 272 | 0.8381 | 0.8647 | 0.1217 | 0.395 | 1.0 |
| real_train_crops | SV | Roland | Bosendorfer | 238 | 0.7635 | 0.7669 | 0.1223 | 0.4474 | 0.9769 |
| real_train_crops | SV | Roland | Fazioli | 221 | 0.7673 | 0.7709 | 0.139 | 0.3909 | 0.9997 |
| real_train_crops | SV | Kawai | Casio | 304 | 0.866 | 0.8841 | 0.1105 | 0.5408 | 1.0 |
| real_train_crops | SV | Kawai | Bosendorfer | 266 | 0.8046 | 0.8232 | 0.1277 | 0.4216 | 1.0 |
| real_train_crops | SV | Kawai | Fazioli | 247 | 0.8073 | 0.8496 | 0.1382 | 0.4217 | 1.0 |
| real_train_crops | SV | Casio | Bosendorfer | 224 | 0.8179 | 0.832 | 0.1144 | 0.4095 | 1.0 |
| real_train_crops | SV | Casio | Fazioli | 208 | 0.7976 | 0.8067 | 0.1338 | 0.3885 | 1.0 |
| real_train_crops | SV | Bosendorfer | Fazioli | 182 | 0.714 | 0.7148 | 0.1264 | 0.3891 | 0.994 |
