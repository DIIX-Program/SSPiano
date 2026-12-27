# SSPiano — Task 12 Training Data Audit Report

- **Canonical Root**: `D:\HocTap\HocThacSy\Môn Hệ thống thị giác máy tính_TS. Võ Thị Tường Vi\SSPiano\piano-logo-dataset\piano-logo-dataset` (unmodified)
- **Train (Full Valid)**: 244 images
- **Train (Real-Only Valid)**: 129 images (`real_photo_cleaned`, `real_photo_web`, valid `real_photo`)
- **Validation**: 75 images
- **Test (Valid Held-Out)**: 46 images
- **Excluded Pending Negatives**: 3 (`negative_020.jpg`, `negative_006.jpg`, `negative_058.jpg`)
- **Explicit `source_group` Coverage**: 57 / 368 images

## Class Distribution (Boxes per Split)

| split | class_id | brand | box_count |
| --- | --- | --- | --- |
| test | 0 | Yamaha | 6 |
| test | 1 | Roland | 4 |
| test | 2 | Kawai | 7 |
| test | 3 | Casio | 6 |
| test | 4 | Bosendorfer | 9 |
| test | 5 | Fazioli | 6 |
| train | 0 | Yamaha | 31 |
| train | 1 | Roland | 35 |
| train | 2 | Kawai | 33 |
| train | 3 | Casio | 41 |
| train | 4 | Bosendorfer | 31 |
| train | 5 | Fazioli | 36 |
| val | 0 | Yamaha | 10 |
| val | 1 | Roland | 10 |
| val | 2 | Kawai | 9 |
| val | 3 | Casio | 14 |
| val | 4 | Bosendorfer | 16 |
| val | 5 | Fazioli | 15 |
