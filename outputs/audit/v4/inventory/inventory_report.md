# SSPiano — Dataset Inventory & Metadata Audit Report (Task 02.1)

- **Dataset Root**: `D:\HocTap\HocThacSy\Môn Hệ thống thị giác máy tính_TS. Võ Thị Tường Vi\SSPiano\piano-logo-dataset\piano-logo-dataset`
- **Mode**: Read-only audit (no original files modified, moved, or renamed).

## 1. Split Inventory

| split | image_files | label_files | empty_label_files | non_empty_label_files | total_boxes | positive_images | negative_images | missing_labels | orphan_labels | unreadable_images | unsupported_extensions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 246 | 246 | 42 | 204 | 207 | 204 | 42 | 0 | 0 | 0 | 0 |
| val | 75 | 75 | 9 | 66 | 74 | 66 | 9 | 0 | 0 | 0 | 0 |
| test | 47 | 47 | 9 | 38 | 38 | 38 | 9 | 0 | 0 | 0 | 0 |
| total | 368 | 368 | 60 | 308 | 319 | 308 | 60 | 0 | 0 | 0 | 0 |

## 2. Source Type Distribution

| source_type | image_count | train_count | val_count | test_count | percentage | box_count |
| --- | --- | --- | --- | --- | --- | --- |
| ai_generated | 28 | 19 | 6 | 3 | 7.61 | 28 |
| augmented_from_ai | 29 | 19 | 7 | 3 | 7.88 | 29 |
| augmented_from_real | 117 | 77 | 26 | 14 | 31.79 | 120 |
| real_photo | 60 | 42 | 9 | 9 | 16.3 | 0 |
| real_photo_cleaned | 116 | 77 | 24 | 15 | 31.52 | 121 |
| real_photo_web | 18 | 12 | 3 | 3 | 4.89 | 21 |

## 3. Per-Class Image & Bounding Box Inventory

| class_id | brand | total_boxes | unique_images | train_images | val_images | test_images | real_photo_cleaned | real_photo_web | augmented_from_real | ai_generated | augmented_from_ai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 47 | 47 | 31 | 10 | 6 | 20 | 0 | 19 | 4 | 4 |
| 1 | Roland | 49 | 49 | 35 | 10 | 4 | 25 | 0 | 16 | 8 | 0 |
| 2 | Kawai | 49 | 49 | 33 | 9 | 7 | 28 | 0 | 17 | 4 | 0 |
| 3 | Casio | 61 | 59 | 39 | 14 | 6 | 7 | 14 | 21 | 4 | 13 |
| 4 | Bosendorfer | 56 | 50 | 31 | 10 | 9 | 20 | 0 | 21 | 4 | 5 |
| 5 | Fazioli | 57 | 54 | 35 | 13 | 6 | 16 | 4 | 23 | 4 | 7 |

> **Note on Independence**: Each brand appears in 45–50 unique image files, but these counts include augmented crops and AI-generated images. Source-group independence (verifying >= 20 independent real-world scenes per brand) is deferred to **Task 02.3**.

## 4. Metadata Consistency Checks

| check_name | expected | actual | status | details |
| --- | --- | --- | --- | --- |
| required_directories_exist | 0 missing | 0 missing | PASS | All expected directories exist. |
| class_definitions_consistent | ['Yamaha', 'Roland', 'Kawai', 'Casio', 'Bosendorfer', 'Fazioli'] | classes.txt=['Yamaha', 'Roland', 'Kawai', 'Casio', 'Bosendorfer', 'Fazioli'], data.yaml=['Yamaha', 'Roland', 'Kawai', 'Casio', 'Bosendorfer', 'Fazioli'] | PASS | nc=6 |
| data_yaml_paths_valid | True | True | PASS | path=., train=images/train, val=images/val, test=images/test |
| image_label_pairing_and_readability | 0 missing, 0 orphan, 0 unreadable, 0 unsupported, 0 duplicate filenames | missing=0, orphan=0, unreadable=0, unsupported=0, duplicates=0 | PASS | All images and labels pair 1-to-1 and open cleanly. |
| split_image_counts | {'train': 246, 'val': 75, 'test': 47, 'total': 368} | {'train': 246, 'val': 75, 'test': 47, 'total': 368} | PASS | positive=308, negative=60, boxes=319 |
| annotation_report_reconciliation | 379 total (319 pos, 60 neg), 368 unique files, 0 missing/conflicts | 379 total (319 pos, 60 neg), 368 unique, missing_on_disk=0, missing_in_ann=0, conflicts=0, split_mismatch=0 | PASS | All annotation_report.csv records reconciled against disk. |
| ai_generated_report_reconciliation | 57 records (28 ai_generated, 29 augmented_from_ai), 57 unique, 0 missing | 57 records ({'augmented_from_ai': 29, 'ai_generated': 28}), 57 unique, missing_on_disk=0, type_mismatch=0 | PASS | AI-generated & AI-augmented records matched to disk and annotation_report.csv. |
| negatives_report_reconciliation | 60 records, 60 unique, 60 empty labels, 0 missing URL/license | 60 records, 60 unique, missing_on_disk=0, non_empty_labels=0, missing_url=0, missing_license=0 | PASS | All negative samples map to existing images with empty YOLO labels and attribution metadata. |
| web_additions_report_reconciliation | 18 records (14 Casio, 4 Fazioli), 0 missing on disk, 0 missing URL/license | 18 records ({'Casio': 14, 'Fazioli': 4}), missing_on_disk=0, missing_url=0, missing_lic=0 | PASS | Wikimedia web additions reconciled against disk. |
| templates_report_reconciliation | 72 templates (12/brand), separate from scene images | 72 records, disk_imgs=72, missing_imgs=0, missing_lbls=0 | PASS | Reference templates verified separately from scene images. |
| removed_other_logo_excluded | 0 removed files present on disk | 0 present (of 10 removed) | PASS | All 10 removed images are absent from images/. |
| source_type_distribution | {'ai_generated': 28, 'augmented_from_ai': 29, 'augmented_from_real': 117, 'real_photo_cleaned': 116, 'real_photo_web': 18, 'real_photo': 60} | {'ai_generated': 28, 'augmented_from_ai': 29, 'augmented_from_real': 117, 'real_photo': 60, 'real_photo_cleaned': 116, 'real_photo_web': 18} | PASS | Every image mapped to a single source_type. |
