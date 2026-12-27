# SSPiano — Reference Logo Templates Audit Report (Subtask 02.V4.5)

- **Total Templates Inspected**: 72 (expected 72, 12 per brand)
- **Valid Template Labels**: 72 / 72
- **Brand & Class ID Matches**: 72 / 72
- **Within-Template Exact SHA-256 Duplicates**: 4
- **Template-vs-Test Leakage Candidates**: 0

## 1. Per-Brand Template Summary

| class_id | brand | template_count | valid_labels | brand_matches | min_logo_area_ratio | median_logo_area_ratio | max_logo_area_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | 12 | 12 | 12 | 0.0381 | 0.1324 | 0.1464 |
| 1 | Roland | 12 | 12 | 12 | 0.0381 | 0.1317 | 0.1456 |
| 2 | Kawai | 12 | 12 | 12 | 0.0349 | 0.121 | 0.1336 |
| 3 | Casio | 12 | 12 | 12 | 0.0332 | 0.1142 | 0.1264 |
| 4 | Bosendorfer | 12 | 12 | 12 | 0.0373 | 0.1286 | 0.1424 |
| 5 | Fazioli | 12 | 12 | 12 | 0.0476 | 0.1644 | 0.1816 |

## 2. Recommended Primary Templates (1–3 per Brand)

| class_id | brand | recommended_template | variant | logo_area_ratio | role |
| --- | --- | --- | --- | --- | --- |
| 0 | Yamaha | yamaha_logo_01.jpg | official_on_white | 0.1464 | primary_reference |
| 0 | Yamaha | yamaha_logo_02.jpg | black_on_white | 0.1464 | primary_reference |
| 0 | Yamaha | yamaha_logo_04.jpg | gold_on_black | 0.1324 | primary_reference |
| 1 | Roland | roland_logo_01.jpg | official_on_white | 0.1456 | primary_reference |
| 1 | Roland | roland_logo_02.jpg | black_on_white | 0.1456 | primary_reference |
| 1 | Roland | roland_logo_04.jpg | gold_on_black | 0.1317 | primary_reference |
| 2 | Kawai | kawai_logo_01.jpg | official_on_white | 0.1336 | primary_reference |
| 2 | Kawai | kawai_logo_02.jpg | black_on_white | 0.1336 | primary_reference |
| 2 | Kawai | kawai_logo_04.jpg | gold_on_black | 0.121 | primary_reference |
| 3 | Casio | casio_logo_01.jpg | official_on_white | 0.1264 | primary_reference |
| 3 | Casio | casio_logo_02.jpg | black_on_white | 0.1264 | primary_reference |
| 3 | Casio | casio_logo_04.jpg | gold_on_black | 0.1142 | primary_reference |
| 4 | Bosendorfer | bosendorfer_logo_01.jpg | official_on_white | 0.1424 | primary_reference |
| 4 | Bosendorfer | bosendorfer_logo_02.jpg | black_on_white | 0.1424 | primary_reference |
| 4 | Bosendorfer | bosendorfer_logo_04.jpg | gold_on_black | 0.1286 | primary_reference |
| 5 | Fazioli | fazioli_logo_01.jpg | official_on_white | 0.1816 | primary_reference |
| 5 | Fazioli | fazioli_logo_02.jpg | black_on_white | 0.1816 | primary_reference |
| 5 | Fazioli | fazioli_logo_04.jpg | gold_on_black | 0.1644 | primary_reference |

> **Histogram Note**: Because templates are rendered on solid plain backgrounds (`official_on_white`, `black_on_white`, `gold_on_black`, etc.) with `logo_area_ratio` covering the cropped logo region, Task 03 should extract HSV histograms **inside the template's YOLO bounding box** (and/or mask out pure white/black background pixels) so background color does not dominate the logo histogram.
