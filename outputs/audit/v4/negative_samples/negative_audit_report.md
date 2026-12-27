# SSPiano — Negative Samples Validation Report (Task 02.4)

- **Dataset Root**: `D:\HocTap\HocThacSy\Môn Hệ thống thị giác máy tính_TS. Võ Thị Tường Vi\SSPiano\piano-logo-dataset\piano-logo-dataset`
- **Mode**: Read-only visual and metadata audit of all 60 negative samples.

## 1. Quantitative Summary

| metric | value |
| --- | --- |
| total_negative_images | 60 |
| valid_negative | 57 |
| invalid_negative | 2 |
| ambiguous | 1 |
| unreadable | 0 |
| pending_visual_inspection | 0 |
| valid_negative_train | 40 |
| valid_negative_val | 9 |
| valid_negative_test | 8 |
| complete_source_url_count | 60 |
| complete_license_count | 60 |
| complete_artist_count | 60 |
| positive_negative_similarity_candidates | 2 |
| meets_30_valid_negatives_requirement | True |

## 2. Scene Category Breakdown

| scene | review_status | count |
| --- | --- | --- |
| bedroom interior window | VALID_NEGATIVE | 4 |
| cello orchestra | VALID_NEGATIVE | 2 |
| choir singing church | VALID_NEGATIVE | 5 |
| grand piano back view | INVALID_NEGATIVE | 2 |
| grand piano back view | VALID_NEGATIVE | 3 |
| hands playing piano keys | VALID_NEGATIVE | 8 |
| living room interior sofa | VALID_NEGATIVE | 13 |
| piano strings interior | VALID_NEGATIVE | 8 |
| sheet music piano stand | VALID_NEGATIVE | 8 |
| street cafe exterior | VALID_NEGATIVE | 3 |
| synthesizer keyboard close up | AMBIGUOUS | 1 |
| synthesizer keyboard close up | VALID_NEGATIVE | 3 |

## 3. Positive-Negative Similarity Candidates

| negative_filename | negative_split | positive_filename | positive_split | exact_sha256_match | dhash_distance | phash_distance | ssim | orb_good_matches | orb_ransac_inliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| negative_012.jpg | train | kawai28_clean.jpg | train | False | 10 | 30 | 0.6079 | 4 | 4 |
| negative_036.jpg | train | kawai_ai_03_macro_walnut.jpg | test | False | 10 | 26 | 0.2517 | 13 | 4 |

## 4. Source & License Completeness Issues

All 60 negative samples have complete scene, wikimedia_title, source_url, license, and artist metadata.

## 5. Carried-Forward Unresolved Items from Task 02.3

- Six cross-split near-duplicate candidates (`LEAK_001`–`LEAK_006` in `outputs/audit/provenance/split_leakage_report.csv`) remain carried forward as unresolved/pending manual confirmation.
