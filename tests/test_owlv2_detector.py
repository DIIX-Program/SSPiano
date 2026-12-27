"""Unit tests for Task 09 & Task 11 OWLv2 filtering and NMS variants."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.models.owlv2_detector import (
    apply_nms_variant,
    compute_bbox_iomin,
    filter_and_nms_owlv2,
)

BRANDS = ["Yamaha", "Roland", "Kawai", "Casio", "Bosendorfer", "Fazioli"]


def test_owlv2_filter_and_nms() -> None:
    raw = [
        {"class_id": 0, "bbox_xyxy": (10.0, 10.0, 100.0, 50.0), "score": 0.25},
        {"class_id": 1, "bbox_xyxy": (12.0, 12.0, 102.0, 52.0), "score": 0.18},
        {"class_id": 2, "bbox_xyxy": (200.0, 200.0, 280.0, 240.0), "score": 0.08},
    ]
    kept = filter_and_nms_owlv2(raw, BRANDS, score_threshold=0.12, nms_iou_threshold=0.45)
    assert len(kept) == 1
    assert kept[0]["brand"] == "Yamaha"
    assert kept[0]["score"] == 0.25


def test_nms_variants_comprehensive() -> None:
    # 1. Empty predictions
    k_empty, d_empty = apply_nms_variant([], BRANDS, 0.3, nms_type="region_arbitration")
    assert k_empty == [] and d_empty == []

    # 2. Invalid coordinates filtered out
    k_inv, _ = apply_nms_variant(
        [{"class_id": 0, "bbox_xyxy": (50.0, 50.0, 40.0, 60.0), "score": 0.9}],
        BRANDS,
        0.3,
        nms_type="global",
    )
    assert k_inv == []

    # 3. Same-class and cross-class duplicate suppression + non-overlapping logo preserved
    raw_dup = [
        {"class_id": 4, "bbox_xyxy": (249.0, 608.0, 569.0, 698.0), "score": 0.54},  # Bosendorfer
        {"class_id": 4, "bbox_xyxy": (255.0, 610.0, 560.0, 695.0), "score": 0.45},  # same-class dup
        {"class_id": 5, "bbox_xyxy": (252.0, 616.0, 330.0, 707.0), "score": 0.34},  # nested Fazioli ('B')
        {"class_id": 1, "bbox_xyxy": (329.0, 383.0, 553.0, 403.0), "score": 0.37},  # separate box
    ]
    # Global NMS (IoU=0.45) keeps nested Fazioli because IoU ~ 0.22 < 0.45
    k_glob, _ = apply_nms_variant(raw_dup, BRANDS, 0.3, nms_type="global", nms_iou_threshold=0.45)
    assert [x["brand"] for x in k_glob] == ["Bosendorfer", "Roland", "Fazioli"]

    # Class-aware NMS also keeps Fazioli
    k_ca, _ = apply_nms_variant(raw_dup, BRANDS, 0.3, nms_type="class_aware", nms_iou_threshold=0.45)
    assert len(k_ca) == 3

    # Region arbitration (NMS-D) suppresses nested Fazioli via IoMin >= 0.70 while keeping Roland
    assert compute_bbox_iomin((249.0, 608.0, 569.0, 698.0), (252.0, 616.0, 330.0, 707.0)) > 0.85
    k_reg, d_reg = apply_nms_variant(
        raw_dup, BRANDS, 0.3, nms_type="region_arbitration", nms_iou_threshold=0.45, containment_threshold=0.70
    )
    assert [x["brand"] for x in k_reg] == ["Bosendorfer", "Roland"]
    assert len(d_reg) == 2

    # 4. Score ties handled deterministically
    ties = [
        {"class_id": 2, "bbox_xyxy": (10.0, 10.0, 100.0, 50.0), "score": 0.50},
        {"class_id": 0, "bbox_xyxy": (10.0, 10.0, 100.0, 50.0), "score": 0.50},
    ]
    k_tie, _ = apply_nms_variant(ties, BRANDS, 0.3, nms_type="region_arbitration")
    assert len(k_tie) == 1 and k_tie[0]["class_id"] == 0
