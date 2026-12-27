"""Unit and integration tests for Task 02.2 YOLO annotation geometry & quality audit."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.annotation_audit import _validate_box_geometry, run_annotation_audit
from sspiano.data.yolo_annotations import (
    compute_bbox_iou,
    parse_yolo_line_strict,
    yolo_to_pixel_bbox,
)


def test_parse_yolo_line_valid() -> None:
    res = parse_yolo_line_strict("2 0.5 0.5 0.2 0.1", line_no=1, valid_class_ids=range(6))
    assert res.error == ""
    assert res.box is not None
    assert res.box.class_id == 2
    assert res.box.width == 0.2


def test_parse_yolo_line_invalid_class_id() -> None:
    res_range = parse_yolo_line_strict("6 0.5 0.5 0.2 0.1", valid_class_ids=range(6))
    assert res_range.box is None and "out of allowed range" in res_range.error

    res_float = parse_yolo_line_strict("1.0 0.5 0.5 0.2 0.1", valid_class_ids=range(6))
    assert res_float.box is None and "Invalid integer" in res_float.error


def test_parse_yolo_line_invalid_coordinates() -> None:
    res_nan = parse_yolo_line_strict("0 nan 0.5 0.2 0.1", valid_class_ids=range(6))
    assert res_nan.box is None and "Non-finite" in res_nan.error

    res_inf = parse_yolo_line_strict("0 0.5 inf 0.2 0.1", valid_class_ids=range(6))
    assert res_inf.box is None and "Non-finite" in res_inf.error

    res_fields = parse_yolo_line_strict("0 0.5 0.5 0.2", valid_class_ids=range(6))
    assert res_fields.box is None and "Expected 5 fields" in res_fields.error


def test_geometry_out_of_range_and_zero_area() -> None:
    ok_oob, errs_oob, _ = _validate_box_geometry(0.95, 0.5, 0.2, 0.1, 1000, 1000, eps=1e-6)
    assert not ok_oob
    assert any("x_max" in e for e in errs_oob)

    ok_zero, errs_zero, _ = _validate_box_geometry(0.5, 0.5, 0.0, 0.1, 1000, 1000, eps=1e-6)
    assert not ok_zero
    assert any("width" in e or "area" in e for e in errs_zero)


def test_yolo_to_pixel_and_iou() -> None:
    box_a = yolo_to_pixel_bbox(0.5, 0.5, 0.2, 0.4, 1000, 500)
    assert box_a == (400.0, 150.0, 600.0, 350.0)
    assert compute_bbox_iou(box_a, box_a) == 1.0
    assert compute_bbox_iou(box_a, (0.0, 0.0, 10.0, 10.0)) == 0.0


def test_dataset_annotations_integration() -> None:
    res = run_annotation_audit(
        project_root=PROJECT_ROOT,
        config_path=PROJECT_ROOT / "configs" / "dataset.yaml",
        visual_output_dir=None,
    )
    assert len(res.label_structure_errors) == 0
    assert len(res.geometry_validation) == 319
    assert len(res.box_statistics) == 319
    assert res.geometry_validation["is_valid"].all()
