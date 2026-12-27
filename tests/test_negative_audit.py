"""Integration tests for Task 02.4 negative samples validation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.negative_audit import run_negative_audit


def test_negative_audit_counts_and_labels() -> None:
    res = run_negative_audit(
        project_root=PROJECT_ROOT,
        config_path=PROJECT_ROOT / "configs" / "dataset.yaml",
        output_dir=None,
        visual_findings_path=PROJECT_ROOT / "configs" / "negative_visual_findings.json",
    )
    assert len(res.negative_review) == 60
    assert res.negative_review["label_file_exists"].all()
    assert res.negative_review["label_file_empty"].all()
    assert res.negative_review["readable"].all()

    summary = dict(
        zip(
            res.negative_validation_summary["metric"],
            res.negative_validation_summary["value"],
        )
    )
    assert int(summary["total_negative_images"]) == 60
    assert int(summary["valid_negative"]) == 57
    assert int(summary["invalid_negative"]) == 2
    assert int(summary["ambiguous"]) == 1
    assert bool(summary["meets_30_valid_negatives_requirement"]) is True
