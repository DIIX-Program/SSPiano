"""Integration tests for Dataset V4 reference template audit (Subtask 02.V4.5)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.template_audit import run_template_audit


def test_template_audit_v4() -> None:
    res = run_template_audit(
        project_root=PROJECT_ROOT,
        config_path=PROJECT_ROOT / "configs" / "dataset.yaml",
        output_dir=None,
    )
    assert len(res.template_inventory) == 72
    assert res.template_inventory["label_exists"].all()
    assert res.template_inventory["label_valid"].all()
    assert res.template_inventory["brand_match"].all()
    assert (res.template_brand_summary["template_count"] == 12).all()
    assert len(res.template_test_leakage) == 0
