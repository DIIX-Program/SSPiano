"""Tests for Dataset V4 inventory and metadata reconciliation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sspiano.data.dataset_audit import run_inventory_audit


def test_inventory_audit_counts_and_consistency() -> None:
    """Verify actual V4 dataset counts and metadata consistency checks."""
    config_path = PROJECT_ROOT / "configs" / "dataset.yaml"
    res = run_inventory_audit(project_root=PROJECT_ROOT, config_path=config_path)

    assert len(res.dataset_inventory) == 368
    assert res.dataset_inventory["readable"].all()
    assert res.dataset_inventory["has_label_file"].all()

    total_row = res.split_inventory[res.split_inventory["split"] == "total"].iloc[0]
    assert int(total_row["image_files"]) == 368
    assert int(total_row["positive_images"]) == 308
    assert int(total_row["negative_images"]) == 60
    assert int(total_row["total_boxes"]) == 319
    assert int(total_row["missing_labels"]) == 0
    assert int(total_row["orphan_labels"]) == 0

    assert (res.metadata_consistency["status"] == "PASS").all()
