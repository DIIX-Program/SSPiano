"""Runtime summary statistics for detection pipelines (Task 07.4)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def summarize_runtime_series(values_ms: pd.Series, label: str, stage: str) -> Dict[str, Any]:
    """Compute mean, median, std, min, max for a runtime series in milliseconds."""
    arr = pd.to_numeric(values_ms, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if arr.size == 0:
        return {
            "method": label,
            "stage": stage,
            "count": 0,
            "mean_ms": np.nan,
            "median_ms": np.nan,
            "std_ms": np.nan,
            "min_ms": np.nan,
            "max_ms": np.nan,
        }
    return {
        "method": label,
        "stage": stage,
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }
