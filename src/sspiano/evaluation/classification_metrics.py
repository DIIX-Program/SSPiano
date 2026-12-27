"""Multi-class classification evaluation metrics for Task 08."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    brands: Sequence[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compute per-class Precision/Recall/F1, confusion matrix, and macro/accuracy summary."""
    labels = list(range(len(brands)))
    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )

    per_brand_df = pd.DataFrame(
        [
            {
                "class_id": cid,
                "brand": brands[cid],
                "support": int(sup[cid]),
                "precision": round(float(prec[cid]), 4),
                "recall": round(float(rec[cid]), 4),
                "f1": round(float(f1[cid]), 4),
            }
            for cid in labels
        ]
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=brands, columns=brands)

    summary = {
        "count": len(y_true),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
    }
    return per_brand_df, cm_df, summary
