"""Honest point-level evaluation metrics (no point-adjustment inflation)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calibrate_quantile_threshold(val_normal_scores: np.ndarray, quantile: float) -> float:
    """Select anomaly threshold purely from normal validation scores (zero attack labels)."""
    if not np.isfinite(val_normal_scores).all():
        raise ValueError("Non-finite values found in val_normal_scores.")
    return float(np.quantile(val_normal_scores, quantile))


def compute_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute full binary classification metrics with explicit pos_label=1."""
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if len(y_true) != len(scores):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, scores={len(scores)}")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite anomaly scores encountered.")

    y_pred = (scores > threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Theoretical upper bound (reported separately as oracle, NEVER used for tuning!)
    prec_curve, rec_curve, thr_curve = precision_recall_curve(y_true, scores, pos_label=1)
    denom = prec_curve[:-1] + rec_curve[:-1]
    f1_curve = np.divide(
        2.0 * prec_curve[:-1] * rec_curve[:-1],
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1_curve))
    oracle_f1 = float(f1_curve[best_idx])
    oracle_thr = float(thr_curve[best_idx])

    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, scores, pos_label=1)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "oracle_best_f1": oracle_f1,
        "oracle_threshold": oracle_thr,
        "positive_rate": float(y_true.mean()),
    }