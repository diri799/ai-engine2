"""Classification and calibration metrics with small-sample guards."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.models.calibration import calibration_report


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, object]:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    samples = int(len(y))
    if samples == 0:
        return {"samples": 0, "note": "no samples"}
    labels_present = np.unique(y)
    predicted = (p >= threshold).astype(int)
    result: dict[str, object] = {
        "samples": samples,
        "positives": int((y == 1).sum()),
        "baseRate": round(float(y.mean()), 4),
        "threshold": threshold,
        "confusionMatrix": {
            "tn": int(((y == 0) & (predicted == 0)).sum()),
            "fp": int(((y == 0) & (predicted == 1)).sum()),
            "fn": int(((y == 1) & (predicted == 0)).sum()),
            "tp": int(((y == 1) & (predicted == 1)).sum()),
        },
    }
    if len(labels_present) > 1:
        result["rocAuc"] = round(float(roc_auc_score(y, p)), 4)
        result["brier"] = round(float(brier_score_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4)
        result["logLoss"] = round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])), 4)
        result["accuracy"] = round(float(accuracy_score(y, predicted)), 4)
        result["balancedAccuracy"] = round(float(balanced_accuracy_score(y, predicted)), 4)
        result["precision"] = round(float(precision_score(y, predicted, zero_division=0)), 4)
        result["recall"] = round(float(recall_score(y, predicted, zero_division=0)), 4)
        result["f1"] = round(float(f1_score(y, predicted, zero_division=0)), 4)
    else:
        result["note"] = "single-class sample; AUC and calibration metrics unavailable"
    return result


def calibration_summary(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, object]:
    return calibration_report(y_true, y_prob)


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0 or not math.isfinite(denominator):
        return None
    return numerator / denominator
