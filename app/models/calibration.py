"""Probability calibration.

A raw classifier output is not a probability of success. Calibration fits a
monotonic mapping from raw score to observed frequency using a chronological
held-out window. Isotonic regression is used when there are enough samples;
otherwise a Platt (logistic) calibration is fitted. The calibration method and
its metrics are stored with the artifact and reported in the registry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


@dataclass
class Calibrator:
    method: str
    model: IsotonicRegression | LogisticRegression

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        raw = np.asarray(probabilities, dtype=float).reshape(-1)
        if self.method == "isotonic":
            calibrated = self.model.predict(raw)
        else:
            calibrated = self.model.predict_proba(raw.reshape(-1, 1))[:, 1]
        return np.clip(np.asarray(calibrated, dtype=float), 0.0, 1.0)

    def to_dict(self) -> dict:
        return {"method": self.method, "model": self.model}


def fit_calibrator(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    method: str = "auto",
    min_isotonic_samples: int = 200,
) -> Calibrator:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    if len(y) == 0 or len(np.unique(y)) < 2:
        raise ValueError("Calibration requires samples from both classes")
    chosen = method
    if method == "auto":
        chosen = "isotonic" if len(y) >= min_isotonic_samples else "sigmoid"
    if chosen == "isotonic":
        model: IsotonicRegression | LogisticRegression = IsotonicRegression(
            y_min=0.0, y_max=1.0, out_of_bounds="clip"
        )
        model.fit(p, y)
    else:
        chosen = "sigmoid"
        model = LogisticRegression(solver="lbfgs")
        model.fit(p.reshape(-1, 1), y)
    return Calibrator(chosen, model)


def calibration_report(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> dict[str, object]:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.clip(np.asarray(y_prob, dtype=float).reshape(-1), 1e-6, 1 - 1e-6)
    if len(y) == 0:
        return {"samples": 0, "brier": None, "logLoss": None, "expectedCalibrationError": None, "buckets": []}
    edges = np.linspace(0.0, 1.0, bins + 1)
    buckets: list[dict[str, object]] = []
    weighted_error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (p >= lower) & (p < upper if upper < 1.0 else p <= upper)
        count = int(mask.sum())
        if count == 0:
            continue
        observed = float(y[mask].mean())
        predicted = float(p[mask].mean())
        buckets.append(
            {
                "bucket": f"{lower:.1f}-{upper:.1f}",
                "predicted": round(predicted, 4),
                "observed": round(observed, 4),
                "samples": count,
            }
        )
        weighted_error += count * abs(predicted - observed)
    return {
        "samples": int(len(y)),
        "brier": round(float(brier_score_loss(y, p)), 4) if len(np.unique(y)) > 1 else None,
        "logLoss": round(float(log_loss(y, p, labels=[0, 1])), 4) if len(np.unique(y)) > 1 else None,
        "expectedCalibrationError": round(weighted_error / len(y), 4),
        "buckets": buckets,
    }
