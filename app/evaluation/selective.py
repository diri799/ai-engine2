"""Threshold-aware evaluation for models that select trades.

A classifier that is accurate but never confident enough to act is not useful,
and one that is confident but rarely right is worse. These helpers describe what
happens at an explicit decision threshold, how stable that choice is across
chronological folds, and how uncertain the ranking metric is.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def _rounded(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return round(number, 4) if math.isfinite(number) else None


def selective_metrics(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    threshold: float = 0.5,
) -> dict[str, float | int | str | None]:
    """Describe the trades a threshold would have selected.

    ``precision`` is the share of selected trades that reached the target, and
    ``lift`` is its excess over the base rate. Both are null when the threshold
    selects nothing: an inactive threshold has no measured precision.
    """
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    samples = int(len(y))
    if samples == 0:
        return {"samples": 0, "threshold": _rounded(threshold), "note": "no samples"}
    selected = p >= threshold
    selected_count = int(selected.sum())
    positives = int((y == 1).sum())
    base_rate = float(y.mean())
    precision = float(y[selected].mean()) if selected_count else None
    recall = (
        float(y[selected].sum()) / positives
        if selected_count and positives
        else None
    )
    return {
        "samples": samples,
        "threshold": _rounded(threshold),
        "positives": positives,
        "baseRate": _rounded(base_rate),
        "selected": selected_count,
        "coverage": _rounded(selected_count / samples),
        "precision": _rounded(precision),
        "recall": _rounded(recall),
        "lift": _rounded(precision - base_rate) if precision is not None else None,
    }


def threshold_sweep(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
) -> list[dict[str, float | int | str | None]]:
    return [selective_metrics(y_true, y_prob, threshold) for threshold in thresholds]


def brier_skill_score(brier: float | None, base_rate: float | None) -> float | None:
    """Brier skill against the no-skill predictor that always predicts the base rate."""
    if brier is None or base_rate is None:
        return None
    no_skill = float(base_rate) * (1.0 - float(base_rate))
    if no_skill <= 0 or not math.isfinite(no_skill):
        return None
    return _rounded(1.0 - float(brier) / no_skill)


def bootstrap_auc_interval(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    *,
    resamples: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    """Bootstrap the AUC so a small test window is not presented as a precise score.

    The seed is fixed so two runs over the same data report the same interval.
    Resamples that contain a single class are skipped; if none are usable the
    interval is null rather than fabricated.
    """
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    if len(y) != len(p) or len(y) == 0:
        return {"resamples": int(resamples), "usable": 0, "lower": None, "upper": None, "mean": None}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(int(resamples)):
        index = rng.integers(0, len(y), len(y))
        sample_y = y[index]
        if np.unique(sample_y).size < 2:
            continue
        values.append(float(roc_auc_score(sample_y, p[index])))
    if not values:
        return {"resamples": int(resamples), "usable": 0, "lower": None, "upper": None, "mean": None}
    lower, upper = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "resamples": int(resamples),
        "usable": len(values),
        "lower": _rounded(lower),
        "upper": _rounded(upper),
        "mean": _rounded(np.mean(values)),
    }


def select_threshold(
    y_true: np.ndarray | Sequence[int],
    y_prob: np.ndarray | Sequence[float],
    *,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    min_selected_ratio: float = 0.05,
    criterion: str = "f1",
) -> dict[str, object]:
    """Choose a decision threshold on validation data only.

    Candidates must select at least ``min_selected_ratio`` of the window; the
    highest F1 wins, with ties resolved to the higher threshold so the more
    conservative rule is kept. When nothing qualifies the threshold falls back
    to 0.5 and the sweep explains why.
    """
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    minimum = max(1, int(math.ceil(len(y) * min_selected_ratio))) if len(y) else 1
    sweep = threshold_sweep(y, p, thresholds)
    best: dict[str, float | int | str | None] | None = None
    best_score = -1.0
    for entry in sweep:
        precision = entry.get("precision")
        recall = entry.get("recall")
        if entry["selected"] < minimum or precision is None or recall is None:
            continue
        if criterion == "precision":
            score = float(precision)
        else:
            denominator = float(precision) + float(recall)
            score = (2.0 * float(precision) * float(recall) / denominator) if denominator else 0.0
        if score > best_score or (score == best_score and best is not None and float(entry["threshold"] or 0) > float(best["threshold"] or 0)):
            best = entry
            best_score = score
    chosen = best or selective_metrics(y, p, 0.5)
    return {
        "selectedOn": "validation",
        "criterion": criterion,
        "minSelected": minimum,
        "threshold": chosen.get("threshold", 0.5),
        "selected": chosen.get("selected", 0),
        "precision": chosen.get("precision"),
        "recall": chosen.get("recall"),
        "f1": _rounded(best_score) if best is not None else None,
        "sweep": sweep,
    }


def fold_stability(folds: Sequence[dict[str, object]], chance: float = 0.5) -> dict[str, float | int | None]:
    """Summarise how consistent the ranking metric is across walk-forward folds."""
    aucs: list[float] = []
    for fold in folds:
        metrics = fold.get("metrics") if isinstance(fold, dict) else None
        if not isinstance(metrics, dict):
            continue
        auc = metrics.get("rocAuc")
        if isinstance(auc, (int, float)) and not isinstance(auc, bool):
            aucs.append(float(auc))
    total = len(aucs)
    if total == 0:
        return {
            "foldsTotal": 0,
            "foldsAboveChance": 0,
            "meanAuc": None,
            "minAuc": None,
            "maxAuc": None,
            "stdAuc": None,
        }
    above = sum(1 for auc in aucs if auc > chance)
    return {
        "foldsTotal": total,
        "foldsAboveChance": above,
        "meanAuc": _rounded(np.mean(aucs)),
        "minAuc": _rounded(np.min(aucs)),
        "maxAuc": _rounded(np.max(aucs)),
        "stdAuc": _rounded(np.std(aucs)),
    }
