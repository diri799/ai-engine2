"""Chronological walk-forward evaluation.

Samples are sorted by signal timestamp. Each fold trains on everything up to
the fold boundary and tests on the following block. An embargo (the label
horizon) is removed from the end of each training block so that labels from
the training set cannot overlap the test window.

Two embargo schemes are supported:

* ``embargo`` in samples — correct only when the dataset is a single timeframe
  with a fixed number of bars per label;
* ``signal_times``/``label_ends`` in nanoseconds — the fold cut is moved to the
  last training sample whose label has resolved before the test window starts.
  Use this whenever samples mix pairs or timeframes.

This is an expanding-window scheme: later folds see more history, never the
future. It is the only scheme used to report out-of-sample performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.evaluation.metrics import classification_metrics


@dataclass
class Fold:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def make_folds(
    n_samples: int,
    n_folds: int = 4,
    embargo: int = 0,
    min_train: int = 100,
    signal_times: np.ndarray | None = None,
    label_ends: np.ndarray | None = None,
) -> list[Fold]:
    if n_samples < min_train + n_folds:
        return []
    usable = n_samples - min_train
    test_size = max(usable // n_folds, 1)
    folds: list[Fold] = []
    for fold in range(n_folds):
        train_end = min(min_train + fold * test_size, n_samples)
        test_start = train_end
        test_end = min(test_start + test_size, n_samples)
        if test_start >= test_end:
            break
        if signal_times is not None and label_ends is not None:
            boundary = signal_times[test_start]
            crossing = np.flatnonzero(label_ends[:test_start] > boundary)
            train_cut = int(crossing[0]) if crossing.size else test_start
        else:
            train_cut = max(0, test_start - embargo)
        if train_cut <= 0:
            continue
        folds.append(Fold(0, train_cut, test_start, test_end))
    return folds


def evaluate(
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[], object],
    timestamps: list[str] | None = None,
    n_folds: int = 4,
    embargo: int = 0,
    threshold: float = 0.5,
    signal_times: np.ndarray | None = None,
    label_ends: np.ndarray | None = None,
    min_train: int | None = None,
) -> dict[str, object]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).reshape(-1)
    folds = make_folds(
        len(y),
        n_folds=n_folds,
        embargo=embargo,
        min_train=min_train if min_train is not None else max(60, len(y) // 2),
        signal_times=signal_times,
        label_ends=label_ends,
    )
    results: list[dict[str, object]] = []
    aucs: list[float] = []
    briers: list[float] = []
    for fold in folds:
        model = model_factory()
        model.fit(X[fold.train_start : fold.train_end], y[fold.train_start : fold.train_end])
        probabilities = model.predict_proba(X[fold.test_start : fold.test_end])[:, 1]
        metrics = classification_metrics(y[fold.test_start : fold.test_end], probabilities, threshold)
        entry: dict[str, object] = {
            "trainSamples": fold.train_end - fold.train_start,
            "testSamples": fold.test_end - fold.test_start,
            "metrics": metrics,
        }
        if timestamps:
            entry["windowStart"] = timestamps[fold.test_start]
            entry["windowEnd"] = timestamps[fold.test_end - 1]
        results.append(entry)
        if isinstance(metrics.get("rocAuc"), float):
            aucs.append(float(metrics["rocAuc"]))
        if isinstance(metrics.get("brier"), float):
            briers.append(float(metrics["brier"]))
    aggregate: dict[str, object] = {
        "folds": len(results),
        "meanAuc": round(float(np.mean(aucs)), 4) if aucs else None,
        "meanBrier": round(float(np.mean(briers)), 4) if briers else None,
    }
    return {"aggregate": aggregate, "folds": results}
