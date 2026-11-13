"""Tests for the classification metrics a candidate evaluation must report."""

from __future__ import annotations

import numpy as np

from app.evaluation.metrics import classification_metrics
from training.train import flat_metrics


def test_confusion_matrix_counts_every_outcome_at_the_threshold() -> None:
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.1])

    result = classification_metrics(y, p, threshold=0.5)

    assert result["confusionMatrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}


def test_balanced_accuracy_averages_the_two_class_recalls() -> None:
    # An imbalanced sample where plain accuracy flatters a lazy classifier:
    # predicting the majority class everywhere scores 0.8 accuracy but only
    # 0.5 balanced accuracy.
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1, 0.4, 0.3])

    result = classification_metrics(y, p, threshold=0.5)

    assert result["accuracy"] == 0.8
    assert result["balancedAccuracy"] == 0.5
    assert result["confusionMatrix"] == {"tn": 8, "fp": 0, "fn": 2, "tp": 0}


def test_single_class_sample_reports_a_matrix_but_no_balanced_accuracy() -> None:
    y = np.array([1, 1, 1, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6])

    result = classification_metrics(y, p, threshold=0.5)

    assert result["confusionMatrix"] == {"tn": 0, "fp": 0, "fn": 0, "tp": 4}
    assert "balancedAccuracy" not in result


def test_empty_sample_reports_no_matrix() -> None:
    result = classification_metrics(np.array([]), np.array([]))

    assert result["samples"] == 0
    assert "confusionMatrix" not in result


def test_flat_metrics_surfaces_balanced_accuracy_and_flattens_the_matrix() -> None:
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.1])

    flat = flat_metrics(classification_metrics(y, p, threshold=0.5))

    assert flat["balancedAccuracy"] == 0.6667
    assert flat["confusionTn"] == 2
    assert flat["confusionFp"] == 1
    assert flat["confusionFn"] == 1
    assert flat["confusionTp"] == 2
    # The registry evidence schema admits primitives only, never a nested dict.
    assert "confusionMatrix" not in flat