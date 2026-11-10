"""Tests for threshold-aware evaluation helpers."""

from __future__ import annotations

import numpy as np

from app.evaluation.selective import (
    brier_skill_score,
    bootstrap_auc_interval,
    fold_stability,
    select_threshold,
    selective_metrics,
    threshold_sweep,
)


def test_selective_metrics_describe_the_trades_a_threshold_selects() -> None:
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.4, 0.2, 0.7, 0.1])

    result = selective_metrics(y, p, 0.5)

    assert result["samples"] == 6
    assert result["baseRate"] == 0.5
    assert result["selected"] == 3
    assert result["coverage"] == 0.5
    assert result["precision"] == 0.6667
    assert result["recall"] == 0.6667
    assert result["lift"] == 0.1667


def test_an_inactive_threshold_reports_no_precision_instead_of_zero() -> None:
    result = selective_metrics([1, 0, 1, 0], [0.2, 0.1, 0.3, 0.05], 0.95)

    assert result["selected"] == 0
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["lift"] is None


def test_threshold_sweep_selects_fewer_trades_as_the_bar_rises() -> None:
    y = [1, 0, 1, 0, 1, 0, 1, 0]
    p = [0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.15]

    sweep = threshold_sweep(y, p)

    selected = [entry["selected"] for entry in sweep]
    assert selected == sorted(selected, reverse=True)
    assert sweep[0]["threshold"] == 0.5
    assert sweep[-1]["selected"] == 2


def test_brier_skill_score_is_positive_only_when_it_beats_the_base_rate() -> None:
    assert brier_skill_score(0.10, 0.5) == 0.6
    assert brier_skill_score(0.30, 0.5) == -0.2
    assert brier_skill_score(0.10, 0.0) is None
    assert brier_skill_score(None, 0.5) is None


def test_bootstrap_interval_is_deterministic_and_bounded() -> None:
    y = [0, 0, 1, 1, 0, 1]
    p = [0.1, 0.2, 0.8, 0.9, 0.3, 0.7]

    first = bootstrap_auc_interval(y, p, seed=7)
    second = bootstrap_auc_interval(y, p, seed=7)

    assert first == second
    assert 0 < first["usable"] <= first["resamples"]
    assert 0.0 <= first["lower"] <= first["upper"] <= 1.0


def test_bootstrap_interval_refuses_to_invent_a_single_class_interval() -> None:
    result = bootstrap_auc_interval([1, 1, 1, 1], [0.9, 0.8, 0.7, 0.6])
    assert result["usable"] == 0
    assert result["lower"] is None
    assert result["upper"] is None


def test_threshold_selection_uses_validation_only_and_keeps_the_higher_tie() -> None:
    y = [0, 0, 1, 1]
    p = [0.05, 0.10, 0.90, 0.95]

    selection = select_threshold(y, p)

    assert selection["selectedOn"] == "validation"
    assert selection["threshold"] == 0.80
    assert selection["selected"] == 2
    assert selection["precision"] == 1.0
    assert selection["recall"] == 1.0
    assert len(selection["sweep"]) == 7


def test_threshold_selection_falls_back_honestly_when_nothing_qualifies() -> None:
    selection = select_threshold([0, 1, 0, 1], [0.1, 0.2, 0.05, 0.30])

    assert selection["threshold"] == 0.5
    assert selection["selected"] == 0
    assert selection["f1"] is None


def test_fold_stability_summarises_only_measured_folds() -> None:
    folds = [
        {"metrics": {"rocAuc": 0.60}},
        {"metrics": {"rocAuc": 0.55}},
        {"metrics": {"rocAuc": 0.40}},
        {"metrics": {"note": "single class"}},
    ]

    result = fold_stability(folds)

    assert result["foldsTotal"] == 3
    assert result["foldsAboveChance"] == 2
    assert result["meanAuc"] == 0.5167
    assert result["minAuc"] == 0.4
    assert result["maxAuc"] == 0.6


def test_fold_stability_reports_nothing_when_no_fold_was_measured() -> None:
    result = fold_stability([])
    assert result["foldsTotal"] == 0
    assert result["meanAuc"] is None
