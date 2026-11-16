"""Tests for the independent promotion gate vector.

Every gate must fail closed: a missing or non-numeric metric is a failure, and
``activationSupported`` stays false unless the trainer reports the artifact is
servable, so ``all`` cannot be true for a non-servable artifact.
"""

from __future__ import annotations

from typing import Any

import pytest

from training.independent_gates import (
    independent_promotion_gates,
    statistical_gates_passed,
)


def good(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "metrics": {"rocAuc": 0.62, "brier": 0.18, "baseRate": 0.5},
        "calibration": {"expectedCalibrationError": 0.05},
        "baseline": {"rocAuc": 0.55},
        "walk_forward": {"aggregate": {"meanAuc": 0.58}},
        "selective": {"selected": 80, "precision": 0.62, "baseRate": 0.5},
        "auc_interval": {"lower": 0.54, "upper": 0.70},
        "stability": {"foldsTotal": 4, "foldsAboveChance": 4},
        "test_samples": 200,
        "min_samples": 100,
        "diagnostics": {
            "byPair": {"EUR/USD": {"samples": 120, "calibrated": {"rocAuc": 0.60}}},
            "byTimeframe": {"1h": {"samples": 200, "calibrated": {"rocAuc": 0.61}}},
        },
        "activation_supported": False,
    }
    values.update(overrides)
    return values


def test_all_statistical_gates_pass_but_activation_stays_blocked() -> None:
    gates = independent_promotion_gates(**good())

    assert gates["activationSupported"] is False
    assert gates["all"] is False
    assert statistical_gates_passed(gates) is True
    assert all(isinstance(value, bool) for value in gates.values())


def test_activation_can_only_pass_when_the_family_supports_it() -> None:
    gates = independent_promotion_gates(**good(activation_supported=True))

    assert gates["activationSupported"] is True
    assert gates["all"] is True


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"metrics": {"rocAuc": 0.50, "brier": 0.18, "baseRate": 0.5}}, "auc"),
        ({"auc_interval": {"lower": 0.49}}, "aucConfidence"),
        ({"metrics": {"rocAuc": 0.62, "brier": 0.30, "baseRate": 0.5}}, "brier"),
        ({"metrics": {"rocAuc": 0.62, "brier": 0.26, "baseRate": 0.5}}, "brierSkill"),
        ({"calibration": {"expectedCalibrationError": 0.2}}, "calibration"),
        ({"selective": {"selected": 20, "precision": 0.9, "baseRate": 0.5}}, "selectivePrecision"),
        ({"selective": {"selected": 80, "precision": 0.51, "baseRate": 0.5}}, "selectivePrecision"),
        ({"baseline": {"rocAuc": 0.75}}, "beatsBaseline"),
        ({"walk_forward": {"aggregate": {"meanAuc": 0.50}}}, "walkForward"),
        ({"stability": {"foldsTotal": 4, "foldsAboveChance": 2}}, "walkForwardStability"),
        ({"stability": {"foldsTotal": 2, "foldsAboveChance": 2}}, "walkForwardStability"),
    ],
)
def test_each_gate_fails_independently(override: dict[str, Any], expected: str) -> None:
    gates = independent_promotion_gates(**good(**override))

    assert gates[expected] is False
    assert statistical_gates_passed(gates) is False


def test_slice_integrity_requires_pair_and_timeframe_coverage() -> None:
    missing_pairs = independent_promotion_gates(
        **good(diagnostics={"byTimeframe": {"1h": {"samples": 200, "calibrated": {"rocAuc": 0.61}}}})
    )
    assert missing_pairs["sliceIntegrity"] is False

    weak_slice = independent_promotion_gates(
        **good(
            diagnostics={
                "byPair": {"EUR/USD": {"samples": 120, "calibrated": {"rocAuc": 0.40}}},
                "byTimeframe": {"1h": {"samples": 200, "calibrated": {"rocAuc": 0.61}}},
            }
        )
    )
    assert weak_slice["sliceIntegrity"] is False

    thin_slice = independent_promotion_gates(
        **good(
            diagnostics={
                "byPair": {"EUR/USD": {"samples": 10, "calibrated": {"rocAuc": 0.9}}},
                "byTimeframe": {"1h": {"samples": 10, "calibrated": {"rocAuc": 0.9}}},
            }
        )
    )
    assert thin_slice["sliceIntegrity"] is False


def test_missing_evidence_never_passes_a_gate() -> None:
    gates = independent_promotion_gates(
        metrics={},
        calibration={},
        baseline={},
        walk_forward={},
        selective={},
        auc_interval={},
        stability={},
        test_samples=0,
        min_samples=100,
        diagnostics=None,
    )

    assert gates["all"] is False
    assert statistical_gates_passed(gates) is False
    assert gates["enoughSamples"] is False
    assert gates["auc"] is False
    assert gates["brierSkill"] is False
    assert gates["activationSupported"] is False


def test_thresholds_are_configurable() -> None:
    gates = independent_promotion_gates(
        **good(min_samples=1000, thresholds={"minTestSamples": 50})
    )
    assert gates["enoughSamples"] is False

    relaxed = independent_promotion_gates(
        **good(
            metrics={"rocAuc": 0.62, "brier": 0.18, "baseRate": 0.5},
            thresholds={"minTestSamples": 150},
        )
    )
    assert relaxed["enoughSamples"] is True
