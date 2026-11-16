"""Promotion gates for the independent model family.

The statistical gates mirror the technique floors but add threshold-aware and
stability checks that matter for a strategy that must choose when to trade.
The vector always contains ``activationSupported``; it is true only when the
trainer reports the artifact is servable through the reviewed inference path,
and ``all`` stays false otherwise even when every statistical gate passes.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from app.evaluation.selective import brier_skill_score

DEFAULT_INDEPENDENT_GATES: dict[str, float | int] = {
    "minTestSamples": 100,
    "minAuc": 0.55,
    "minAucLower": 0.50,
    "maxBrier": 0.25,
    "minBrierSkill": 0.0,
    "maxEce": 0.10,
    "minSelected": 30,
    "minPrecisionLift": 0.02,
    "baselineTolerance": 0.01,
    "minWalkForwardAuc": 0.52,
    "minWalkForwardFolds": 3,
    "minStableFolds": 3,
    "minSliceSamples": 25,
    "minSliceAuc": 0.50,
}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _slice_gate(
    diagnostics: Mapping[str, Any] | None,
    min_samples: int,
    min_auc: float,
) -> bool:
    if not diagnostics:
        return False
    for column in ("byPair", "byTimeframe"):
        slices = diagnostics.get(column) or {}
        qualified = [
            entry
            for entry in slices.values()
            if isinstance(entry, dict) and int(entry.get("samples", 0)) >= min_samples
        ]
        if not qualified:
            return False
        for entry in qualified:
            auc = (entry.get("calibrated") or {}).get("rocAuc")
            if not _finite(auc) or float(auc) < min_auc:
                return False
    return True


def independent_promotion_gates(
    *,
    metrics: Mapping[str, Any],
    calibration: Mapping[str, Any],
    baseline: Mapping[str, Any],
    walk_forward: Mapping[str, Any],
    selective: Mapping[str, Any],
    auc_interval: Mapping[str, Any],
    stability: Mapping[str, Any],
    test_samples: int,
    min_samples: int,
    diagnostics: Mapping[str, Any] | None = None,
    activation_supported: bool = False,
    thresholds: Mapping[str, float | int] | None = None,
) -> dict[str, bool]:
    floors = {**DEFAULT_INDEPENDENT_GATES, **(thresholds or {})}
    auc = metrics.get("rocAuc")
    brier = metrics.get("brier")
    ece = calibration.get("expectedCalibrationError")
    wf_auc = (walk_forward.get("aggregate") or {}).get("meanAuc")
    baseline_auc = baseline.get("rocAuc")
    skill = brier_skill_score(
        brier if _finite(brier) else None,
        metrics.get("baseRate") if _finite(metrics.get("baseRate")) else None,
    )
    precision = selective.get("precision")
    base_rate = selective.get("baseRate")
    selected = int(selective.get("selected", 0) or 0)
    folds_total = int(stability.get("foldsTotal", 0) or 0)
    folds_above = int(stability.get("foldsAboveChance", 0) or 0)

    gates: dict[str, bool] = {
        "enoughSamples": int(test_samples) >= max(int(min_samples), int(floors["minTestSamples"])),
        "auc": _finite(auc) and float(auc) >= float(floors["minAuc"]),
        "aucConfidence": _finite(auc_interval.get("lower"))
        and float(auc_interval["lower"]) >= float(floors["minAucLower"]),
        "brier": _finite(brier) and float(brier) <= float(floors["maxBrier"]),
        "brierSkill": _finite(skill) and float(skill) > float(floors["minBrierSkill"]),
        "calibration": _finite(ece) and float(ece) <= float(floors["maxEce"]),
        "selectivePrecision": (
            selected >= int(floors["minSelected"])
            and _finite(precision)
            and _finite(base_rate)
            and float(precision) >= float(base_rate) + float(floors["minPrecisionLift"])
        ),
        "beatsBaseline": _finite(auc)
        and _finite(baseline_auc)
        and float(auc) >= float(baseline_auc) - float(floors["baselineTolerance"]),
        "walkForward": _finite(wf_auc) and float(wf_auc) >= float(floors["minWalkForwardAuc"]),
        "walkForwardStability": (
            folds_total >= int(floors["minWalkForwardFolds"])
            and folds_above >= int(floors["minStableFolds"])
        ),
        "sliceIntegrity": _slice_gate(
            diagnostics,
            int(floors["minSliceSamples"]),
            float(floors["minSliceAuc"]),
        ),
        "activationSupported": bool(activation_supported),
    }
    gates["all"] = all(gates.values())
    return gates


def statistical_gates_passed(gates: Mapping[str, bool]) -> bool:
    """Gate status ignoring the activation-support blocker."""
    return all(
        bool(value)
        for key, value in gates.items()
        if key not in ("all", "activationSupported")
    )
