"""Train a candidate model for the independent AI path.

This trainer cannot promote. It reuses the existing chronological evaluation,
calibration and promotion gates from ``training.train``, but registers the
artifact as a candidate of the independent model family only. Activation is
decided by the gated activation path; a candidate is servable only when it has
exactly one training timeframe, a positive horizon, a fitted calibrator and
recorded calibration metrics.

Usage:
    ./.venv/bin/python -m training.train_independent \
        --dataset artifacts/datasets/dsi-....csv.gz
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.config import get_settings
from app.evaluation.dataset_quality import require_validated_dataset
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.models import registry
from app.models.calibration import calibration_report, fit_calibrator
from app.evaluation.metrics import classification_metrics
from app.evaluation.selective import (
    brier_skill_score,
    bootstrap_auc_interval,
    fold_stability,
    select_threshold,
    selective_metrics,
    threshold_sweep,
)
from app.evaluation.walk_forward import evaluate as walk_forward_evaluate
from training.common import EVALUATION_VERSION, dataset_checksum
from training.independent_gates import (
    independent_promotion_gates,
    statistical_gates_passed,
)
from training.train import (
    ALGORITHMS,
    MIN_IMPROVEMENT,
    MIN_TEST_SAMPLES,
    SLICE_MIN_SAMPLES,
    fit_estimator,
    flat_metrics,
    load_dataset,
    make_estimator,
    review_blockers,
    select_on_validation,
    slice_diagnostics,
    time_aware_split,
)

ACTIVATION_BLOCK = (
    "Independent model artifact is not servable: the reviewed inference path "
    "requires exactly one training timeframe, a positive horizon, a fitted "
    "calibrator and recorded calibration metrics."
)


def independent_decision_reason(
    statistical_ok: bool, blockers: list[str], activation_supported: bool = True
) -> str:
    if not statistical_ok:
        return (
            "One or more statistical gates failed; the candidate needs a richer "
            "dataset or a better model before review."
        )
    if blockers:
        return (
            "Every statistical gate passed, but review blockers remain; the candidate "
            "cannot be promoted until they are resolved."
        )
    if not activation_supported:
        return (
            "Every statistical gate passed, but the artifact is not servable "
            "(single timeframe, horizon, calibrator and calibration metrics are required)."
        )
    return (
        "Every statistical gate passed. Promotion is decided by the gated activation "
        "path (operator or automatic); the registry is never bypassed."
    )


def _minutes(timeframe: str) -> int:
    return {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}.get(timeframe, 60)


def run(
    dataset_path: Path,
    *,
    model_type: str = "gradient_boosting",
    select: bool = False,
    timeframes: list[str] | None = None,
    horizon: int | None = None,
    seed: int = 42,
) -> dict[str, object]:
    settings = get_settings()
    horizon_bars = settings.train_horizon_bars if horizon is None else horizon
    frame, meta = load_dataset(dataset_path)

    if meta.get("modelFamily") != "independent":
        raise SystemExit(
            "Dataset is not an independent model dataset; build it with "
            "training.build_independent_dataset."
        )
    require_validated_dataset(meta, expected_feature_schema=FEATURE_SCHEMA, path=dataset_path)
    if timeframes:
        frame = frame.loc[frame["timeframe"].astype(str).isin(timeframes)].reset_index(drop=True)
        if frame.empty:
            raise SystemExit(f"No samples for timeframes {timeframes}.")
    missing = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing:
        raise SystemExit(f"Dataset is missing independent features {missing}.")
    if len(frame) < settings.train_min_samples:
        raise SystemExit(
            f"Dataset has {len(frame)} samples, below the minimum {settings.train_min_samples}."
        )

    feature_frame = frame[list(FEATURE_NAMES)].apply(pd.to_numeric, errors="coerce")
    if bool(feature_frame.isna().any().any()):
        offenders = sorted(feature_frame.columns[feature_frame.isna().any()].tolist())
        raise SystemExit(
            f"Dataset has missing feature values for {offenders}; rebuild it instead of "
            "substituting zeros at training time."
        )
    if not np.isfinite(feature_frame.to_numpy(dtype=float)).all():
        raise SystemExit(
            "Dataset has infinite feature values; rebuild it before training."
        )
    X = feature_frame.to_numpy(dtype=float)
    y = frame["label"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise SystemExit("Dataset contains a single class; a model cannot be trained or evaluated.")

    timestamps = frame["signalTime"].astype(str).tolist()
    trained_timeframes = sorted(frame["timeframe"].unique().tolist())

    splits = time_aware_split(frame, horizon_bars=horizon_bars)
    train_idx, validation_idx, test_idx = splits.train, splits.validation, splits.test
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[validation_idx], y[validation_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    selection: dict[str, object] = {
        "selectedOn": "validation",
        "candidateAuc": {},
        "selected": model_type,
    }
    if select:
        chosen, scores, estimator = select_on_validation(
            ALGORITHMS, X_train, y_train, X_val, y_val, seed
        )
        selection = {"selectedOn": "validation", "candidateAuc": scores, "selected": chosen}
        model_type = chosen
    else:
        estimator = fit_estimator(model_type, seed, X_train, y_train)

    raw_val = estimator.predict_proba(X_val)[:, 1]
    calibrator = fit_calibrator(y_val, raw_val)
    calibrated_val = calibrator.predict(raw_val)
    raw_all = estimator.predict_proba(X)[:, 1]
    calibrated_all = calibrator.predict(raw_all)
    raw_test = raw_all[test_idx]
    calibrated_test = calibrated_all[test_idx]
    raw_metrics = classification_metrics(y_test, raw_test)
    metrics = classification_metrics(y_test, calibrated_test)
    calibration = calibration_report(y_test, calibrated_test)

    baseline = make_estimator("logistic", seed).fit(X_train, y_train)
    baseline_metrics = classification_metrics(y_test, baseline.predict_proba(X_test)[:, 1])

    walk_forward = walk_forward_evaluate(
        X,
        y,
        model_factory=lambda: make_estimator(model_type, seed),
        timestamps=timestamps,
        n_folds=4,
        signal_times=splits.signal_times,
        label_ends=splits.label_ends,
    )

    # The threshold is chosen on validation data only and then applied once to
    # the test window, so the selective metrics stay out of sample.
    threshold_selection = select_threshold(y_val, calibrated_val)
    decision_threshold = float(threshold_selection["threshold"])
    selective_test = selective_metrics(y_test, calibrated_test, decision_threshold)
    threshold_sweep_test = threshold_sweep(y_test, calibrated_test)
    auc_interval = bootstrap_auc_interval(y_test, calibrated_test, seed=seed)
    stability = fold_stability(walk_forward["folds"])

    split_meta = splits.metadata(frame)
    single_timeframe = len(trained_timeframes) == 1
    diagnostics = {
        "byTimeframe": slice_diagnostics(frame, y, raw_all, calibrated_all, test_idx, "timeframe"),
        "byPair": slice_diagnostics(frame, y, raw_all, calibrated_all, test_idx, "pair"),
    }
    review = review_blockers(frame, test_idx, metrics, diagnostics, trained_timeframes)

    activation_supported = (
        single_timeframe and horizon_bars > 0 and calibrator is not None and bool(calibration)
    )
    activation_blocked = not activation_supported
    activation_blocked_reason = None if activation_supported else ACTIVATION_BLOCK

    gates = independent_promotion_gates(
        metrics=metrics,
        calibration=calibration,
        baseline=baseline_metrics,
        walk_forward=walk_forward,
        selective=selective_test,
        auc_interval=auc_interval,
        stability=stability,
        test_samples=int(test_idx.size),
        min_samples=settings.train_min_samples,
        diagnostics=diagnostics,
        activation_supported=activation_supported,
    )
    # Family-scoped incumbent comparison (mirrors training.train). Only an
    # active *independent* model is a valid baseline.
    active_version = registry.active_version("independent")
    active_entry = registry.find_model(active_version) if active_version else None
    active_auc = None
    if active_entry and active_entry.get("modelFamily") == "independent":
        value = active_entry.get("metrics", {}).get("rocAuc")
        active_auc = float(value) if isinstance(value, (int, float)) else None
    auc = metrics.get("rocAuc")
    gates["beatsActive"] = isinstance(auc, float) and (
        active_auc is None or auc >= active_auc + MIN_IMPROVEMENT
    )
    gates["all"] = all(value for key, value in gates.items() if key != "all")
    statistical_ok = statistical_gates_passed(gates)
    skill = brier_skill_score(metrics.get("brier"), metrics.get("baseRate"))

    version = f"ind-model-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    model_dir = settings.artifact_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"{version}.joblib"
    evidence_source = meta.get("evidenceSource", "HISTORICAL_BACKTEST")
    execution_environment = meta.get("executionEnvironment")
    execution_assumptions_version = meta.get("executionAssumptionsVersion")

    artifact_metrics = {
        **flat_metrics(metrics),
        "rawRocAuc": raw_metrics.get("rocAuc"),
        "rawBrier": raw_metrics.get("brier"),
        "noSkillBrier": review["noSkillBrier"],
        "brierSkill": skill,
        "calibrationMethod": calibrator.method,
        "expectedCalibrationError": calibration.get("expectedCalibrationError"),
        "trainSamples": int(train_idx.size),
        "validationSamples": int(validation_idx.size),
        "testSamples": int(test_idx.size),
        "horizonBars": horizon_bars,
        "calibration": calibration,
        "baseline": flat_metrics(baseline_metrics),
        "walkForward": walk_forward.get("aggregate", {}),
        "walkForwardStability": stability,
        "aucInterval": auc_interval,
        "thresholdSelection": {
            key: value for key, value in threshold_selection.items() if key != "sweep"
        },
        "selective": selective_test,
        "thresholdSweep": threshold_sweep_test,
        "slices": diagnostics,
        "reviewBlockers": review["blockers"],
        "statisticalGatesPassed": statistical_ok,
    }
    artifact = {
        "model": estimator,
        "calibrator": calibrator,
        "feature_names": list(FEATURE_NAMES),
        "feature_schema_version": FEATURE_SCHEMA,
        "version": version,
        "algorithm": model_type,
        "horizon_bars": horizon_bars,
        "per_row_horizon": True,
        "timeframes": trained_timeframes,
        "timeframe_minutes": int(_minutes(trained_timeframes[0])) if single_timeframe else 0,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": artifact_metrics,
        "dataset_version": meta.get("version", dataset_path.stem),
        "dataset_checksum": dataset_checksum(dataset_path),
        "splits": split_meta,
        "algorithmSelection": selection,
        "promotionGates": gates,
        "model_family": "independent",
        "prediction_source": "INDEPENDENT_AI",
        "evidence_source": evidence_source,
        "execution_environment": execution_environment,
        "execution_assumptions_version": execution_assumptions_version,
        "activation_blocked": activation_blocked,
        "activation_blocked_reason": activation_blocked_reason,
    }
    joblib.dump(artifact, artifact_path)

    evaluated_at = datetime.now(timezone.utc).isoformat()
    dataset_version = meta.get("version", dataset_path.stem)

    def evaluation_metrics(payload: dict) -> dict[str, object]:
        return {
            **payload,
            "evaluationVersion": EVALUATION_VERSION,
            "evaluatedAt": evaluated_at,
            "featureSchemaVersion": FEATURE_SCHEMA,
            "datasetVersion": dataset_version,
            "modelVersion": version,
            "evidenceSource": evidence_source,
            "executionEnvironment": execution_environment,
            "executionAssumptionsVersion": execution_assumptions_version,
        }

    evaluations = [
        {
            "kind": "OUT_OF_SAMPLE",
            "windowStart": timestamps[int(test_idx[0])],
            "windowEnd": timestamps[int(test_idx[-1])],
            "sampleSize": int(test_idx.size),
            "metrics": evaluation_metrics(
                {
                    **flat_metrics(metrics),
                    "brierSkill": skill,
                    # The registry response schema only admits primitive
                    # evaluation metrics, so the selective record is flattened.
                    "selectiveThreshold": selective_test.get("threshold"),
                    "selectiveSelected": selective_test.get("selected"),
                    "selectiveCoverage": selective_test.get("coverage"),
                    "selectivePrecision": selective_test.get("precision"),
                    "selectiveRecall": selective_test.get("recall"),
                    "selectiveLift": selective_test.get("lift"),
                    "aucLower": auc_interval.get("lower"),
                    "aucUpper": auc_interval.get("upper"),
                    "walkForwardStableFolds": stability.get("foldsAboveChance"),
                }
            ),
        },
        {
            "kind": "BASELINE",
            "windowStart": timestamps[int(test_idx[0])],
            "windowEnd": timestamps[int(test_idx[-1])],
            "sampleSize": int(test_idx.size),
            "metrics": evaluation_metrics(flat_metrics(baseline_metrics)),
        },
    ]
    for fold in walk_forward["folds"]:
        evaluations.append(
            {
                "kind": "WALK_FORWARD",
                "windowStart": fold.get("windowStart"),
                "windowEnd": fold.get("windowEnd"),
                "sampleSize": fold.get("testSamples", 0),
                "metrics": evaluation_metrics(flat_metrics(fold.get("metrics", {}))),
            }
        )

    decision = {
        "promoted": False,
        "gatesAllPassed": bool(gates["all"]),
        "statisticalGatesPassed": statistical_ok,
        "reviewBlockers": review["blockers"],
        "activationSupported": activation_supported,
        "activationBlocked": activation_blocked,
        "activationBlockedReason": activation_blocked_reason,
        "reason": independent_decision_reason(
            statistical_ok, review["blockers"], activation_supported=activation_supported
        ),
    }
    report = {
        "model": version,
        "modelFamily": "independent",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "version": meta.get("version", dataset_path.stem),
            "evidenceSource": evidence_source,
            "executionEnvironment": execution_environment,
            "executionAssumptionsVersion": execution_assumptions_version,
            "checksum": artifact["dataset_checksum"],
            "sampleCount": int(meta.get("sampleCount", len(frame))),
            "usedSampleCount": int(len(frame)),
            "timeframes": trained_timeframes,
            "pairs": sorted(frame["pair"].unique().tolist()) if "pair" in frame else [],
            "windowStart": timestamps[0],
            "windowEnd": timestamps[-1],
            "labelCounts": {str(key): int(value) for key, value in frame["label"].value_counts().items()},
            "composition": meta.get("composition"),
            "featureAudit": meta.get("featureAudit"),
            "sourceSeries": meta.get("sourceSeries"),
            "sampling": meta.get("sampling"),
        },
        "algorithm": model_type,
        "algorithmSelection": selection,
        "splits": split_meta,
        "evaluation": {
            "evaluationVersion": EVALUATION_VERSION,
            "evaluatedAt": evaluated_at,
            "decisionThreshold": decision_threshold,
            "thresholdSelection": threshold_selection,
            "selective": selective_test,
            "thresholdSweep": threshold_sweep_test,
            "aucInterval": auc_interval,
            "brierSkill": skill,
            "walkForwardStability": stability,
        },
        "metrics": {
            "testRaw": flat_metrics(raw_metrics),
            "testCalibrated": flat_metrics(metrics),
            "calibration": calibration,
            "baseline": flat_metrics(baseline_metrics),
            "walkForward": walk_forward,
        },
        "diagnostics": diagnostics,
        "review": review,
        "gates": gates,
        "decision": decision,
        "note": (
            "Metrics describe historical out-of-sample behaviour of the independent "
            "feature set only. They are not a promise of future results and do not "
            "authorise activation."
        ),
    }

    registry_metrics = {
        **flat_metrics(metrics),
        "rawRocAuc": raw_metrics.get("rocAuc"),
        "calibrationMethod": calibrator.method,
        "expectedCalibrationError": calibration.get("expectedCalibrationError"),
        "trainSamples": int(train_idx.size),
        "validationSamples": int(validation_idx.size),
        "testSamples": int(test_idx.size),
        "horizonBars": horizon_bars,
        "baselineAuc": baseline_metrics.get("rocAuc"),
        "walkForwardAuc": walk_forward.get("aggregate", {}).get("meanAuc"),
        "walkForwardStableFolds": stability.get("foldsAboveChance"),
        "selectedAlgorithm": model_type,
        "noSkillBrier": review["noSkillBrier"],
        "brierSkill": skill,
        "aucLower": auc_interval.get("lower"),
        "decisionThreshold": decision_threshold,
        "selectivePrecision": selective_test.get("precision"),
        "selectiveCoverage": selective_test.get("coverage"),
        "statisticalGatesPassed": statistical_ok,
    }
    registry.upsert_model(
        {
            "version": version,
            "algorithm": model_type,
            "featureSchemaVersion": FEATURE_SCHEMA,
            "artifactPath": f"models/{artifact_path.name}",
            "trainedAt": artifact["trained_at"],
            "trainingWindowStart": split_meta["train"]["start"],
            "trainingWindowEnd": split_meta["validation"]["end"],
            "sampleCount": int(len(frame)),
            "metrics": registry_metrics,
            "datasetVersion": meta.get("version", dataset_path.stem),
            "evaluations": evaluations,
            "timeframes": trained_timeframes,
            "promotionGates": gates,
            "modelFamily": "independent",
            "predictionSource": "INDEPENDENT_AI",
            "evidenceSource": evidence_source,
            "executionEnvironment": execution_environment,
            "executionAssumptionsVersion": execution_assumptions_version,
            "activationBlocked": activation_blocked,
            "activationBlockedReason": activation_blocked_reason,
        }
    )

    reports_dir = settings.artifact_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"eval-ind-{version}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    return {
        "version": version,
        "dataset": meta.get("version"),
        "evidenceSource": evidence_source,
        "executionEnvironment": execution_environment,
        "executionAssumptionsVersion": execution_assumptions_version,
        "algorithm": model_type,
        "algorithmSelection": selection,
        "splits": split_meta,
        "metrics": flat_metrics(metrics),
        "rawMetrics": flat_metrics(raw_metrics),
        "calibration": calibration,
        "baseline": flat_metrics(baseline_metrics),
        "walkForward": walk_forward["aggregate"],
        "walkForwardStability": stability,
        "evaluation": {
            "evaluationVersion": EVALUATION_VERSION,
            "evaluatedAt": evaluated_at,
            "decisionThreshold": decision_threshold,
            "thresholdSelection": {
                key: value for key, value in threshold_selection.items() if key != "sweep"
            },
            "selective": selective_test,
            "thresholdSweep": threshold_sweep_test,
            "aucInterval": auc_interval,
            "brierSkill": skill,
        },
        "gates": gates,
        "statisticalGatesPassed": statistical_ok,
        "review": review,
        "decision": decision,
        "report": str(report_path),
        "minTestSamples": MIN_TEST_SAMPLES,
        "sliceMinSamples": SLICE_MIN_SAMPLES,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train a candidate model for the independent AI path")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--model-type", choices=list(ALGORITHMS), default="gradient_boosting")
    parser.add_argument("--select-on-validation", action="store_true")
    parser.add_argument("--timeframe", nargs="*", default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = args.dataset
    if path is None:
        candidates = sorted((settings.artifact_dir / "datasets").glob("dsi-*.csv.gz"))
        if not candidates:
            raise SystemExit(
                "No independent datasets found; run training.build_independent_dataset first."
            )
        path = max(candidates, key=lambda candidate: (candidate.stat().st_mtime_ns, candidate.name))

    result = run(
        path,
        model_type=args.model_type,
        select=args.select_on_validation,
        timeframes=args.timeframe,
        horizon=args.horizon,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, default=str))
    print(
        "Registered as an independent candidate; activation requires the gated "
        "promotion path. Training never changes live behaviour."
    )


if __name__ == "__main__":
    main()
