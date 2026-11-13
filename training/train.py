"""Train a candidate probability model with chronological evaluation.

Promotion policy (documented and enforced in code):

    A candidate is promoted only when ALL of the following hold:
      * at least MIN_TEST_SAMPLES out-of-sample samples;
      * out-of-sample ROC AUC >= MIN_AUC (calibrated probabilities);
      * bootstrap lower bound of the out-of-sample AUC >= 0.50;
      * out-of-sample Brier score <= MAX_BRIER;
      * positive Brier skill against the base rate;
      * expected calibration error <= MAX_ECE;
      * at least 30 threshold-selected trades with precision >= base rate + 0.02;
      * out-of-sample AUC is not worse than the logistic baseline (-0.01);
      * out-of-sample AUC beats the currently active model by >= MIN_IMPROVEMENT;
      * walk-forward mean AUC >= MIN_WALK_FORWARD_AUC;
      * at least three walk-forward folds, and at least three above chance;
      * no sufficiently sampled pair or timeframe slice below 0.50 AUC;
      * the artifact is compatible with the live inference path.

    The gate vector is produced by ``training.independent_gates`` so both model
    families are judged by the same definitions.

    Even when every gate passes, promotion is only applied with the explicit
    ``--promote`` flag. A completed training job alone never changes live
    behaviour and is never described as "the model learned".

Leakage guards:
    * the test block is never read while selecting the algorithm or fitting the
      calibrator; ``--select-on-validation`` scores candidates on the
      validation block only;
    * each split boundary is a timestamp, and training samples whose label has
      not resolved before the next boundary are dropped (horizon-aware embargo),
      which is required when pairs or timeframes have different horizons;
    * walk-forward folds use the same timestamp embargo.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.evaluation.dataset_quality import require_validated_dataset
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
from app.features.feature_builder import FEATURE_NAMES
from app.models import registry
from app.models.calibration import calibration_report, fit_calibrator
from training.common import (
    EVALUATION_VERSION,
    dataset_checksum,
    time_aware_split,
    timeframe_horizon_minutes,
)
from training.independent_gates import independent_promotion_gates

MIN_TEST_SAMPLES = 100
MIN_AUC = 0.55
MAX_BRIER = 0.25
MAX_ECE = 0.10
MIN_IMPROVEMENT = 0.01
MIN_WALK_FORWARD_AUC = 0.52
ALGORITHMS = ("gradient_boosting", "random_forest", "logistic")
SLICE_MIN_SAMPLES = 25


def load_dataset(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path)
    meta_path = path.with_suffix("").with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    frame = frame.sort_values("signalTime").reset_index(drop=True)
    return frame, meta


def latest_dataset(directory: Path) -> Path:
    candidates = sorted(directory.glob("ds-*.csv.gz"))
    if not candidates:
        raise SystemExit(f"No datasets in {directory}; run training.build_dataset first.")
    return candidates[-1]


def make_estimator(kind: str, seed: int):
    if kind == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
            class_weight="balanced_subsample",
        )
    if kind == "logistic":
        return LogisticRegression(max_iter=2000, random_state=seed, class_weight="balanced")
    return GradientBoostingClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.9,
        random_state=seed,
    )


def fit_estimator(kind: str, seed: int, X: np.ndarray, y: np.ndarray):
    estimator = make_estimator(kind, seed)
    if kind == "logistic":
        estimator.fit(X, y)
    else:
        estimator.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return estimator


def select_on_validation(
    kinds: tuple[str, ...],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[str, dict[str, float | None], object]:
    scores: dict[str, float | None] = {}
    fitted: dict[str, object] = {}
    for kind in kinds:
        estimator = fit_estimator(kind, seed, X_train, y_train)
        metrics = classification_metrics(y_val, estimator.predict_proba(X_val)[:, 1])
        auc = metrics.get("rocAuc")
        scores[kind] = float(auc) if isinstance(auc, float) else None
        fitted[kind] = estimator
    usable = {kind: score for kind, score in scores.items() if score is not None}
    if not usable:
        raise SystemExit(
            "No algorithm could be scored on the validation block (single class?); refusing to fall back to the test block."
        )
    chosen = max(usable, key=lambda kind: usable[kind])
    return chosen, scores, fitted[chosen]


def flat_metrics(metrics: dict) -> dict[str, float | str | None]:
    allowed = {
        "samples",
        "positives",
        "baseRate",
        "threshold",
        "rocAuc",
        "brier",
        "logLoss",
        "accuracy",
        "balancedAccuracy",
        "precision",
        "recall",
        "f1",
        "note",
    }
    flat = {key: value for key, value in metrics.items() if key in allowed}
    # The registry evidence schema admits primitives only, so the confusion
    # matrix is flattened into four counts rather than passed as a nested dict.
    matrix = metrics.get("confusionMatrix")
    if isinstance(matrix, dict):
        for key, name in (
            ("tn", "confusionTn"),
            ("fp", "confusionFp"),
            ("fn", "confusionFn"),
            ("tp", "confusionTp"),
        ):
            value = matrix.get(key)
            if isinstance(value, (int, float)):
                flat[name] = value
    return flat


def slice_diagnostics(
    frame: pd.DataFrame,
    y: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    index: np.ndarray,
    column: str,
) -> dict[str, dict[str, object]]:
    if column not in frame.columns:
        return {}
    values = frame[column].astype(str).to_numpy()
    in_test = np.zeros(len(frame), dtype=bool)
    in_test[index] = True
    slices: dict[str, dict[str, object]] = {}
    for value in sorted(set(values[in_test])):
        selected = in_test & (values == value)
        samples = int(selected.sum())
        if samples == 0:
            continue
        entry: dict[str, object] = {
            "samples": samples,
            "positives": int(y[selected].sum()),
            "baseRate": round(float(y[selected].mean()), 4),
            "raw": flat_metrics(classification_metrics(y[selected], raw[selected])),
            "calibrated": flat_metrics(classification_metrics(y[selected], calibrated[selected])),
        }
        if samples < SLICE_MIN_SAMPLES:
            entry["note"] = f"fewer than {SLICE_MIN_SAMPLES} samples; AUC is unstable"
        slices[value] = entry
    return slices


def review_blockers(
    frame: pd.DataFrame,
    test_idx: np.ndarray,
    metrics: dict,
    diagnostics: dict,
    timeframes: list[str],
) -> dict[str, object]:
    """Reasons a reviewer should not promote even when the coded gates pass.

    The coded gates are unchanged; these are additional, reported checks that
    compare the model with a no-skill predictor and look for fragile slices.
    """
    base_rate = float(frame["label"].iloc[test_idx].mean())
    no_skill = round(base_rate * (1.0 - base_rate), 4)
    blockers: list[str] = []
    brier = metrics.get("brier")
    if isinstance(brier, float) and brier >= no_skill:
        blockers.append(
            f"calibrated Brier {brier} is not better than the no-skill base-rate Brier {no_skill}"
        )
    for column in ("byTimeframe", "byPair"):
        for name, entry in diagnostics.get(column, {}).items():
            if entry.get("samples", 0) < SLICE_MIN_SAMPLES:
                continue
            auc = entry.get("calibrated", {}).get("rocAuc")
            if isinstance(auc, float) and auc < 0.55:
                blockers.append(f"{column[2:].lower()} slice {name} has test AUC {auc}")
    if "timeframe" in frame.columns:
        seen = set(frame["timeframe"].iloc[test_idx].astype(str))
        missing = [timeframe for timeframe in timeframes if timeframe not in seen]
        if missing:
            blockers.append(
                f"test window has no {', '.join(missing)} samples, so those horizons are untested"
            )
    return {"noSkillBrier": no_skill, "blockers": blockers}


def decision_reason(gates_passed: bool, blockers: list[str]) -> str:
    if not gates_passed:
        return "One or more coded gates failed; the model cannot be promoted."
    if blockers:
        return (
            "All coded gates passed, but review blockers remain; promotion requires "
            "an explicit --promote after those are resolved."
        )
    return "All coded gates passed; promotion requires an explicit --promote after review."


def promotion_gates(
    *,
    metrics: dict,
    calibration: dict,
    baseline: dict,
    walk_forward: dict,
    selective: dict,
    auc_interval: dict,
    stability: dict,
    diagnostics: dict,
    test_samples: int,
    min_samples: int,
    active_auc: float | None,
    activation_supported: bool,
) -> dict[str, bool]:
    """Section 12 gate vector for a technique candidate.

    ``independent_promotion_gates`` is family-neutral: it reads a metric,
    calibration, baseline, walk-forward, selective and slice record. The
    technique family adds the incumbent comparison and ties activation
    support to whether the artifact is servable by the live inference path.
    """
    gates = independent_promotion_gates(
        metrics=metrics,
        calibration=calibration,
        baseline=baseline,
        walk_forward=walk_forward,
        selective=selective,
        auc_interval=auc_interval,
        stability=stability,
        test_samples=test_samples,
        min_samples=min_samples,
        diagnostics=diagnostics,
        activation_supported=activation_supported,
        thresholds={
            "minTestSamples": MIN_TEST_SAMPLES,
            "minAuc": MIN_AUC,
            "maxBrier": MAX_BRIER,
            "maxEce": MAX_ECE,
            "minWalkForwardAuc": MIN_WALK_FORWARD_AUC,
            "baselineTolerance": MIN_IMPROVEMENT,
        },
    )
    auc = metrics.get("rocAuc")
    gates["beatsActive"] = isinstance(auc, float) and (
        active_auc is None or auc >= active_auc + MIN_IMPROVEMENT
    )
    gates["all"] = all(value for key, value in gates.items() if key != "all")
    return gates


def run(
    dataset_path: Path,
    *,
    model_type: str = "gradient_boosting",
    select: bool = False,
    timeframes_filter: list[str] | None = None,
    horizon: int | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Train, evaluate and register a technique candidate.

    Returns the same evidence the CLI prints; it never activates a model.
    """
    settings = get_settings()
    horizon_bars = settings.train_horizon_bars if horizon is None else horizon
    path = dataset_path
    frame, meta = load_dataset(path)
    require_validated_dataset(meta, expected_feature_schema=FEATURE_SCHEMA_VERSION, path=path)
    if timeframes_filter:
        frame = frame.loc[
            frame["timeframe"].astype(str).isin(timeframes_filter)
        ].reset_index(drop=True)
        if frame.empty:
            raise SystemExit(f"No samples for timeframes {timeframes_filter}.")
    missing = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing:
        raise SystemExit(f"Dataset is missing features {missing}; rebuild it with the current feature schema.")
    if len(frame) < settings.train_min_samples:
        raise SystemExit(f"Dataset has {len(frame)} samples, below the minimum {settings.train_min_samples}.")

    feature_frame = frame[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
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
    timeframes = sorted(frame["timeframe"].unique().tolist()) if "timeframe" in frame else []

    splits = time_aware_split(frame, horizon_bars=horizon_bars)
    train_idx, validation_idx, test_idx = splits.train, splits.validation, splits.test
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[validation_idx], y[validation_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    selection: dict[str, object] = {"selectedOn": "validation", "candidateAuc": {}, "selected": model_type}
    if select:
        chosen, scores, estimator = select_on_validation(ALGORITHMS, X_train, y_train, X_val, y_val, seed)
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

    # The decision threshold is chosen on validation data and applied once to
    # the test window, so every selective metric below stays out of sample.
    threshold_selection = select_threshold(y_val, calibrated_val)
    decision_threshold = float(threshold_selection["threshold"])
    selective_test = selective_metrics(y_test, calibrated_test, decision_threshold)
    threshold_sweep_test = threshold_sweep(y_test, calibrated_test)
    auc_interval = bootstrap_auc_interval(y_test, calibrated_test, seed=seed)
    stability = fold_stability(walk_forward["folds"])
    skill = brier_skill_score(metrics.get("brier"), metrics.get("baseRate"))

    active_version = registry.active_version()
    active_entry = registry.find_model(active_version) if active_version else None
    active_auc = None
    if active_entry:
        value = active_entry.get("metrics", {}).get("rocAuc")
        active_auc = float(value) if isinstance(value, (int, float)) else None

    version = f"model-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    artifact_dir = settings.artifact_dir / "models"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{version}.joblib"
    split_meta = splits.metadata(frame)
    single_timeframe = len(timeframes) == 1
    diagnostics = {
        "byTimeframe": slice_diagnostics(frame, y, raw_all, calibrated_all, test_idx, "timeframe"),
        "byPair": slice_diagnostics(frame, y, raw_all, calibrated_all, test_idx, "pair"),
    }
    review = review_blockers(frame, test_idx, metrics, diagnostics, timeframes)
    # A pooled multi-timeframe artifact cannot be served: the live path needs a
    # single timeframe and a positive horizon, so activation support is false.
    activation_supported = single_timeframe and horizon_bars > 0
    gates = promotion_gates(
        metrics=metrics,
        calibration=calibration,
        baseline=baseline_metrics,
        walk_forward=walk_forward,
        selective=selective_test,
        auc_interval=auc_interval,
        stability=stability,
        diagnostics=diagnostics,
        test_samples=int(test_idx.size),
        min_samples=settings.train_min_samples,
        active_auc=active_auc,
        activation_supported=activation_supported,
    )
    artifact_metrics = {
        **flat_metrics(metrics),
        "rawRocAuc": raw_metrics.get("rocAuc"),
        "rawBrier": raw_metrics.get("brier"),
        "noSkillBrier": review["noSkillBrier"],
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
        "brierSkill": skill,
        "thresholdSelection": {
            key: value for key, value in threshold_selection.items() if key != "sweep"
        },
        "selective": selective_test,
        "thresholdSweep": threshold_sweep_test,
        "slices": diagnostics,
        "reviewBlockers": review["blockers"],
    }
    artifact = {
        "model": estimator,
        "calibrator": calibrator,
        "feature_names": FEATURE_NAMES,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "version": version,
        "algorithm": model_type,
        "horizon_bars": horizon_bars,
        "timeframes": timeframes,
        # A pooled model has no single bar length, so its horizon in minutes is
        # not well defined; inference refuses mixed-timeframe artifacts.
        "timeframe_minutes": int(_minutes(timeframes[0])) if single_timeframe else 0,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "metrics": artifact_metrics,
        "dataset_version": meta.get("version", path.stem),
        "dataset_checksum": dataset_checksum(path),
        "splits": split_meta,
        "algorithmSelection": selection,
        "promotionGates": gates,
    }
    joblib.dump(artifact, artifact_path)

    # Provenance is attached to every stored evaluation, so the backend can tie
    # a metric set to the candidate, dataset, feature schema and evaluation
    # definition that produced it — not just to when it was synced.
    evaluated_at = datetime.now(timezone.utc).isoformat()
    dataset_version = meta.get("version", path.stem)

    def evaluation_metrics(payload: dict) -> dict[str, object]:
        return {
            **payload,
            "evaluationVersion": EVALUATION_VERSION,
            "evaluatedAt": evaluated_at,
            "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
            "datasetVersion": dataset_version,
            "modelVersion": version,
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
                    # Registry evaluation metrics must stay primitive: the
                    # engine response schema rejects nested values, so the
                    # selective record is flattened here.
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

    report = {
        "model": version,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "version": meta.get("version", path.stem),
            "checksum": artifact["dataset_checksum"],
            "sampleCount": int(meta.get("sampleCount", len(frame))),
            "usedSampleCount": int(len(frame)),
            "timeframes": timeframes,
            "pairs": sorted(frame["pair"].unique().tolist()) if "pair" in frame else [],
            "windowStart": timestamps[0],
            "windowEnd": timestamps[-1],
            "horizonMinutes": sorted(timeframe_horizon_minutes(frame, horizon_bars).unique().tolist()),
            "labelCounts": {str(key): int(value) for key, value in frame["label"].value_counts().items()},
            "labelOverlapBars": (meta.get("sampling") or {}).get("labelOverlapBars"),
            "duplicateSignalTimes": int(len(frame) - frame["signalTime"].nunique()),
            "composition": meta.get("composition"),
            "featureAudit": meta.get("featureAudit"),
            "sourceSeries": meta.get("sourceSeries"),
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
        "decision": {
            "promoted": False,
            "gatesAllPassed": bool(gates["all"]),
            "reviewBlockers": review["blockers"],
            "reason": decision_reason(bool(gates["all"]), review["blockers"]),
            "activeVersionBefore": active_version,
        },
        "note": "Metrics describe historical out-of-sample behaviour only; they are not a promise of future results.",
    }

    methods = timeframes
    trained_at = artifact["trained_at"]
    # The registry is consumed by the Node backend, whose contract only allows
    # primitive metric values. Nested diagnostics stay in the artifact/report.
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
    }
    registry.upsert_model(
        {
            "version": version,
            "algorithm": model_type,
            "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
            "artifactPath": f"models/{artifact_path.name}",
            "trainedAt": trained_at,
            "trainingWindowStart": split_meta["train"]["start"],
            "trainingWindowEnd": split_meta["validation"]["end"],
            "sampleCount": int(len(frame)),
            "metrics": registry_metrics,
            "datasetVersion": meta.get("version", path.stem),
            "evaluations": evaluations,
            "timeframes": methods,
            "promotionGates": gates,
        }
    )

    reports_dir = settings.artifact_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"eval-{version}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    return {
        "version": version,
        "dataset": meta.get("version"),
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
        "review": review,
        "report": str(report_path),
        "reportPath": report_path,
        "reportPayload": report,
        "activeVersionBefore": active_version,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train and evaluate a candidate model")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--model-type", choices=list(ALGORITHMS), default="gradient_boosting")
    parser.add_argument(
        "--select-on-validation",
        action="store_true",
        help="Fit every algorithm and choose the one with the best validation AUC (the test block is not used)",
    )
    parser.add_argument("--timeframe", nargs="*", default=None, help="Restrict training to these timeframes")
    parser.add_argument("--horizon", type=int, default=settings.train_horizon_bars)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--promote", action="store_true", help="Activate the model if all promotion gates pass")
    args = parser.parse_args()

    path = args.dataset or latest_dataset(settings.artifact_dir / "datasets")
    result = run(
        path,
        model_type=args.model_type,
        select=args.select_on_validation,
        timeframes_filter=args.timeframe,
        horizon=args.horizon,
        seed=args.seed,
    )
    gates = result["gates"]
    review = result["review"]
    version = str(result["version"])
    report = result["reportPayload"]
    report_path = result["reportPath"]

    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in {"reportPath", "reportPayload"}},
            indent=2,
            default=str,
        )
    )

    if args.promote:
        if not gates["all"]:
            print("Promotion refused: one or more gates failed. The model remains a candidate.")
            return
        if review["blockers"]:
            print("Promotion refused: review blockers remain.")
            for blocker in review["blockers"]:
                print(f"  - {blocker}")
            return
        registry.set_active(version)
        report["decision"] = {"promoted": True, "reason": "All gates passed; --promote requested.", "activeVersionAfter": version}
        report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"Promoted {version} to active. Restart or reload the AI engine to serve it.")
    else:
        print("Registered as a candidate. Re-run with --promote (or use the internal activate endpoint) after review.")


def _minutes(timeframe: str) -> int:
    return {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}.get(timeframe, 60)


if __name__ == "__main__":
    main()
