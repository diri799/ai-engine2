"""Train a candidate probability model with chronological evaluation.

Promotion policy (documented and enforced in code):

    A candidate is promoted only when ALL of the following hold:
      * at least MIN_TEST_SAMPLES out-of-sample samples;
      * out-of-sample ROC AUC >= 0.55 (calibrated probabilities);
      * out-of-sample Brier score <= 0.25;
      * expected calibration error <= 0.10;
      * out-of-sample AUC is not worse than the logistic baseline (-0.01);
      * out-of-sample AUC beats the currently active model by >= 0.01;
      * walk-forward mean AUC >= 0.52.

    Additional review gates (also enforced before ``--promote`` activates a
    model, because a passing AUC can coexist with a useless probability):
      * calibrated Brier is better than the no-skill base-rate Brier;
      * every tested pair/timeframe slice with >= SLICE_MIN_SAMPLES has AUC >= 0.55;
      * every trained timeframe appears in the test window.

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
from dataclasses import dataclass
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
from app.evaluation.walk_forward import evaluate as walk_forward_evaluate
from app.features.feature_builder import FEATURE_NAMES
from app.models import registry
from app.models.calibration import calibration_report, fit_calibrator
from training.common import dataset_checksum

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


def timeframe_horizon_minutes(frame: pd.DataFrame, horizon_bars: int) -> pd.Series:
    if "horizonMinutes" in frame.columns:
        return frame["horizonMinutes"].astype(float).reset_index(drop=True)
    if "timeframe" in frame.columns:
        return frame["timeframe"].map(_minutes).astype(float) * horizon_bars
    return pd.Series([float(horizon_bars * 60)] * len(frame))


@dataclass
class SplitMasks:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_cut: int
    validation_cut: int
    signal_times: np.ndarray
    label_ends: np.ndarray

    def metadata(self, frame: pd.DataFrame) -> dict[str, object]:
        times = frame["signalTime"].astype(str).tolist()

        def window(index: np.ndarray) -> dict[str, object]:
            if index.size == 0:
                return {"samples": 0, "start": None, "end": None}
            return {
                "samples": int(index.size),
                "start": times[int(index[0])],
                "end": times[int(index[-1])],
            }

        embargoed = int(
            np.count_nonzero(
                (np.arange(len(frame)) < self.train_cut)
                & (self.label_ends > self.signal_times[self.train_cut])
            )
        )
        return {
            "train": window(self.train),
            "validation": window(self.validation),
            "test": window(self.test),
            "boundaries": {
                "trainEnd": times[self.train_cut],
                "validationEnd": times[self.validation_cut],
            },
            "embargo": {
                "scheme": "timestamp",
                "droppedTrainSamples": embargoed,
                "note": "Training samples whose label resolves at or after the next boundary are excluded.",
            },
        }


def time_aware_split(
    frame: pd.DataFrame,
    horizon_bars: int,
    train_fraction: float = 0.65,
    validation_fraction: float = 0.15,
) -> SplitMasks:
    n = len(frame)
    if n < 30:
        raise SystemExit(f"Dataset has {n} samples; at least 30 are needed to split chronologically.")
    train_cut = max(1, int(n * train_fraction))
    validation_cut = min(train_cut + max(1, int(n * validation_fraction)), n - 1)
    if train_cut >= n - 1:
        raise SystemExit("Dataset too small for a chronological train/validation/test split.")

    times = pd.to_datetime(frame["signalTime"], utc=True)
    minutes = timeframe_horizon_minutes(frame, horizon_bars)
    label_ends = times + pd.to_timedelta(minutes, unit="m")
    boundary_1 = times.iloc[train_cut]
    boundary_2 = times.iloc[validation_cut]

    train_mask = (times < boundary_1) & (label_ends <= boundary_1)
    validation_mask = (times >= boundary_1) & (times < boundary_2) & (label_ends <= boundary_2)
    test_mask = times >= boundary_2
    splits = SplitMasks(
        train=np.flatnonzero(train_mask.to_numpy()),
        validation=np.flatnonzero(validation_mask.to_numpy()),
        test=np.flatnonzero(test_mask.to_numpy()),
        train_cut=train_cut,
        validation_cut=validation_cut,
        signal_times=times.astype("int64").to_numpy(),
        label_ends=label_ends.astype("int64").to_numpy(),
    )
    if splits.validation.size == 0:
        raise SystemExit("Validation split is empty after the horizon-aware embargo.")
    if splits.test.size == 0:
        raise SystemExit("Test split is empty; collect more recent data or reduce the horizon.")
    return splits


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
        "precision",
        "recall",
        "f1",
        "note",
    }
    return {key: value for key, value in metrics.items() if key in allowed}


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
    metrics: dict,
    calibration: dict,
    baseline: dict,
    walk_forward: dict,
    active_auc: float | None,
    test_samples: int,
    min_samples: int,
) -> dict[str, bool | str]:
    auc = metrics.get("rocAuc")
    brier = metrics.get("brier")
    ece = calibration.get("expectedCalibrationError")
    wf_auc = walk_forward.get("aggregate", {}).get("meanAuc")
    baseline_auc = baseline.get("rocAuc")
    gates: dict[str, bool | str] = {
        "enoughSamples": test_samples >= max(min_samples, MIN_TEST_SAMPLES),
        "auc": isinstance(auc, float) and auc >= MIN_AUC,
        "brier": isinstance(brier, float) and brier <= MAX_BRIER,
        "calibration": isinstance(ece, float) and ece <= MAX_ECE,
        "beatsBaseline": isinstance(auc, float)
        and isinstance(baseline_auc, float)
        and auc >= baseline_auc - 0.01,
        "beatsActive": isinstance(auc, float)
        and (active_auc is None or auc >= active_auc + MIN_IMPROVEMENT),
        "walkForward": isinstance(wf_auc, float) and wf_auc >= MIN_WALK_FORWARD_AUC,
    }
    gates["all"] = all(bool(value) for key, value in gates.items() if key != "all")
    return gates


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
    frame, meta = load_dataset(path)
    require_validated_dataset(meta, expected_feature_schema=FEATURE_SCHEMA_VERSION, path=path)
    if args.timeframe:
        frame = frame.loc[frame["timeframe"].astype(str).isin(args.timeframe)].reset_index(drop=True)
        if frame.empty:
            raise SystemExit(f"No samples for timeframes {args.timeframe}.")
    missing = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing:
        raise SystemExit(f"Dataset is missing features {missing}; rebuild it with the current feature schema.")
    if len(frame) < settings.train_min_samples:
        raise SystemExit(f"Dataset has {len(frame)} samples, below the minimum {settings.train_min_samples}.")

    X = frame[FEATURE_NAMES].fillna(0.0).to_numpy(dtype=float)
    y = frame["label"].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise SystemExit("Dataset contains a single class; a model cannot be trained or evaluated.")
    timestamps = frame["signalTime"].astype(str).tolist()
    timeframes = sorted(frame["timeframe"].unique().tolist()) if "timeframe" in frame else []

    splits = time_aware_split(frame, horizon_bars=args.horizon)
    train_idx, validation_idx, test_idx = splits.train, splits.validation, splits.test
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[validation_idx], y[validation_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    selection: dict[str, object] = {"selectedOn": "validation", "candidateAuc": {}, "selected": args.model_type}
    if args.select_on_validation:
        chosen, scores, estimator = select_on_validation(ALGORITHMS, X_train, y_train, X_val, y_val, args.seed)
        selection = {"selectedOn": "validation", "candidateAuc": scores, "selected": chosen}
        model_type = chosen
    else:
        model_type = args.model_type
        estimator = fit_estimator(model_type, args.seed, X_train, y_train)

    raw_val = estimator.predict_proba(X_val)[:, 1]
    calibrator = fit_calibrator(y_val, raw_val)
    raw_all = estimator.predict_proba(X)[:, 1]
    calibrated_all = calibrator.predict(raw_all)
    raw_test = raw_all[test_idx]
    calibrated_test = calibrated_all[test_idx]
    raw_metrics = classification_metrics(y_test, raw_test)
    metrics = classification_metrics(y_test, calibrated_test)
    calibration = calibration_report(y_test, calibrated_test)

    baseline = make_estimator("logistic", args.seed).fit(X_train, y_train)
    baseline_metrics = classification_metrics(y_test, baseline.predict_proba(X_test)[:, 1])

    walk_forward = walk_forward_evaluate(
        X,
        y,
        model_factory=lambda: make_estimator(model_type, args.seed),
        timestamps=timestamps,
        n_folds=4,
        signal_times=splits.signal_times,
        label_ends=splits.label_ends,
    )

    active_version = registry.active_version()
    active_entry = registry.find_model(active_version) if active_version else None
    active_auc = None
    if active_entry:
        value = active_entry.get("metrics", {}).get("rocAuc")
        active_auc = float(value) if isinstance(value, (int, float)) else None

    gates = promotion_gates(
        metrics,
        calibration,
        baseline_metrics,
        walk_forward,
        active_auc,
        int(test_idx.size),
        settings.train_min_samples,
    )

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
        "horizonBars": args.horizon,
        "calibration": calibration,
        "baseline": flat_metrics(baseline_metrics),
        "walkForward": walk_forward.get("aggregate", {}),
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
        "horizon_bars": args.horizon,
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

    evaluations = [
        {
            "kind": "OUT_OF_SAMPLE",
            "windowStart": timestamps[int(test_idx[0])],
            "windowEnd": timestamps[int(test_idx[-1])],
            "sampleSize": int(test_idx.size),
            "metrics": flat_metrics(metrics),
        },
        {
            "kind": "BASELINE",
            "windowStart": timestamps[int(test_idx[0])],
            "windowEnd": timestamps[int(test_idx[-1])],
            "sampleSize": int(test_idx.size),
            "metrics": flat_metrics(baseline_metrics),
        },
    ]
    for fold in walk_forward["folds"]:
        evaluations.append(
            {
                "kind": "WALK_FORWARD",
                "windowStart": fold.get("windowStart"),
                "windowEnd": fold.get("windowEnd"),
                "sampleSize": fold.get("testSamples", 0),
                "metrics": flat_metrics(fold.get("metrics", {})),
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
            "horizonMinutes": sorted(timeframe_horizon_minutes(frame, args.horizon).unique().tolist()),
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
        "horizonBars": args.horizon,
        "baselineAuc": baseline_metrics.get("rocAuc"),
        "walkForwardAuc": walk_forward.get("aggregate", {}).get("meanAuc"),
        "selectedAlgorithm": model_type,
        "noSkillBrier": review["noSkillBrier"],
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

    print(
        json.dumps(
            {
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
                "gates": gates,
                "review": review,
                "report": str(report_path),
            },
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
