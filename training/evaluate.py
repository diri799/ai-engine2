"""Re-evaluate a registered model on a dataset.

This script never claims the model "learned" or is profitable. It prints
out-of-sample classification and calibration metrics and appends fresh
evaluation records to the registry so promotions are auditable.

Usage:
    ./.venv/bin/python -m training.evaluate --model model-20261028... \
        --dataset artifacts/datasets/ds-....csv.gz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from app.config import get_settings
from app.evaluation.metrics import classification_metrics
from app.models import registry
from app.models.calibration import calibration_report
from training.common import dataset_checksum
from training.train import flat_metrics, load_dataset, latest_dataset, time_aware_split


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate a registered model")
    parser.add_argument("--model", default=None, help="Model version; defaults to the active model")
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()

    version = args.model or registry.active_version()
    if not version:
        raise SystemExit("No model specified and no active model registered.")
    entry = registry.find_model(version)
    if entry is None:
        raise SystemExit(f"Model {version} is not registered.")

    artifact_path = Path(str(entry["artifactPath"]))
    if not artifact_path.is_absolute():
        artifact_path = settings.artifact_dir / artifact_path
    artifact = joblib.load(artifact_path)

    dataset_path = args.dataset or latest_dataset(settings.artifact_dir / "datasets")
    frame, meta = load_dataset(dataset_path)
    expected = artifact.get("feature_names", [])
    missing = [name for name in expected if name not in frame.columns]
    if missing:
        raise SystemExit(f"Dataset is missing model features {missing}.")

    X = frame[expected].fillna(0.0).to_numpy(dtype=float)
    y = frame["label"].astype(int).to_numpy()
    timestamps = frame["signalTime"].astype(str).tolist()
    horizon = int(artifact.get("horizon_bars", settings.train_horizon_bars))
    splits = time_aware_split(frame, horizon_bars=horizon)
    test_index = splits.test
    test_start, test_end = int(test_index[0]), int(test_index[-1]) + 1

    raw = artifact["model"].predict_proba(X[test_index])[:, 1]
    calibrator = artifact.get("calibrator")
    probabilities = calibrator.predict(raw) if calibrator is not None else raw
    metrics = classification_metrics(y[test_index], probabilities)
    calibration = calibration_report(y[test_index], probabilities)

    evaluation = {
        "kind": "OUT_OF_SAMPLE",
        "windowStart": timestamps[test_start],
        "windowEnd": timestamps[test_end - 1],
        "sampleSize": int(test_index.size),
        "metrics": flat_metrics(metrics),
    }
    registry.upsert_model(
        {
            "version": version,
            "algorithm": entry.get("algorithm"),
            "featureSchemaVersion": entry.get("featureSchemaVersion"),
            "artifactPath": entry.get("artifactPath"),
            "trainedAt": entry.get("trainedAt"),
            "trainingWindowStart": entry.get("trainingWindowStart"),
            "trainingWindowEnd": entry.get("trainingWindowEnd"),
            "sampleCount": entry.get("sampleCount"),
            "metrics": {
                **entry.get("metrics", {}),
                **flat_metrics(metrics),
                "expectedCalibrationError": calibration.get("expectedCalibrationError"),
            },
            "datasetVersion": meta.get("version", dataset_path.stem),
            "datasetChecksum": dataset_checksum(dataset_path),
            "evaluations": [*entry.get("evaluations", []), evaluation],
        }
    )
    print(
        json.dumps(
            {
                "model": version,
                "dataset": meta.get("version", dataset_path.stem),
                "outOfSample": metrics,
                "calibration": calibration,
                "note": "Metrics describe historical out-of-sample behaviour only; they are not a promise of future results.",
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
