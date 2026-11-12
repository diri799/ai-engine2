"""Technique trainer contract: register a candidate, never activate, refuse gaps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.data.schemas import ModelRegistryResponse
from app.evaluation.dataset_quality import assess_dataset_quality
from app.features.feature_builder import FEATURE_NAMES
from app.models import registry
from training import train as technique_train
from training.common import dataset_checksum

START = pd.Timestamp("2026-01-05T00:00:00+00:00")
DUPLICATE_KEYS = ("pair", "timeframe", "signalTime", "setupType", "direction", "entryType")


@pytest.fixture
def artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    get_settings.cache_clear()
    yield target
    get_settings.cache_clear()


def _rows(samples: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index in range(samples):
        label = 1 if (index * 37) % 100 < 50 else 0
        row: dict[str, object] = {
            "pair": "EUR/USD",
            "timeframe": "1h",
            "signalTime": (START + pd.Timedelta(hours=index)).isoformat(),
            "setupType": "bos_continuation",
            "direction": "BUY",
            "entryType": "market",
            "label": label,
        }
        for position, feature in enumerate(FEATURE_NAMES):
            if feature == "rsi_centered":
                row[feature] = 0.01 if label else -0.01
            else:
                row[feature] = ((index * 31 + position * 17) % 97) / 97.0 - 0.5
        rows.append(row)
    return pd.DataFrame(rows)


def _dataset(root: Path, *, samples: int = 400, name: str = "ds-fixture") -> Path:
    frame = _rows(samples)
    datasets = root / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    path = datasets / f"{name}.csv.gz"
    frame.to_csv(path, index=False)

    label_counts = {str(key): int(value) for key, value in frame["label"].value_counts().items()}
    exclusions = {"total": 0, "byReason": {"fixture_filtered": 0}}
    quality = assess_dataset_quality(
        frame,
        feature_names=FEATURE_NAMES,
        dataset_feature_schema=FEATURE_SCHEMA_VERSION,
        served_feature_schema=FEATURE_SCHEMA_VERSION,
        label_counts=label_counts,
        exclusions=exclusions,
        min_samples=60,
        min_decisive=60,
        duplicate_keys=DUPLICATE_KEYS,
    )
    assert quality["status"] == "PASS"
    _write_meta(path, frame, quality)
    return path


def _write_meta(path: Path, frame: pd.DataFrame, quality: dict) -> None:
    path.with_suffix("").with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "version": path.name.split(".")[0],
                "modelFamily": "technique",
                "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
                "sampleCount": len(frame),
                "decisiveCount": quality.get("decisiveCount"),
                "labelCounts": {
                    str(key): int(value) for key, value in frame["label"].value_counts().items()
                },
                "checksum": dataset_checksum(path),
                "exclusions": {"total": 0, "byReason": {"fixture_filtered": 0}},
                "qualityChecks": quality,
            }
        ),
        encoding="utf-8",
    )


def _run_cli(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--dataset", str(path), "--model-type", "logistic", "--horizon", "12"],
    )
    technique_train.main()


def test_the_cli_registers_a_candidate_and_never_activates(
    artifact_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_cli(monkeypatch, _dataset(artifact_dir))

    models = registry.load()["models"]
    assert len(models) == 1
    entry = models[0]
    version = entry["version"]
    assert version.startswith("model-")
    assert entry["featureSchemaVersion"] == FEATURE_SCHEMA_VERSION
    assert entry["sampleCount"] == 400
    assert entry["datasetVersion"] == "ds-fixture"
    kinds = {evaluation["kind"] for evaluation in entry["evaluations"]}
    assert {"OUT_OF_SAMPLE", "BASELINE", "WALK_FORWARD"} <= kinds
    assert "all" in entry["promotionGates"]
    assert entry["metrics"]["trainSamples"] > 0
    assert entry["metrics"]["testSamples"] > 0

    # Every stored evaluation is tied to the candidate, dataset, feature schema
    # and evaluation definition that produced it.
    for record in entry["evaluations"]:
        metrics = record["metrics"]
        assert metrics["evaluationVersion"] == "model-eval-v1"
        assert metrics["modelVersion"] == version
        assert metrics["datasetVersion"] == "ds-fixture"
        assert metrics["featureSchemaVersion"] == FEATURE_SCHEMA_VERSION
        assert metrics["evaluatedAt"]

    assert registry.active_version() is None
    assert registry.latest_history() == []

    artifact = joblib.load(artifact_dir / "models" / f"{version}.joblib")
    assert artifact["feature_names"] == list(FEATURE_NAMES)
    assert artifact["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert artifact["version"] == version
    assert artifact["dataset_version"] == "ds-fixture"
    assert artifact["metrics"]["testSamples"] > 0


def test_evaluation_covers_every_required_metric(artifact_dir: Path) -> None:
    result = technique_train.run(_dataset(artifact_dir), model_type="logistic", horizon=12)

    entry = registry.load()["models"][0]
    registered = entry["metrics"]
    gates = entry["promotionGates"]
    # The technique candidate carries the same Section 12 gate vector the
    # registry enforces at activation time, plus the incumbent comparison.
    assert set(registry.required_gates(entry)) <= set(gates)
    assert gates["beatsActive"] in (True, False)
    assert gates["activationSupported"] is True
    assert gates["all"] == all(value for key, value in gates.items() if key != "all")
    for key in (
        "rocAuc",
        "samples",
        "baseRate",
        "brier",
        "brierSkill",
        "expectedCalibrationError",
        "precision",
        "baselineAuc",
        "walkForwardAuc",
        "walkForwardStableFolds",
        "aucLower",
        "decisionThreshold",
        "selectivePrecision",
        "selectiveCoverage",
    ):
        assert key in registered, key

    artifact = joblib.load(artifact_dir / "models" / f"{entry['version']}.joblib")
    evaluation = artifact["metrics"]
    interval = evaluation["aucInterval"]
    assert interval["resamples"] > 0
    assert 0.0 <= interval["lower"] <= interval["upper"] <= 1.0
    assert evaluation["selective"]["threshold"] == evaluation["thresholdSelection"]["threshold"]
    assert evaluation["thresholdSelection"]["selectedOn"] == "validation"
    assert len(evaluation["thresholdSweep"]) > 0
    assert evaluation["brierSkill"] is not None
    assert evaluation["walkForward"]["folds"] == evaluation["walkForwardStability"]["foldsTotal"]
    assert evaluation["walkForwardStability"]["foldsAboveChance"] >= 0
    assert evaluation["baseline"]["rocAuc"] is not None
    assert set(evaluation["slices"]) == {"byTimeframe", "byPair"}
    assert "1h" in evaluation["slices"]["byTimeframe"]
    assert "EUR/USD" in evaluation["slices"]["byPair"]

    payload = result["reportPayload"]
    assert payload["decision"]["promoted"] is False
    assert payload["evaluation"]["evaluationVersion"] == "model-eval-v1"
    assert payload["evaluation"]["evaluatedAt"]
    assert payload["evaluation"]["selective"]["threshold"] == evaluation["selective"]["threshold"]
    assert payload["metrics"]["walkForward"]["aggregate"]["folds"] >= 3


def test_registry_response_accepts_the_stored_evaluation_records(artifact_dir: Path) -> None:
    technique_train.run(_dataset(artifact_dir), model_type="logistic", horizon=12)

    # The endpoint serialises the registry through this model; nested metric
    # values would make the whole registry unreadable, so it must parse.
    response = ModelRegistryResponse(**registry.snapshot())
    assert response.activeVersion is None
    entry = response.models[0]
    assert {evaluation.kind for evaluation in entry.evaluations} >= {
        "OUT_OF_SAMPLE",
        "BASELINE",
        "WALK_FORWARD",
    }
    for evaluation in entry.evaluations:
        for value in evaluation.metrics.values():
            assert value is None or isinstance(value, (int, float, str))


def _tampered(path: Path, column: str, value: float) -> None:
    frame = pd.read_csv(path)
    frame.loc[3, column] = value
    frame.to_csv(path, index=False)
    # A stale-but-"passing" quality record must not be enough: the trainer has
    # to check the values it is about to fit on.
    _write_meta(path, frame, {"status": "PASS", "checks": []})


def test_missing_feature_values_are_refused_not_zero_filled(
    artifact_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dataset(artifact_dir)
    _tampered(path, "rsi_centered", np.nan)

    with pytest.raises(SystemExit, match="missing feature values"):
        _run_cli(monkeypatch, path)

    assert registry.load()["models"] == []


def test_infinite_feature_values_are_refused(
    artifact_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _dataset(artifact_dir)
    _tampered(path, "rsi_centered", np.inf)

    with pytest.raises(SystemExit, match="infinite feature values"):
        _run_cli(monkeypatch, path)

    assert registry.load()["models"] == []
