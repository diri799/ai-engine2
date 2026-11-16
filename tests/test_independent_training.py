"""Tests for the independent training path.

Training must evaluate chronologically, register a candidate, and never change
the active model. The registry refuses to activate a candidate that failed its
promotion gates.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from app.config import get_settings
from app.data.schemas import ModelRegistryResponse
from app.evaluation.dataset_quality import assess_dataset_quality
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.models import registry
from training.common import dataset_checksum
from training.train_independent import ACTIVATION_BLOCK, run

START = pd.Timestamp("2026-01-05T00:00:00+00:00")


@pytest.fixture
def artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    get_settings.cache_clear()
    yield target
    get_settings.cache_clear()


def _dataset(
    root: Path,
    *,
    samples: int = 240,
    name: str = "dsi-fixture",
    model_family: str = "independent",
    feature_schema: str = FEATURE_SCHEMA,
    labels_all_one: bool = False,
) -> Path:
    rows: list[dict[str, object]] = []
    for index in range(samples):
        label = 1 if labels_all_one or (index * 37) % 100 < 50 else 0
        row: dict[str, object] = {
            "pair": "EUR/USD",
            "timeframe": "1h",
            "signalTime": (START + pd.Timedelta(hours=index)).isoformat(),
            "horizonBars": 12,
            "horizonMinutes": 720,
            "label": label,
        }
        for position, feature in enumerate(FEATURE_NAMES):
            # A learnable signal in ret_1 plus deterministic, bounded noise so
            # the estimator and the calibrator both see two classes.
            if feature == "ret_1":
                row[feature] = 0.01 if label else -0.01
            else:
                row[feature] = ((index * 31 + position * 17) % 97) / 97.0 - 0.5
        rows.append(row)

    datasets = root / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    path = datasets / f"{name}.csv.gz"
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)

    label_counts = {str(key): int(value) for key, value in frame["label"].value_counts().items()}
    exclusions = {"total": 0, "byReason": {"fixture_filtered": 0}}
    quality = assess_dataset_quality(
        frame,
        feature_names=FEATURE_NAMES,
        dataset_feature_schema=feature_schema,
        served_feature_schema=FEATURE_SCHEMA,
        label_counts=label_counts,
        exclusions=exclusions,
        min_samples=60,
        min_decisive=60,
        duplicate_keys=("pair", "timeframe", "signalTime"),
    )
    path.with_suffix("").with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "version": name,
                "modelFamily": model_family,
                "featureSchemaVersion": feature_schema,
                "sampleCount": samples,
                "decisiveCount": quality["decisiveCount"],
                "labelCounts": label_counts,
                "checksum": dataset_checksum(path),
                "exclusions": exclusions,
                "qualityChecks": quality,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_training_registers_a_servable_candidate_and_never_activates(
    artifact_dir: Path,
) -> None:
    path = _dataset(artifact_dir)

    result = run(path, model_type="logistic", horizon=12)

    version = result["version"]
    assert version.startswith("ind-model-")

    entry = registry.find_model(version)
    assert entry is not None
    assert entry["modelFamily"] == "independent"
    assert entry["predictionSource"] == "INDEPENDENT_AI"
    assert entry["featureSchemaVersion"] == FEATURE_SCHEMA
    # A single-timeframe artifact with horizon, calibrator and calibration
    # metrics is servable; promotion still requires the gated activation path.
    assert entry["activationBlocked"] is False
    assert entry["activationBlockedReason"] is None
    gates = entry["promotionGates"]
    assert "all" in gates
    assert gates["activationSupported"] is True
    # 240 samples leave only 48 test rows, below the 100-sample floor.
    assert gates["all"] is False
    assert entry["metrics"]["statisticalGatesPassed"] == bool(gates["all"])
    for key in ("brierSkill", "aucLower", "decisionThreshold", "selectivePrecision"):
        assert key in entry["metrics"]

    # Training must never change live behaviour.
    assert registry.active_version() is None
    assert registry.active_version("independent") is None

    assert result["decision"]["promoted"] is False
    assert result["decision"]["activationBlocked"] is False
    assert result["decision"]["activationSupported"] is True
    assert result["decision"]["statisticalGatesPassed"] is result["statisticalGatesPassed"]
    assert result["gates"]["all"] == entry["promotionGates"]["all"]
    assert result["evaluation"]["thresholdSelection"]["selectedOn"] == "validation"
    assert result["evaluation"]["selective"]["threshold"] == result["evaluation"]["decisionThreshold"]
    assert len(result["evaluation"]["thresholdSweep"]) > 0
    assert result["evaluation"]["aucInterval"]["lower"] is not None

    artifact = joblib.load(artifact_dir / "models" / f"{version}.joblib")
    assert artifact["feature_names"] == list(FEATURE_NAMES)
    assert artifact["feature_schema_version"] == FEATURE_SCHEMA
    assert artifact["model_family"] == "independent"
    assert artifact["activation_blocked"] is False
    assert artifact["promotionGates"]["activationSupported"] is True
    assert artifact["metrics"]["thresholdSelection"]["selectedOn"] == "validation"
    assert artifact["metrics"]["selective"]["selected"] == result["evaluation"]["selective"]["selected"]
    assert "thresholdSweep" in artifact["metrics"]
    assert "aucInterval" in artifact["metrics"]
    assert "walkForwardStability" in artifact["metrics"]

    # Each evaluation carries its own provenance so a metric set can be traced
    # to the candidate, dataset, schema and evaluation definition.
    for record in entry["evaluations"]:
        metrics = record["metrics"]
        assert metrics["evaluationVersion"] == "model-eval-v1"
        assert metrics["modelVersion"] == version
        assert metrics["datasetVersion"] == "dsi-fixture"
        assert metrics["featureSchemaVersion"] == FEATURE_SCHEMA
        assert metrics["evaluatedAt"]

    # The backend reads this exact registry payload; nested evaluation metrics
    # would break its validation for every model.
    response = ModelRegistryResponse(**registry.snapshot())
    assert {evaluation.kind for evaluation in response.models[0].evaluations} >= {
        "OUT_OF_SAMPLE",
        "BASELINE",
        "WALK_FORWARD",
    }

    report = Path(str(result["report"]))
    assert report.is_file()
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["modelFamily"] == "independent"
    assert payload["decision"]["promoted"] is False
    assert payload["decision"]["activationSupported"] is True
    assert payload["gates"]["activationSupported"] is True
    assert payload["evaluation"]["decisionThreshold"] == result["evaluation"]["decisionThreshold"]
    assert payload["evaluation"]["selective"]["precision"] == result["evaluation"]["selective"]["precision"]


def test_servable_candidate_reports_activation_supported(artifact_dir: Path) -> None:
    result = run(_dataset(artifact_dir), model_type="logistic", horizon=12)
    assert result["gates"]["activationSupported"] is True
    assert result["decision"]["activationBlocked"] is False
    assert result["decision"]["activationBlockedReason"] is None
    entry = registry.find_model(str(result["version"]))
    assert entry["activationBlocked"] is False
    # Servable does not mean activated: training never promotes.
    assert registry.active_version("independent") is None
    assert registry.latest_history() == []


def test_pooled_candidate_is_not_servable(artifact_dir: Path) -> None:
    single = _dataset(artifact_dir, samples=240, name="dsi-pool-a")
    other = _dataset(artifact_dir, samples=240, name="dsi-pool-b")
    frame = pd.concat([pd.read_csv(single), pd.read_csv(other)], ignore_index=True)
    frame["timeframe"] = ["1h"] * 240 + ["4h"] * 240
    datasets = artifact_dir / "datasets"
    pooled = datasets / "dsi-pooled.csv.gz"
    frame.to_csv(pooled, index=False)

    label_counts = {str(key): int(value) for key, value in frame["label"].value_counts().items()}
    exclusions = {"total": 0, "byReason": {"fixture_filtered": 0}}
    quality = assess_dataset_quality(
        frame,
        feature_names=FEATURE_NAMES,
        dataset_feature_schema=FEATURE_SCHEMA,
        served_feature_schema=FEATURE_SCHEMA,
        label_counts=label_counts,
        exclusions=exclusions,
        min_samples=60,
        min_decisive=60,
        duplicate_keys=("pair", "timeframe", "signalTime"),
    )
    pooled.with_suffix("").with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "version": "dsi-pooled",
                "modelFamily": "independent",
                "featureSchemaVersion": FEATURE_SCHEMA,
                "sampleCount": 480,
                "decisiveCount": quality["decisiveCount"],
                "labelCounts": label_counts,
                "checksum": dataset_checksum(pooled),
                "exclusions": exclusions,
                "qualityChecks": quality,
            }
        ),
        encoding="utf-8",
    )

    result = run(pooled, model_type="logistic", horizon=12)
    assert result["gates"]["activationSupported"] is False
    assert result["decision"]["activationBlocked"] is True
    assert result["decision"]["activationBlockedReason"] == ACTIVATION_BLOCK
    entry = registry.find_model(str(result["version"]))
    assert entry["activationBlocked"] is True


def test_a_candidate_that_failed_gates_cannot_be_activated(artifact_dir: Path) -> None:
    result = run(_dataset(artifact_dir), model_type="logistic", horizon=12)

    # The fixture leaves 48 test samples, below the 100-sample floor, so the
    # gated activation path refuses the candidate even though it is servable.
    with pytest.raises(ValueError, match="promotion gates"):
        registry.set_active(str(result["version"]))
    assert registry.active_version() is None
    assert registry.active_version("independent") is None
    assert registry.latest_history() == []


def test_training_rejects_a_non_independent_dataset(artifact_dir: Path) -> None:
    path = _dataset(artifact_dir, model_family="smc")

    with pytest.raises(SystemExit, match="not an independent model dataset"):
        run(path, model_type="logistic", horizon=12)


def test_training_rejects_a_feature_schema_mismatch(artifact_dir: Path) -> None:
    path = _dataset(artifact_dir, feature_schema="independent-features-v0")

    with pytest.raises(SystemExit, match="feature schema"):
        run(path, model_type="logistic", horizon=12)


def test_training_rejects_a_dataset_without_labels_from_both_classes(
    artifact_dir: Path,
) -> None:
    path = _dataset(artifact_dir, labels_all_one=True)

    with pytest.raises(SystemExit, match="quality checks"):
        run(path, model_type="logistic", horizon=12)
