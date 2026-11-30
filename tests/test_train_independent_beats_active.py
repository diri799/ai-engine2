"""Stage 2: independent trainer records beatsActive and evidence provenance.

The replay builder must tag its output HISTORICAL_BACKTEST; the observation-fed
path tags LIVE_PAPER_TRADE. The trainer propagates the dataset's evidenceSource
and executionAssumptionsVersion into the artifact, evaluations and registry, and
adds a family-scoped beatsActive gate. Servability follows the artifact shape;
training itself never activates a candidate.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

from app.config import get_settings
from app.evaluation.dataset_quality import assess_dataset_quality
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.models import registry
from training import train_independent
from training.common import dataset_checksum
from training.train_independent import run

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
    evidence_source: str = "LIVE_PAPER_TRADE",
    execution_environment: str | None = None,
    execution_assumptions_version: str | None = "paper-exec-1.0.0",
) -> Path:
    rows: list[dict[str, object]] = []
    for index in range(240):
        label = 1 if (index * 37) % 100 < 50 else 0
        row: dict[str, object] = {
            "pair": "EUR/USD",
            "timeframe": "1h",
            "signalTime": (START + pd.Timedelta(hours=index)).isoformat(),
            "horizonBars": 12,
            "horizonMinutes": 720,
            "label": label,
        }
        for position, feature in enumerate(FEATURE_NAMES):
            if feature == "ret_1":
                row[feature] = 0.01 if label else -0.01
            else:
                row[feature] = ((index * 31 + position * 17) % 97) / 97.0 - 0.5
        rows.append(row)

    datasets = root / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)
    path = datasets / "dsi-fixture.csv.gz"
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)

    label_counts = {str(k): int(v) for k, v in frame["label"].value_counts().items()}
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
    path.with_suffix("").with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "version": "dsi-fixture",
                "modelFamily": "independent",
                "predictionSource": "INDEPENDENT_AI",
                "evidenceSource": evidence_source,
                "executionEnvironment": execution_environment,
                "executionAssumptionsVersion": execution_assumptions_version,
                "featureSchemaVersion": FEATURE_SCHEMA,
                "sampleCount": 240,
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


@pytest.mark.parametrize("evidence_source", ["LIVE_PAPER_TRADE", "HISTORICAL_BACKTEST"])
def test_trainer_adds_beats_active_and_propagates_evidence(
    artifact_dir: Path, evidence_source: str
) -> None:
    path = _dataset(artifact_dir, evidence_source=evidence_source)
    result = run(path, model_type="logistic", horizon=12)
    assert "beatsActive" in result["gates"]
    # No active independent model exists -> beatsActive passes trivially.
    assert result["gates"]["beatsActive"] is True
    # Single-timeframe artifact with calibrator: servable, but never auto-activated.
    assert result["gates"]["activationSupported"] is True
    assert result["decision"]["activationBlocked"] is False
    entry = registry.find_model(result["version"])
    assert entry is not None
    assert entry["evidenceSource"] == evidence_source
    assert entry["executionEnvironment"] is None
    assert entry["executionAssumptionsVersion"] == "paper-exec-1.0.0"
    assert entry["activationBlocked"] is False
    assert registry.active_version("independent") is None
    for evaluation in entry["evaluations"]:
        assert evaluation["metrics"]["evidenceSource"] == evidence_source
        assert evaluation["metrics"]["executionEnvironment"] is None
        assert evaluation["metrics"]["executionAssumptionsVersion"] == "paper-exec-1.0.0"

    artifact = joblib.load(artifact_dir / entry["artifactPath"])
    assert artifact["evidence_source"] == evidence_source
    assert artifact["execution_environment"] is None
    assert artifact["execution_assumptions_version"] == "paper-exec-1.0.0"

    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["dataset"]["evidenceSource"] == evidence_source
    assert report["dataset"]["executionEnvironment"] is None
    assert report["dataset"]["executionAssumptionsVersion"] == "paper-exec-1.0.0"
    assert result["executionEnvironment"] is None
    assert result["executionAssumptionsVersion"] == "paper-exec-1.0.0"


def test_trainer_propagates_broker_demo_execution_provenance(artifact_dir: Path) -> None:
    path = _dataset(
        artifact_dir,
        evidence_source="BROKER_DEMO_TRADE",
        execution_environment="DEMO",
        execution_assumptions_version="broker-demo-exec-1.0.0",
    )

    result = run(path, model_type="logistic", horizon=12)

    entry = registry.find_model(result["version"])
    assert entry is not None
    assert entry["evidenceSource"] == "BROKER_DEMO_TRADE"
    assert entry["executionEnvironment"] == "DEMO"
    assert entry["executionAssumptionsVersion"] == "broker-demo-exec-1.0.0"
    for evaluation in entry["evaluations"]:
        assert evaluation["metrics"]["evidenceSource"] == "BROKER_DEMO_TRADE"
        assert evaluation["metrics"]["executionEnvironment"] == "DEMO"
        assert evaluation["metrics"]["executionAssumptionsVersion"] == "broker-demo-exec-1.0.0"

    artifact = joblib.load(artifact_dir / entry["artifactPath"])
    assert artifact["evidence_source"] == "BROKER_DEMO_TRADE"
    assert artifact["execution_environment"] == "DEMO"
    assert artifact["execution_assumptions_version"] == "broker-demo-exec-1.0.0"

    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    assert report["dataset"]["evidenceSource"] == "BROKER_DEMO_TRADE"
    assert report["dataset"]["executionEnvironment"] == "DEMO"
    assert report["dataset"]["executionAssumptionsVersion"] == "broker-demo-exec-1.0.0"
    assert result["executionEnvironment"] == "DEMO"
    assert result["executionAssumptionsVersion"] == "broker-demo-exec-1.0.0"


def test_default_trainer_selects_the_newest_dataset_when_names_sort_backwards(
    artifact_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = artifact_dir / "datasets"
    datasets.mkdir()
    older = datasets / "dsi-20261115120000-ffffffff.csv.gz"
    newer = datasets / "dsi-20261115120000-00000000.csv.gz"
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")
    os.utime(older, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    os.utime(newer, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_001))
    selected: list[Path] = []

    monkeypatch.setattr(sys, "argv", ["train_independent"])
    monkeypatch.setattr(
        train_independent,
        "run",
        lambda path, **kwargs: selected.append(path) or {"version": "model-ind-1"},
    )

    train_independent.main()

    assert selected == [newer]


def test_required_gates_includes_beats_active_for_independent() -> None:
    model = {"modelFamily": "independent", "promotionGates": {"all": False}}
    gates = registry.required_gates(model)
    assert "beatsActive" in gates
    assert "activationSupported" in gates
    # No duplicate gate names.
    assert len(gates) == len(set(gates))


def test_replay_builder_tags_historical_backtest() -> None:
    import training.build_independent_dataset as replay
    assert replay.EVIDENCE_SOURCE == "HISTORICAL_BACKTEST"