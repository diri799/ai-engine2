"""Adversarial broker-learning regressions at the real API and registry boundaries.

Trust boundary: the training endpoint is service-token authenticated, so
observation provenance is an authenticated backend-to-engine claim, not a
cryptographically signed market attestation. These tests reject inconsistent
claims; they cannot prove that a token holder did not rewrite every field into a
coherent non-broker claim. No test claims coherent relabeling is detectable.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from app.api import training
from app.config import get_settings
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.main import app
from app.models import registry
from tests.test_registry_family import _entry, artifacts  # noqa: F401

HEADERS = {"x-service-token": "test-service-token"}
BROKER_VERSION = "broker-demo-exec-1.0.0"
PAPER_VERSION = "paper-exec-1.0.0"
BROKER_DATASET_VERSION = "dsi-security-broker"
MISSING = object()


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    training._JOBS.clear()
    training._set_active(None)
    training._LOADED_DIR = None
    training._CANCEL_REQUESTS.clear()
    yield TestClient(app)
    training._JOBS.clear()
    training._set_active(None)
    training._LOADED_DIR = None
    training._CANCEL_REQUESTS.clear()
    get_settings.cache_clear()


def _observation(
    *,
    source: str = "BROKER_DEMO_TRADE",
    environment: object = "DEMO",
) -> dict:
    observation = {
        "predictionId": "pred-security-0001",
        "pair": "EUR/USD",
        "timeframe": "1h",
        "signalTime": "2026-11-10T10:00:00+00:00",
        "direction": "BUY",
        "action": "BUY",
        "regime": "trending_up",
        "horizonBars": 12,
        "horizonMinutes": 720,
        "entryPrice": "1.1000",
        "stopLoss": "1.0900",
        "target1": "1.1200",
        "rewardRisk": "2.0",
        "confidence": 0.6,
        "bias": 0.4,
        "agreement": 0.7,
        "features": {name: 0.1 for name in FEATURE_NAMES},
        "featureQuality": {name: "computed" for name in FEATURE_NAMES},
        "featureSchemaVersion": FEATURE_SCHEMA,
        "status": "TARGET_REACHED",
        "evidenceSource": source,
        "costAdjustedRealizedR": 1.5,
        "grossRealizedR": None,
        "resolvedAt": "2026-11-10T22:00:00+00:00",
        "barsToResolve": 8,
        "mfeR": 2.1,
        "maeR": -0.3,
    }
    if environment is not MISSING:
        observation["executionEnvironment"] = environment
    return observation


def _payload(run_id: str, source: str, observation: dict) -> dict:
    return {
        "runId": run_id,
        "family": "independent",
        "source": source,
        "observations": [observation],
        "executionAssumptionsVersion": (
            BROKER_VERSION if source == "broker_demo" else PAPER_VERSION
        ),
    }


def _wait_for_terminal(client: TestClient, run_id: str) -> dict:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        body = client.get(
            f"/internal/v1/training/runs/{run_id}", headers=HEADERS
        ).json()
        if body["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            return body
        time.sleep(0.01)
    raise AssertionError(f"training run did not finish: {body}")


def _assert_rejected_before_creation(
    client: TestClient,
    run_id: str,
    payload: dict,
    detail: str,
) -> None:
    response = client.post(
        "/internal/v1/training/runs", json=payload, headers=HEADERS
    )
    if response.status_code == 202:
        # If a defense regresses, let the real worker finish before asserting RED
        # so the disposable fixture is never removed under a background thread.
        _wait_for_terminal(client, run_id)
    assert response.status_code == 400
    assert detail in response.json()["detail"]
    assert run_id not in training._JOBS
    assert training._ACTIVE is None
    artifact_dir = get_settings().artifact_dir
    assert not (artifact_dir / "training-runs" / f"{run_id}.json").exists()
    assert not list((artifact_dir / "exports").glob(f"training-{run_id}*"))
    assert not list((artifact_dir / "datasets").glob("dsi-*"))
    stored = registry.load()
    assert stored["datasets"] == []
    assert stored["datasetFailures"] == []


def test_broker_rows_cannot_be_relabelled_as_live_paper_training(
    client: TestClient,
) -> None:
    run_id = "securitypaper01"
    observation = _observation(source="BROKER_DEMO_TRADE", environment="DEMO")
    # The row is independently eligible as broker evidence, but the requested
    # live-paper batch must reject the source mismatch before creating a job.
    _assert_rejected_before_creation(
        client,
        run_id,
        _payload(run_id, "live_paper", observation),
        "does not match the requested live_paper source",
    )


@pytest.mark.parametrize(
    "environment",
    [
        pytest.param("SIMULATED", id="simulated"),
        pytest.param(MISSING, id="missing"),
        pytest.param(None, id="null"),
        pytest.param("UNKNOWN", id="literal-unknown"),
        pytest.param("REAL", id="real"),
    ],
)
def test_broker_rows_with_ineligible_environments_are_rejected_before_creation(
    client: TestClient,
    environment: object,
) -> None:
    run_id = "securitybroker1"
    _assert_rejected_before_creation(
        client,
        run_id,
        _payload(
            run_id,
            "broker_demo",
            _observation(environment=environment),
        ),
        "not eligible",
    )


@pytest.mark.parametrize(
    "version",
    [
        pytest.param(MISSING, id="missing"),
        pytest.param(None, id="null"),
        pytest.param(PAPER_VERSION, id="live-paper-version"),
        pytest.param("broker-demo-exec-0.9.0", id="old-broker-version"),
        pytest.param(f"{BROKER_VERSION} ", id="noncanonical-whitespace"),
    ],
)
def test_broker_build_requires_the_canonical_execution_version_before_creation(
    client: TestClient,
    version: object,
) -> None:
    run_id = "securityversion"
    payload = _payload(run_id, "broker_demo", _observation())
    if version is MISSING:
        payload.pop("executionAssumptionsVersion")
    else:
        payload["executionAssumptionsVersion"] = version
    _assert_rejected_before_creation(
        client,
        run_id,
        payload,
        f"Broker demo training requires {BROKER_VERSION}",
    )


def _broker_entry(version: str = "ind-security-broker") -> dict:
    entry = _entry(version, "independent")
    entry.update(
        {
            "evidenceSource": "BROKER_DEMO_TRADE",
            "executionEnvironment": "DEMO",
            "executionAssumptionsVersion": BROKER_VERSION,
            "datasetVersion": BROKER_DATASET_VERSION,
        }
    )
    return entry


def _broker_dataset() -> dict:
    return {
        "version": BROKER_DATASET_VERSION,
        "evidenceSource": "BROKER_DEMO_TRADE",
        "executionEnvironment": "DEMO",
        "executionAssumptionsVersion": BROKER_VERSION,
    }


def _artifact_provenance(entry: dict) -> dict:
    return {
        "version": entry.get("version"),
        "dataset_version": entry.get("datasetVersion"),
        "evidence_source": entry.get("evidenceSource"),
        "execution_environment": entry.get("executionEnvironment"),
        "execution_assumptions_version": entry.get("executionAssumptionsVersion"),
    }


def _register_candidate(
    artifacts: Path,
    *,
    entry_updates: dict | None = None,
    dataset_updates: dict | None = None,
    artifact_updates: dict | None = None,
) -> dict:
    entry = dict(entry_updates) if entry_updates is not None else _broker_entry()
    dataset = dict(dataset_updates) if dataset_updates is not None else _broker_dataset()
    artifact = _artifact_provenance(entry)
    artifact.update(artifact_updates or {})
    registry.upsert_dataset(dataset)
    artifact_path = artifacts / entry["artifactPath"]
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    registry.upsert_model(entry)
    return entry


def _assert_activation_refused(
    artifacts: Path,
    reason_fragment: str,
) -> None:
    version = "ind-security-broker"
    entry = registry.find_model(version)
    assert entry is not None
    assert entry["promotionGates"]["all"] is True
    assert all(
        passed is True
        for name, passed in entry["promotionGates"].items()
        if name != "all"
    )
    assessment = registry.activation_assessment(version)
    assert assessment["schemaCompatibility"]["compatible"] is True
    assert all(assessment["gateResults"].values())
    assert assessment["eligible"] is False
    assert any(reason_fragment in reason for reason in assessment["failureReasons"])
    with pytest.raises(ValueError, match=re.escape(reason_fragment)):
        registry.set_active(version, reason="adversarial security fixture")
    assert registry.active_version("independent") is None
    assert registry.latest_history() == []


@pytest.mark.parametrize("environment", ["SIMULATED", pytest.param(None, id="missing")])
def test_activation_api_refuses_invalid_broker_environment_without_switching_models(
    artifacts: Path, environment: str | None
) -> None:
    baseline = _entry("ind-security-baseline", "independent")
    baseline["evidenceSource"] = "LIVE_PAPER_TRADE"
    registry.upsert_model(baseline)
    registry.set_active(baseline["version"], reason="baseline")
    entry = _broker_entry()
    if environment is None:
        entry.pop("executionEnvironment")
    else:
        entry["executionEnvironment"] = environment
    _register_candidate(artifacts, entry_updates=entry)

    response = TestClient(app).post(
        "/internal/models/ind-security-broker/activate",
        headers=HEADERS,
        json={"operator": "admin-security", "reason": "adversarial walkthrough"},
    )

    assert response.status_code == 409
    detail = response.json()["detail"]
    assert "executionEnvironment=DEMO" in detail["message"]
    assert detail["audit"]["outcome"] == "REFUSED"
    assert registry.active_version("independent") == "ind-security-baseline"
    assert [item["toVersion"] for item in registry.latest_history()] == [
        "ind-security-baseline"
    ]


def test_matching_broker_candidate_with_every_gate_passed_can_activate(
    artifacts: Path,
) -> None:
    _register_candidate(artifacts)

    assessment = registry.activation_assessment("ind-security-broker")

    assert assessment["eligible"] is True
    assert assessment["failureReasons"] == []
    event = registry.set_active("ind-security-broker", reason="valid control")
    assert event["toVersion"] == "ind-security-broker"
    assert registry.active_version("independent") == "ind-security-broker"


@pytest.mark.parametrize(
    "environment",
    [
        pytest.param("SIMULATED", id="simulated"),
        pytest.param(MISSING, id="missing"),
        pytest.param(None, id="null"),
        pytest.param("UNKNOWN", id="literal-unknown"),
        pytest.param("REAL", id="real"),
    ],
)
def test_forged_registry_environment_cannot_activate_despite_passing_gates(
    artifacts: Path,
    environment: object,
) -> None:
    entry = _broker_entry()
    if environment is MISSING:
        entry.pop("executionEnvironment")
    else:
        entry["executionEnvironment"] = environment
    _register_candidate(artifacts, entry_updates=entry)

    _assert_activation_refused(artifacts, "executionEnvironment=DEMO")


@pytest.mark.parametrize(
    "environment",
    [
        pytest.param("SIMULATED", id="simulated"),
        pytest.param(MISSING, id="missing-artifact-field"),
        pytest.param("UNKNOWN", id="literal-unknown"),
    ],
)
def test_forged_artifact_environment_cannot_activate_despite_passing_gates(
    artifacts: Path,
    environment: object,
) -> None:
    _register_candidate(artifacts)
    artifact_path = artifacts / "models" / "ind-security-broker.joblib"
    artifact = joblib.load(artifact_path)
    if environment is MISSING:
        artifact.pop("execution_environment")
    else:
        artifact["execution_environment"] = environment
    joblib.dump(artifact, artifact_path)

    _assert_activation_refused(artifacts, "artifact provenance differs from registry")


@pytest.mark.parametrize(
    ("entry_version", "dataset_version"),
    [
        pytest.param(MISSING, BROKER_VERSION, id="missing-model-version"),
        pytest.param(BROKER_VERSION, MISSING, id="missing-dataset-version"),
        pytest.param(MISSING, MISSING, id="missing-both-versions"),
        pytest.param(None, BROKER_VERSION, id="null-model-version"),
        pytest.param("broker-demo-exec-2.0.0", BROKER_VERSION, id="model-mismatch"),
        pytest.param(BROKER_VERSION, PAPER_VERSION, id="dataset-mismatch"),
    ],
)
def test_missing_or_mismatched_execution_version_cannot_activate(
    artifacts: Path,
    entry_version: object,
    dataset_version: object,
) -> None:
    entry = _broker_entry()
    dataset = _broker_dataset()
    if entry_version is MISSING:
        entry.pop("executionAssumptionsVersion")
    else:
        entry["executionAssumptionsVersion"] = entry_version
    if dataset_version is MISSING:
        dataset.pop("executionAssumptionsVersion")
    else:
        dataset["executionAssumptionsVersion"] = dataset_version
    _register_candidate(artifacts, entry_updates=entry, dataset_updates=dataset)

    _assert_activation_refused(artifacts, "same execution assumptions version")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("evidenceSource", "LIVE_PAPER_TRADE", id="wrong-source"),
        pytest.param("executionEnvironment", "SIMULATED", id="simulated"),
        pytest.param("executionEnvironment", MISSING, id="missing-environment"),
        pytest.param("executionEnvironment", "UNKNOWN", id="unknown-environment"),
    ],
)
def test_mismatched_linked_dataset_provenance_cannot_activate(
    artifacts: Path,
    field: str,
    value: object,
) -> None:
    dataset = _broker_dataset()
    if value is MISSING:
        dataset.pop(field)
    else:
        dataset[field] = value
    _register_candidate(artifacts, dataset_updates=dataset)

    _assert_activation_refused(artifacts, "linked BROKER_DEMO_TRADE DEMO dataset")


def test_artifact_path_escape_cannot_activate(
    artifacts: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside = artifacts.parent / "outside-security-broker.joblib"
    joblib.dump(_artifact_provenance(_broker_entry()), outside)
    entry = _broker_entry()
    entry["artifactPath"] = "../outside-security-broker.joblib"
    registry.upsert_dataset(_broker_dataset())
    registry.upsert_model(entry)
    loads: list[Path] = []
    real_load = joblib.load

    def record_load(path):
        loads.append(Path(path))
        return real_load(path)

    monkeypatch.setattr(registry.joblib, "load", record_load)

    _assert_activation_refused(artifacts, "unreadable broker artifact")
    assert loads == []


def test_unreadable_artifact_cannot_activate(artifacts: Path) -> None:
    _register_candidate(artifacts)
    (artifacts / "models" / "ind-security-broker.joblib").write_bytes(
        b"not a joblib artifact"
    )

    _assert_activation_refused(artifacts, "unreadable broker artifact")


@pytest.mark.parametrize(
    ("artifact_key", "different_value"),
    [
        pytest.param("version", "ind-other", id="model-version"),
        pytest.param("dataset_version", "dsi-other", id="dataset-version"),
        pytest.param("evidence_source", "LIVE_PAPER_TRADE", id="evidence-source"),
        pytest.param("execution_environment", "SIMULATED", id="environment"),
        pytest.param(
            "execution_assumptions_version",
            "broker-demo-exec-2.0.0",
            id="execution-version",
        ),
    ],
)
def test_registry_artifact_provenance_mismatch_cannot_activate(
    artifacts: Path,
    artifact_key: str,
    different_value: str,
) -> None:
    _register_candidate(
        artifacts,
        artifact_updates={artifact_key: different_value},
    )

    _assert_activation_refused(artifacts, "artifact provenance differs from registry")
