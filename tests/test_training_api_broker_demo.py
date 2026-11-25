from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import training
from app.config import get_settings
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.main import app

HEADERS = {"x-service-token": "test-service-token"}
BROKER_VERSION = "broker-demo-exec-1.0.0"
MISSING = object()


def _observation(index: int) -> dict:
    return {
        "predictionId": f"pred-{index:05d}",
        "pair": "EUR/USD",
        "timeframe": "1h",
        "signalTime": (
            f"2026-11-{10 + index // 24:02d}T{index % 24:02d}:00:00+00:00"
        ),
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
        "status": "TARGET_REACHED" if index % 2 == 0 else "STOP_REACHED",
        "evidenceSource": "BROKER_DEMO_TRADE",
        "executionEnvironment": "DEMO",
        "costAdjustedRealizedR": 1.5 if index % 2 == 0 else -1.0,
        "grossRealizedR": None,
        "resolvedAt": "2026-11-15T00:00:00+00:00",
        "barsToResolve": 8,
        "mfeR": 2.1,
        "maeR": -0.3,
    }


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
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


def _payload(run_id: str, observations: list[dict]) -> dict:
    return {
        "runId": run_id,
        "family": "independent",
        "source": "broker_demo",
        "observations": observations,
        "executionAssumptionsVersion": BROKER_VERSION,
    }


def _wait(client: TestClient, run_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    body: dict = {}
    while time.time() < deadline:
        body = client.get(f"/internal/v1/training/runs/{run_id}", headers=HEADERS).json()
        if body["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            return body
        time.sleep(0.01)
    raise AssertionError(f"training run did not finish: {body}")


def _assert_rejected(client: TestClient, run_id: str, payload: dict, detail: str) -> None:
    response = client.post(
        "/internal/v1/training/runs",
        json=payload,
        headers=HEADERS,
    )
    assert response.status_code == 400
    assert detail in response.json()["detail"]
    assert run_id not in training._JOBS
    assert training._ACTIVE is None
    assert not (get_settings().artifact_dir / "training-runs" / f"{run_id}.json").exists()


def test_broker_demo_run_forwards_exact_observations_and_version(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[str, object] = {}
    builder_started = threading.Event()
    release_builder = threading.Event()

    def fake_build(observations_dir, output_dir, *, execution_assumptions_version):
        captured["calls"] = captured.get("calls", []) + [execution_assumptions_version]
        files = sorted(Path(observations_dir).glob("observations-*.json"))
        captured["files"] = [json.loads(path.read_text()) for path in files]
        builder_started.set()
        release_builder.wait(timeout=5.0)
        dataset = Path(output_dir) / "dsi-20261115000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    def fake_run(dataset_path, **kwargs):
        captured["dataset"] = dataset_path
        return {"version": "model-ind-broker001", "decision": "REJECT"}

    monkeypatch.setattr(training, "build_broker_demo_dataset", fake_build)
    monkeypatch.setattr(training.train_independent, "run", fake_run)

    observations = [_observation(index) for index in range(80)]
    run_id = "brokerdemo0001"
    response = client.post(
        "/internal/v1/training/runs",
        json=_payload(run_id, observations),
        headers=HEADERS,
    )
    assert response.status_code == 202
    assert response.json()["runId"] == run_id
    assert builder_started.wait(timeout=2.0)
    try:
        building = client.get(
            f"/internal/v1/training/runs/{run_id}", headers=HEADERS
        ).json()
        assert building["status"] == "BUILDING"
        assert building["stage"] == (
            "Building a labelled dataset from stored broker-demo observations"
        )
        assert "live-paper" not in building["stage"]
    finally:
        release_builder.set()

    body = _wait(client, run_id)
    assert body["status"] == "COMPLETED"
    assert body["datasetVersion"] == "dsi-20261115000000"
    assert body["modelVersion"] == "model-ind-broker001"

    files = captured["files"]
    assert len(files) == 1
    assert files[0]["observations"] == observations
    assert files[0]["executionAssumptionsVersion"] == BROKER_VERSION
    assert captured["calls"] == [BROKER_VERSION]
    assert captured["dataset"].name == "dsi-20261115000000.csv.gz"


def test_broker_demo_rejects_the_technique_family(client: TestClient):
    payload = _payload("brokerdemo0002", [_observation(0)])
    payload["family"] = "technique"
    _assert_rejected(client, payload["runId"], payload, "independent")


def test_broker_demo_requires_observations(client: TestClient):
    _assert_rejected(client, "brokerdemo0003", _payload("brokerdemo0003", []), "observations")


@pytest.mark.parametrize(
    ("source", "environment", "detail"),
    [
        pytest.param("BROKER_DEMO_TRADE", "SIMULATED", "not eligible", id="simulated"),
        pytest.param("BROKER_DEMO_TRADE", MISSING, "not eligible", id="missing-environment"),
        pytest.param("BROKER_DEMO_TRADE", None, "not eligible", id="null-environment"),
        pytest.param("BROKER_DEMO_TRADE", "REAL", "not eligible", id="real"),
        pytest.param(
            "LIVE_PAPER_TRADE", None, "does not match", id="live-paper-source"
        ),
        pytest.param("UNKNOWN_TRADE", None, "not eligible", id="unknown-source"),
    ],
)
def test_broker_demo_rejects_ineligible_or_mismatched_provenance(
    client: TestClient, source: str, environment: object, detail: str
):
    observation = _observation(0)
    observation["evidenceSource"] = source
    if environment is MISSING:
        observation.pop("executionEnvironment")
    else:
        observation["executionEnvironment"] = environment
    run_id = "brokerdemo0004"
    _assert_rejected(client, run_id, _payload(run_id, [observation]), detail)


@pytest.mark.parametrize(
    "version",
    [
        pytest.param(MISSING, id="missing"),
        pytest.param(None, id="null"),
        pytest.param("paper-exec-1.0.0", id="paper-version"),
        pytest.param("broker-demo-exec-0.9.0", id="old-broker-version"),
        pytest.param("broker-demo-exec-1.0.0 ", id="noncanonical-whitespace"),
    ],
)
def test_broker_demo_requires_the_canonical_execution_version(
    client: TestClient, version: object
):
    run_id = "brokerdemo0005"
    payload = _payload(run_id, [_observation(0)])
    if version is MISSING:
        payload.pop("executionAssumptionsVersion")
    else:
        payload["executionAssumptionsVersion"] = version
    _assert_rejected(
        client,
        run_id,
        payload,
        "Broker demo training requires broker-demo-exec-1.0.0",
    )


def test_broker_builder_refusal_is_persisted_as_failed_without_a_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def refuse(observations_dir, output_dir, *, execution_assumptions_version):
        raise SystemExit("No labelled broker-demo observations were produced")

    monkeypatch.setattr(training, "build_broker_demo_dataset", refuse)

    run_id = "brokerdemo0006"
    response = client.post(
        "/internal/v1/training/runs",
        json=_payload(run_id, [_observation(0)]),
        headers=HEADERS,
    )
    assert response.status_code == 202

    body = _wait(client, run_id)
    assert body["status"] == "FAILED"
    assert "No labelled broker-demo observations" in body["error"]
    assert body["modelVersion"] is None
    assert body["datasetVersion"] is None

    record = get_settings().artifact_dir / "training-runs" / f"{run_id}.json"
    persisted = json.loads(record.read_text())
    assert persisted["status"] == "FAILED"
    assert persisted["modelVersion"] is None
    assert persisted["datasetVersion"] is None
