from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import training
from app.config import get_settings
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.main import app

HEADERS = {"x-service-token": "test-service-token"}


def _observation(index: int) -> dict:
    return {
        "predictionId": f"pred-{index:05d}",
        "pair": "EUR/USD",
        "timeframe": "1h",
        "signalTime": f"2026-10-{(index // 24) + 1:02d}T{index % 24:02d}:00:00+00:00",
        "direction": "BUY",
        "action": "BUY",
        "regime": "trending_up",
        "horizonBars": 12,
        "horizonMinutes": 720,
        "entryPrice": "1.1",
        "stopLoss": "1.09",
        "target1": "1.12",
        "rewardRisk": "2.0",
        "confidence": 0.6,
        "bias": 0.3,
        "agreement": 0.7,
        "features": {name: 0.1 for name in FEATURE_NAMES},
        "featureQuality": {name: "computed" for name in FEATURE_NAMES},
        "featureSchemaVersion": FEATURE_SCHEMA,
        "status": "TARGET_REACHED" if index % 2 == 0 else "STOP_REACHED",
        "grossRealizedR": 2.0,
        "costAdjustedRealizedR": 1.5 if index % 2 == 0 else -1.0,
        "resolvedAt": "2026-10-11T00:00:00+00:00",
        "barsToResolve": 5,
        "mfeR": 1.0,
        "maeR": -0.2,
        "evidenceSource": "LIVE_PAPER_TRADE",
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
        "source": "live_paper",
        "observations": observations,
        "executionAssumptionsVersion": "paper-exec-1.0.0",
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


def _assert_no_job(run_id: str) -> None:
    assert run_id not in training._JOBS
    assert training._ACTIVE is None
    assert not (get_settings().artifact_dir / "training-runs" / f"{run_id}.json").exists()


def test_live_paper_request_requires_observations(client: TestClient):
    response = client.post(
        "/internal/v1/training/runs",
        json=_payload("livepaper0001", []),
        headers=HEADERS,
    )
    assert response.status_code == 400
    assert "observations" in response.json()["detail"]
    _assert_no_job("livepaper0001")


def test_replay_request_still_requires_candles(client: TestClient):
    response = client.post(
        "/internal/v1/training/runs",
        json={"runId": "replay000001", "family": "independent", "source": "replay", "series": []},
        headers=HEADERS,
    )
    assert response.status_code == 400
    assert "No candles" in response.json()["detail"]
    _assert_no_job("replay000001")


def test_live_paper_rejects_the_technique_family(client: TestClient):
    payload = _payload("livepaper0003", [_observation(0)])
    payload["family"] = "technique"
    response = client.post("/internal/v1/training/runs", json=payload, headers=HEADERS)
    assert response.status_code == 400
    assert "independent" in response.json()["detail"]
    _assert_no_job("livepaper0003")


@pytest.mark.parametrize("environment", ["SIMULATED", "DEMO"])
def test_live_paper_rejects_mismatched_environment_claims(
    client: TestClient, environment: str
):
    observation = _observation(0)
    observation["executionEnvironment"] = environment
    run_id = f"livepaperenv{environment.lower()}"
    response = client.post(
        "/internal/v1/training/runs",
        json=_payload(run_id, [observation]),
        headers=HEADERS,
    )
    if response.status_code == 202:
        # Finish the erroneously admitted worker before the RED assertion so the
        # disposable fixture is not torn down underneath a background thread.
        _wait(client, run_id)
    assert response.status_code == 400
    assert "not eligible" in response.json()["detail"]
    _assert_no_job(run_id)


def test_live_paper_run_builds_from_observations(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[str, object] = {}

    def fake_build(observations_dir, output_dir, *, execution_assumptions_version):
        captured["executionAssumptionsVersion"] = execution_assumptions_version
        files = sorted(Path(observations_dir).glob("observations-*.json"))
        captured["files"] = [json.loads(path.read_text()) for path in files]
        dataset = Path(output_dir) / "dsi-20261115000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    def fake_run(dataset_path, **kwargs):
        captured["dataset"] = dataset_path
        return {"version": "model-ind-live0001", "decision": "REJECT"}

    monkeypatch.setattr(training.build_live_paper_dataset, "build", fake_build)
    monkeypatch.setattr(training.train_independent, "run", fake_run)

    observations = [_observation(index) for index in range(80)]
    response = client.post(
        "/internal/v1/training/runs",
        json=_payload("livepaper0002", observations),
        headers=HEADERS,
    )
    assert response.status_code == 202
    assert response.json()["runId"] == "livepaper0002"

    body = _wait(client, "livepaper0002")
    assert body["status"] == "COMPLETED"
    assert body["datasetVersion"] == "dsi-20261115000000"
    assert body["modelVersion"] == "model-ind-live0001"

    # The builder received exactly the observations the backend posted, in the
    # batch format the live-paper builder reads, with the cost version intact.
    files = captured["files"]
    assert len(files) == 1
    assert files[0]["observations"] == observations
    assert files[0]["executionAssumptionsVersion"] == "paper-exec-1.0.0"
    assert captured["executionAssumptionsVersion"] == "paper-exec-1.0.0"
    assert captured["dataset"].name == "dsi-20261115000000.csv.gz"


def test_live_paper_refusal_is_recorded_instead_of_crashing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def refuse(observations_dir, output_dir, *, execution_assumptions_version):
        raise SystemExit("No labelled live-paper samples were produced")

    monkeypatch.setattr(training.build_live_paper_dataset, "build", refuse)

    response = client.post(
        "/internal/v1/training/runs",
        json=_payload("livepaper0004", [_observation(0)]),
        headers=HEADERS,
    )
    assert response.status_code == 202

    body = _wait(client, "livepaper0004")
    assert body["status"] == "FAILED"
    assert "No labelled live-paper samples" in body["error"]
    assert body["modelVersion"] is None