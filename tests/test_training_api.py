from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import training
from app.config import get_settings
from app.main import app

HEADERS = {"x-service-token": "test-service-token"}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    training._JOBS.clear()
    training._set_active(None)
    yield TestClient(app)
    training._JOBS.clear()
    training._set_active(None)
    get_settings.cache_clear()


def _candles(count: int = 4) -> list[dict]:
    return [
        {
            "time": f"2026-11-0{1 + index}T00:00:00+00:00",
            "open": 1.1,
            "high": 1.11,
            "low": 1.09,
            "close": 1.105,
            "volume": 100,
            "complete": True,
        }
        for index in range(count)
    ]


def _payload(run_id: str = "run-12345678") -> dict:
    return {
        "runId": run_id,
        "family": "independent",
        "series": [
            {
                "pair": "EUR/USD",
                "timeframe": "1h",
                "candles": _candles(),
                "provider": "twelve-data",
                "providerMode": "live",
            }
        ],
        "warmup": 120,
    }


def _wait(client: TestClient, run_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    body: dict = {}
    while time.time() < deadline:
        body = client.get(f"/internal/v1/training/runs/{run_id}", headers=HEADERS).json()
        if body["status"] in {"COMPLETED", "FAILED"}:
            return body
        time.sleep(0.01)
    raise AssertionError(f"training run did not finish: {body}")


def test_training_endpoints_require_the_service_token(client: TestClient):
    assert client.post("/internal/v1/training/runs", json=_payload()).status_code == 401
    assert client.get("/internal/v1/training/runs").status_code == 401


def test_a_request_without_candles_is_rejected(client: TestClient):
    payload = _payload()
    payload["series"][0]["candles"] = []
    response = client.post("/internal/v1/training/runs", json=payload, headers=HEADERS)
    assert response.status_code == 400
    assert "No candles" in response.json()["detail"]


def test_runs_reuse_the_cli_builder_and_trainer(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[str, object] = {}

    def fake_build(**kwargs):
        captured.update(kwargs)
        exports = Path(kwargs["exports_dir"])
        files = sorted(exports.glob("candles-*.json"))
        captured["files"] = [json.loads(path.read_text()) for path in files]
        dataset = Path(kwargs["output_dir"]) / "dsi-20261112000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    def fake_run(dataset_path, **kwargs):
        captured["dataset"] = dataset_path
        captured["train_kwargs"] = kwargs
        return {
            "version": "model-ind-20261112000000",
            "statisticalGatesPassed": False,
            "decision": "REJECT",
            "gates": [{"key": "auc", "passed": False}],
            "metrics": {"rocAuc": 0.5},
            "splits": {"train": {"samples": 10}},
        }

    monkeypatch.setattr(training.build_independent_dataset, "build", fake_build)
    monkeypatch.setattr(training.train_independent, "run", fake_run)

    response = client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS)
    assert response.status_code == 202
    assert response.json()["runId"] == "run-12345678"

    body = _wait(client, "run-12345678")
    assert body["status"] == "COMPLETED"
    assert body["datasetVersion"] == "dsi-20261112000000"
    assert body["modelVersion"] == "model-ind-20261112000000"
    assert body["result"]["decision"] == "REJECT"

    # The builder received the exact candle payload the backend sent, written
    # in the same export format the CLI reads.
    files = captured["files"]
    assert len(files) == 1
    assert files[0]["pair"] == "EUR/USD"
    assert files[0]["timeframe"] == "1h"
    assert files[0]["provider"] == "twelve-data"
    assert len(files[0]["candles"]) == 4
    assert captured["dataset"].name == "dsi-20261112000000.csv.gz"
    assert captured["train_kwargs"]["seed"] == 42


def test_a_refusal_is_recorded_instead_of_crashing_the_worker(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def refuse(**kwargs):
        raise SystemExit("No labelled independent samples were produced")

    monkeypatch.setattr(training.build_independent_dataset, "build", refuse)

    response = client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS)
    assert response.status_code == 202

    body = _wait(client, "run-12345678")
    assert body["status"] == "FAILED"
    assert "No labelled independent samples" in body["error"]
    assert body["modelVersion"] is None


def test_a_retried_request_does_not_start_a_second_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    calls: list[str] = []

    def fake_build(**kwargs):
        calls.append(str(kwargs["exports_dir"]))
        dataset = Path(kwargs["output_dir"]) / "dsi-20261112000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    monkeypatch.setattr(training.build_independent_dataset, "build", fake_build)
    monkeypatch.setattr(
        training.train_independent,
        "run",
        lambda path, **kwargs: {"version": "model-ind-1", "decision": "REJECT"},
    )

    first = client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS)
    _wait(client, "run-12345678")
    second = client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS)

    assert first.status_code == 202
    assert second.status_code == 202
    assert len(calls) == 1


def test_a_second_run_is_refused_while_one_is_active(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    release = threading.Event()

    def slow_build(**kwargs):
        release.wait(timeout=5)
        dataset = Path(kwargs["output_dir"]) / "dsi-20261112000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    monkeypatch.setattr(training.build_independent_dataset, "build", slow_build)
    monkeypatch.setattr(
        training.train_independent,
        "run",
        lambda path, **kwargs: {"version": "model-ind-1", "decision": "REJECT"},
    )

    try:
        assert (
            client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS).status_code
            == 202
        )
        second = client.post(
            "/internal/v1/training/runs", json=_payload("run-87654321"), headers=HEADERS
        )
        assert second.status_code == 409
        assert "already in progress" in second.json()["detail"]
    finally:
        release.set()

    assert _wait(client, "run-12345678")["status"] == "COMPLETED"
