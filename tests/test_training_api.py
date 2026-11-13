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
    training._LOADED_DIR = None
    training._CANCEL_REQUESTS.clear()
    yield TestClient(app)
    training._JOBS.clear()
    training._set_active(None)
    training._LOADED_DIR = None
    training._CANCEL_REQUESTS.clear()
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


def _wait_status(client: TestClient, run_id: str, target: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    body: dict = {}
    while time.time() < deadline:
        body = client.get(f"/internal/v1/training/runs/{run_id}", headers=HEADERS).json()
        if body["status"] == target:
            return body
        if body["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            raise AssertionError(f"run reached {body['status']} before {target}")
        time.sleep(0.01)
    raise AssertionError(f"run did not reach {target}: {body}")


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


def _fake_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_build(**kwargs):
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


def _record_file(tmp_path: Path, run_id: str) -> Path:
    return tmp_path / "artifacts" / "training-runs" / f"{run_id}.json"


def test_a_completed_run_is_persisted_and_survives_a_restart(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _fake_training(monkeypatch)
    client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS)
    assert _wait(client, "run-12345678")["status"] == "COMPLETED"

    stored = json.loads(_record_file(tmp_path, "run-12345678").read_text())
    assert stored["status"] == "COMPLETED"
    assert stored["modelVersion"] == "model-ind-1"
    assert stored["completedAt"]

    # Simulate a process restart: memory is empty, only the file remains.
    training._JOBS.clear()
    training._LOADED_DIR = None

    body = client.get("/internal/v1/training/runs/run-12345678", headers=HEADERS).json()
    assert body["status"] == "COMPLETED"
    assert body["modelVersion"] == "model-ind-1"
    listed = client.get("/internal/v1/training/runs", headers=HEADERS).json()["runs"]
    assert [item["runId"] for item in listed] == ["run-12345678"]


def test_a_run_interrupted_by_a_restart_is_recorded_as_failed(
    client: TestClient, tmp_path: Path
):
    record = {
        "runId": "run-interrupted1",
        "family": "independent",
        "status": "TRAINING",
        "stage": "Training and evaluating a candidate",
        "requestedAt": "2026-11-12T10:00:00+00:00",
        "startedAt": "2026-11-12T10:00:01+00:00",
        "completedAt": None,
        "seriesCount": 1,
        "candleCount": 400,
        "datasetVersion": "dsi-20261112100000",
        "modelVersion": None,
        "error": None,
        "result": {"datasetVersion": "dsi-20261112100000"},
    }
    path = _record_file(tmp_path, "run-interrupted1")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    training._LOADED_DIR = None

    body = client.get("/internal/v1/training/runs/run-interrupted1", headers=HEADERS).json()

    assert body["status"] == "FAILED"
    assert "restarted" in body["error"]
    assert body["completedAt"]
    assert body["modelVersion"] is None
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["status"] == "FAILED"
    assert stored["error"] == training.INTERRUPTED_ERROR
    assert stored["completedAt"]


def test_startup_reconciliation_reports_interrupted_runs(
    client: TestClient, tmp_path: Path
):
    record = {
        "runId": "run-interrupted2",
        "family": "independent",
        "status": "BUILDING",
        "stage": "Building a labelled dataset",
        "requestedAt": "2026-11-12T10:00:00+00:00",
        "seriesCount": 1,
        "candleCount": 400,
    }
    path = _record_file(tmp_path, "run-interrupted2")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    training._LOADED_DIR = None
    training._JOBS.clear()

    assert training.reconcile_interrupted_runs() == 1
    assert training.reconcile_interrupted_runs() == 0
    assert json.loads(path.read_text())["status"] == "FAILED"


def test_run_ids_cannot_escape_the_artifact_directory(client: TestClient):
    payload = _payload(run_id="../../evil-run")
    response = client.post("/internal/v1/training/runs", json=payload, headers=HEADERS)

    assert response.status_code == 422


def test_the_technique_family_uses_the_technique_pipeline(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    captured: dict[str, dict] = {}

    def fake_build(**kwargs):
        captured["build"] = kwargs
        dataset = Path(kwargs["output_dir"]) / "ds-20261112000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    def fake_run(path, **kwargs):
        captured["run"] = {"path": path, **kwargs}
        return {
            "version": "model-20261112000000",
            "gates": {"all": False},
            "metrics": {"rocAuc": 0.5},
            "splits": {"train": {"samples": 10}},
        }

    monkeypatch.setattr(training.build_dataset, "build", fake_build)
    monkeypatch.setattr(training.train, "run", fake_run)

    payload = _payload("run-tech-000001")
    payload["family"] = "technique"
    payload["warmup"] = 220
    payload["horizonBars"] = 12
    response = client.post("/internal/v1/training/runs", json=payload, headers=HEADERS)

    assert response.status_code == 202
    body = _wait(client, "run-tech-000001")
    assert body["status"] == "COMPLETED"
    assert body["family"] == "technique"
    assert body["datasetVersion"] == "ds-20261112000000"
    assert body["modelVersion"] == "model-20261112000000"
    assert captured["build"]["horizon"] == 12
    assert captured["run"]["horizon"] == 12
    stored = json.loads(_record_file(tmp_path, "run-tech-000001").read_text())
    assert stored["family"] == "technique"
    assert stored["status"] == "COMPLETED"


def test_cancel_requires_the_service_token(client: TestClient):
    assert (
        client.post("/internal/v1/training/runs/run-12345678/cancel").status_code == 401
    )


def test_a_building_run_can_be_cancelled_before_training_starts(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    release = threading.Event()
    trained: list[object] = []

    def slow_build(**kwargs):
        release.wait(timeout=5)
        dataset = Path(kwargs["output_dir"]) / "dsi-20261112000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    def fake_run(path, **kwargs):
        trained.append(path)
        return {"version": "model-ind-1", "decision": "REJECT"}

    monkeypatch.setattr(training.build_independent_dataset, "build", slow_build)
    monkeypatch.setattr(training.train_independent, "run", fake_run)

    try:
        assert (
            client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS).status_code
            == 202
        )
        _wait_status(client, "run-12345678", "BUILDING")
        cancel = client.post("/internal/v1/training/runs/run-12345678/cancel", headers=HEADERS)
        assert cancel.status_code == 200
        assert cancel.json()["status"] == "CANCELLED"
    finally:
        release.set()

    deadline = time.time() + 5
    while time.time() < deadline and training._ACTIVE is not None:
        time.sleep(0.01)

    body = client.get("/internal/v1/training/runs/run-12345678", headers=HEADERS).json()
    assert body["status"] == "CANCELLED"
    assert body["modelVersion"] is None
    # A cancelled run must never train or register a candidate.
    assert trained == []


def test_a_training_run_cannot_be_cancelled(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    release = threading.Event()

    def fake_build(**kwargs):
        dataset = Path(kwargs["output_dir"]) / "dsi-20261112000000.csv.gz"
        dataset.parent.mkdir(parents=True, exist_ok=True)
        dataset.write_bytes(b"fixture")
        return dataset

    def slow_run(path, **kwargs):
        release.wait(timeout=5)
        return {"version": "model-ind-1", "decision": "REJECT"}

    monkeypatch.setattr(training.build_independent_dataset, "build", fake_build)
    monkeypatch.setattr(training.train_independent, "run", slow_run)

    try:
        assert (
            client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS).status_code
            == 202
        )
        _wait_status(client, "run-12345678", "TRAINING")
        cancel = client.post("/internal/v1/training/runs/run-12345678/cancel", headers=HEADERS)
        assert cancel.status_code == 409
        assert "cannot be interrupted" in cancel.json()["detail"]
    finally:
        release.set()

    assert _wait(client, "run-12345678")["status"] == "COMPLETED"


def test_a_finished_run_cannot_be_cancelled(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    _fake_training(monkeypatch)
    client.post("/internal/v1/training/runs", json=_payload(), headers=HEADERS)
    assert _wait(client, "run-12345678")["status"] == "COMPLETED"

    cancel = client.post("/internal/v1/training/runs/run-12345678/cancel", headers=HEADERS)
    assert cancel.status_code == 409


def test_a_cancelled_run_is_terminal_and_survives_a_restart(
    client: TestClient, tmp_path: Path
):
    record = {
        "runId": "run-cancelled01",
        "family": "independent",
        "status": "CANCELLED",
        "stage": "Cancelled by operator",
        "requestedAt": "2026-11-12T10:00:00+00:00",
        "completedAt": "2026-11-12T10:00:05+00:00",
        "seriesCount": 1,
        "candleCount": 4,
        "datasetVersion": "dsi-20261112100000",
        "modelVersion": None,
        "error": None,
        "result": None,
    }
    path = _record_file(tmp_path, "run-cancelled01")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    training._LOADED_DIR = None

    body = client.get("/internal/v1/training/runs/run-cancelled01", headers=HEADERS).json()
    assert body["status"] == "CANCELLED"
    assert body["modelVersion"] is None
