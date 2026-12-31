"""Raw model-state export endpoints used by the backend's durable snapshot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

HEADERS = {"x-service-token": "test-service-token"}


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    yield target
    get_settings.cache_clear()


def _seed_registry(artifacts: Path, models: list[dict[str, object]] | None = None) -> dict[str, object]:
    registry = {
        "activeVersion": "t-1",
        "activeTechnique": "t-1",
        "activeIndependent": None,
        "models": models if models is not None else [
            {"version": "t-1", "artifactPath": "models/t-1.joblib"},
        ],
        "datasets": [{"version": "ds-1", "path": "datasets/ds-1.csv"}],
        "datasetFailures": [{"id": "failure-1", "reason": "not enough samples"}],
        "history": [
            {
                "id": "event-1",
                "action": "PROMOTE",
                "fromVersion": None,
                "toVersion": "t-1",
                "reason": "fixture",
                "occurredAt": "2026-11-01T00:00:00+00:00",
            }
        ],
    }
    (artifacts / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
    return registry


def test_registry_export_requires_the_service_token(artifacts: Path) -> None:
    _seed_registry(artifacts)
    client = TestClient(app)
    assert client.get("/internal/v1/state/registry").status_code == 401
    assert client.get(
        "/internal/v1/state/registry", headers={"x-service-token": "wrong-token"}
    ).status_code == 401


def test_registry_export_returns_the_full_raw_registry(artifacts: Path) -> None:
    seed = _seed_registry(artifacts)
    client = TestClient(app)
    response = client.get("/internal/v1/state/registry", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body == seed
    # The trimmed /internal/models response omits history; the export must not.
    assert body["history"] == seed["history"]
    assert body["datasetFailures"] == seed["datasetFailures"]


def test_artifact_export_returns_raw_bytes_with_integrity_headers(artifacts: Path) -> None:
    _seed_registry(artifacts)
    payload = b"not-really-a-joblib-artifact-but-raw-bytes"
    target = artifacts / "models" / "t-1.joblib"
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)
    client = TestClient(app)

    response = client.get("/internal/v1/models/t-1/artifact", headers=HEADERS)
    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-type"] == "application/octet-stream"
    assert response.headers["x-artifact-sha256"] == hashlib.sha256(payload).hexdigest()
    assert response.headers["x-artifact-path"] == "models/t-1.joblib"
    assert response.headers["x-artifact-size"] == str(len(payload))


def test_artifact_export_requires_the_service_token(artifacts: Path) -> None:
    _seed_registry(artifacts)
    target = artifacts / "models" / "t-1.joblib"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"bytes")
    client = TestClient(app)
    assert client.get("/internal/v1/models/t-1/artifact").status_code == 401
    assert client.get(
        "/internal/v1/models/t-1/artifact", headers={"x-service-token": "wrong-token"}
    ).status_code == 401


def test_artifact_export_returns_404_for_unknown_version_or_missing_file(artifacts: Path) -> None:
    _seed_registry(
        artifacts,
        models=[
            {"version": "t-1", "artifactPath": "models/missing.joblib"},
        ],
    )
    client = TestClient(app)
    assert client.get("/internal/v1/models/unknown/artifact", headers=HEADERS).status_code == 404
    assert client.get("/internal/v1/models/t-1/artifact", headers=HEADERS).status_code == 404


@pytest.mark.parametrize(
    "artifact_path",
    [
        "../secret.joblib",
        "models/../secret.joblib",
        "models/./secret.joblib",
        "/etc/passwd",
        "models\\t-1.joblib",
        "datasets/t-1.joblib",
        "models//t-1.joblib",
        "models/",
        "models",
        "models/\x00bad",
    ],
)
def test_artifact_export_rejects_paths_outside_models(
    artifacts: Path, artifact_path: str
) -> None:
    secret = artifacts.parent / "secret.joblib"
    secret.write_bytes(b"top-secret")
    _seed_registry(
        artifacts,
        models=[{"version": "t-1", "artifactPath": artifact_path}],
    )
    client = TestClient(app)
    response = client.get("/internal/v1/models/t-1/artifact", headers=HEADERS)
    assert response.status_code == 400
    assert b"top-secret" not in response.content
