"""Family slots on the engine API surface: registry, health, ready, info, reload.

Pydantic response models strip undeclared fields, so these tests assert the
raw JSON keys the backend sync and health probes consume.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA
from app.main import app
from app.models import registry
from tests.test_promotion_api import (  # noqa: F401
    HEADERS,
    _artifact,
    _entry,
    _gates,
    _independent_artifact,
    _write,
    artifacts,
)


def _wire_fields(entry: dict[str, object]) -> dict[str, object]:
    # ModelArtifactInfo requires these on the wire; the promotion helpers omit
    # them because those tests never serialise the registry response.
    entry.update(
        {"trainingWindowStart": None, "trainingWindowEnd": None, "sampleCount": 240}
    )
    return entry


def _ind_entry(artifacts: Path, version: str) -> dict[str, object]:
    gates = {name: True for name in registry.required_gates({"modelFamily": "independent"})}
    gates["all"] = True
    entry = {
        "version": version,
        "algorithm": "logistic",
        "featureSchemaVersion": INDEPENDENT_FEATURE_SCHEMA,
        "artifactPath": _independent_artifact(artifacts, version),
        "trainedAt": "2026-11-01T00:00:00+00:00",
        "metrics": {"rocAuc": 0.6},
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        "evidenceSource": "LIVE_PAPER_TRADE",
        "promotionGates": gates,
    }
    return _wire_fields(entry)


def test_registry_response_exposes_family_slots(artifacts: Path) -> None:
    _write(
        artifacts,
        [
            _wire_fields(_entry("t-1", _artifact(artifacts, "t-1"), _gates())),
            _ind_entry(artifacts, "i-1"),
        ],
    )
    client = TestClient(app)
    assert client.post(
        "/internal/models/t-1/activate", headers=HEADERS, json={"operator": "admin"}
    ).status_code == 200
    assert client.post(
        "/internal/models/i-1/activate", headers=HEADERS, json={"operator": "admin"}
    ).status_code == 200

    body = client.get("/internal/models", headers=HEADERS).json()
    assert body["activeTechnique"] == "t-1"
    assert body["activeIndependent"] == "i-1"
    assert body["activeVersion"] == "t-1"


def test_health_reports_independent_model(artifacts: Path) -> None:
    _write(artifacts, [_ind_entry(artifacts, "i-1")])
    client = TestClient(app)
    assert client.post(
        "/internal/models/i-1/activate", headers=HEADERS, json={"operator": "admin"}
    ).status_code == 200

    body = client.get("/health").json()
    assert body["activeIndependentModel"] == "i-1"
    assert body["activeModel"] is None


def test_ready_and_model_info_report_the_independent_slot(artifacts: Path) -> None:
    _write(artifacts, [_ind_entry(artifacts, "i-1")])
    client = TestClient(app)
    assert client.post(
        "/internal/models/i-1/activate", headers=HEADERS, json={"operator": "admin"}
    ).status_code == 200

    ready = client.get("/ready").json()
    assert ready["checks"]["model"]["activeIndependentModel"] == "i-1"
    assert ready["checks"]["model"]["independentError"] is None

    info = client.get("/internal/v1/model/info", headers=HEADERS).json()
    assert info["activeIndependentModel"] == "i-1"
    assert info["independentLoadError"] is None
    assert info["activeModel"] is None


def test_reload_endpoint_reloads_registry(artifacts: Path) -> None:
    _write(artifacts, [_ind_entry(artifacts, "i-1")])
    # Seed the slot through the registry only; inference has not loaded it.
    registry.set_active("i-1", reason="seeded")
    client = TestClient(app)

    response = client.post("/internal/models/reload", headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["independentVersion"] == "i-1"
    assert client.post("/internal/models/reload").status_code == 401