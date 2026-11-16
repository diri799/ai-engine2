"""Promotion endpoint: every attempt is audited and refusals change nothing."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.features.feature_builder import FEATURE_NAMES
from app.independent.features import FEATURE_NAMES as INDEPENDENT_FEATURE_NAMES
from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA
from app.main import app
from app.models import promotion_audit, registry
from app.models.calibration import fit_calibrator
from app.models.inference import model_service

HEADERS = {"x-service-token": "test-service-token"}


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    model_service._active = None
    model_service._error = None
    model_service._active_independent = None
    model_service._independent_error = None
    model_service._loaded = False
    yield target
    model_service._active = None
    model_service._error = None
    model_service._active_independent = None
    model_service._independent_error = None
    model_service._loaded = False
    get_settings.cache_clear()


def _gates(**failures: bool) -> dict[str, bool]:
    gates = {name: True for name in registry.required_gates({"modelFamily": "technique"})}
    gates.update(failures)
    gates["all"] = all(value for key, value in gates.items() if key != "all")
    return gates


def _artifact(artifacts: Path, version: str) -> str:
    model = LogisticRegression().fit(
        np.array([[0.0] * len(FEATURE_NAMES), [1.0] * len(FEATURE_NAMES)]),
        np.array([0, 1]),
    )
    calibrator = fit_calibrator(
        np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8])
    )
    relative = f"models/{version}.joblib"
    target = artifacts / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "calibrator": calibrator,
            "feature_names": list(FEATURE_NAMES),
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "version": version,
            "timeframes": ["1h"],
            "timeframe_minutes": 60,
            "horizon_bars": 12,
            "trained_at": "2026-11-01T00:00:00+00:00",
            "metrics": {"calibration": {"expectedCalibrationError": 0.05}},
        },
        target,
    )
    return relative


def _entry(version: str, artifact_path: str, gates: dict[str, bool]) -> dict[str, object]:
    return {
        "version": version,
        "algorithm": "logistic",
        "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
        "artifactPath": artifact_path,
        "trainedAt": "2026-11-01T00:00:00+00:00",
        "metrics": {"rocAuc": 0.6},
        "modelFamily": "technique",
        "promotionGates": gates,
    }


def _write(artifacts: Path, entries: list[dict[str, object]]) -> None:
    (artifacts / "registry.json").write_text(
        json.dumps({"activeVersion": None, "models": entries, "datasets": []}),
        encoding="utf-8",
    )


def test_a_gate_refusal_is_audited_and_leaves_the_active_model_unchanged(
    artifacts: Path,
) -> None:
    _write(
        artifacts,
        [
            _entry("approved", _artifact(artifacts, "approved"), _gates()),
            _entry("failed", _artifact(artifacts, "failed"), _gates(auc=False)),
        ],
    )
    client = TestClient(app)
    first = client.post(
        "/internal/models/approved/activate",
        headers=HEADERS,
        json={"operator": "admin-1", "reason": "initial promotion"},
    )
    assert first.status_code == 200
    assert registry.active_version() == "approved"

    refused = client.post(
        "/internal/models/failed/activate",
        headers=HEADERS,
        json={"operator": "admin-2", "reason": "review"},
    )
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert "auc" in detail["message"]
    audit = detail["audit"]
    assert audit["outcome"] == "REFUSED"
    assert audit["candidateVersion"] == "failed"
    assert audit["modelFamily"] == "technique"
    assert "auc" in audit["gateVector"]
    assert audit["gateResults"]["auc"] is False
    assert audit["operator"] == "admin-2"
    assert audit["reason"] == "review"
    assert audit["schemaCompatibility"] == {
        "model": FEATURE_SCHEMA_VERSION,
        "engine": FEATURE_SCHEMA_VERSION,
        "compatible": True,
    }
    assert audit["occurredAt"]
    assert audit["auditResult"]["outcome"] == "REFUSED"

    # The refusal is durably recorded by the engine and did not change the
    # active model or append a promotion event.
    assert promotion_audit.tail(1)[0]["id"] == audit["id"]
    assert registry.active_version() == "approved"
    assert [item["toVersion"] for item in registry.latest_history()] == ["approved"]


def test_successful_activation_and_rollback_record_both_versions(artifacts: Path) -> None:
    _write(
        artifacts,
        [
            _entry("old", _artifact(artifacts, "old"), _gates()),
            _entry("new", _artifact(artifacts, "new"), _gates()),
        ],
    )
    client = TestClient(app)
    assert client.post(
        "/internal/models/old/activate",
        headers=HEADERS,
        json={"operator": "admin-1"},
    ).status_code == 200

    response = client.post(
        "/internal/models/new/activate",
        headers=HEADERS,
        json={"operator": "admin-2", "reason": "scheduled review", "action": "ROLLBACK"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["activeVersion"] == "new"
    assert payload["event"]["fromVersion"] == "old"
    assert payload["event"]["toVersion"] == "new"
    assert payload["audit"]["outcome"] == "ACTIVATED"
    assert payload["audit"]["auditResult"]["eventId"] == payload["event"]["id"]
    assert registry.active_version() == "new"
    assert [item["toVersion"] for item in registry.latest_history()] == ["new", "old"]


def test_activation_loads_the_model_into_inference_and_predictions_reference_the_version(
    artifacts: Path,
) -> None:
    _write(artifacts, [_entry("approved", _artifact(artifacts, "approved"), _gates())])
    client = TestClient(app)
    assert client.post(
        "/internal/models/approved/activate",
        headers=HEADERS,
        json={"operator": "admin-1", "reason": "every gate passed"},
    ).status_code == 200

    # Activation must leave a serving model loaded, not just a registry flag.
    assert model_service.active is not None
    assert model_service.active.version == "approved"

    # A fresh load (as after a restart) reads the active version and serves it.
    reloaded = model_service.load()
    assert reloaded is not None
    assert reloaded.version == "approved"

    features = {name: 0.5 for name in FEATURE_NAMES}
    prediction = reloaded.predict(features)
    assert prediction is not None
    assert prediction.model_version == "approved"
    assert prediction.calibrated is True
    assert 0.0 <= prediction.value <= 1.0
    assert prediction.horizon_minutes == 12 * 60


def test_an_unloadable_artifact_is_refused_without_moving_the_active_model(
    artifacts: Path,
) -> None:
    _write(
        artifacts,
        [
            _entry("approved", _artifact(artifacts, "approved"), _gates()),
            _entry("broken", "models/broken.joblib", _gates()),
        ],
    )
    client = TestClient(app)
    assert client.post(
        "/internal/models/approved/activate",
        headers=HEADERS,
        json={"operator": "admin-1"},
    ).status_code == 200

    refused = client.post(
        "/internal/models/broken/activate",
        headers=HEADERS,
        json={"operator": "admin-1"},
    )
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert "artifact" in detail["message"]
    assert detail["audit"]["failureReasons"] == [detail["message"]]
    assert registry.active_version() == "approved"
    assert [item["toVersion"] for item in registry.latest_history()] == ["approved"]


def test_an_unknown_version_is_refused_and_audited(artifacts: Path) -> None:
    _write(artifacts, [])
    client = TestClient(app)

    refused = client.post(
        "/internal/models/missing/activate",
        headers=HEADERS,
        json={"operator": "admin-1"},
    )
    assert refused.status_code == 404
    detail = refused.json()["detail"]
    assert detail["audit"]["outcome"] == "REFUSED"
    assert detail["audit"]["schemaCompatibility"]["compatible"] is False
    assert registry.active_version() is None
    assert registry.latest_history() == []


def _independent_artifact(artifacts: Path, version: str) -> str:
    model = LogisticRegression().fit(
        np.array(
            [[0.0] * len(INDEPENDENT_FEATURE_NAMES), [1.0] * len(INDEPENDENT_FEATURE_NAMES)]
        ),
        np.array([0, 1]),
    )
    calibrator = fit_calibrator(
        np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8])
    )
    relative = f"models/{version}.joblib"
    target = artifacts / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "calibrator": calibrator,
            "feature_names": list(INDEPENDENT_FEATURE_NAMES),
            "feature_schema_version": INDEPENDENT_FEATURE_SCHEMA,
            "model_family": "independent",
            "version": version,
            "timeframes": ["1h"],
            "timeframe_minutes": 60,
            "horizon_bars": 12,
            "trained_at": "2026-11-01T00:00:00+00:00",
            "metrics": {
                "calibration": {"expectedCalibrationError": 0.05},
                "decisionThreshold": 0.5,
            },
        },
        target,
    )
    return relative


def test_independent_activation_serves_the_independent_slot_only(artifacts: Path) -> None:
    gates = {name: True for name in registry.required_gates({"modelFamily": "independent"})}
    gates["all"] = True
    entry = {
        "version": "ind-live",
        "algorithm": "logistic",
        "featureSchemaVersion": INDEPENDENT_FEATURE_SCHEMA,
        "artifactPath": _independent_artifact(artifacts, "ind-live"),
        "trainedAt": "2026-11-01T00:00:00+00:00",
        "metrics": {"rocAuc": 0.6},
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        "evidenceSource": "LIVE_PAPER_TRADE",
        "promotionGates": gates,
    }
    _write(artifacts, [entry])
    client = TestClient(app)

    response = client.post(
        "/internal/models/ind-live/activate",
        headers=HEADERS,
        json={"operator": "admin-1", "reason": "reviewed inference path"},
    )
    assert response.status_code == 200
    assert response.json()["audit"]["outcome"] == "ACTIVATED"
    assert response.json()["audit"]["modelFamily"] == "independent"

    # The independent slot serves the model; the technique slot stays untouched.
    assert model_service.active_independent is not None
    assert model_service.active_independent.version == "ind-live"
    assert registry.active_version("independent") == "ind-live"
    assert registry.active_version() is None
    assert model_service.active is None
