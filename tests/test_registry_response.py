"""The registry API must preserve evidence-source metadata on the wire.

The backend sync persists ``evidenceSource`` and ``executionAssumptionsVersion``
from this response. A response model that drops them silently untags every
synced dataset and candidate — caught by the Stage 2 live-paper walkthrough,
which the mocked integration suites could not see.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from app.models import registry
from training.train_independent import ACTIVATION_BLOCK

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


def _dataset(version: str, evidence_source: str, execution_version: str | None) -> dict:
    return {
        "version": version,
        "path": f"datasets/{version}.csv.gz",
        "sampleCount": 80,
        "pairCount": 1,
        "windowStart": "2026-10-20T00:00:00+00:00",
        "windowEnd": "2026-11-03T08:00:00+00:00",
        "featureSchemaVersion": "independent-features-v1",
        "labelDefinition": "cost-adjusted verdict sign",
        "checksum": "fixture",
        "createdAt": "2026-11-15T00:00:00+00:00",
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        "evidenceSource": evidence_source,
        "executionAssumptionsVersion": execution_version,
    }


def test_registry_response_preserves_evidence_source_and_execution_version(artifacts: Path) -> None:
    registry.upsert_dataset(_dataset("dsi-20261115000000", "LIVE_PAPER_TRADE", "paper-exec-1.0.0"))
    registry.upsert_dataset(_dataset("dsi-20261115000001", "HISTORICAL_BACKTEST", None))
    registry.upsert_model({
        "version": "ind-model-20261115000000",
        "algorithm": "gradient_boosting",
        "featureSchemaVersion": "independent-features-v1",
        "artifactPath": "models/ind-model-20261115000000.joblib",
        "trainedAt": "2026-11-15T00:00:00+00:00",
        "trainingWindowStart": None,
        "trainingWindowEnd": None,
        "sampleCount": 80,
        "metrics": {},
        "datasetVersion": "dsi-20261115000000",
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        "evidenceSource": "LIVE_PAPER_TRADE",
        "executionAssumptionsVersion": "paper-exec-1.0.0",
        "activationBlocked": True,
        "activationBlockedReason": ACTIVATION_BLOCK,
    })

    response = TestClient(app).get("/internal/models", headers=HEADERS)

    assert response.status_code == 200
    payload = response.json()
    live = next(d for d in payload["datasets"] if d["version"] == "dsi-20261115000000")
    assert live["evidenceSource"] == "LIVE_PAPER_TRADE"
    assert live["executionAssumptionsVersion"] == "paper-exec-1.0.0"
    replay = next(d for d in payload["datasets"] if d["version"] == "dsi-20261115000001")
    assert replay["evidenceSource"] == "HISTORICAL_BACKTEST"
    assert replay["executionAssumptionsVersion"] is None
    model = payload["models"][0]
    assert model["evidenceSource"] == "LIVE_PAPER_TRADE"
    assert model["executionAssumptionsVersion"] == "paper-exec-1.0.0"
    assert model["activationBlocked"] is True