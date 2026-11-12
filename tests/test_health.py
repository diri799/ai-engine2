from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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
    yield TestClient(app)
    get_settings.cache_clear()


def test_health_is_process_liveness_only(client: TestClient):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["service"] == "forex-ai-engine"


def test_ready_reports_each_subsystem_separately(client: TestClient):
    body = client.get("/ready").json()
    checks = body["checks"]
    assert body["status"] in {"ok", "degraded"}
    assert checks["application"]["status"] == "up"
    # A missing model is reported, not treated as an engine fault.
    assert checks["model"]["status"] in {"ready", "none"}
    assert checks["featureSchema"]["status"] == "up"
    assert checks["featureSchema"]["independentFeatureCount"] > 0
    assert checks["learning"]["artifactDirWritable"] is True
    assert isinstance(checks["learning"]["registryPresent"], bool)
    assert body["status"] == "ok"


def test_ready_degrades_when_the_learning_store_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()

    def fail(self: Path, *args: object, **kwargs: object) -> int:
        raise OSError("read-only filesystem")

    monkeypatch.setattr(Path, "write_text", fail)
    try:
        with TestClient(app) as test_client:
            body = test_client.get("/ready").json()
    finally:
        get_settings.cache_clear()

    assert body["status"] == "degraded"
    assert body["checks"]["learning"]["status"] == "degraded"
    assert body["checks"]["learning"]["artifactDirWritable"] is False
    assert "read-only filesystem" in (body["checks"]["learning"]["detail"] or "")


def test_model_info_and_feature_schema_require_the_service_token(client: TestClient):
    assert client.get("/internal/v1/model/info").status_code == 401
    assert client.get("/internal/v1/features/schema").status_code == 401

    info = client.get("/internal/v1/model/info", headers=HEADERS).json()
    assert "activeModel" in info
    assert isinstance(info["models"], list)

    schema = client.get("/internal/v1/features/schema", headers=HEADERS).json()
    assert schema["technique"]["version"]
    assert schema["independent"]["version"]
    assert schema["independent"]["minBars"] > 0
    names = {feature["name"] for feature in schema["independent"]["features"]}
    assert "atr_pct" in names
    assert "ret_20" in names
    units = {feature["name"]: feature["unit"] for feature in schema["independent"]["features"]}
    assert units["atr_pct"] == "fraction_of_price"
    assert units["ret_1"] == "fraction"
