from __future__ import annotations

from pathlib import Path

import pytest

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA
from app.models import registry


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _entry(version: str, family: str = "technique") -> dict:
    schema = INDEPENDENT_FEATURE_SCHEMA if family == "independent" else FEATURE_SCHEMA_VERSION
    return {
        "version": version,
        "modelFamily": family,
        "featureSchemaVersion": schema,
        "artifactPath": f"models/{version}.joblib",
        "metrics": {},
        "promotionGates": {name: True for name in registry.REQUIRED_GATES} | {"all": True},
    }


def test_technique_promotion_mirrors_legacy_slot(artifacts: Path) -> None:
    registry.upsert_model(_entry("t-1"))
    event = registry.set_active("t-1", reason="test")
    assert event["modelFamily"] == "technique"
    assert registry.active_version() == "t-1"
    assert registry.active_version("technique") == "t-1"
    assert registry.active_version("independent") is None
    snap = registry.snapshot()
    assert snap["activeVersion"] == "t-1"
    assert snap["activeTechnique"] == "t-1"
    assert snap["activeIndependent"] is None


def test_second_technique_promotion_records_previous(artifacts: Path) -> None:
    registry.upsert_model(_entry("t-1"))
    registry.upsert_model(_entry("t-2"))
    registry.set_active("t-1")
    event = registry.set_active("t-2")
    assert event["fromVersion"] == "t-1"
    assert event["toVersion"] == "t-2"
    assert registry.active_version("technique") == "t-2"


def test_independent_slot_is_isolated_from_technique(artifacts: Path) -> None:
    registry.upsert_model(_entry("t-1"))
    registry.upsert_model(_entry("i-1", "independent"))
    registry.set_active("t-1")
    # Seed the independent slot directly: the activation block is lifted in T5.
    data = registry.load()
    data["activeIndependent"] = "i-1"
    registry.save(data)
    assert registry.active_version("independent") == "i-1"
    assert registry.active_version("technique") == "t-1"
    assert registry.snapshot()["activeVersion"] == "t-1"


def test_legacy_registry_falls_back_for_technique_only(artifacts: Path) -> None:
    registry.upsert_model(_entry("t-legacy"))
    registry.save({"activeVersion": "t-legacy", "models": registry.load()["models"],
                   "datasets": [], "datasetFailures": [], "history": []})
    assert registry.active_version("technique") == "t-legacy"
    assert registry.active_version("independent") is None


def test_legacy_active_pointing_at_independent_is_not_technique(artifacts: Path) -> None:
    registry.upsert_model(_entry("i-legacy", "independent"))
    registry.save({"activeVersion": "i-legacy", "models": registry.load()["models"],
                   "datasets": [], "datasetFailures": [], "history": []})
    assert registry.active_version("technique") is None


def test_deactivate_clears_technique_slot_and_legacy(artifacts: Path) -> None:
    registry.upsert_model(_entry("t-1"))
    registry.set_active("t-1")
    event = registry.set_active(None, reason="stand down")
    assert event["action"] == "DEACTIVATE"
    assert registry.active_version("technique") is None
    assert registry.load()["activeVersion"] is None


def test_set_active_rejects_family_mismatch(artifacts: Path) -> None:
    registry.upsert_model(_entry("t-1"))
    with pytest.raises(ValueError):
        registry.set_active("t-1", family="independent")