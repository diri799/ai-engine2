from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import get_settings
from app.models import registry


@pytest.fixture
def artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _entry(version: str, gates: dict[str, bool] | None) -> dict[str, object]:
    entry: dict[str, object] = {
        "version": version,
        "algorithm": "test",
        "featureSchemaVersion": "features-v1",
        "artifactPath": f"models/{version}.joblib",
        "trainedAt": "2026-10-28T00:00:00+00:00",
        "metrics": {},
    }
    if gates is not None:
        entry["promotionGates"] = gates
    return entry


def _write(artifact_dir: Path, entries: list[dict[str, object]]) -> None:
    (artifact_dir / "registry.json").write_text(
        json.dumps({"activeVersion": None, "models": entries, "datasets": []}),
        encoding="utf-8",
    )


def test_set_active_refuses_a_model_that_failed_gates(artifact_dir: Path) -> None:
    _write(
        artifact_dir,
        [
            _entry(
                "failed",
                {"all": False, "auc": False, "brier": True, "enoughSamples": True},
            )
        ],
    )
    with pytest.raises(ValueError, match="auc"):
        registry.set_active("failed")
    assert registry.active_version() is None


def test_set_active_refuses_a_model_without_recorded_gates(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("untested", None)])
    with pytest.raises(ValueError, match="no promotion evaluation"):
        registry.set_active("untested")


def test_set_active_allows_a_model_that_passed_every_gate(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("passed", {"all": True, "auc": True, "brier": True})])
    registry.set_active("passed")
    assert registry.active_version() == "passed"


def test_blockers_lists_only_failed_gates(artifact_dir: Path) -> None:
    blockers = registry.promotion_blockers(
        _entry("mixed", {"all": False, "auc": False, "brier": True, "beatsBaseline": False})
    )
    assert blockers == ["auc", "beatsBaseline"]


def test_promotion_appends_an_audit_event(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("passed", {"all": True, "auc": True, "brier": True})])
    event = registry.set_active("passed", reason="reviewed")
    assert event["action"] == "PROMOTE"
    assert event["fromVersion"] is None
    assert event["toVersion"] == "passed"
    history = registry.latest_history()
    assert len(history) == 1
    assert history[0]["id"] == event["id"]
    assert registry.active_version() == "passed"


def test_a_refused_promotion_does_not_append_history(artifact_dir: Path) -> None:
    _write(
        artifact_dir,
        [_entry("failed", {"all": False, "auc": False, "brier": True})],
    )
    with pytest.raises(ValueError):
        registry.set_active("failed")
    assert registry.latest_history() == []


def test_rollback_records_the_previous_version(artifact_dir: Path) -> None:
    _write(
        artifact_dir,
        [
            _entry("first", {"all": True, "auc": True}),
            _entry("second", {"all": True, "auc": True}),
        ],
    )
    registry.set_active("first")
    event = registry.set_active("second", reason="rollback")
    assert event["fromVersion"] == "first"
    assert event["toVersion"] == "second"
    assert [item["toVersion"] for item in registry.latest_history()] == ["second", "first"]


def test_set_active_refuses_an_independent_family_model(artifact_dir: Path) -> None:
    entry = _entry("indep", {"all": True, "auc": True, "brier": True})
    entry["modelFamily"] = "independent"
    entry["featureSchemaVersion"] = "independent-features-v1"
    _write(artifact_dir, [entry])

    with pytest.raises(ValueError, match="independent family"):
        registry.set_active("indep")
    assert registry.active_version() is None
    assert registry.latest_history() == []


def test_set_active_refuses_a_model_with_a_stale_feature_schema(artifact_dir: Path) -> None:
    entry = _entry("stale", {"all": True, "auc": True, "brier": True})
    entry["featureSchemaVersion"] = "features-v0"
    _write(artifact_dir, [entry])

    with pytest.raises(ValueError, match="feature schema"):
        registry.set_active("stale")
    assert registry.active_version() is None
    assert registry.latest_history() == []
