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


def _gates(**failures: bool) -> dict[str, bool]:
    gates = {name: True for name in registry.required_gates({"modelFamily": "technique"})}
    gates.update(failures)
    gates["all"] = all(value for key, value in gates.items() if key != "all")
    return gates


def _entry(
    version: str,
    gates: dict[str, bool] | None,
    **overrides: object,
) -> dict[str, object]:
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
    entry.update(overrides)
    return entry


def _write(artifact_dir: Path, entries: list[dict[str, object]]) -> None:
    (artifact_dir / "registry.json").write_text(
        json.dumps({"activeVersion": None, "models": entries, "datasets": []}),
        encoding="utf-8",
    )


def test_set_active_refuses_a_model_that_failed_gates(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("failed", _gates(auc=False))])
    with pytest.raises(ValueError, match="auc"):
        registry.set_active("failed")
    assert registry.active_version() is None


def test_set_active_refuses_a_model_that_failed_out_of_sample_performance(
    artifact_dir: Path,
) -> None:
    # selectivePrecision and brier are computed on the out-of-sample slice; a
    # model that fails them must not activate even if every other gate passed.
    _write(artifact_dir, [_entry("oos-failed", _gates(selectivePrecision=False, brier=False))])
    with pytest.raises(ValueError, match="selectivePrecision"):
        registry.set_active("oos-failed")
    assert registry.active_version() is None
    assert registry.latest_history() == []


def test_set_active_refuses_a_model_that_failed_walk_forward(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("wf-failed", _gates(walkForward=False))])
    with pytest.raises(ValueError, match="walkForward"):
        registry.set_active("wf-failed")
    assert registry.active_version() is None
    assert registry.latest_history() == []


def test_set_active_refuses_a_model_that_failed_walk_forward_stability(
    artifact_dir: Path,
) -> None:
    _write(artifact_dir, [_entry("wf-unstable", _gates(walkForwardStability=False))])
    with pytest.raises(ValueError, match="walkForwardStability"):
        registry.set_active("wf-unstable")
    assert registry.active_version() is None
    assert registry.latest_history() == []


def test_set_active_refuses_a_model_without_recorded_gates(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("untested", None)])
    with pytest.raises(ValueError, match="no promotion evaluation"):
        registry.set_active("untested")


def test_set_active_refuses_a_model_missing_a_required_gate(artifact_dir: Path) -> None:
    gates = _gates()
    gates.pop("aucConfidence")
    gates["all"] = all(value for key, value in gates.items() if key != "all")
    _write(artifact_dir, [_entry("partial", gates)])

    with pytest.raises(ValueError, match="aucConfidence"):
        registry.set_active("partial")
    assert registry.active_version() is None


def test_set_active_allows_a_model_that_passed_every_gate(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("passed", _gates())])
    registry.set_active("passed")
    assert registry.active_version() == "passed"


def test_blockers_lists_only_failed_gates(artifact_dir: Path) -> None:
    blockers = registry.promotion_blockers(
        _entry("mixed", _gates(auc=False, beatsBaseline=False))
    )
    assert blockers == ["auc", "beatsBaseline"]


def test_assessment_describes_the_gate_vector_and_schema_compatibility(
    artifact_dir: Path,
) -> None:
    _write(artifact_dir, [_entry("passed", _gates(), modelFamily="technique")])

    assessment = registry.activation_assessment("passed")
    assert assessment["eligible"] is True
    assert assessment["candidateVersion"] == "passed"
    assert assessment["modelFamily"] == "technique"
    assert assessment["gateVector"] == list(registry.required_gates({"modelFamily": "technique"}))
    assert set(assessment["gateResults"]) == set(assessment["gateVector"])
    assert assessment["schemaCompatibility"] == {
        "model": "features-v1",
        "engine": "features-v1",
        "compatible": True,
    }
    assert assessment["failureReasons"] == []


def test_assessment_reports_gate_and_schema_failures(artifact_dir: Path) -> None:
    entry = _entry("stale", _gates(auc=False), featureSchemaVersion="features-v0")
    _write(artifact_dir, [entry])

    assessment = registry.activation_assessment("stale")
    assert assessment["eligible"] is False
    assert assessment["gateResults"]["auc"] is False
    assert assessment["schemaCompatibility"]["compatible"] is False
    joined = " ".join(assessment["failureReasons"])
    assert "auc" in joined
    assert "feature schema" in joined


def test_promotion_appends_an_audit_event(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("passed", _gates())])
    event = registry.set_active("passed", reason="reviewed")
    assert event["action"] == "PROMOTE"
    assert event["fromVersion"] is None
    assert event["toVersion"] == "passed"
    history = registry.latest_history()
    assert len(history) == 1
    assert history[0]["id"] == event["id"]
    assert registry.active_version() == "passed"


def test_a_refused_promotion_does_not_append_history(artifact_dir: Path) -> None:
    _write(artifact_dir, [_entry("failed", _gates(auc=False))])
    with pytest.raises(ValueError):
        registry.set_active("failed")
    assert registry.latest_history() == []


def test_rollback_records_the_previous_version(artifact_dir: Path) -> None:
    _write(
        artifact_dir,
        [_entry("first", _gates()), _entry("second", _gates())],
    )
    registry.set_active("first")
    event = registry.set_active("second", reason="rollback")
    assert event["fromVersion"] == "first"
    assert event["toVersion"] == "second"
    assert [item["toVersion"] for item in registry.latest_history()] == ["second", "first"]


def test_set_active_refuses_research_only_independent_evidence(artifact_dir: Path) -> None:
    gates = {name: True for name in registry.required_gates({"modelFamily": "independent"})}
    gates["all"] = True
    entry = _entry(
        "indep",
        gates,
        modelFamily="independent",
        featureSchemaVersion="independent-features-v1",
        evidenceSource="HISTORICAL_BACKTEST",
    )
    _write(artifact_dir, [entry])

    with pytest.raises(ValueError, match="research-only"):
        registry.set_active("indep")
    assert registry.active_version() is None
    assert registry.active_version("independent") is None
    assert registry.latest_history() == []


def test_set_active_refuses_a_model_with_a_stale_feature_schema(artifact_dir: Path) -> None:
    entry = _entry("stale", _gates(), featureSchemaVersion="features-v0")
    _write(artifact_dir, [entry])

    with pytest.raises(ValueError, match="feature schema"):
        registry.set_active("stale")
    assert registry.active_version() is None
    assert registry.latest_history() == []
