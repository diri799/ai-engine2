"""Activation policy after the reviewed independent inference path exists.

Independent candidates with every gate passed, eligible evidence and the
independent feature schema may activate; research-only evidence never
qualifies. The technique family keeps its existing policy unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import FEATURE_SCHEMA_VERSION
from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA
from app.models import registry
from tests.test_registry_family import _entry, artifacts  # noqa: F401


def _ind_entry(version: str, evidence=None) -> dict:
    entry = _entry(version, "independent")
    if evidence is not None:
        entry["evidenceSource"] = evidence
    return entry


def test_eligible_independent_candidate_can_activate(artifacts: Path) -> None:
    registry.upsert_model(_ind_entry("i-1", "LIVE_PAPER_TRADE"))
    event = registry.set_active("i-1", reason="reviewed")
    assert event["modelFamily"] == "independent"
    assert registry.active_version("independent") == "i-1"
    assert registry.active_version("technique") is None


def test_research_only_evidence_is_refused(artifacts: Path) -> None:
    registry.upsert_model(_ind_entry("i-2", "HISTORICAL_BACKTEST"))
    assessment = registry.activation_assessment("i-2")
    assert assessment["eligible"] is False
    assert any("research-only" in reason for reason in assessment["failureReasons"])
    with pytest.raises(ValueError):
        registry.set_active("i-2")


def test_null_evidence_source_is_tolerated(artifacts: Path) -> None:
    registry.upsert_model(_ind_entry("i-3"))
    assert registry.activation_assessment("i-3")["eligible"] is True


def test_independent_schema_mismatch_is_refused(artifacts: Path) -> None:
    entry = _ind_entry("i-4", "LIVE_PAPER_TRADE")
    entry["featureSchemaVersion"] = FEATURE_SCHEMA_VERSION  # technique schema
    registry.upsert_model(entry)
    assessment = registry.activation_assessment("i-4")
    assert assessment["eligible"] is False
    assert assessment["schemaCompatibility"]["engine"] == INDEPENDENT_FEATURE_SCHEMA


def test_technique_evidence_policy_is_unchanged(artifacts: Path) -> None:
    entry = _entry("t-1")
    entry["evidenceSource"] = "HISTORICAL_BACKTEST"
    registry.upsert_model(entry)
    assert registry.activation_assessment("t-1")["eligible"] is True