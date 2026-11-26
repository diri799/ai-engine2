"""Activation policy after the reviewed independent inference path exists.

Independent candidates with every gate passed, eligible evidence and the
independent feature schema may activate; research-only evidence never
qualifies. The technique family keeps its existing policy unchanged.
"""

from __future__ import annotations

from pathlib import Path

import joblib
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


BROKER_EXECUTION_VERSION = "broker-demo-exec-1.0.0"
BROKER_DATASET_VERSION = "dsi-broker-demo-1"


def _broker_entry(version: str) -> dict:
    entry = _ind_entry(version, "BROKER_DEMO_TRADE")
    entry.update(
        {
            "datasetVersion": BROKER_DATASET_VERSION,
            "executionEnvironment": "DEMO",
            "executionAssumptionsVersion": BROKER_EXECUTION_VERSION,
        }
    )
    return entry


def _broker_dataset(version: str = BROKER_DATASET_VERSION) -> dict:
    return {
        "version": version,
        "evidenceSource": "BROKER_DEMO_TRADE",
        "executionEnvironment": "DEMO",
        "executionAssumptionsVersion": BROKER_EXECUTION_VERSION,
    }


def _broker_artifact(entry: dict) -> dict:
    return {
        "version": entry.get("version"),
        "dataset_version": entry.get("datasetVersion"),
        "evidence_source": entry.get("evidenceSource"),
        "execution_environment": entry.get("executionEnvironment"),
        "execution_assumptions_version": entry.get("executionAssumptionsVersion"),
    }


def _register_broker_candidate(
    artifacts: Path,
    version: str = "i-broker-1",
    *,
    model_updates: dict | None = None,
    dataset_updates: dict | None = None,
    artifact_updates: dict | None = None,
) -> dict:
    entry = _broker_entry(version)
    entry.update(model_updates or {})
    dataset = _broker_dataset(entry["datasetVersion"])
    dataset.update(dataset_updates or {})
    registry.upsert_dataset(dataset)
    artifact = _broker_artifact(entry)
    artifact.update(artifact_updates or {})
    artifact_path = artifacts / entry["artifactPath"]
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    registry.upsert_model(entry)
    return entry


def _register_broker_model(
    artifacts: Path, entry: dict, artifact: dict | None = None
) -> None:
    artifact_path = artifacts / entry["artifactPath"]
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_broker_artifact(entry) if artifact is None else artifact, artifact_path)
    registry.upsert_model(entry)


def _assert_broker_refused(version: str, reason_fragment: str) -> None:
    assessment = registry.activation_assessment(version)
    assert assessment["eligible"] is False
    assert any(reason_fragment in reason for reason in assessment["failureReasons"])
    with pytest.raises(ValueError, match=reason_fragment):
        registry.set_active(version)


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


def test_matching_broker_demo_candidate_can_activate(artifacts: Path) -> None:
    _register_broker_candidate(artifacts)

    assessment = registry.activation_assessment("i-broker-1")
    assert assessment["eligible"] is True
    assert assessment["failureReasons"] == []

    event = registry.set_active("i-broker-1", reason="reviewed demo evidence")
    assert event["modelFamily"] == "independent"
    assert registry.active_version("independent") == "i-broker-1"


@pytest.mark.parametrize("environment", ["SIMULATED", None, "MISSING", "REAL"])
def test_broker_demo_requires_demo_environment(
    artifacts: Path, environment: str | None
) -> None:
    if environment == "MISSING":
        entry = _broker_entry("i-broker-1")
        del entry["executionEnvironment"]
        registry.upsert_dataset(_broker_dataset())
        artifact_path = artifacts / "models" / "i-broker-1.joblib"
        artifact_path.parent.mkdir(parents=True)
        joblib.dump(_broker_artifact(entry), artifact_path)
        registry.upsert_model(entry)
    else:
        _register_broker_candidate(
            artifacts, model_updates={"executionEnvironment": environment}
        )

    _assert_broker_refused("i-broker-1", "executionEnvironment=DEMO")


def test_broker_demo_requires_a_linked_dataset(artifacts: Path) -> None:
    entry = _broker_entry("i-broker-1")
    artifact_path = artifacts / entry["artifactPath"]
    artifact_path.parent.mkdir(parents=True)
    joblib.dump(_broker_artifact(entry), artifact_path)
    registry.upsert_model(entry)

    _assert_broker_refused("i-broker-1", "linked BROKER_DEMO_TRADE DEMO dataset")


@pytest.mark.parametrize("dataset_version", ["MISSING", None, "", 42])
def test_broker_demo_requires_nonempty_string_dataset_version(
    artifacts: Path, dataset_version: object
) -> None:
    entry = _broker_entry("i-broker-1")
    dataset = _broker_dataset()
    if dataset_version == "MISSING":
        del entry["datasetVersion"]
        del dataset["version"]
    else:
        entry["datasetVersion"] = dataset_version
        dataset["version"] = dataset_version
    registry.upsert_dataset(dataset)
    _register_broker_model(artifacts, entry)

    _assert_broker_refused("i-broker-1", "datasetVersion")


def test_broker_demo_rejects_dataset_without_version(artifacts: Path) -> None:
    entry = _broker_entry("i-broker-1")
    dataset = _broker_dataset()
    del dataset["version"]
    registry.upsert_dataset(dataset)
    _register_broker_model(artifacts, entry)

    _assert_broker_refused("i-broker-1", "linked BROKER_DEMO_TRADE DEMO dataset")


@pytest.mark.parametrize("dataset_version", ["MISSING", None])
def test_broker_demo_rejects_absent_artifact_dataset_version_with_null_linkage(
    artifacts: Path, dataset_version: object
) -> None:
    entry = _broker_entry("i-broker-1")
    dataset = _broker_dataset()
    if dataset_version == "MISSING":
        del entry["datasetVersion"]
        del dataset["version"]
    else:
        entry["datasetVersion"] = None
        dataset["version"] = None
    registry.upsert_dataset(dataset)
    artifact = _broker_artifact(entry)
    del artifact["dataset_version"]
    _register_broker_model(artifacts, entry, artifact)

    _assert_broker_refused("i-broker-1", "artifact provenance differs from registry")


@pytest.mark.parametrize(
    "duplicate_updates",
    [{}, {"executionEnvironment": "SIMULATED"}],
    ids=["matching-provenance", "conflicting-provenance"],
)
def test_broker_demo_rejects_duplicate_dataset_versions(
    artifacts: Path, duplicate_updates: dict
) -> None:
    registry.upsert_dataset(_broker_dataset())
    duplicate = _broker_dataset()
    duplicate.update(duplicate_updates)
    data = registry.load()
    data["datasets"].append(duplicate)
    registry.save(data)
    _register_broker_model(artifacts, _broker_entry("i-broker-1"))

    _assert_broker_refused("i-broker-1", "exactly one")


@pytest.mark.parametrize("malformed_entry", [None, "not-a-mapping", ["not-a-mapping"]])
@pytest.mark.parametrize("position", ["before", "after"])
def test_broker_demo_rejects_non_mapping_dataset_entries(
    artifacts: Path, malformed_entry: object, position: str
) -> None:
    registry.upsert_dataset(_broker_dataset())
    data = registry.load()
    if position == "before":
        data["datasets"].insert(0, malformed_entry)
    else:
        data["datasets"].append(malformed_entry)
    registry.save(data)
    _register_broker_model(artifacts, _broker_entry("i-broker-1"))

    _assert_broker_refused("i-broker-1", "datasets")


@pytest.mark.parametrize(
    "datasets",
    ["MISSING", None, {"not": "a list"}, "not-a-list", (_broker_dataset(),)],
    ids=["missing", "null", "mapping", "string", "tuple"],
)
def test_broker_demo_rejects_malformed_datasets_container(
    artifacts: Path, monkeypatch: pytest.MonkeyPatch, datasets: object
) -> None:
    _register_broker_model(artifacts, _broker_entry("i-broker-1"))
    data = registry.load()
    if datasets == "MISSING":
        del data["datasets"]
    else:
        data["datasets"] = datasets
    monkeypatch.setattr(registry, "load", lambda: data)

    _assert_broker_refused("i-broker-1", "linked BROKER_DEMO_TRADE DEMO dataset")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evidenceSource", "LIVE_PAPER_TRADE"),
        ("evidenceSource", None),
        ("executionEnvironment", "SIMULATED"),
        ("executionEnvironment", None),
    ],
)
def test_broker_demo_requires_matching_dataset_provenance(
    artifacts: Path, field: str, value: str | None
) -> None:
    _register_broker_candidate(artifacts, dataset_updates={field: value})

    _assert_broker_refused("i-broker-1", "linked BROKER_DEMO_TRADE DEMO dataset")


@pytest.mark.parametrize(
    ("model_version", "dataset_version"),
    [
        ("broker-demo-exec-2.0.0", BROKER_EXECUTION_VERSION),
        (BROKER_EXECUTION_VERSION, "broker-demo-exec-2.0.0"),
        (None, BROKER_EXECUTION_VERSION),
        (BROKER_EXECUTION_VERSION, None),
        (None, None),
        ("broker-demo-exec-2.0.0", "broker-demo-exec-2.0.0"),
    ],
)
def test_broker_demo_requires_canonical_matching_execution_assumptions(
    artifacts: Path, model_version: str | None, dataset_version: str | None
) -> None:
    _register_broker_candidate(
        artifacts,
        model_updates={"executionAssumptionsVersion": model_version},
        dataset_updates={"executionAssumptionsVersion": dataset_version},
    )

    _assert_broker_refused("i-broker-1", "same execution assumptions version")


def test_broker_demo_rejects_missing_artifact_path(artifacts: Path) -> None:
    entry = _broker_entry("i-broker-1")
    del entry["artifactPath"]
    registry.upsert_dataset(_broker_dataset())
    artifact_path = artifacts / "models" / "i-broker-1.joblib"
    artifact_path.parent.mkdir(parents=True)
    joblib.dump(_broker_artifact(entry), artifact_path)
    registry.upsert_model(entry)

    _assert_broker_refused("i-broker-1", "missing artifact path")


def test_broker_demo_rejects_missing_artifact_file(artifacts: Path) -> None:
    entry = _broker_entry("i-broker-1")
    registry.upsert_dataset(_broker_dataset())
    registry.upsert_model(entry)

    _assert_broker_refused("i-broker-1", "unreadable broker artifact")


def test_broker_demo_rejects_unreadable_artifact(artifacts: Path) -> None:
    _register_broker_candidate(artifacts)
    (artifacts / "models" / "i-broker-1.joblib").write_bytes(b"not a joblib artifact")

    _assert_broker_refused("i-broker-1", "unreadable broker artifact")


def test_broker_demo_rejects_non_mapping_artifact(artifacts: Path) -> None:
    _register_broker_candidate(artifacts)
    joblib.dump(["not", "a", "mapping"], artifacts / "models" / "i-broker-1.joblib")

    _assert_broker_refused("i-broker-1", "invalid broker artifact")


def test_broker_demo_rejects_path_escaping_artifact(artifacts: Path) -> None:
    outside = artifacts.parent / "outside-broker.joblib"
    joblib.dump(_broker_artifact(_broker_entry("i-broker-1")), outside)
    entry = _broker_entry("i-broker-1")
    entry["artifactPath"] = "../outside-broker.joblib"
    registry.upsert_dataset(_broker_dataset())
    registry.upsert_model(entry)

    _assert_broker_refused("i-broker-1", "unreadable broker artifact")


@pytest.mark.parametrize(
    ("artifact_key", "different_value"),
    [
        ("evidence_source", "LIVE_PAPER_TRADE"),
        ("execution_environment", "SIMULATED"),
        ("execution_assumptions_version", "broker-demo-exec-2.0.0"),
        ("dataset_version", "dsi-other"),
        ("version", "ind-model-other"),
    ],
)
def test_broker_demo_rejects_artifact_registry_mismatch(
    artifacts: Path, artifact_key: str, different_value: str
) -> None:
    _register_broker_candidate(artifacts, artifact_updates={artifact_key: different_value})

    _assert_broker_refused("i-broker-1", "artifact provenance differs from registry")


@pytest.mark.parametrize(
    "artifact_key",
    [
        "evidence_source",
        "execution_environment",
        "execution_assumptions_version",
        "dataset_version",
        "version",
    ],
)
def test_broker_demo_rejects_missing_artifact_provenance(
    artifacts: Path, artifact_key: str
) -> None:
    _register_broker_candidate(artifacts)
    artifact_path = artifacts / "models" / "i-broker-1.joblib"
    artifact = joblib.load(artifact_path)
    del artifact[artifact_key]
    joblib.dump(artifact, artifact_path)

    _assert_broker_refused("i-broker-1", "artifact provenance differs from registry")


def test_unknown_evidence_source_fails_closed(artifacts: Path) -> None:
    registry.upsert_model(_ind_entry("i-unknown", "UNKNOWN_TRADE"))

    assessment = registry.activation_assessment("i-unknown")
    assert assessment["eligible"] is False
    assert any("research-only" in reason for reason in assessment["failureReasons"])


def test_technique_broker_source_does_not_trigger_independent_artifact_checks(
    artifacts: Path,
) -> None:
    entry = _entry("t-broker")
    entry["evidenceSource"] = "BROKER_DEMO_TRADE"
    entry["executionEnvironment"] = "DEMO"
    registry.upsert_model(entry)

    assert registry.activation_assessment("t-broker")["eligible"] is True
