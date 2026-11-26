"""File-based model registry.

The registry is the single source of truth for which model, if any, is
allowed to produce calibrated probabilities. It is deliberately explicit:

* a model is registered as CANDIDATE with its metrics and evaluations;
* promotion is an explicit action (CLI ``--promote`` or an authenticated
  internal API call) that applies the documented gates;
* rollback means activating an older, previously evaluated version.

Nothing here trains or evaluates; see ``training/``.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.independent.evidence_policy import counts_toward_promotion
from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA

_LOCK = threading.RLock()
BROKER_DEMO_EXECUTION_VERSION = "broker-demo-exec-1.0.0"


def registry_path() -> Path:
    return get_settings().artifact_dir / "registry.json"


def models_dir() -> Path:
    path = get_settings().artifact_dir / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def datasets_dir() -> Path:
    path = get_settings().artifact_dir / "datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _empty() -> dict[str, Any]:
    return {
        "activeVersion": None,
        "activeTechnique": None,
        "activeIndependent": None,
        "models": [],
        "datasets": [],
        "datasetFailures": [],
        "history": [],
    }


def load() -> dict[str, Any]:
    path = registry_path()
    if not path.is_file():
        return _empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty()
    if not isinstance(data, dict):
        return _empty()
    data.setdefault("activeVersion", None)
    data.setdefault("activeTechnique", None)
    data.setdefault("activeIndependent", None)
    data.setdefault("models", [])
    data.setdefault("datasets", [])
    data.setdefault("datasetFailures", [])
    data.setdefault("history", [])
    if not isinstance(data["models"], list):
        data["models"] = []
    if not isinstance(data["datasets"], list):
        data["datasets"] = []
    if not isinstance(data["datasetFailures"], list):
        data["datasetFailures"] = []
    if not isinstance(data["history"], list):
        data["history"] = []
    return data


def save(registry: dict[str, Any]) -> None:
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def upsert_model(entry: dict[str, Any]) -> dict[str, Any]:
    """Insert or replace a model entry, preserving existing evaluations."""
    with _LOCK:
        registry = load()
        existing = next(
            (model for model in registry["models"] if model.get("version") == entry.get("version")),
            None,
        )
        if existing is not None:
            merged = {**existing, **entry}
            if "evaluations" not in entry and existing.get("evaluations"):
                merged["evaluations"] = existing["evaluations"]
            index = registry["models"].index(existing)
            registry["models"][index] = merged
        else:
            registry["models"].append(entry)
        save(registry)
        return registry


def upsert_dataset(entry: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        registry = load()
        existing = next(
            (dataset for dataset in registry["datasets"] if dataset.get("version") == entry.get("version")),
            None,
        )
        if existing is not None:
            registry["datasets"][registry["datasets"].index(existing)] = {**existing, **entry}
        else:
            registry["datasets"].append(entry)
        save(registry)
        return registry


def record_failed_dataset(entry: dict[str, Any]) -> dict[str, Any]:
    """Append a failed dataset build so aborts are visible instead of silent."""
    with _LOCK:
        registry = load()
        record = {"id": uuid.uuid4().hex, "recordedAt": utc_now(), **entry}
        registry["datasetFailures"] = (registry["datasetFailures"] + [record])[-50:]
        save(registry)
        return registry


def find_model(version: str) -> dict[str, Any] | None:
    return next((model for model in load()["models"] if model.get("version") == version), None)


def _family_of(entry: dict[str, Any]) -> str:
    return entry.get("modelFamily") or "technique"


def _slot_key(family: str) -> str:
    return "activeIndependent" if family == "independent" else "activeTechnique"


#: Gates every candidate is evaluated against before it may serve probabilities.
#: A gate that was never recorded counts as a failure: a metric set produced by
#: an older, weaker evaluation cannot silently qualify a model.
REQUIRED_GATES: tuple[str, ...] = (
    "enoughSamples",
    "auc",
    "aucConfidence",
    "brier",
    "brierSkill",
    "calibration",
    "selectivePrecision",
    "beatsBaseline",
    "walkForward",
    "walkForwardStability",
    "sliceIntegrity",
    "beatsActive",
    "activationSupported",
)


def required_gates(model: dict[str, Any]) -> tuple[str, ...]:
    """Gate names a model of this family must record as passed.

    Both families now require beatsActive; the independent trainer records it
    family-scoped (only an active independent model is a valid incumbent).
    """
    return REQUIRED_GATES


def promotion_blockers(model: dict[str, Any]) -> list[str]:
    """Return the gates a model failed. Missing gates are treated as a failure."""
    gates = model.get("promotionGates")
    if not isinstance(gates, dict) or "all" not in gates:
        return ["no promotion evaluation recorded"]
    missing = [name for name in required_gates(model) if name not in gates]
    failed = [
        name for name, passed in gates.items() if name != "all" and passed is not True
    ]
    return sorted(set(missing) | set(failed))


def _broker_dataset_matches(
    registry: dict[str, Any], entry: dict[str, Any]
) -> tuple[bool, str]:
    dataset_version = entry.get("datasetVersion")
    if not isinstance(dataset_version, str) or not dataset_version:
        return (
            False,
            f"Model {entry.get('version')} requires a nonempty string datasetVersion "
            "for BROKER_DEMO_TRADE evidence",
        )
    datasets = registry.get("datasets")
    if not isinstance(datasets, list) or any(
        not isinstance(item, Mapping) for item in datasets
    ):
        return (
            False,
            f"Model {entry.get('version')} requires registry datasets to be a list of "
            "mappings with exactly one linked BROKER_DEMO_TRADE DEMO dataset",
        )
    matching_datasets = [
        item for item in datasets if item.get("version") == dataset_version
    ]
    if len(matching_datasets) != 1:
        return (
            False,
            f"Model {entry.get('version')} requires exactly one linked "
            "BROKER_DEMO_TRADE DEMO dataset with datasetVersion "
            f"{dataset_version!r}",
        )
    dataset = matching_datasets[0]
    if (
        dataset.get("evidenceSource") != "BROKER_DEMO_TRADE"
        or dataset.get("executionEnvironment") != "DEMO"
    ):
        return (
            False,
            f"Model {entry.get('version')} requires a linked BROKER_DEMO_TRADE DEMO dataset",
        )
    if (
        entry.get("executionAssumptionsVersion") != BROKER_DEMO_EXECUTION_VERSION
        or dataset.get("executionAssumptionsVersion") != BROKER_DEMO_EXECUTION_VERSION
    ):
        return (
            False,
            f"Model {entry.get('version')} and its linked dataset must record the same "
            f"execution assumptions version {BROKER_DEMO_EXECUTION_VERSION}",
        )
    return True, ""


def _broker_artifact_matches(entry: dict[str, Any]) -> tuple[bool, str]:
    try:
        relative_path = entry.get("artifactPath")
        if not isinstance(relative_path, str) or not relative_path:
            return False, "missing artifact path"
        root = get_settings().artifact_dir.resolve()
        artifact_path = (root / relative_path).resolve()
        artifact_path.relative_to(root)
        artifact = joblib.load(artifact_path)
    except Exception:
        return False, "unreadable broker artifact"
    if not isinstance(artifact, dict):
        return False, "invalid broker artifact"
    expected = {
        "version": entry.get("version"),
        "dataset_version": entry.get("datasetVersion"),
        "evidence_source": entry.get("evidenceSource"),
        "execution_environment": entry.get("executionEnvironment"),
        "execution_assumptions_version": entry.get("executionAssumptionsVersion"),
    }
    if any(
        key not in artifact or artifact[key] != value
        for key, value in expected.items()
    ):
        return False, "artifact provenance differs from registry"
    return True, ""


def _assessment(registry: dict[str, Any], version: str) -> dict[str, Any]:
    entry = next(
        (model for model in registry["models"] if model.get("version") == version),
        None,
    )
    if entry is None:
        return {
            "eligible": False,
            "candidateVersion": version,
            "modelFamily": None,
            "gateVector": list(REQUIRED_GATES),
            "gateResults": {},
            "failureReasons": [f"unknown model version {version}"],
            "schemaCompatibility": {
                "model": None,
                "engine": FEATURE_SCHEMA_VERSION,
                "compatible": False,
            },
        }
    gates = entry.get("promotionGates")
    gate_results = (
        {name: value for name, value in gates.items() if name != "all"}
        if isinstance(gates, dict)
        else {}
    )
    family = entry.get("modelFamily") or "technique"
    model_schema = entry.get("featureSchemaVersion")
    engine_schema = (
        INDEPENDENT_FEATURE_SCHEMA if family == "independent" else FEATURE_SCHEMA_VERSION
    )
    schema_ok = model_schema == engine_schema
    reasons: list[str] = []
    if family == "independent":
        evidence_source = entry.get("evidenceSource")
        execution_environment = entry.get("executionEnvironment")
        if evidence_source is not None and not counts_toward_promotion(
            evidence_source, execution_environment
        ):
            reasons.append(
                f"Model {version} was trained on {evidence_source} evidence, which is "
                "research-only and never qualifies a model for promotion"
            )
        if evidence_source == "BROKER_DEMO_TRADE":
            if execution_environment != "DEMO":
                reasons.append(
                    f"Model {version} must have executionEnvironment=DEMO for "
                    "BROKER_DEMO_TRADE evidence"
                )
            dataset_matches, dataset_reason = _broker_dataset_matches(registry, entry)
            if not dataset_matches:
                reasons.append(dataset_reason)
            artifact_matches, artifact_reason = _broker_artifact_matches(entry)
            if not artifact_matches:
                reasons.append(artifact_reason)
    if not schema_ok:
        reasons.append(
            f"Model {version} uses feature schema {model_schema!r}, but the engine "
            f"serves {engine_schema!r} for the {family} family"
        )
    blockers = promotion_blockers(entry)
    if blockers:
        reasons.append(
            f"Model {version} did not pass promotion gates: {', '.join(blockers)}"
        )
    return {
        "eligible": not reasons,
        "candidateVersion": version,
        "modelFamily": family,
        "gateVector": list(required_gates(entry)),
        "gateResults": gate_results,
        "failureReasons": reasons,
        "schemaCompatibility": {
            "model": model_schema,
            "engine": engine_schema,
            "compatible": schema_ok,
        },
    }


def activation_assessment(version: str) -> dict[str, Any]:
    """Evaluate a promotion request without changing the active model."""
    return _assessment(load(), version)


def active_version(family: str = "technique") -> str | None:
    registry = load()
    version = registry.get(_slot_key(family))
    if version:
        return version if find_model(version) is not None else None
    if family == "technique":
        legacy = registry.get("activeVersion")
        if legacy:
            entry = find_model(legacy)
            if entry is not None and _family_of(entry) == "technique":
                return legacy
    return None


def set_active(
    version: str | None,
    *,
    family: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Activate a version that passed every gate and append an audit event.

    The active slot is per family; the technique slot is mirrored into the
    legacy ``activeVersion`` key so older readers keep working.
    """
    with _LOCK:
        registry = load()
        entry = None
        if version is not None:
            entry = next(
                (model for model in registry["models"] if model.get("version") == version),
                None,
            )
            if entry is None:
                raise KeyError(f"Unknown model version {version}")
            assessment = _assessment(registry, version)
            if not assessment["eligible"]:
                raise ValueError("; ".join(assessment["failureReasons"]))
        resolved_family = family or (_family_of(entry) if entry is not None else "technique")
        if entry is not None and family is not None and _family_of(entry) != family:
            raise ValueError(
                f"Model {version} belongs to family {_family_of(entry)!r}, not {family!r}"
            )
        previous = active_version(resolved_family)
        event = {
            "id": uuid.uuid4().hex,
            "action": "PROMOTE" if version is not None else "DEACTIVATE",
            "fromVersion": previous,
            "toVersion": version,
            "modelFamily": resolved_family,
            "reason": reason,
            "occurredAt": utc_now(),
        }
        registry[_slot_key(resolved_family)] = version
        if resolved_family == "technique":
            registry["activeVersion"] = version
        registry["history"].append(event)
        save(registry)
        return event


def latest_history(limit: int = 50) -> list[dict[str, Any]]:
    history = load()["history"]
    return list(reversed(history))[: max(0, limit)]


def snapshot() -> dict[str, Any]:
    registry = load()
    return {
        "activeVersion": active_version("technique"),
        "activeTechnique": active_version("technique"),
        "activeIndependent": active_version("independent"),
        "models": registry["models"],
        "datasets": registry["datasets"],
        "datasetFailures": registry["datasetFailures"],
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
