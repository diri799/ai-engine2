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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import FEATURE_SCHEMA_VERSION, get_settings

_LOCK = threading.RLock()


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
    return {"activeVersion": None, "models": [], "datasets": [], "history": []}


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
    data.setdefault("models", [])
    data.setdefault("datasets", [])
    data.setdefault("history", [])
    if not isinstance(data["models"], list):
        data["models"] = []
    if not isinstance(data["datasets"], list):
        data["datasets"] = []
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


def find_model(version: str) -> dict[str, Any] | None:
    return next((model for model in load()["models"] if model.get("version") == version), None)


def promotion_blockers(model: dict[str, Any]) -> list[str]:
    """Return the gates a model failed. Missing gates are treated as a failure."""
    gates = model.get("promotionGates")
    if not isinstance(gates, dict) or "all" not in gates:
        return ["no promotion evaluation recorded"]
    return sorted(
        name for name, passed in gates.items() if name != "all" and passed is not True
    )


def active_version() -> str | None:
    registry = load()
    version = registry.get("activeVersion")
    if version and find_model(version) is None:
        return None
    return version


def set_active(version: str | None, *, reason: str | None = None) -> dict[str, Any]:
    """Activate a version that passed every gate and append an audit event.

    Returns the history event so callers can persist the exact same identifier
    instead of guessing whether a promotion has already been recorded.
    """
    with _LOCK:
        registry = load()
        previous = registry.get("activeVersion")
        if version is not None:
            entry = next(
                (model for model in registry["models"] if model.get("version") == version),
                None,
            )
            if entry is None:
                raise KeyError(f"Unknown model version {version}")
            if entry.get("modelFamily") == "independent":
                raise ValueError(
                    f"Model {version} belongs to the independent family and cannot be "
                    "activated until the independent inference path is wired and reviewed"
                )
            if entry.get("featureSchemaVersion") != FEATURE_SCHEMA_VERSION:
                raise ValueError(
                    f"Model {version} uses feature schema "
                    f"{entry.get('featureSchemaVersion')!r}, but the engine serves "
                    f"{FEATURE_SCHEMA_VERSION!r}"
                )
            blockers = promotion_blockers(entry)
            if blockers:
                raise ValueError(
                    f"Model {version} did not pass promotion gates: {', '.join(blockers)}"
                )
        event = {
            "id": uuid.uuid4().hex,
            "action": "PROMOTE" if version is not None else "DEACTIVATE",
            "fromVersion": previous,
            "toVersion": version,
            "reason": reason,
            "occurredAt": utc_now(),
        }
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
        "activeVersion": active_version(),
        "models": registry["models"],
        "datasets": registry["datasets"],
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
