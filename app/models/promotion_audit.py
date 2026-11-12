"""Append-only audit of every model-activation attempt.

The engine enforces promotion itself, so it also records what it decided and
why. A refusal is evidence: it names the candidate, family, gate vector,
recorded gate results, failure reasons, schema compatibility, operator and
timestamp. The backend stores its own copy for durable history; this file is
the engine's independent record.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import get_settings

_LOCK = threading.Lock()

#: Bounded so an operator spamming a failing promotion cannot grow the file
#: without limit; the backend keeps the durable history.
MAX_ENTRIES = 500


def log_path() -> Path:
    return get_settings().artifact_dir / "promotion-attempts.jsonl"


def record(
    *,
    version: str,
    assessment: dict[str, Any],
    outcome: str,
    message: str,
    operator: str | None,
    reason: str | None,
    action: str,
    event: dict[str, Any] | None = None,
    failure_reasons: list[str] | None = None,
) -> dict[str, Any]:
    entry = {
        "id": uuid.uuid4().hex,
        "candidateVersion": version,
        "modelFamily": assessment.get("modelFamily"),
        "action": action,
        "outcome": outcome,
        "gateVector": assessment.get("gateVector", []),
        "gateResults": assessment.get("gateResults", {}),
        "failureReasons": (
            failure_reasons
            if failure_reasons is not None
            else assessment.get("failureReasons", [])
        ),
        "schemaCompatibility": assessment.get("schemaCompatibility", {}),
        "operator": operator,
        "reason": reason,
        "occurredAt": datetime.now(timezone.utc).isoformat(),
        "auditResult": {
            "outcome": outcome,
            "message": message,
            "eventId": (event or {}).get("id"),
        },
    }
    path = log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        lines.append(json.dumps(entry, separators=(",", ":"), default=str))
        path.write_text("\n".join(lines[-MAX_ENTRIES:]) + "\n", encoding="utf-8")
    return entry


def tail(limit: int = 50) -> list[dict[str, Any]]:
    path = log_path()
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines[-max(0, limit):]]
