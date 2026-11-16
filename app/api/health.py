"""Health and readiness endpoints.

``/health`` is process liveness only. ``/ready`` reports the subsystems that
matter to the backend separately, so an HTTP 200 never implies that the model,
feature schema or learning store are usable.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import APIRouter

from app.config import ENGINE_VERSION, FEATURE_SCHEMA_VERSION, get_settings
from app.data.schemas import HealthResponse
from app.independent.features import FEATURE_NAMES as INDEPENDENT_FEATURE_NAMES
from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA
from app.models import registry
from app.models.inference import model_service

router = APIRouter()
_STARTED_AT = time.monotonic()


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    status = model_service.status()
    return HealthResponse(
        status="ok",
        service="forex-ai-engine",
        version=ENGINE_VERSION,
        activeModel=status.get("version"),
        activeIndependentModel=status.get("independentVersion"),
        uptimeSeconds=round(time.monotonic() - _STARTED_AT, 2),
        featureSchemaVersion=FEATURE_SCHEMA_VERSION,
        independentFeatureSchemaVersion=INDEPENDENT_FEATURE_SCHEMA,
    )


def _learning_state(artifact_dir: Path) -> dict[str, object]:
    """Reports whether the learning store can be written and read.

    The free deployment has no persistent disk, so this says nothing about
    durability across restarts; it only reports whether the current process can
    use its artifact directory.
    """
    probe = artifact_dir / f".ready-{uuid.uuid4().hex}"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        writable = True
    except OSError as error:
        writable = False
        return {
            "status": "degraded",
            "artifactDirWritable": False,
            "registryPresent": registry.registry_path().is_file(),
            "detail": f"artifact directory is not writable: {error}",
        }
    registry_present = registry.registry_path().is_file()
    return {
        "status": "up" if writable else "degraded",
        "artifactDirWritable": writable,
        "registryPresent": registry_present,
        "detail": None
        if registry_present
        else "no registry artifact on this instance; models and datasets must be synced or restored",
    }


@router.get("/ready", tags=["health"])
def ready() -> dict[str, object]:
    settings = get_settings()
    model = model_service.status()
    learning = _learning_state(settings.artifact_dir)
    checks = {
        "application": {"status": "up"},
        "model": {
            "status": "ready" if model.get("version") else "none",
            "activeModel": model.get("version"),
            "error": model.get("error"),
            "activeIndependentModel": model.get("independentVersion"),
            "independentError": model.get("independentError"),
        },
        "featureSchema": {
            "status": "up" if INDEPENDENT_FEATURE_NAMES else "down",
            "techniqueVersion": FEATURE_SCHEMA_VERSION,
            "independentVersion": INDEPENDENT_FEATURE_SCHEMA,
            "independentFeatureCount": len(INDEPENDENT_FEATURE_NAMES),
        },
        "learning": learning,
    }
    healthy = learning["status"] == "up" and checks["featureSchema"]["status"] == "up"
    return {
        "status": "ok" if healthy else "degraded",
        "service": "forex-ai-engine",
        "version": ENGINE_VERSION,
        "uptimeSeconds": round(time.monotonic() - _STARTED_AT, 2),
        "checks": checks,
    }
