"""Unauthenticated liveness endpoint.

It exposes only process-level information: version, uptime and the active
model version. No market data, secrets or registry contents are returned.
"""

from __future__ import annotations

import time

from fastapi import APIRouter

from app.config import ENGINE_VERSION, FEATURE_SCHEMA_VERSION
from app.data.schemas import HealthResponse
from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA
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
        uptimeSeconds=round(time.monotonic() - _STARTED_AT, 2),
        featureSchemaVersion=FEATURE_SCHEMA_VERSION,
        independentFeatureSchemaVersion=INDEPENDENT_FEATURE_SCHEMA,
    )
