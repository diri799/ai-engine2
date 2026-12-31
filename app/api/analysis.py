"""Authenticated analysis and registry endpoints.

Every route here requires the shared service token. There is deliberately no
public training endpoint and no ability to change live analysis behaviour
from an unauthenticated caller.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Response
from pydantic import BaseModel

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.data.schemas import AnalysisRequest, AnalysisResponse, ModelRegistryResponse
from app.data.validation import DataValidationError
from app.features.feature_builder import FEATURE_NAMES as TECHNIQUE_FEATURE_NAMES
from app.independent.features import feature_schema as independent_feature_schema
from app.models import promotion_audit, registry
from app.models.inference import model_service
from app.models.state_store import safe_artifact_path
from app.strategies.pipeline import run_analysis


class ActivationRequest(BaseModel):
    """Who asked for the promotion and why (recorded with the audit)."""

    operator: str | None = None
    reason: str | None = None
    action: Literal["PROMOTE", "ROLLBACK"] = "PROMOTE"


def technique_feature_schema() -> dict[str, object]:
    return {"version": FEATURE_SCHEMA_VERSION, "features": list(TECHNIQUE_FEATURE_NAMES)}

logger = logging.getLogger(__name__)
router = APIRouter()


def require_service_token(x_service_token: str | None = Header(default=None)) -> None:
    expected = get_settings().service_token
    if not expected:
        raise HTTPException(status_code=503, detail="Service token is not configured")
    if not x_service_token or not hmac.compare_digest(x_service_token, expected):
        raise HTTPException(status_code=401, detail="Invalid service token")


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    dependencies=[Depends(require_service_token)],
    tags=["analysis"],
)
def analyze(request: AnalysisRequest) -> AnalysisResponse:
    try:
        return run_analysis(request)
    except DataValidationError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - never leak internals to the caller
        logger.exception("analysis failed for %s %s", request.pair, request.timeframe)
        raise HTTPException(status_code=500, detail="Analysis failed") from None


@router.get(
    "/internal/models",
    response_model=ModelRegistryResponse,
    dependencies=[Depends(require_service_token)],
    tags=["models"],
)
def list_models() -> ModelRegistryResponse:
    return ModelRegistryResponse(**registry.snapshot())


@router.get(
    "/internal/v1/state/registry",
    dependencies=[Depends(require_service_token)],
    tags=["models"],
)
def export_registry_state() -> dict[str, object]:
    """Raw registry for durable snapshotting; includes history and failures."""
    return registry.load()


@router.get(
    "/internal/v1/models/{version}/artifact",
    dependencies=[Depends(require_service_token)],
    tags=["models"],
)
def export_model_artifact(version: str) -> Response:
    entry = registry.find_model(version)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown model version {version}")
    relative = safe_artifact_path(entry.get("artifactPath"))
    if relative is None:
        raise HTTPException(status_code=400, detail="Invalid model artifact path")
    root = get_settings().artifact_dir.resolve()
    models_root = (root / "models").resolve()
    target = (root / relative).resolve()
    try:
        target.relative_to(models_root)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Invalid model artifact path") from error
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact for model {version} not found")
    data = target.read_bytes()
    headers = {
        "x-artifact-sha256": hashlib.sha256(data).hexdigest(),
        "x-artifact-path": relative,
        "x-artifact-size": str(len(data)),
    }
    return Response(content=data, media_type="application/octet-stream", headers=headers)


@router.get("/internal/v1/model/info", dependencies=[Depends(require_service_token)], tags=["models"])
def model_info() -> dict[str, object]:
    status = model_service.status()
    return {
        "activeModel": status.get("version"),
        "loadError": status.get("error"),
        "activeIndependentModel": status.get("independentVersion"),
        "independentLoadError": status.get("independentError"),
        "models": [
            {
                "version": model.get("version"),
                "algorithm": model.get("algorithm"),
                "stage": model.get("stage"),
                "featureSchemaVersion": model.get("featureSchemaVersion"),
                "datasetVersion": model.get("datasetVersion"),
            }
            for model in registry.load()["models"]
        ],
    }


@router.get(
    "/internal/v1/features/schema",
    dependencies=[Depends(require_service_token)],
    tags=["models"],
)
def features_schema() -> dict[str, object]:
    return {"technique": technique_feature_schema(), "independent": independent_feature_schema()}


@router.post(
    "/internal/models/{version}/activate",
    dependencies=[Depends(require_service_token)],
    tags=["models"],
)
def activate_model(version: str, request: ActivationRequest | None = None) -> dict[str, object]:
    payload = request or ActivationRequest()
    assessment = registry.activation_assessment(version)

    def record(
        outcome: str,
        message: str,
        event: dict[str, object] | None = None,
        failure_reasons: list[str] | None = None,
    ) -> dict[str, object]:
        return promotion_audit.record(
            version=version,
            assessment=assessment,
            outcome=outcome,
            message=message,
            operator=payload.operator,
            reason=payload.reason,
            action=payload.action,
            event=event,
            failure_reasons=failure_reasons,
        )

    if registry.find_model(version) is None:
        message = f"Unknown model version {version}"
        audit = record("REFUSED", message)
        raise HTTPException(status_code=404, detail={"message": message, "audit": audit})
    # Report the gate refusal before attempting to load the artifact: the gate
    # vector is the reason the promotion is rejected, and registry.set_active
    # enforces the same decision again inside its lock.
    if not assessment["eligible"]:
        message = "; ".join(assessment["failureReasons"])
        audit = record("REFUSED", message)
        raise HTTPException(status_code=409, detail={"message": message, "audit": audit})
    try:
        active = model_service.activate(version)
    except ValueError as exc:
        message = str(exc)
        audit = record("REFUSED", message, failure_reasons=[message])
        raise HTTPException(status_code=409, detail={"message": message, "audit": audit}) from exc
    if active is None:
        family = (registry.find_model(version) or {}).get("modelFamily")
        load_error = (
            model_service.independent_error
            if family == "independent"
            else model_service.error
        )
        message = f"Model {version} could not be activated: {load_error}"
        audit = record("REFUSED", message)
        raise HTTPException(status_code=409, detail={"message": message, "audit": audit})
    event = next(
        (
            item
            for item in registry.latest_history(10)
            if item.get("toVersion") == active
        ),
        None,
    )
    audit = record("ACTIVATED", f"Model {version} is active", event)
    return {"activeVersion": active, "event": event, "audit": audit}


@router.post(
    "/internal/models/reload",
    dependencies=[Depends(require_service_token)],
    tags=["models"],
)
def reload_models() -> dict[str, object]:
    model_service.reload()
    return {"status": "reloaded", **model_service.status()}
