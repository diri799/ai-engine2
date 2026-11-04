"""Internal learning endpoints for the independent path.

The backend owns the durable prediction and outcome tables; the engine owns
the learning analysis. The backend posts verified outcomes here and receives
the resulting summary, insights, conservative policy and applied adaptations.
Both routes require the shared service token.

No route can train or promote a model, and none can loosen the live policy:
the learning module only withholds scopes or raises thresholds.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from fastapi import APIRouter, Depends, HTTPException

from app.api.analysis import require_service_token
from app.independent import learning
from app.independent.policy import DEFAULT_POLICY

logger = logging.getLogger(__name__)
router = APIRouter()


class LearnRequest(BaseModel):
    outcomes: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)


@router.post(
    "/independent/learn",
    dependencies=[Depends(require_service_token)],
    tags=["independent"],
)
def learn(request: LearnRequest) -> dict[str, Any]:
    if not request.outcomes:
        raise HTTPException(status_code=400, detail="At least one outcome is required")
    try:
        return learning.ingest(request.outcomes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception:  # noqa: BLE001 - never leak internals
        logger.exception("independent learning ingest failed")
        raise HTTPException(status_code=500, detail="Learning ingest failed") from None


@router.get(
    "/independent/learning",
    dependencies=[Depends(require_service_token)],
    tags=["independent"],
)
def learning_state() -> dict[str, Any]:
    report = learning.load_report()
    if not report:
        return {
            "generatedAt": None,
            "outcomeCount": 0,
            "summary": None,
            "insights": [],
            "adaptations": [],
            "history": [],
            "policy": DEFAULT_POLICY.as_dict(),
            "note": "No verified independent outcomes have been ingested yet.",
        }
    return {**report, "history": learning.load_history(limit=20)}
