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
from app.independent.executed import TRADE_SOURCES
from app.independent.policy import DEFAULT_POLICY
from app.independent.thresholds import (
    MIN_TRADE_ADAPTATION_EVIDENCE,
    MIN_TRADE_EVIDENCE,
)

logger = logging.getLogger(__name__)
router = APIRouter()


class LearnRequest(BaseModel):
    outcomes: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)
    executedTrades: list[dict[str, Any]] = Field(default_factory=list, max_length=5000)
    #: Approved adaptations owned by the backend. The engine's artifact store is
    #: ephemeral, so these are re-applied idempotently after a restart.
    adaptations: list[dict[str, Any]] = Field(default_factory=list, max_length=200)


class ApproveRequest(BaseModel):
    approvedByUserId: str | None = Field(default=None, max_length=64)


class RollbackRequest(BaseModel):
    actorUserId: str | None = Field(default=None, max_length=64)


@router.post(
    "/independent/learn",
    dependencies=[Depends(require_service_token)],
    tags=["independent"],
)
def learn(request: LearnRequest) -> dict[str, Any]:
    if not request.outcomes and not request.executedTrades and not request.adaptations:
        raise HTTPException(
            status_code=400,
            detail="At least one outcome, trade or approved adaptation is required",
        )
    try:
        return learning.ingest(
            request.outcomes,
            trades=request.executedTrades,
            approved_adaptations=request.adaptations,
        )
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
            "policyHistory": [],
            "note": "No verified independent outcomes have been ingested yet.",
            "executed": {
                "overall": {
                    "scope": "overall",
                    "key": "all",
                    "sample": 0,
                    "wins": 0,
                    "losses": 0,
                    "breakeven": 0,
                    "scored": 0,
                    "winRate": None,
                    "expectancyR": None,
                    "totalR": None,
                },
                "count": 0,
                "wins": 0,
                "losses": 0,
                "breakeven": 0,
                "winRate": None,
                "expectancyR": None,
                "minTradeEvidence": MIN_TRADE_EVIDENCE,
                "minTradeAdaptationEvidence": MIN_TRADE_ADAPTATION_EVIDENCE,
                "byPair": [],
                "byRegime": [],
                "byDirection": [],
                "bySource": {source: 0 for source in TRADE_SOURCES},
                "insights": [],
                "conflicts": [],
                "executedCount": 0,
            },
            "executedCount": 0,
        }
    return {
        **report,
        "history": learning.load_history(limit=20),
        "policyHistory": learning.load_policy_history(limit=20),
    }


@router.post(
    "/independent/adaptations/{fingerprint}/approve",
    dependencies=[Depends(require_service_token)],
    tags=["independent"],
)
def approve_adaptation(fingerprint: str, request: ApproveRequest) -> dict[str, Any]:
    try:
        return learning.activate(
            fingerprint, approved_by=request.approvedByUserId
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception:  # noqa: BLE001 - never leak internals
        logger.exception("independent adaptation approval failed")
        raise HTTPException(status_code=500, detail="Adaptation approval failed") from None


@router.post(
    "/independent/adaptations/{fingerprint}/rollback",
    dependencies=[Depends(require_service_token)],
    tags=["independent"],
)
def rollback_adaptation(fingerprint: str, request: RollbackRequest) -> dict[str, Any]:
    try:
        return learning.rollback(
            fingerprint, rolled_back_by=request.actorUserId
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception:  # noqa: BLE001 - never leak internals
        logger.exception("independent adaptation rollback failed")
        raise HTTPException(status_code=500, detail="Adaptation rollback failed") from None
