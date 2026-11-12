"""Internal training-run endpoints.

Training used to be reachable only through a shell command on the machine that
held the candle exports. That made it impossible to retrain the deployed
engine, whose filesystem starts empty and cannot see the backend's database.
These routes close that gap:

* the backend posts completed candles it already stores (never synthetic ones)
  under a caller-generated run id;
* the engine writes them to a temporary exports directory and reuses the exact
  dataset builder and trainer the CLI uses;
* the run executes in a background thread and the backend polls its status.

Nothing here can promote a model, change thresholds or loosen a gate. A
successful run registers a CANDIDATE exactly as the CLI does.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.analysis import require_service_token
from app.config import get_settings
from training import build_independent_dataset, train_independent

logger = logging.getLogger(__name__)
router = APIRouter()

#: Enough series for a multi-pair, multi-timeframe dataset without letting one
#: request exhaust the instance's memory or the 4 MB request limit.
MAX_SERIES = 8
MAX_CANDLES_PER_SERIES = 4000
MAX_TOTAL_CANDLES = 30000
MAX_RETAINED_JOBS = 25

TERMINAL = {"COMPLETED", "FAILED"}

JobStatus = Literal["QUEUED", "BUILDING", "TRAINING", "COMPLETED", "FAILED"]


class CandleSeries(BaseModel):
    pair: str = Field(min_length=3, max_length=24)
    timeframe: str = Field(min_length=2, max_length=4)
    candles: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_CANDLES_PER_SERIES)
    provider: str | None = Field(default=None, max_length=64)
    providerMode: str | None = Field(default=None, max_length=32)
    exportedAt: str | None = None
    completeness: str | None = Field(default=None, max_length=32)
    targetBars: int | None = None
    warnings: list[str] | None = None


class TrainingRunRequest(BaseModel):
    runId: str = Field(min_length=8, max_length=64)
    family: Literal["independent"] = "independent"
    series: list[CandleSeries] = Field(min_length=1, max_length=MAX_SERIES)
    timeframes: list[str] = Field(default_factory=list)
    stride: int = Field(default=1, ge=1, le=20)
    maxBars: int = Field(default=0, ge=0, le=5000)
    warmup: int = Field(default=120, ge=60, le=500)
    modelType: str = Field(default="gradient_boosting", max_length=32)
    seed: int = Field(default=42, ge=0, le=1_000_000)


@dataclass
class TrainingJob:
    run_id: str
    family: str
    status: str = "QUEUED"
    stage: str = "Waiting to start"
    requested_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    completed_at: str | None = None
    series_count: int = 0
    candle_count: int = 0
    dataset_version: str | None = None
    model_version: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "runId": self.run_id,
            "family": self.family,
            "status": self.status,
            "stage": self.stage,
            "requestedAt": self.requested_at,
            "startedAt": self.started_at,
            "completedAt": self.completed_at,
            "seriesCount": self.series_count,
            "candleCount": self.candle_count,
            "datasetVersion": self.dataset_version,
            "modelVersion": self.model_version,
            "error": self.error,
            "result": self.result,
        }


_JOBS: dict[str, TrainingJob] = {}
_ACTIVE: str | None = None
_LOCK = threading.RLock()


def _record(job: TrainingJob) -> None:
    with _LOCK:
        _JOBS[job.run_id] = job
        if len(_JOBS) > MAX_RETAINED_JOBS:
            finished = [
                run_id
                for run_id, item in _JOBS.items()
                if item.status in TERMINAL and run_id != job.run_id
            ]
            for run_id in finished[: len(_JOBS) - MAX_RETAINED_JOBS]:
                _JOBS.pop(run_id, None)


def _set_active(run_id: str | None) -> None:
    global _ACTIVE
    with _LOCK:
        _ACTIVE = run_id


def _write_exports(request: TrainingRunRequest, directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    total = 0
    for index, series in enumerate(request.series):
        payload = {
            "pair": series.pair,
            "timeframe": series.timeframe,
            "candles": series.candles,
            "provider": series.provider,
            "providerMode": series.providerMode,
            "exportedAt": series.exportedAt,
            "completeness": series.completeness,
            "targetBars": series.targetBars,
            "warnings": series.warnings or [],
        }
        safe_pair = series.pair.replace("/", "")
        path = directory / f"candles-{index:02d}-{safe_pair}-{series.timeframe}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        total += len(series.candles)
    return total


def _execute(job: TrainingJob, request: TrainingRunRequest, exports_dir: Path) -> None:
    settings = get_settings()
    try:
        job.status = "BUILDING"
        job.stage = "Building a labelled dataset from the supplied candles"
        job.started_at = datetime.now(timezone.utc).isoformat()
        candle_count = _write_exports(request, exports_dir)
        job.candle_count = candle_count

        dataset_path = build_independent_dataset.build(
            exports_dir=exports_dir,
            output_dir=settings.artifact_dir / "datasets",
            timeframes=list(request.timeframes),
            pairs=None,
            stride=request.stride,
            max_bars=request.maxBars,
            warmup=request.warmup,
        )
        job.dataset_version = (
            dataset_path.name[: -len(".csv.gz")]
            if dataset_path.name.endswith(".csv.gz")
            else dataset_path.stem
        )
        job.result = {"datasetVersion": job.dataset_version}

        job.status = "TRAINING"
        job.stage = "Training and evaluating a candidate"
        training = train_independent.run(
            dataset_path,
            model_type=request.modelType,
            seed=request.seed,
        )
        job.model_version = str(training.get("version")) if training.get("version") else None
        job.result = {
            "datasetVersion": job.dataset_version,
            "modelVersion": job.model_version,
            "statisticalGatesPassed": training.get("statisticalGatesPassed"),
            "decision": training.get("decision"),
            "gates": training.get("gates"),
            "metrics": training.get("metrics"),
            "splits": training.get("splits"),
        }
        job.status = "COMPLETED"
        job.stage = (
            "Candidate registered. Activation remains a separate, audited decision."
            if job.model_version
            else "Training finished without registering a model"
        )
        logger.info(
            "training run %s completed (dataset=%s model=%s)",
            job.run_id,
            job.dataset_version,
            job.model_version,
        )
    except SystemExit as error:  # builder and trainer refuse with SystemExit
        job.status = "FAILED"
        job.error = str(error) or "Training refused to run"
        job.stage = "Refused: " + job.error
        logger.warning("training run %s refused: %s", job.run_id, job.error)
    except Exception as error:  # noqa: BLE001 - record, never crash the worker
        job.status = "FAILED"
        job.error = f"{type(error).__name__}: {error}"
        job.stage = "Failed"
        logger.exception("training run %s failed", job.run_id)
    finally:
        job.completed_at = datetime.now(timezone.utc).isoformat()
        shutil.rmtree(exports_dir, ignore_errors=True)
        _set_active(None)


@router.post(
    "/internal/v1/training/runs",
    dependencies=[Depends(require_service_token)],
    tags=["training"],
    status_code=202,
)
def start_training_run(request: TrainingRunRequest) -> dict[str, Any]:
    if request.family != "independent":
        raise HTTPException(
            status_code=400,
            detail="Only the independent family can be trained through this endpoint",
        )
    total = sum(len(series.candles) for series in request.series)
    if total == 0:
        raise HTTPException(status_code=400, detail="No candles were supplied for training")
    if total > MAX_TOTAL_CANDLES:
        raise HTTPException(
            status_code=413,
            detail=f"{total} candles exceed the {MAX_TOTAL_CANDLES}-candle limit for one run",
        )
    with _LOCK:
        existing = _JOBS.get(request.runId)
    if existing is not None:
        # Idempotent: a retried request must not start a second run.
        return existing.as_dict()
    with _LOCK:
        active = _ACTIVE
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Training run {active} is already in progress",
        )

    job = TrainingJob(
        run_id=request.runId,
        family=request.family,
        series_count=len(request.series),
        candle_count=total,
        stage="Queued",
    )
    _record(job)
    _set_active(request.runId)

    exports_dir = get_settings().artifact_dir / "exports" / f"training-{request.runId or uuid.uuid4()}"
    worker = threading.Thread(
        target=_execute,
        args=(job, request, exports_dir),
        name=f"training-{request.runId[:8]}",
        daemon=True,
    )
    worker.start()
    return job.as_dict()


@router.get(
    "/internal/v1/training/runs/{run_id}",
    dependencies=[Depends(require_service_token)],
    tags=["training"],
)
def training_run(run_id: str) -> dict[str, Any]:
    with _LOCK:
        job = _JOBS.get(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown training run {run_id}")
    return job.as_dict()


@router.get(
    "/internal/v1/training/runs",
    dependencies=[Depends(require_service_token)],
    tags=["training"],
)
def list_training_runs() -> dict[str, Any]:
    with _LOCK:
        jobs = [job.as_dict() for job in _JOBS.values()]
    jobs.sort(key=lambda item: str(item.get("requestedAt")), reverse=True)
    return {"runs": jobs}
