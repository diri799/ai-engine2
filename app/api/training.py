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
import os
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.analysis import require_service_token
from app.config import get_settings
from app.independent.evidence_policy import qualifies_for_training
from app.independent.execution import EXECUTION_ASSUMPTIONS_VERSION
from training import (
    build_dataset,
    build_independent_dataset,
    build_live_paper_dataset,
    train,
    train_independent,
)
from training.build_broker_demo_dataset import (
    EXECUTION_ASSUMPTIONS_VERSION as BROKER_EXECUTION_ASSUMPTIONS_VERSION,
    build as build_broker_demo_dataset,
)

logger = logging.getLogger(__name__)
router = APIRouter()

#: Enough series for a multi-pair, multi-timeframe dataset without letting one
#: request exhaust the instance's memory or the 4 MB request limit.
MAX_SERIES = 8
MAX_CANDLES_PER_SERIES = 4000
MAX_TOTAL_CANDLES = 30000
MAX_OBSERVATIONS = 30000
MAX_RETAINED_JOBS = 25

TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}

INTERRUPTED_ERROR = (
    "The AI engine restarted while this run was in progress, so it did not finish. "
    "Start the run again."
)

JobStatus = Literal["QUEUED", "BUILDING", "TRAINING", "COMPLETED", "FAILED", "CANCELLED"]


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
    # The run id becomes a file name and an artifact directory, so it must be a
    # plain token; the backend always sends a UUID.
    runId: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    family: Literal["independent", "technique"] = "independent"
    source: Literal["replay", "live_paper", "broker_demo"] = "replay"
    series: list[CandleSeries] = Field(default_factory=list, max_length=MAX_SERIES)
    observations: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_OBSERVATIONS)
    executionAssumptionsVersion: str | None = Field(default=None, max_length=64)
    timeframes: list[str] = Field(default_factory=list)
    stride: int = Field(default=1, ge=1, le=20)
    maxBars: int = Field(default=0, ge=0, le=5000)
    warmup: int = Field(default=120, ge=60, le=500)
    horizonBars: int = Field(default=12, ge=1, le=200)
    modelType: str = Field(default="gradient_boosting", max_length=32)
    seed: int = Field(default=42, ge=0, le=1_000_000)


def _validate_observation_request(request: TrainingRunRequest) -> None:
    if request.family != "independent":
        raise HTTPException(
            status_code=400,
            detail="Observation-fed training is independent-family only",
        )
    if not request.observations:
        raise HTTPException(
            status_code=400,
            detail="No stored observations were supplied for training",
        )
    if (
        request.source == "broker_demo"
        and request.executionAssumptionsVersion != BROKER_EXECUTION_ASSUMPTIONS_VERSION
    ):
        raise HTTPException(
            status_code=400,
            detail="Broker demo training requires broker-demo-exec-1.0.0",
        )
    expected_source = (
        "BROKER_DEMO_TRADE" if request.source == "broker_demo" else "LIVE_PAPER_TRADE"
    )
    for index, observation in enumerate(request.observations):
        source = observation.get("evidenceSource")
        environment = observation.get("executionEnvironment")
        if not qualifies_for_training(str(source), environment):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Observation {index} is not eligible for {request.source} training: "
                    f"source={source!r}, executionEnvironment={environment!r}"
                ),
            )
        if source != expected_source:
            raise HTTPException(
                status_code=400,
                detail=f"Observation {index} does not match the requested {request.source} source",
            )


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
_LOADED_DIR: str | None = None
#: Runs an operator asked to cancel. Cancellation is cooperative: it is honoured
#: at the boundary before training starts, because a running fit cannot be
#: interrupted and the trainer registers a candidate as a side effect.
_CANCEL_REQUESTS: set[str] = set()


class _RunCancelled(Exception):
    """Raised inside the worker when a cancel request is honoured."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _job_dir() -> Path:
    return get_settings().artifact_dir / "training-runs"


def _persist(job: TrainingJob) -> None:
    """Write the run record through to disk so a restart cannot erase it."""
    directory = _job_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{job.run_id}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(job.as_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, target)


def _from_record(payload: Mapping[str, Any]) -> TrainingJob | None:
    try:
        return TrainingJob(
            run_id=str(payload["runId"]),
            family=str(payload["family"]),
            status=str(payload["status"]),
            stage=str(payload.get("stage") or ""),
            requested_at=str(payload.get("requestedAt") or ""),
            started_at=payload.get("startedAt"),
            completed_at=payload.get("completedAt"),
            series_count=int(payload.get("seriesCount") or 0),
            candle_count=int(payload.get("candleCount") or 0),
            dataset_version=payload.get("datasetVersion"),
            model_version=payload.get("modelVersion"),
            error=payload.get("error"),
            result=payload.get("result"),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _prune() -> None:
    while len(_JOBS) > MAX_RETAINED_JOBS:
        finished = [run_id for run_id, job in _JOBS.items() if job.status in TERMINAL]
        if not finished:
            return
        oldest = min(finished, key=lambda run_id: _JOBS[run_id].requested_at)
        _JOBS.pop(oldest, None)
        (_job_dir() / f"{oldest}.json").unlink(missing_ok=True)


def reconcile_interrupted_runs() -> int:
    """Load persisted runs, failing any that were active when the process stopped.

    A background thread cannot survive a restart, so an unfinished record is
    proof the run was cut short. It is recorded as failed with that reason —
    never left looking active and never marked complete. Returns how many runs
    were interrupted.
    """
    global _ACTIVE, _LOADED_DIR
    directory = _job_dir()
    interrupted = 0
    with _LOCK:
        _JOBS.clear()
        _ACTIVE = None
        _CANCEL_REQUESTS.clear()
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(payload, dict):
                    continue
                job = _from_record(payload)
                if job is None:
                    continue
                if job.status not in TERMINAL:
                    job.status = "FAILED"
                    job.error = INTERRUPTED_ERROR
                    job.stage = "Interrupted: " + INTERRUPTED_ERROR
                    job.completed_at = _now()
                    _persist(job)
                    interrupted += 1
                _JOBS[job.run_id] = job
        _prune()
        _LOADED_DIR = str(directory)
    return interrupted


def _ensure_loaded() -> None:
    with _LOCK:
        if _LOADED_DIR != str(_job_dir()):
            reconcile_interrupted_runs()


def _record(job: TrainingJob) -> None:
    with _LOCK:
        _JOBS[job.run_id] = job
        _persist(job)
        _prune()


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


def _write_observations(request: TrainingRunRequest, directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "observations": request.observations,
        "executionAssumptionsVersion": request.executionAssumptionsVersion,
        "exportedAt": _now(),
    }
    (directory / "observations-00.json").write_text(json.dumps(payload), encoding="utf-8")
    return len(request.observations)


def _execute(job: TrainingJob, request: TrainingRunRequest, exports_dir: Path) -> None:
    global _ACTIVE
    settings = get_settings()
    try:
        job.status = "BUILDING"
        if request.source == "broker_demo":
            job.stage = "Building a labelled dataset from stored broker-demo observations"
        else:
            job.stage = "Building a labelled dataset from the supplied candles"
        job.started_at = _now()
        _persist(job)

        if request.source in {"live_paper", "broker_demo"}:
            if request.source == "broker_demo":
                job.stage = "Building a labelled dataset from stored broker-demo observations"
            else:
                job.stage = "Building a labelled dataset from stored live-paper observations"
            observation_count = _write_observations(request, exports_dir)
            job.candle_count = observation_count
            if request.source == "broker_demo":
                dataset_path = build_broker_demo_dataset(
                    exports_dir,
                    settings.artifact_dir / "datasets",
                    execution_assumptions_version=BROKER_EXECUTION_ASSUMPTIONS_VERSION,
                )
            else:
                dataset_path = build_live_paper_dataset.build(
                    exports_dir,
                    settings.artifact_dir / "datasets",
                    execution_assumptions_version=request.executionAssumptionsVersion
                    or EXECUTION_ASSUMPTIONS_VERSION,
                )
        elif request.family == "independent":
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
        else:
            candle_count = _write_exports(request, exports_dir)
            job.candle_count = candle_count
            dataset_path = build_dataset.build(
                exports_dir=exports_dir,
                output_dir=settings.artifact_dir / "datasets",
                timeframes=list(request.timeframes),
                pairs=None,
                horizon=request.horizonBars,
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
        _persist(job)

        with _LOCK:
            if job.run_id in _CANCEL_REQUESTS:
                raise _RunCancelled()
            job.status = "TRAINING"
            job.stage = "Training and evaluating a candidate"
        _persist(job)
        if request.family == "independent":
            training = train_independent.run(
                dataset_path,
                model_type=request.modelType,
                seed=request.seed,
            )
        else:
            training = train.run(
                dataset_path,
                model_type=request.modelType,
                horizon=request.horizonBars,
                seed=request.seed,
            )
        # The status flip, completion time and disk write share the reader's
        # lock: a poller must never see a terminal status before the record
        # (including completedAt) has been persisted.
        with _LOCK:
            job.model_version = (
                str(training.get("version")) if training.get("version") else None
            )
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
            job.completed_at = _now()
            _persist(job)
        logger.info(
            "training run %s completed (dataset=%s model=%s)",
            job.run_id,
            job.dataset_version,
            job.model_version,
        )
    except _RunCancelled:
        with _LOCK:
            job.status = "CANCELLED"
            job.stage = "Cancelled by operator before training started"
            job.error = None
            if job.completed_at is None:
                job.completed_at = _now()
            _persist(job)
        logger.info("training run %s cancelled", job.run_id)
    except SystemExit as error:  # builder and trainer refuse with SystemExit
        with _LOCK:
            job.status = "FAILED"
            job.error = str(error) or "Training refused to run"
            job.stage = "Refused: " + job.error
            job.completed_at = _now()
            _persist(job)
        logger.warning("training run %s refused: %s", job.run_id, job.error)
    except Exception as error:  # noqa: BLE001 - record, never crash the worker
        with _LOCK:
            job.status = "FAILED"
            job.error = f"{type(error).__name__}: {error}"
            job.stage = "Failed"
            job.completed_at = _now()
            _persist(job)
        logger.exception("training run %s failed", job.run_id)
    finally:
        shutil.rmtree(exports_dir, ignore_errors=True)
        with _LOCK:
            if _ACTIVE == job.run_id:
                _ACTIVE = None
            if job.completed_at is None:
                job.completed_at = _now()
            try:
                _persist(job)
            except OSError as error:
                logger.warning("could not persist training run %s: %s", job.run_id, error)


@router.post(
    "/internal/v1/training/runs",
    dependencies=[Depends(require_service_token)],
    tags=["training"],
    status_code=202,
)
def start_training_run(request: TrainingRunRequest) -> dict[str, Any]:
    global _ACTIVE
    if request.source in {"live_paper", "broker_demo"}:
        _validate_observation_request(request)
        if len(request.observations) > MAX_OBSERVATIONS:
            raise HTTPException(
                status_code=413,
                detail=f"{len(request.observations)} observations exceed the {MAX_OBSERVATIONS} limit",
            )
        total = len(request.observations)
    else:
        total = sum(len(series.candles) for series in request.series)
        if total == 0:
            raise HTTPException(status_code=400, detail="No candles were supplied for training")
        if total > MAX_TOTAL_CANDLES:
            raise HTTPException(
                status_code=413,
                detail=f"{total} candles exceed the {MAX_TOTAL_CANDLES}-candle limit for one run",
            )
    _ensure_loaded()
    with _LOCK:
        existing = _JOBS.get(request.runId)
        if existing is not None:
            # Idempotent: a retried request must not start a second run.
            return existing.as_dict()
        if _ACTIVE is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Training run {_ACTIVE} is already in progress",
            )

        job = TrainingJob(
            run_id=request.runId,
            family=request.family,
            series_count=len(request.series),
            candle_count=total,
            stage="Queued",
        )
        _record(job)
        _ACTIVE = request.runId
        exports_dir = get_settings().artifact_dir / "exports" / f"training-{request.runId}"
        try:
            worker = threading.Thread(
                target=_execute,
                args=(job, request, exports_dir),
                name=f"training-{request.runId[:8]}",
                daemon=True,
            )
            worker.start()
        except Exception:
            if _ACTIVE == request.runId:
                _ACTIVE = None
            _JOBS.pop(request.runId, None)
            try:
                (_job_dir() / f"{request.runId}.json").unlink(missing_ok=True)
            except OSError as error:
                logger.warning("could not roll back training run %s: %s", request.runId, error)
            raise
    return job.as_dict()


@router.get(
    "/internal/v1/training/runs/{run_id}",
    dependencies=[Depends(require_service_token)],
    tags=["training"],
)
def training_run(run_id: str) -> dict[str, Any]:
    _ensure_loaded()
    with _LOCK:
        job = _JOBS.get(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown training run {run_id}")
    return job.as_dict()


@router.post(
    "/internal/v1/training/runs/{run_id}/cancel",
    dependencies=[Depends(require_service_token)],
    tags=["training"],
)
def cancel_training_run(run_id: str) -> dict[str, Any]:
    """Cancel a run that has not started training.

    Cancellation is cooperative and only honoured before the fit begins: a
    running trainer cannot be interrupted and registers a candidate as a side
    effect, so a TRAINING run is refused rather than silently killed. The status
    transition and the worker's pre-train check share the same lock, so a run
    can never be marked CANCELLED after it has started training.
    """
    _ensure_loaded()
    with _LOCK:
        job = _JOBS.get(run_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown training run {run_id}")
        if job.status in TERMINAL:
            raise HTTPException(
                status_code=409,
                detail=f"Training run {run_id} already {job.status.lower()}",
            )
        if job.status == "TRAINING":
            raise HTTPException(
                status_code=409,
                detail="Training is already running and cannot be interrupted; it will complete or fail",
            )
        _CANCEL_REQUESTS.add(run_id)
        job.status = "CANCELLED"
        job.stage = "Cancelled by operator"
        job.completed_at = _now()
        _persist(job)
        return job.as_dict()


@router.get(
    "/internal/v1/training/runs",
    dependencies=[Depends(require_service_token)],
    tags=["training"],
)
def list_training_runs() -> dict[str, Any]:
    _ensure_loaded()
    with _LOCK:
        jobs = [job.as_dict() for job in _JOBS.values()]
    jobs.sort(key=lambda item: str(item.get("requestedAt")), reverse=True)
    return {"runs": jobs}
