"""FastAPI entrypoint for the AI Forex analysis engine.

Run locally:
    ./.venv/bin/uvicorn app.main:app --port 8000

The service is private: the backend is the only caller and every analysis or
registry request must present the shared service token.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.api import analysis, health, independent, training
from app.config import ENGINE_VERSION, get_settings
from app.models.inference import model_service
from app.models.state_store import restore_model_state

logging.basicConfig(
    level=getattr(logging, get_settings().log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


class RequestSizeLimit(BaseHTTPMiddleware):
    def __init__(self, app, max_bytes: int) -> None:
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        length = request.headers.get("content-length")
        if length is not None:
            try:
                if int(length) > self.max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"error": {"code": "PAYLOAD_TOO_LARGE", "message": "Request body too large"}},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"error": {"code": "INVALID_REQUEST", "message": "Invalid Content-Length"}},
                )
        return await call_next(request)


@asynccontextmanager
async def lifespan(_: FastAPI):
    started = time.monotonic()
    interrupted = training.reconcile_interrupted_runs()
    if interrupted:
        logger.warning(
            "%d training run(s) were interrupted by a restart and recorded as failed",
            interrupted,
        )
    restore = restore_model_state()
    if restore.get("status") == "restored":
        logger.info(
            "restored model state from backend snapshot (%s artifact(s))",
            restore.get("artifacts", 0),
        )
    elif restore.get("status") == "failed":
        logger.warning("model state restore failed: %s", restore.get("error"))
    model_service.load()
    status = model_service.status()
    if status.get("error"):
        logger.warning("model registry warning: %s", status["error"])
    logger.info(
        "AI engine %s ready (active model: %s) in %.2fs",
        ENGINE_VERSION,
        status.get("version") or "none",
        time.monotonic() - started,
    )
    yield
    logger.info("AI engine shutting down")


app = FastAPI(
    title="AI Forex Intelligence Engine",
    version=ENGINE_VERSION,
    description=(
        "Deterministic Smart Money Concepts analysis with optional calibrated "
        "probability estimation. Signals only: this service never places orders."
    ),
    lifespan=lifespan,
)
app.add_middleware(RequestSizeLimit, max_bytes=get_settings().max_request_bytes)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "INVALID_REQUEST",
                "message": "Request validation failed",
                "requestId": request.headers.get("x-request-id"),
                "details": exc.errors(),
            }
        },
    )


app.include_router(health.router)
app.include_router(analysis.router)
app.include_router(independent.router)
app.include_router(training.router)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "forex-ai-engine", "version": ENGINE_VERSION, "docs": "/docs"}
