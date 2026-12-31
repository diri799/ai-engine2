"""Runtime configuration for the AI engine.

The service is intentionally configuration-light: it only needs a shared
service token, artifact locations and a handful of inference guardrails.
Secrets are read from the environment (or a local .env file that is never
committed); nothing sensitive is ever returned over HTTP.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ENGINE_VERSION = "0.1.0"
STRATEGY_VERSION = "smc-hybrid-1.0.0"
SCHEMA_VERSION = "1.0.0"
FEATURE_SCHEMA_VERSION = "features-v1"

#: Minimum number of completed candles required on the analysis timeframe.
MIN_TARGET_CANDLES = 60
#: Minimum number of completed candles required on a context timeframe.
MIN_CONTEXT_CANDLES = 40
#: How long a last candle may be "old" before data is considered stale.
STALE_AFTER_MINUTES: dict[str, int] = {
    "5m": 30,
    "15m": 60,
    "1h": 180,
    "4h": 720,
    "1d": 4320,
}
#: Maximum number of bars used by analysis, per timeframe.
MAX_BARS = 1500

#: Historical independent target R-multiples. The environment may override them
#: but the default preserves the behaviour every existing artifact was built with.
DEFAULT_INDEPENDENT_TARGET_R_MULTIPLES: tuple[float, float] = (2.0, 3.0)


def _parse_r_multiples(raw: str) -> tuple[float, float]:
    """Parse two positive, ascending R-multiples from a comma-separated string."""
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2:
        raise ValueError("INDEPENDENT_TARGET_R_MULTIPLES must contain exactly two values")
    try:
        first, second = (float(part) for part in parts)
    except ValueError as exc:
        raise ValueError("INDEPENDENT_TARGET_R_MULTIPLES must be numeric") from exc
    if first <= 0 or second <= 0 or second <= first:
        raise ValueError("INDEPENDENT_TARGET_R_MULTIPLES must be positive and ascending")
    return (first, second)


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (keeps the dependency footprint small)."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    env: str
    host: str
    port: int
    log_level: str
    artifact_dir: Path
    service_token: str
    backend_url: str | None
    max_candles_per_timeframe: int
    max_request_bytes: int
    data_stale_after_minutes: int
    active_model_version: str | None
    train_horizon_bars: int
    train_min_samples: int
    train_min_decisive: int
    independent_target_r_multiples: tuple[float, float]
    # Execution-cost defaults mirrored from backend config/env.ts (paper-exec-1.0.0).
    paper_spread_pips: float
    paper_slippage_pips: float
    paper_commission_per_lot: float
    paper_swap_per_day: float
    paper_lot_size: float
    execution_assumptions_version: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    _load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    artifact_dir = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
    if not artifact_dir.is_absolute():
        artifact_dir = (Path(__file__).resolve().parent.parent / artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        env=os.getenv("ENV", "development"),
        host=os.getenv("AI_ENGINE_HOST", "127.0.0.1"),
        port=int(os.getenv("AI_ENGINE_PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "info"),
        artifact_dir=artifact_dir,
        service_token=os.getenv("SERVICE_TOKEN", ""),
        backend_url=(os.getenv("BACKEND_URL") or "").strip().rstrip("/") or None,
        max_candles_per_timeframe=int(os.getenv("MAX_CANDLES_PER_TIMEFRAME", "5000")),
        max_request_bytes=int(os.getenv("MAX_REQUEST_BYTES", "4000000")),
        data_stale_after_minutes=int(os.getenv("DATA_STALE_AFTER_MINUTES", "90")),
        active_model_version=os.getenv("ACTIVE_MODEL_VERSION") or None,
        train_horizon_bars=int(os.getenv("TRAIN_HORIZON_BARS", "12")),
        train_min_samples=int(os.getenv("TRAIN_MIN_SAMPLES", "60")),
        train_min_decisive=int(os.getenv("TRAIN_MIN_DECISIVE", "60")),
        independent_target_r_multiples=_parse_r_multiples(
            os.getenv("INDEPENDENT_TARGET_R_MULTIPLES", "2.0,3.0")
        ),
        paper_spread_pips=float(os.getenv("PAPER_SPREAD_PIPS", "2.0")),
        paper_slippage_pips=float(os.getenv("PAPER_SLIPPAGE_PIPS", "0.5")),
        paper_commission_per_lot=float(os.getenv("PAPER_COMMISSION_PER_LOT", "7.0")),
        paper_swap_per_day=float(os.getenv("PAPER_SWAP_PER_DAY", "0.0")),
        paper_lot_size=float(os.getenv("PAPER_LOT_SIZE", "100000")),
        execution_assumptions_version=os.getenv(
            "EXECUTION_ASSUMPTIONS_VERSION", "paper-exec-1.0.0"
        ),
    )
