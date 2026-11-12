"""Versioned feature vector construction.

FEATURE_SCHEMA_VERSION must change whenever FEATURE_NAMES changes. Model
artifacts record the schema they were trained with; inference refuses to run
when the schemas differ, rather than silently producing meaningless
probabilities.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from app.config import FEATURE_SCHEMA_VERSION
from app.data.schemas import Direction, MarketRegime, SetupType
from app.features.indicators import session_for
from app.features.market_structure import MarketStructure
from app.strategies.candidates import Candidate

FEATURE_NAMES: list[str] = [
    "htf_alignment",
    "local_trend",
    "regime_trending",
    "regime_ranging",
    "regime_volatile",
    "direction_buy",
    "setup_bos",
    "setup_choch",
    "setup_sweep",
    "setup_order_block",
    "setup_fvg",
    "entry_distance_atr",
    "stop_distance_atr",
    "reward_risk",
    "setup_score",
    "rsi_centered",
    "macd_hist_atr",
    "atr_pct",
    "ema20_dist_atr",
    "ema50_dist_atr",
    "ema200_dist_atr",
    "ema_stack_atr",
    "range_position",
    "zone_fvg",
    "zone_order_block",
    "zone_structure_level",
    "zone_sweep",
    "sweep_confluence",
    "session_london",
    "session_new_york",
    "session_tokyo",
    "session_sydney",
    "session_overlap",
    "hour_sin",
    "hour_cos",
    "day_of_week",
]


def _finite(value: float | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _numeric(value: object) -> float | None:
    """The measured value, or None when the input is absent or not finite."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def build_features(
    frame: pd.DataFrame,
    structure: MarketStructure,
    regime: MarketRegime,
    candidate: Candidate,
    timestamp: datetime | None = None,
) -> dict[str, float]:
    return build_features_with_quality(frame, structure, regime, candidate, timestamp)[0]


def build_features_with_quality(
    frame: pd.DataFrame,
    structure: MarketStructure,
    regime: MarketRegime,
    candidate: Candidate,
    timestamp: datetime | None = None,
) -> tuple[dict[str, float], dict[str, object]]:
    """Return the feature vector and the provenance of each input it needed.

    A substitute is never applied silently: any input that was missing,
    non-numeric or non-finite is listed in ``fallbackInputs`` so a dataset
    builder can exclude the sample instead of training on an invented value.
    """
    last = frame.iloc[-1]
    fallbacks: list[str] = []

    close_raw = _numeric(last["close"])
    close = close_raw if close_raw is not None else 0.0
    if close_raw is None:
        fallbacks.append("close")

    atr_raw = _numeric(structure.atr_last)
    if atr_raw is None or atr_raw <= 0:
        fallbacks.append("atr14")
    atr = atr_raw if atr_raw is not None and atr_raw > 0 else 1e-9

    rsi_raw = _numeric(last.get("rsi14"))
    if rsi_raw is None:
        fallbacks.append("rsi14")
    rsi = rsi_raw if rsi_raw is not None else 50.0

    macd_raw = _numeric(last.get("macd_hist"))
    if macd_raw is None:
        fallbacks.append("macd_hist")
    macd_hist = macd_raw if macd_raw is not None else 0.0

    def ema(name: str) -> float:
        measured = _numeric(last.get(name))
        if measured is None:
            fallbacks.append(name)
            return close
        return measured

    ema20 = ema("ema20")
    ema50 = ema("ema50")
    ema200 = ema("ema200")

    volatility_raw = _numeric(last.get("volatility_pct"))
    if volatility_raw is None:
        fallbacks.append("volatility_pct")
    volatility_pct = volatility_raw if volatility_raw is not None else 0.0

    stamp = timestamp or last["time"].to_pydatetime()
    stamp = stamp.astimezone(timezone.utc)
    session = session_for(stamp)
    hour_angle = 2 * math.pi * (stamp.hour / 24.0)
    direction_sign = 1.0 if candidate.direction == Direction.BUY else -1.0

    htf = structure.htf_bias.value
    if htf == "neutral":
        htf_alignment = 0.0
    elif (htf == "bullish") == (candidate.direction == Direction.BUY):
        htf_alignment = 1.0
    else:
        htf_alignment = -1.0

    local = structure.trend
    local_trend = 1.0 if local == "bullish" else -1.0 if local == "bearish" else 0.0

    setup = candidate.setup_type
    sweep_confluence = 1.0 if any(e.kind.value == "liquidity_sweep" for e in candidate.evidence) else 0.0

    features = {
        "htf_alignment": htf_alignment,
        "local_trend": local_trend,
        "regime_trending": 1.0 if regime in (MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN) else 0.0,
        "regime_ranging": 1.0 if regime == MarketRegime.RANGING else 0.0,
        "regime_volatile": 1.0 if regime == MarketRegime.VOLATILE else 0.0,
        "direction_buy": 1.0 if candidate.direction == Direction.BUY else 0.0,
        "setup_bos": 1.0 if setup == SetupType.BOS_CONTINUATION else 0.0,
        "setup_choch": 1.0 if setup == SetupType.CHOCH_REVERSAL else 0.0,
        "setup_sweep": 1.0 if setup == SetupType.LIQUIDITY_SWEEP_REVERSAL else 0.0,
        "setup_order_block": 1.0 if setup == SetupType.ORDER_BLOCK_REACTION else 0.0,
        "setup_fvg": 1.0 if setup == SetupType.FVG_RETRACEMENT else 0.0,
        "entry_distance_atr": direction_sign * (close - candidate.entry_ref) / atr,
        "stop_distance_atr": candidate.risk / atr,
        "reward_risk": candidate.reward_risk,
        "setup_score": candidate.score / 100.0,
        "rsi_centered": (rsi - 50.0) / 50.0,
        "macd_hist_atr": macd_hist / atr,
        "atr_pct": volatility_pct,
        "ema20_dist_atr": (close - ema20) / atr,
        "ema50_dist_atr": (close - ema50) / atr,
        "ema200_dist_atr": (close - ema200) / atr,
        "ema_stack_atr": (ema20 - ema50) / atr,
        "range_position": structure.range_position(candidate.entry_ref),
        "zone_fvg": 1.0 if candidate.zone_source == "fvg" else 0.0,
        "zone_order_block": 1.0 if candidate.zone_source == "order_block" else 0.0,
        "zone_structure_level": 1.0 if candidate.zone_source == "structure_level" else 0.0,
        "zone_sweep": 1.0 if candidate.zone_source == "sweep" else 0.0,
        "sweep_confluence": sweep_confluence,
        "session_london": 1.0 if session == "london" else 0.0,
        "session_new_york": 1.0 if session == "new_york" else 0.0,
        "session_tokyo": 1.0 if session == "tokyo" else 0.0,
        "session_sydney": 1.0 if session == "sydney" else 0.0,
        "session_overlap": 1.0 if session == "london_new_york" else 0.0,
        "hour_sin": math.sin(hour_angle),
        "hour_cos": math.cos(hour_angle),
        "day_of_week": stamp.weekday() / 5.0,
    }

    quality = {
        "schemaVersion": FEATURE_SCHEMA_VERSION,
        "fallbackInputs": sorted(set(fallbacks)),
        "complete": not fallbacks,
    }
    return features, quality


def vector(features: dict[str, float]) -> list[float]:
    return [_finite(features.get(name)) for name in FEATURE_NAMES]


def schema_version() -> str:
    return FEATURE_SCHEMA_VERSION
