"""Causal feature extraction for the independent path.

Every feature is computed from completed bars at or before the analysis
timestamp. Nothing here looks forward, and nothing here reads SMC setups,
SMC zones or rule-strategy output. The vector is intentionally plain numbers
so it can be persisted with a prediction and reused for training later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import timezone

import numpy as np
import pandas as pd

from app.engines.regime_engine import RegimeIntelligence
from app.features.market_structure import MarketStructure

#: Minimum completed target bars before the independent view is usable.
MIN_BARS = 60
#: Feature vector version, independent of the SMC-driven ``features-v1``.
FEATURE_SCHEMA = "independent-features-v1"

#: Ordered feature contract. Training and inference both use this list, so a
#: dataset built with a different order or membership is rejected rather than
#: silently trained on misaligned columns.
FEATURE_NAMES: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "ema20_dist_atr",
    "ema50_dist_atr",
    "ema200_dist_atr",
    "ema_stack",
    "rsi14",
    "rsi_distance",
    "macd_hist_atr",
    "atr_pct",
    "atr_ratio",
    "realized_vol_20",
    "range_expansion",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "trend_efficiency_20",
    "mtf_agreement",
    "mtf_frames",
    "htf_bias",
    "range_position",
    "regime_trend",
    "regime_confidence",
    "regime_uncertainty",
    "regime_reversal_risk",
    "session_london",
    "session_new_york",
    "session_overlap",
    "session_asia",
    "hour_utc",
    "day_of_week",
)


@dataclass(frozen=True)
class IndependentFeatures:
    values: dict[str, float]
    ready: bool
    notes: list[str] = field(default_factory=list)


def _finite(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _sign(value: float) -> float:
    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


def _return_over(close: pd.Series, bars: int) -> float:
    if len(close) <= bars:
        return 0.0
    reference = _finite(close.iloc[-bars - 1])
    if reference <= 0:
        return 0.0
    return _finite(close.iloc[-1]) / reference - 1.0


def _trend_efficiency(close: pd.Series, bars: int = 20) -> float:
    if len(close) <= bars:
        return 0.0
    window = close.tail(bars + 1).astype(float)
    travelled = float(window.iloc[-1] - window.iloc[0])
    path = float(window.diff().abs().sum())
    if path <= 0:
        return 0.0
    return travelled / path


def _mtf_agreement(higher_frames: dict[str, pd.DataFrame]) -> tuple[float, int]:
    """Average signed higher-timeframe distance from EMA50, in ATR units."""
    votes: list[float] = []
    for frame in higher_frames.values():
        if frame is None or len(frame) < 30:
            continue
        last = frame.iloc[-1]
        close = _finite(last.get("close"))
        ema50 = _finite(last.get("ema50"), default=float("nan"))
        atr_value = _finite(last.get("atr14"), default=0.0)
        if not math.isfinite(ema50) or atr_value <= 0:
            continue
        votes.append(max(-1.0, min(1.0, (close - ema50) / atr_value)))
    if not votes:
        return 0.0, 0
    return sum(votes) / len(votes), len(votes)


def _last_session(structure: MarketStructure) -> str | None:
    return structure.session


def extract_features(
    frame: pd.DataFrame,
    structure: MarketStructure,
    regime: RegimeIntelligence,
    higher_frames: dict[str, pd.DataFrame] | None = None,
) -> IndependentFeatures:
    notes: list[str] = []
    if len(frame) < MIN_BARS:
        return IndependentFeatures(
            values={},
            ready=False,
            notes=[f"Only {len(frame)} completed bars; {MIN_BARS} are required."],
        )

    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    open_ = frame["open"].astype(float)
    last_close = _finite(close.iloc[-1])
    atr_value = _finite(frame["atr14"].iloc[-1]) if "atr14" in frame else 0.0
    if atr_value <= 0:
        atr_value = max(last_close * 1e-4, 1e-9)
        notes.append("ATR was unavailable; a price-scaled fallback was used.")

    def ema_distance(column: str) -> float:
        if column not in frame:
            return 0.0
        value = _finite(frame[column].iloc[-1], default=float("nan"))
        if not math.isfinite(value):
            return 0.0
        return (last_close - value) / atr_value

    ema20 = ema_distance("ema20")
    ema50 = ema_distance("ema50")
    ema200 = ema_distance("ema200")
    if ema20 > 0 and ema50 > 0 and ema200 > 0:
        stack = 1.0
    elif ema20 < 0 and ema50 < 0 and ema200 < 0:
        stack = -1.0
    else:
        stack = 0.0

    rsi_value = _finite(frame["rsi14"].iloc[-1], default=50.0) if "rsi14" in frame else 50.0
    macd_hist = _finite(frame["macd_hist"].iloc[-1]) if "macd_hist" in frame else 0.0

    returns = close.pct_change().dropna()
    realized = float(returns.tail(20).std(ddof=0)) if len(returns) >= 20 else 0.0
    realized = realized if math.isfinite(realized) else 0.0

    ranges = (high - low).astype(float)
    median_range = float(ranges.tail(20).median()) if len(ranges) >= 20 else 0.0
    range_expansion = float(ranges.iloc[-1]) / median_range if median_range > 0 else 0.0

    atr_series = frame["atr14"].astype(float).dropna() if "atr14" in frame else pd.Series(dtype=float)
    atr_median = float(atr_series.tail(100).median()) if len(atr_series) >= 20 else 0.0
    atr_ratio = atr_value / atr_median if atr_median > 0 else 1.0

    body = abs(_finite(close.iloc[-1]) - _finite(open_.iloc[-1]))
    span = max(_finite(high.iloc[-1]) - _finite(low.iloc[-1]), 1e-12)
    upper_wick = max(0.0, _finite(high.iloc[-1]) - max(_finite(open_.iloc[-1]), _finite(close.iloc[-1])))
    lower_wick = max(0.0, min(_finite(open_.iloc[-1]), _finite(close.iloc[-1])) - _finite(low.iloc[-1]))

    session = _last_session(structure)
    timestamp = frame["time"].iloc[-1].to_pydatetime().astimezone(timezone.utc)
    mtf, mtf_frames = _mtf_agreement(higher_frames or {})

    values: dict[str, float] = {
        "ret_1": _return_over(close, 1),
        "ret_3": _return_over(close, 3),
        "ret_5": _return_over(close, 5),
        "ret_10": _return_over(close, 10),
        "ret_20": _return_over(close, 20),
        "ema20_dist_atr": ema20,
        "ema50_dist_atr": ema50,
        "ema200_dist_atr": ema200,
        "ema_stack": stack,
        "rsi14": rsi_value,
        "rsi_distance": (rsi_value - 50.0) / 50.0,
        "macd_hist_atr": macd_hist / atr_value,
        "atr_pct": atr_value / last_close if last_close > 0 else 0.0,
        "atr_ratio": atr_ratio,
        "realized_vol_20": realized,
        "range_expansion": range_expansion,
        "body_ratio": body / span,
        "upper_wick_ratio": upper_wick / span,
        "lower_wick_ratio": lower_wick / span,
        "trend_efficiency_20": _trend_efficiency(close, 20),
        "mtf_agreement": mtf,
        "mtf_frames": float(mtf_frames),
        "htf_bias": 1.0 if structure.htf_bias.value == "bullish" else -1.0 if structure.htf_bias.value == "bearish" else 0.0,
        "range_position": structure.range_position(last_close),
        "regime_trend": float(regime.trend_direction),
        "regime_confidence": float(regime.confidence),
        "regime_uncertainty": float(regime.uncertainty),
        "regime_reversal_risk": float(regime.reversal_risk),
        "session_london": 1.0 if session == "london" else 0.0,
        "session_new_york": 1.0 if session == "new_york" else 0.0,
        "session_overlap": 1.0 if session == "london_new_york" else 0.0,
        "session_asia": 1.0 if session in {"tokyo", "sydney"} else 0.0,
        "hour_utc": float(timestamp.hour),
        "day_of_week": float(timestamp.weekday()),
    }
    return IndependentFeatures(values=values, ready=True, notes=notes)
