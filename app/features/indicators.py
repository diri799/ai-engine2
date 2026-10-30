"""Technical indicators.

All indicators are causal: the value at bar *i* uses only bars <= *i*.
Parameter choices are fixed and versioned through FEATURE_SCHEMA_VERSION.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.data.schemas import IndicatorSnapshot


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + rs))
    # A flat (all-loss-free) window is a maximally strong market, not NaN.
    result = result.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    return result


def macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    line = series.ewm(span=fast, adjust=False, min_periods=fast).mean() - series.ewm(
        span=slow, adjust=False, min_periods=slow
    ).mean()
    signal_line = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, signal_line, line - signal_line


def true_range(frame: pd.DataFrame) -> pd.Series:
    previous_close = frame["close"].shift(1)
    ranges = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    return true_range(frame).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def add_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    close = enriched["close"].astype(float)
    enriched["ema20"] = ema(close, 20)
    enriched["ema50"] = ema(close, 50)
    enriched["ema200"] = ema(close, 200)
    enriched["rsi14"] = rsi(close, 14)
    line, signal_line, histogram = macd(close)
    enriched["macd_line"] = line
    enriched["macd_signal"] = signal_line
    enriched["macd_hist"] = histogram
    enriched["atr14"] = atr(enriched, 14)
    enriched["volatility_pct"] = enriched["atr14"] / close * 100.0
    body = (close - enriched["open"].astype(float)).abs()
    span = (enriched["high"] - enriched["low"]).replace(0.0, np.nan)
    enriched["body_ratio"] = (body / span).fillna(0.0)
    enriched["range_pct"] = span / close * 100.0
    return enriched


def pip_size(pair: str) -> float:
    return 0.01 if pair.endswith("JPY") else 0.0001


def price_decimals(pair: str) -> int:
    return 3 if pair.endswith("JPY") else 5


def format_price(pair: str, value: float | None) -> str | None:
    if value is None:
        return None
    if not math.isfinite(value):
        return None
    return f"{value:.{price_decimals(pair)}f}"


def session_for(timestamp: datetime) -> str:
    """Approximate FX session label from the UTC hour (documented heuristic)."""
    hour = timestamp.astimezone(timezone.utc).hour
    london = 7 <= hour < 16
    new_york = 12 <= hour < 21
    tokyo = 0 <= hour < 9
    sydney = hour >= 21 or hour < 6
    if london and new_york:
        return "london_new_york"
    if london:
        return "london"
    if new_york:
        return "new_york"
    if tokyo:
        return "tokyo"
    if sydney:
        return "sydney"
    return "off_hours"


def _last(series: pd.Series) -> float | None:
    if series.empty:
        return None
    value = series.iloc[-1]
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    if pd.isna(value):
        return None
    return float(value)


def snapshot(enriched: pd.DataFrame, pair: str, session: str | None = None) -> IndicatorSnapshot:
    close = enriched["close"].astype(float)
    atr_value = _last(enriched["atr14"])
    atr_pips = atr_value / pip_size(pair) if atr_value is not None else None
    return IndicatorSnapshot(
        ema20=format_price(pair, _last(enriched["ema20"])),
        ema50=format_price(pair, _last(enriched["ema50"])),
        ema200=format_price(pair, _last(enriched["ema200"])),
        rsi14=round(_last(enriched["rsi14"]), 2) if _last(enriched["rsi14"]) is not None else None,
        macd={
            "line": _round(_last(enriched["macd_line"])),
            "signal": _round(_last(enriched["macd_signal"])),
            "histogram": _round(_last(enriched["macd_hist"])),
        },
        atr14=format_price(pair, atr_value),
        atrPips=round(atr_pips, 1) if atr_pips is not None else None,
        volatilityPct=_round(_last(enriched["volatility_pct"]), 3),
        session=session or (session_for(enriched["time"].iloc[-1].to_pydatetime()) if len(enriched) else None),
    )


def _round(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(value, digits)
