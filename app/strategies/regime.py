"""Market-regime classification.

This is a deterministic heuristic, not a probabilistic model. It is used to
filter setups (for example, reversal setups are down-weighted in strong
trends) and to report context to the user.

Rules, evaluated on completed candles:
    * volatile  — ATR(14) is above 1.6x its own 100-bar median.
    * trending_up / trending_down — EMA20, EMA50 and EMA200 are stacked and
      the EMAs are separated by at least 0.2 ATR; price on the same side.
    * ranging   — EMA20 and EMA50 are within 0.25 ATR and price chops around
      them.
    * unknown   — none of the above, or insufficient history.
"""

from __future__ import annotations

import math

import pandas as pd

from app.data.schemas import MarketRegime, RegimeAssessment


def _value(row: pd.Series, column: str) -> float | None:
    if column not in row:
        return None
    value = row[column]
    if value is None or pd.isna(value):
        return None
    return float(value)


def classify(frame: pd.DataFrame) -> RegimeAssessment:
    if len(frame) < 60:
        return RegimeAssessment(
            label=MarketRegime.UNKNOWN,
            confidence=None,
            reasons=["Insufficient history for regime classification."],
        )
    last = frame.iloc[-1]
    close = float(last["close"])
    ema20 = _value(last, "ema20")
    ema50 = _value(last, "ema50")
    ema200 = _value(last, "ema200")
    atr = _value(last, "atr14")
    if atr is None or atr <= 0 or ema20 is None or ema50 is None or ema200 is None:
        return RegimeAssessment(
            label=MarketRegime.UNKNOWN,
            confidence=None,
            reasons=["Indicator warm-up incomplete; regime unknown."],
        )

    atr_series = frame["atr14"].dropna()
    median_atr = float(atr_series.tail(100).median()) if len(atr_series) else math.nan
    atr_ratio = atr / median_atr if median_atr and math.isfinite(median_atr) else 1.0
    stack_up = ema20 > ema50 > ema200 and close > ema20
    stack_down = ema20 < ema50 < ema200 and close < ema20
    separation = (max(ema20, ema50, ema200) - min(ema20, ema50, ema200)) / atr
    compression = abs(ema20 - ema50) / atr

    if atr_ratio >= 1.6:
        confidence = min(1.0, (atr_ratio - 1.6) / 1.4 + 0.5)
        return RegimeAssessment(
            label=MarketRegime.VOLATILE,
            confidence=round(confidence, 3),
            reasons=[
                f"ATR(14) is {atr_ratio:.2f}x its 100-bar median.",
                "Wide ranges make fixed stops and targets less reliable; size down.",
            ],
        )
    if stack_up and separation >= 0.2:
        confidence = min(1.0, 0.5 + separation / 2.0)
        return RegimeAssessment(
            label=MarketRegime.TRENDING_UP,
            confidence=round(confidence, 3),
            reasons=[
                "EMA20 > EMA50 > EMA200 with price above EMA20.",
                f"EMA stack separation is {separation:.2f} ATR.",
            ],
        )
    if stack_down and separation >= 0.2:
        confidence = min(1.0, 0.5 + separation / 2.0)
        return RegimeAssessment(
            label=MarketRegime.TRENDING_DOWN,
            confidence=round(confidence, 3),
            reasons=[
                "EMA20 < EMA50 < EMA200 with price below EMA20.",
                f"EMA stack separation is {separation:.2f} ATR.",
            ],
        )
    if compression <= 0.25:
        confidence = min(1.0, 0.5 + (0.25 - compression))
        return RegimeAssessment(
            label=MarketRegime.RANGING,
            confidence=round(confidence, 3),
            reasons=[
                "EMA20 and EMA50 are compressed relative to ATR.",
                "Breakout follow-through is less reliable inside the range.",
            ],
        )
    return RegimeAssessment(
        label=MarketRegime.UNKNOWN,
        confidence=None,
        reasons=["Mixed EMA alignment; regime not confidently classified."],
    )
