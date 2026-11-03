"""Market reading for the independent path.

This module turns the independent feature vector, the structure view and the
regime assessment into a deterministic, human-readable narrative. It is
descriptive only: it states what price did, what changed and what would
invalidate the current read. It never produces a probability, a price target
or a trade level — those belong to the generator and, eventually, to a
validated model.

The text is assembled from numbers so the same candles always produce the
same narrative. No language model is involved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.engines.regime_engine import RegimeIntelligence
from app.features.indicators import format_price
from app.features.market_structure import MarketStructure
from app.independent.features import IndependentFeatures

#: Below this absolute score the independent reading is called neutral.
DIRECTION_THRESHOLD = 0.30


@dataclass(frozen=True)
class MarketNarrative:
    summary: str
    what_happened: str
    what_changed: str
    direction: str
    momentum: str
    volatility: str
    structure_state: str
    mtf_state: str
    expectation: str
    invalidation: list[str]
    uncertainty: float
    observations: list[str]


def _value(features: IndependentFeatures, key: str, default: float = 0.0) -> float:
    value = features.values.get(key, default)
    return value if math.isfinite(value) else default


def _sign(value: float) -> float:
    if value > 0:
        return 1.0
    if value < 0:
        return -1.0
    return 0.0


def direction_score(features: IndependentFeatures) -> float:
    """A bounded, transparent directional score in [-1, 1].

    Each component contributes a sign weighted by how directly it measures
    direction. The score is a description of current behaviour, not a
    probability.
    """
    components = [
        (_sign(_value(features, "ret_5")), 0.20),
        (_sign(_value(features, "ret_20")), 0.15),
        (_sign(_value(features, "ema_stack")), 0.20),
        (_sign(_value(features, "macd_hist_atr")), 0.15),
        (_sign(_value(features, "rsi_distance")), 0.10),
        (_sign(_value(features, "mtf_agreement")), 0.10),
        (_sign(_value(features, "htf_bias")), 0.10),
    ]
    return max(-1.0, min(1.0, sum(sign * weight for sign, weight in components)))


def _direction_label(score: float) -> str:
    if score >= DIRECTION_THRESHOLD:
        return "bullish"
    if score <= -DIRECTION_THRESHOLD:
        return "bearish"
    return "neutral"


def _momentum(features: IndependentFeatures) -> str:
    fast = _value(features, "ret_5")
    slow = _value(features, "ret_20")
    macd = _value(features, "macd_hist_atr")
    if fast > 0 and slow > 0 and macd > 0:
        return "rising"
    if fast < 0 and slow < 0 and macd < 0:
        return "falling"
    if abs(fast) < 5e-4 and abs(slow) < 1e-3:
        return "flat"
    if fast > 0:
        return "improving"
    if fast < 0:
        return "fading"
    return "mixed"


def _volatility(features: IndependentFeatures, regime: RegimeIntelligence) -> str:
    ratio = _value(features, "atr_ratio", 1.0)
    if ratio >= 1.3:
        return "expanding"
    if ratio <= 0.8:
        return "contracting"
    if regime.volatility_regime in {"high", "elevated"}:
        return "elevated"
    if regime.volatility_regime in {"low", "quiet"}:
        return "quiet"
    return "normal"


def _structure_state(structure: MarketStructure, features: IndependentFeatures) -> str:
    position = _value(features, "range_position", 0.5)
    trend = structure.trend
    if trend == "bullish":
        return "trending_bullish" if position >= 0.5 else "bullish_pullback"
    if trend == "bearish":
        return "trending_bearish" if position <= 0.5 else "bearish_pullback"
    if position >= 0.65:
        return "range_premium"
    if position <= 0.35:
        return "range_discount"
    return "range_equilibrium"


def _mtf_state(features: IndependentFeatures) -> str:
    frames = int(_value(features, "mtf_frames"))
    agreement = _value(features, "mtf_agreement")
    if frames <= 0:
        return "no_higher_timeframe_data"
    if agreement >= 0.25:
        return "higher_timeframes_bullish"
    if agreement <= -0.25:
        return "higher_timeframes_bearish"
    return "higher_timeframes_mixed"


def _price(pair: str, value: float) -> str:
    formatted = format_price(pair, value)
    return formatted if formatted is not None else f"{value:.5f}"


def _invalidation(
    pair: str,
    direction: str,
    structure: MarketStructure,
    last_close: float,
) -> list[str]:
    notes: list[str] = []
    if direction == "bullish":
        lows = [
            swing.price
            for swing in structure.swings
            if swing.kind == "low" and swing.price < last_close
        ]
        level = max(lows) if lows else structure.range_low
        notes.append(
            f"A completed close below the confirmed swing low at {_price(pair, level)} "
            "would invalidate the bullish reading."
        )
    elif direction == "bearish":
        highs = [
            swing.price
            for swing in structure.swings
            if swing.kind == "high" and swing.price > last_close
        ]
        level = min(highs) if highs else structure.range_high
        notes.append(
            f"A completed close above the confirmed swing high at {_price(pair, level)} "
            "would invalidate the bearish reading."
        )
    else:
        notes.append(
            f"A completed close outside {_price(pair, structure.range_low)}–"
            f"{_price(pair, structure.range_high)} would resolve the current range."
        )
    notes.append(
        "A regime shift to high volatility or a reversal against the reading "
        "would require the view to be rebuilt."
    )
    return notes


def build_narrative(
    *,
    pair: str,
    timeframe: str,
    structure: MarketStructure,
    regime: RegimeIntelligence,
    features: IndependentFeatures,
) -> MarketNarrative:
    if not features.ready:
        text = (
            f"The independent view is not available on {timeframe}: "
            + " ".join(features.notes or ["insufficient completed history."])
        )
        return MarketNarrative(
            summary=text,
            what_happened=text,
            what_changed="No change can be described without enough completed bars.",
            direction="neutral",
            momentum="unknown",
            volatility="unknown",
            structure_state="unknown",
            mtf_state="unknown",
            expectation="The independent model stands aside until history is sufficient.",
            invalidation=["More completed candles are required before any view is valid."],
            uncertainty=0.95,
            observations=list(features.notes),
        )

    score = direction_score(features)
    direction = _direction_label(score)
    momentum = _momentum(features)
    volatility = _volatility(features, regime)
    structure_state = _structure_state(structure, features)
    mtf_state = _mtf_state(features)
    last_close = structure.last_close

    ret_5 = _value(features, "ret_5")
    ret_20 = _value(features, "ret_20")
    rsi = _value(features, "rsi14", 50.0)
    atr_ratio = _value(features, "atr_ratio", 1.0)
    range_expansion = _value(features, "range_expansion", 1.0)
    efficiency = _value(features, "trend_efficiency_20")
    position = _value(features, "range_position", 0.5)
    session = structure.session or "unknown session"

    stack = _value(features, "ema_stack")
    stack_label = "bullishly stacked" if stack > 0 else "bearishly stacked" if stack < 0 else "not stacked"

    what_happened = (
        f"Price closed at {_price(pair, last_close)} after a {ret_5:+.2%} move over "
        f"five bars and {ret_20:+.2%} over twenty. RSI(14) is {rsi:.1f} and the "
        f"EMA20/50/200 stack is {stack_label}."
    )
    what_changed = (
        f"ATR is {atr_ratio:.2f}x its 100-bar median and the latest range is "
        f"{range_expansion:.2f}x the 20-bar median range, so volatility is "
        f"{volatility}. Trend efficiency over twenty bars is {efficiency:+.2f} and "
        f"price sits at {position:.2f} of the dealing range."
    )
    if direction == "bullish":
        expectation = (
            "The independent reading favours continuation higher while price holds "
            "above the recent confirmed swing lows."
        )
    elif direction == "bearish":
        expectation = (
            "The independent reading favours continuation lower while price holds "
            "below the recent confirmed swing highs."
        )
    else:
        expectation = (
            "The independent reading has no directional edge; the model should stand "
            "aside until the structure resolves."
        )
    expectation += " This describes current behaviour, not a probability."

    summary = f"{what_happened} {what_changed} {expectation}"
    invalidation = _invalidation(pair, direction, structure, last_close)

    mtf_frames = int(_value(features, "mtf_frames"))
    uncertainty = 0.55 * regime.uncertainty + 0.30 * (1.0 - abs(score))
    if mtf_frames <= 0:
        uncertainty += 0.15
    uncertainty = max(0.05, min(0.95, uncertainty))

    observations = [
        f"20-bar return {ret_20:+.2%}; 5-bar return {ret_5:+.2%}.",
        f"Trend efficiency (20) {efficiency:+.2f}; EMA stack {stack:+.0f}.",
        f"RSI(14) {rsi:.1f}; MACD histogram {_value(features, 'macd_hist_atr'):+.3f} ATR.",
        f"ATR ratio {atr_ratio:.2f}; range expansion {range_expansion:.2f}.",
        f"Price at {position:.2f} of the {structure.range_low:.5f}–{structure.range_high:.5f} range.",
        f"Session {session}; {mtf_frames} higher-timeframe series available.",
        f"Regime {regime.label} with trend direction {regime.trend_direction:+d} and "
        f"uncertainty {regime.uncertainty:.2f}.",
    ]

    return MarketNarrative(
        summary=summary,
        what_happened=what_happened,
        what_changed=what_changed,
        direction=direction,
        momentum=momentum,
        volatility=volatility,
        structure_state=structure_state,
        mtf_state=mtf_state,
        expectation=expectation,
        invalidation=invalidation,
        uncertainty=round(uncertainty, 4),
        observations=observations,
    )
