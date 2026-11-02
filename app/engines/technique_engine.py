"""Engine B — Technical strategy intelligence.

Wraps the established technique modules (SMC structure, liquidity, fair value
gaps, order blocks, EMA/RSI/MACD, range location, trendlines) behind the same
assessment interface as the other engines.

Two rules keep this honest:

* Every technique produces a described observation with the measured value,
  not a bare BUY/SELL. A technique that is not implemented or not validated
  (currently Fibonacci) is recorded with zero weight and an explicit note.
* Correlated techniques are aggregated per family before scoring, so three
  momentum indicators agreeing do not outweigh one structural observation.
"""

from __future__ import annotations

import math

import pandas as pd

from app.engines.base import EngineAssessment, Observation, combine
from app.features.market_structure import MarketStructure
from app.strategies.smc.swings import find_swings

ENGINE_NAME = "techniques"
ENGINE_VERSION = "techniques-1.0.0"

MIN_BARS = 40

#: Maximum share of Engine B's confidence each technique family may carry.
FAMILY_BUDGET: dict[str, float] = {
    "structure": 0.30,
    "liquidity": 0.20,
    "momentum": 0.20,
    "location": 0.20,
    "context": 0.10,
}


def _number(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _last(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns or frame.empty:
        return None
    return _number(frame[column].iloc[-1])


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _decay(age: int, horizon: int, floor: float = 0.25) -> float:
    if age < 0:
        return 0.0
    return max(floor, 1.0 - age / horizon)


def _structure_technique(structure: MarketStructure, last_index: int) -> Observation | None:
    if not structure.events:
        return None
    event = structure.events[-1]
    age = last_index - event.index
    if age > 20:
        return None
    direction = 1 if event.direction == "bullish" else -1
    base = 0.9 if event.kind in ("BOS", "MSS") else 0.75
    return Observation(
        key="smc_structure",
        label=f"SMC {event.kind}",
        direction=direction,
        weight=round(base * _decay(age, 20), 4),
        description=(
            f"{event.kind} {event.direction} at {event.level:.5f} "
            f"({event.displacement:.2f} ATR displacement), {age} bar(s) old."
        ),
        value=event.displacement,
        family="structure",
    )


def _sweep_technique(structure: MarketStructure, last_index: int) -> Observation | None:
    if not structure.sweeps:
        return None
    sweep = structure.sweeps[-1]
    age = last_index - sweep.index
    if age > 8:
        return None
    direction = 1 if sweep.direction == "bullish" else -1
    return Observation(
        key="liquidity_sweep",
        label="Liquidity sweep",
        direction=direction,
        weight=round(0.8 * _decay(age, 10), 4),
        description=(
            f"{sweep.kind.replace('_', ' ')} liquidity swept at {sweep.level:.5f} "
            f"and price closed back at {sweep.close:.5f}, {age} bar(s) old."
        ),
        value=float(age),
        family="liquidity",
    )


def _nearest_gap(structure: MarketStructure, close: float, atr: float):
    best = None
    best_distance = None
    for gap in structure.fvgs:
        if gap.filled:
            continue
        top, bottom = gap.top, gap.bottom
        if bottom - 3.5 * atr > close or top + 3.5 * atr < close:
            continue
        distance = max(bottom - close, close - top, 0.0)
        if best_distance is None or distance < best_distance:
            best, best_distance = gap, distance
    return best


def _fvg_technique(structure: MarketStructure, close: float, atr: float, last_index: int) -> Observation | None:
    gap = _nearest_gap(structure, close, atr)
    if gap is None:
        return None
    age = last_index - gap.index
    direction = 1 if gap.kind == "bullish" else -1
    return Observation(
        key="fair_value_gap",
        label="Fair value gap",
        direction=direction,
        weight=round(0.55 * _decay(age, 40, floor=0.3), 4),
        description=(
            f"Unfilled {gap.kind} FVG {gap.bottom:.5f}–{gap.top:.5f} "
            f"({gap.size / atr:.2f} ATR), {age} bar(s) old."
        ),
        value=gap.size / atr,
        family="liquidity",
    )


def _order_block_technique(structure: MarketStructure, close: float, atr: float, last_index: int) -> Observation | None:
    candidates = [
        block
        for block in structure.order_blocks
        if block.active and last_index - block.structure_index <= 30
    ]
    if not candidates:
        return None
    block = min(
        candidates,
        key=lambda item: max(item.bottom - close, close - item.top, 0.0),
    )
    direction = 1 if block.kind == "bullish" else -1
    age = last_index - block.structure_index
    return Observation(
        key="order_block",
        label="Order block",
        direction=direction,
        weight=round(0.6 * _decay(age, 30), 4),
        description=(
            f"Active {block.kind} order block {block.bottom:.5f}–{block.top:.5f}, "
            f"{age} bar(s) since the break that created it."
        ),
        value=float(age),
        family="liquidity",
    )


def _location_technique(structure: MarketStructure, close: float) -> Observation | None:
    position = structure.range_position(close)
    if position <= 0.35:
        direction, description = 1, f"Price sits in discount at {position:.0%} of the dealing range."
    elif position >= 0.65:
        direction, description = -1, f"Price sits in premium at {position:.0%} of the dealing range."
    else:
        direction, description = 0, "Price sits at equilibrium of the dealing range."
    return Observation(
        key="premium_discount",
        label="Premium / discount",
        direction=direction,
        weight=0.5 if direction else 0.0,
        description=description,
        value=position,
        family="location",
    )


def _level_proximity_technique(structure: MarketStructure, close: float, atr: float) -> Observation | None:
    if atr <= 0 or not structure.swings:
        return None
    swing_highs = [swing.price for swing in structure.swings[-12:] if swing.kind == "high" and swing.price > close]
    swing_lows = [swing.price for swing in structure.swings[-12:] if swing.kind == "low" and swing.price < close]
    above = min(swing_highs) - close if swing_highs else None
    below = close - max(swing_lows) if swing_lows else None
    if above is None and below is None:
        return None

    def strength(distance: float) -> float:
        return round(0.35 * max(0.2, 1.0 - (distance / atr) / 3.5), 4)

    if below is None or (above is not None and above < below):
        return Observation(
            key="level_proximity",
            label="Support / resistance",
            direction=-1,
            weight=strength(above or 0.0),
            description=f"Nearest swing level is {(above or 0.0) / atr:.1f} ATR above price; resistance is closer than support.",
            value=(above or 0.0) / atr,
            family="location",
        )
    return Observation(
        key="level_proximity",
        label="Support / resistance",
        direction=1,
        weight=strength(below),
        description=f"Nearest swing level is {below / atr:.1f} ATR below price; support is closer than resistance.",
        value=below / atr,
        family="location",
    )


def _trendline_technique(frame: pd.DataFrame, atr: float, last_index: int) -> Observation | None:
    swings = find_swings(frame)
    lows = [swing for swing in swings if swing.kind == "low"][-2:]
    highs = [swing for swing in swings if swing.kind == "high"][-2:]
    close = float(frame["close"].iloc[-1])
    bullish = False
    bearish = False
    detail = ""
    if len(lows) == 2 and lows[1].index > lows[0].index:
        slope = (lows[1].price - lows[0].price) / max(lows[1].index - lows[0].index, 1)
        projected = lows[1].price + slope * (last_index - lows[1].index)
        if slope > 0 and close >= projected - 0.25 * atr:
            bullish = True
            detail = f"Rising support line through swing lows {lows[0].price:.5f} and {lows[1].price:.5f} holds."
    if len(highs) == 2 and highs[1].index > highs[0].index:
        slope = (highs[1].price - highs[0].price) / max(highs[1].index - highs[0].index, 1)
        projected = highs[1].price + slope * (last_index - highs[1].index)
        if slope < 0 and close <= projected + 0.25 * atr:
            bearish = True
            detail = f"Falling resistance line through swing highs {highs[0].price:.5f} and {highs[1].price:.5f} holds."
    if bullish and bearish:
        return None
    if bullish:
        return Observation("trendline", "Trendline", 1, 0.4, detail, value=1.0, family="structure")
    if bearish:
        return Observation("trendline", "Trendline", -1, 0.4, detail, value=-1.0, family="structure")
    return None


def _ema_technique(frame: pd.DataFrame) -> Observation | None:
    close = _last(frame, "close")
    ema20 = _last(frame, "ema20")
    ema50 = _last(frame, "ema50")
    ema200 = _last(frame, "ema200")
    if close is None or ema20 is None or ema50 is None or ema200 is None:
        return None
    if ema20 > ema50 > ema200 and close > ema20:
        direction, description = 1, "EMA20 > EMA50 > EMA200 with price above EMA20."
    elif ema20 < ema50 < ema200 and close < ema20:
        direction, description = -1, "EMA20 < EMA50 < EMA200 with price below EMA20."
    else:
        direction, description = 0, "EMAs are not stacked in either direction."
    return Observation(
        key="ema_stack",
        label="EMA 20/50/200",
        direction=direction,
        weight=0.65 if direction else 0.0,
        description=description,
        value=0.0,
        family="momentum",
    )


def _rsi_technique(frame: pd.DataFrame) -> Observation | None:
    rsi = _last(frame, "rsi14")
    if rsi is None:
        return None
    direction = 1 if rsi >= 55 else -1 if rsi <= 45 else 0
    strength = min(1.0, abs(rsi - 50.0) / 20.0)
    return Observation(
        key="rsi",
        label="RSI(14)",
        direction=direction,
        weight=round(0.35 * strength, 4),
        description=f"RSI(14) is {rsi:.1f}.",
        value=rsi,
        family="momentum",
    )


def _macd_technique(frame: pd.DataFrame) -> Observation | None:
    histogram = _last(frame, "macd_hist")
    line = _last(frame, "macd_line")
    signal = _last(frame, "macd_signal")
    if histogram is None:
        return None
    direction = _sign(histogram)
    detail = "flat"
    if direction > 0:
        detail = "above its signal line" if line is not None and signal is not None and line > signal else "positive"
    elif direction < 0:
        detail = "below its signal line" if line is not None and signal is not None and line < signal else "negative"
    return Observation(
        key="macd",
        label="MACD",
        direction=direction,
        weight=0.4 if direction else 0.0,
        description=f"MACD histogram is {detail} ({histogram:+.6f}).",
        value=histogram,
        family="momentum",
    )


def _fibonacci_technique(frame: pd.DataFrame, last_index: int) -> Observation | None:
    swings = find_swings(frame)
    lows = [swing for swing in swings if swing.kind == "low"]
    highs = [swing for swing in swings if swing.kind == "high"]
    if not lows or not highs:
        return None
    low, high = lows[-1], highs[-1]
    close = float(frame["close"].iloc[-1])
    span = abs(high.price - low.price)
    if span <= 0:
        return None
    if low.index < high.index:
        retracement = (high.price - close) / span
        leg = "up"
    else:
        retracement = (close - low.price) / span
        leg = "down"
    inside = 0.382 <= retracement <= 0.618
    return Observation(
        key="fibonacci",
        label="Fibonacci retracement",
        direction=0,
        weight=0.0,
        description=(
            f"Price retraced {retracement:.1%} of the last {leg} leg"
            f"{' (inside 38.2–61.8%)' if inside else ''}; recorded for validation, not scored."
        ),
        value=retracement,
        family="location",
    )


def _volatility_technique(frame: pd.DataFrame, atr: float) -> Observation | None:
    if "atr14" not in frame.columns or atr <= 0:
        return None
    series = frame["atr14"].dropna()
    if series.empty:
        return None
    median = float(series.tail(100).median())
    if median <= 0:
        return None
    ratio = atr / median
    if ratio >= 1.3:
        label = "expanding"
    elif ratio <= 0.7:
        label = "contracting"
    else:
        label = "normal"
    return Observation(
        key="volatility",
        label="ATR volatility",
        direction=0,
        weight=0.0,
        description=f"ATR(14) is {ratio:.2f}x its 100-bar median ({label}).",
        value=ratio,
        family="context",
    )


def _session_technique(frame: pd.DataFrame) -> Observation | None:
    if "session" not in frame.columns:
        return None
    session = frame["session"].iloc[-1]
    if session is None or pd.isna(session):
        return None
    return Observation(
        key="session",
        label="Session",
        direction=0,
        weight=0.0,
        description=f"Analysis runs during the {str(session).replace('_', ' ')} session.",
        value=0.0,
        family="context",
    )


def _family_observations(techniques: list[Observation]) -> list[Observation]:
    """Collapse correlated techniques into one weighted observation per family."""
    families: list[Observation] = []
    for family, budget in FAMILY_BUDGET.items():
        members = [
            observation
            for observation in techniques
            if observation.family == family and observation.direction != 0 and observation.weight > 0
        ]
        if not members:
            continue
        total = sum(observation.weight for observation in members)
        if total <= 0:
            continue
        net = sum(observation.direction * observation.weight for observation in members) / total
        if net == 0:
            continue
        families.append(
            Observation(
                key=f"family:{family}",
                label=f"{family.title()} techniques",
                direction=_sign(net),
                weight=round(budget * abs(net), 4),
                description=f"{len(members)} {family} technique(s) net {net:+.2f}.",
                value=net,
                family=family,
            )
        )
    return families


def analyse_techniques(
    frame: pd.DataFrame,
    structure: MarketStructure,
    *,
    pair: str,
    timeframe: str,
) -> EngineAssessment:
    """Assess the same candles through established techniques."""
    if len(frame) < MIN_BARS:
        return EngineAssessment(
            engine=ENGINE_NAME,
            version=ENGINE_VERSION,
            status="insufficient_data",
            direction="NONE",
            bias=0.0,
            confidence=0.0,
            notes=[f"Only {len(frame)} completed bars; {MIN_BARS} are required."],
            data_points=len(frame),
        )
    atr = structure.atr_last
    if atr <= 0:
        return EngineAssessment(
            engine=ENGINE_NAME,
            version=ENGINE_VERSION,
            status="insufficient_data",
            direction="NONE",
            bias=0.0,
            confidence=0.0,
            notes=["ATR is unavailable, so technique distances cannot be normalised."],
            data_points=len(frame),
        )

    last_index = len(frame) - 1
    close = float(frame["close"].iloc[-1])

    techniques = [
        _structure_technique(structure, last_index),
        _sweep_technique(structure, last_index),
        _fvg_technique(structure, close, atr, last_index),
        _order_block_technique(structure, close, atr, last_index),
        _location_technique(structure, close),
        _level_proximity_technique(structure, close, atr),
        _trendline_technique(frame, atr, last_index),
        _ema_technique(frame),
        _rsi_technique(frame),
        _macd_technique(frame),
        _fibonacci_technique(frame, last_index),
        _volatility_technique(frame, atr),
        _session_technique(frame),
    ]
    present = [observation for observation in techniques if observation is not None]

    families = _family_observations(present)
    assessment = combine(
        engine=ENGINE_NAME,
        version=ENGINE_VERSION,
        observations=families,
        data_points=len(frame),
        full_weight=sum(FAMILY_BUDGET.values()) or 1.0,
        min_weight=0.15,
    )
    assessment.observations = present

    dominant = _sign(assessment.bias)
    ordered = sorted(
        (observation for observation in present if observation.direction != 0 and observation.weight > 0),
        key=lambda observation: observation.weight,
        reverse=True,
    )
    assessment.supporting = [
        observation.description for observation in ordered if observation.direction == dominant
    ][:4]
    assessment.contradicting = [
        observation.description for observation in ordered if observation.direction == -dominant
    ][:4]
    assessment.features.update(
        {
            "tech.bias": round(assessment.bias, 6),
            "tech.confidence": round(assessment.confidence, 6),
            "tech.technique_count": float(len(present)),
            "tech.directional_count": float(len(ordered)),
        }
    )
    for family in families:
        assessment.features[f"tech.family_{family.family}"] = round(family.value or 0.0, 6)
    assessment.notes.append(
        f"Evaluated {len(present)} techniques across {len(families)} families on {timeframe} for {pair}."
    )
    return assessment
