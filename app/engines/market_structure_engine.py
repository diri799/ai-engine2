"""Engine A — Market structure and behaviour intelligence.

This engine asks one question: *what is price actually doing?* It measures
swing progression, trend efficiency, expansion and contraction, breakout
behaviour, level reactions, buying/selling pressure, momentum shifts,
impulse versus correction, gaps and higher-timeframe agreement.

It deliberately does not know about SMC setups, indicator rules or any named
strategy. Every observation is a measurement with a direction and a weight;
the aggregation is transparent and reproducible. Thresholds below are fixed
and versioned through ``ENGINE_VERSION`` so a change in behaviour is visible
in stored assessments.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.engines.base import EngineAssessment, Observation, combine
from app.features.indicators import atr as atr_series
from app.strategies.smc.swings import find_swings

ENGINE_NAME = "market_structure"
ENGINE_VERSION = "market-structure-1.0.0"

#: Below this many completed candles the engine declines to judge.
MIN_BARS = 60
#: Bars used for range width, breakout reference and efficiency.
LOOKBACK = 20


def _number(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _last(frame: pd.DataFrame, column: str) -> float | None:
    if column not in frame.columns or frame.empty:
        return None
    return _number(frame[column].iloc[-1])


def _current_atr(frame: pd.DataFrame) -> float:
    value = _last(frame, "atr14")
    if value is not None and value > 0:
        return value
    if len(frame) < 15:
        return 0.0
    computed = atr_series(frame)
    tail = computed.dropna()
    if tail.empty:
        return 0.0
    return float(tail.iloc[-1])


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _swing_observation(frame: pd.DataFrame) -> tuple[Observation | None, float]:
    if "time" not in frame.columns:
        return None, 0.0
    swings = find_swings(frame)
    highs = [swing.price for swing in swings if swing.kind == "high"][-4:]
    lows = [swing.price for swing in swings if swing.kind == "low"][-4:]
    if len(highs) < 2 or len(lows) < 2:
        return None, 0.0
    steps = 0
    positive = 0
    negative = 0
    for series in (highs, lows):
        for previous, current in zip(series, series[1:]):
            steps += 1
            if current > previous:
                positive += 1
            elif current < previous:
                negative += 1
    if steps == 0:
        return None, 0.0
    magnitude = abs(positive - negative) / steps
    direction = 1 if positive > negative else -1 if negative > positive else 0
    if direction > 0:
        label = "Higher highs and higher lows"
    elif direction < 0:
        label = "Lower highs and lower lows"
    else:
        label = "Mixed swing structure"
    description = f"{label} across the last {steps + 2} confirmed swings."
    return (
        Observation(
            key="swing_structure",
            label="Swing structure",
            direction=direction,
            weight=round(0.85 * magnitude, 4),
            description=description,
            value=magnitude,
        ),
        magnitude,
    )


def _efficiency_observation(frame: pd.DataFrame, period: int = LOOKBACK) -> tuple[Observation | None, float, float]:
    close = frame["close"].to_numpy(dtype=float)
    if len(close) < period + 1:
        return None, 0.0, 0.0
    window = close[-(period + 1) :]
    net = float(window[-1] - window[0])
    path = float(np.abs(np.diff(window)).sum())
    if path <= 0:
        return None, 0.0, 0.0
    efficiency = abs(net) / path
    direction = _sign(net) if efficiency >= 0.25 else 0
    distance = net / close[0] if close[0] else 0.0
    description = (
        f"Net movement over {period} bars is {efficiency:.0%} of the distance travelled "
        f"({'directional' if direction else 'choppy'})."
    )
    return (
        Observation(
            key="trend_efficiency",
            label="Trend efficiency",
            direction=direction,
            weight=round(0.9 * efficiency, 4),
            description=description,
            value=efficiency,
        ),
        efficiency,
        distance,
    )


def _breakout_observation(frame: pd.DataFrame, atr: float) -> tuple[Observation | None, float]:
    if atr <= 0 or len(frame) < LOOKBACK + 2:
        return None, 0.0
    prior_high = float(frame["high"].iloc[-LOOKBACK - 1 : -1].max())
    prior_low = float(frame["low"].iloc[-LOOKBACK - 1 : -1].min())
    last = frame.iloc[-1]
    close = float(last["close"])
    high = float(last["high"])
    low = float(last["low"])
    threshold = 0.1 * atr

    direction = 0
    weight = 0.0
    state = 0.0
    if close > prior_high + threshold:
        direction, weight, state = 1, 0.8, 1.0
        description = "Price closed above the prior 20-bar high: bullish breakout."
    elif close < prior_low - threshold:
        direction, weight, state = -1, 0.8, -1.0
        description = "Price closed below the prior 20-bar low: bearish breakout."
    elif high > prior_high and close < prior_high:
        direction, weight, state = -1, 0.7, 0.5
        description = "Failed upside breakout: the high exceeded resistance but closed back inside."
    elif low < prior_low and close > prior_low:
        direction, weight, state = 1, 0.7, -0.5
        description = "Failed downside breakout: the low broke support but closed back inside."
    else:
        description = "Price is inside the prior 20-bar range; no breakout signal."
    return (
        Observation(
            key="breakout",
            label="Breakout behaviour",
            direction=direction,
            weight=weight,
            description=description,
            value=state,
        ),
        state,
    )


def _range_observation(frame: pd.DataFrame, atr: float) -> tuple[Observation | None, float]:
    if atr <= 0 or len(frame) < LOOKBACK:
        return None, 0.0
    recent = frame.tail(LOOKBACK)
    width = float(recent["high"].max() - recent["low"].min())
    ratio = width / atr
    if ratio <= 6.0:
        description = (
            f"The last {LOOKBACK} bars span {ratio:.1f} ATR: compressed, range-bound conditions."
        )
    elif ratio >= 9.0:
        description = (
            f"The last {LOOKBACK} bars span {ratio:.1f} ATR: wide, expanding conditions."
        )
    else:
        description = f"The last {LOOKBACK} bars span {ratio:.1f} ATR."
    return (
        Observation(
            key="range_width",
            label="Range formation",
            direction=0,
            weight=0.0,
            description=description,
            value=ratio,
        ),
        ratio,
    )


def _rejection_observation(frame: pd.DataFrame, atr: float) -> tuple[Observation | None, int]:
    if atr <= 0 or "time" not in frame.columns:
        return None, 0
    swings = find_swings(frame)
    if not swings:
        return None, 0
    last_close = float(frame["close"].iloc[-1])
    recent = frame.tail(4)
    for swing in reversed(swings[-14:]):
        if abs(swing.price - last_close) > 0.75 * atr:
            continue
        if swing.kind == "high":
            touched = (recent["high"] > swing.price) & (recent["close"] < swing.price)
            if bool(touched.any()):
                return (
                    Observation(
                        key="level_rejection",
                        label="Level rejection",
                        direction=-1,
                        weight=0.6,
                        description=(
                            f"Price probed the swing high at {swing.price:.5f} and closed back below it."
                        ),
                        value=-1.0,
                    ),
                    -1,
                )
        else:
            touched = (recent["low"] < swing.price) & (recent["close"] > swing.price)
            if bool(touched.any()):
                return (
                    Observation(
                        key="level_rejection",
                        label="Level rejection",
                        direction=1,
                        weight=0.6,
                        description=(
                            f"Price probed the swing low at {swing.price:.5f} and closed back above it."
                        ),
                        value=1.0,
                    ),
                    1,
                )
    return None, 0


def _pressure_observation(frame: pd.DataFrame, window: int = 10) -> tuple[Observation | None, float, float]:
    if len(frame) < window:
        return None, 0.0, 0.0
    recent = frame.tail(window)
    span = (recent["high"] - recent["low"]).replace(0.0, np.nan)
    clv = (((recent["close"] - recent["low"]) - (recent["high"] - recent["close"])) / span).fillna(0.0)
    mean_clv = float(clv.mean())
    body = ((recent["close"] - recent["open"]).abs() / span).fillna(0.0)
    mean_body = float(body.mean())
    direction = 1 if mean_clv > 0.12 else -1 if mean_clv < -0.12 else 0
    description = (
        f"Average close location over {window} bars is {mean_clv:+.2f}: "
        f"{'buyers' if direction > 0 else 'sellers' if direction < 0 else 'neither side'} "
        f"close price away from the opposite extreme."
    )
    return (
        Observation(
            key="pressure",
            label="Buying/selling pressure",
            direction=direction,
            weight=round(min(0.55, abs(mean_clv)), 4),
            description=description,
            value=mean_clv,
        ),
        mean_clv,
        mean_body,
    )


def _momentum_observation(frame: pd.DataFrame, atr: float) -> tuple[Observation | None, float, float]:
    close = frame["close"].to_numpy(dtype=float)
    if len(close) < 22 or close[-21] == 0 or close[-6] == 0:
        return None, 0.0, 0.0
    fast = float(close[-1] / close[-6] - 1.0)
    slow = float(close[-1] / close[-21] - 1.0)
    fast_sign = _sign(fast)
    slow_sign = _sign(slow)
    # A one-ATR move over the window is treated as full-strength momentum.
    atr_pct = atr / close[-1] if close[-1] else 0.0
    strength = _clamp(abs(slow) / atr_pct, 0.0, 1.0) if atr_pct > 0 else 0.0
    if fast_sign == 0 and slow_sign == 0:
        direction, weight = 0, 0.0
        description = "Momentum is flat over both the 5-bar and 20-bar windows."
    elif fast_sign == slow_sign:
        direction, weight = slow_sign, 0.45 * strength
        description = "Momentum is confirmed: the short and medium windows point the same way."
    else:
        direction, weight = fast_sign, 0.3 * strength
        description = "Momentum is shifting: the short window disagrees with the medium window."
    return (
        Observation(
            key="momentum",
            label="Momentum change",
            direction=direction,
            weight=round(weight, 4),
            description=description,
            value=fast - slow,
        ),
        fast,
        slow,
    )


def _impulse_observation(frame: pd.DataFrame) -> tuple[Observation | None, float]:
    if "time" not in frame.columns:
        return None, 0.0
    swings = find_swings(frame)
    points = [swing for swing in swings if swing.index >= len(frame) - 60]
    if len(points) < 4:
        return None, 0.0
    deltas = [abs(second.price - first.price) for first, second in zip(points, points[1:])]
    if not deltas:
        return None, 0.0
    prior = deltas[:-1]
    average = sum(prior) / len(prior) if prior else 0.0
    last_move = points[-1].price - points[-2].price
    if average <= 0:
        return None, 0.0
    ratio = abs(last_move) / average
    if ratio >= 1.2:
        direction = _sign(last_move)
        weight = 0.5
        label = "impulsive"
    elif ratio <= 0.6:
        direction = 0
        weight = 0.0
        label = "corrective"
    else:
        direction = 0
        weight = 0.0
        label = "normal"
    return (
        Observation(
            key="impulse",
            label="Impulse vs correction",
            direction=direction,
            weight=weight,
            description=f"The latest swing leg is {ratio:.1f}x the prior average: {label}.",
            value=ratio,
        ),
        ratio,
    )


def _volatility_observation(frame: pd.DataFrame, atr: float) -> tuple[Observation | None, float]:
    series = frame["atr14"].dropna() if "atr14" in frame.columns else pd.Series(dtype=float)
    if series.empty:
        series = atr_series(frame).dropna()
    if series.empty or atr <= 0:
        return None, 1.0
    median = float(series.tail(100).median())
    if median <= 0:
        return None, 1.0
    ratio = atr / median
    if ratio >= 1.3:
        description = f"Volatility is expanding: ATR is {ratio:.1f}x its 100-bar median."
    elif ratio <= 0.7:
        description = f"Volatility is contracting: ATR is {ratio:.2f}x its 100-bar median."
    else:
        description = f"Volatility is steady: ATR is {ratio:.2f}x its 100-bar median."
    return (
        Observation(
            key="volatility",
            label="Volatility expansion",
            direction=0,
            weight=0.0,
            description=description,
            value=ratio,
        ),
        ratio,
    )


def _velocity_observation(frame: pd.DataFrame, atr: float) -> tuple[Observation | None, float]:
    if atr <= 0 or len(frame) < 55:
        return None, 1.0
    span = (frame["high"] - frame["low"]).tail(50)
    recent = float(span.tail(5).mean())
    baseline = float(span.median())
    if baseline <= 0:
        return None, 1.0
    ratio = recent / baseline
    if ratio >= 1.5:
        description = f"Price velocity is accelerating ({ratio:.1f}x the 50-bar median range)."
    elif ratio <= 0.6:
        description = f"Price velocity is fading ({ratio:.2f}x the 50-bar median range)."
    else:
        description = f"Price velocity is normal ({ratio:.2f}x the 50-bar median range)."
    return (
        Observation(
            key="velocity",
            label="Price velocity",
            direction=0,
            weight=0.0,
            description=description,
            value=ratio,
        ),
        ratio,
    )


def _gap_observation(frame: pd.DataFrame, atr: float) -> tuple[Observation | None, float]:
    if atr <= 0 or len(frame) < 5:
        return None, 0.0
    recent = frame.tail(20)
    opens = recent["open"].to_numpy(dtype=float)
    closes = recent["close"].to_numpy(dtype=float)
    highs = recent["high"].to_numpy(dtype=float)
    lows = recent["low"].to_numpy(dtype=float)
    bias = 0.0
    count = 0
    for index in range(1, len(recent)):
        gap = opens[index] - closes[index - 1]
        if abs(gap) < 0.25 * atr:
            continue
        if gap > 0 and opens[index] > highs[index - 1]:
            bias += gap
            count += 1
        elif gap < 0 and opens[index] < lows[index - 1]:
            bias += gap
            count += 1
    if count == 0:
        return None, 0.0
    normalised = bias / (atr * count)
    direction = _sign(normalised)
    return (
        Observation(
            key="gaps",
            label="Gap / displacement",
            direction=direction,
            weight=round(min(0.4, abs(normalised)), 4),
            description=f"{count} imbalance gap(s) in the last 20 bars, net direction {'up' if direction > 0 else 'down'}.",
            value=normalised,
        ),
        normalised,
    )


def _core_vote(frame: pd.DataFrame) -> float | None:
    close = frame["close"].to_numpy(dtype=float)
    if len(close) < 21:
        return None
    net = float(close[-1] - close[-21])
    path = float(np.abs(np.diff(close[-21:])).sum())
    efficiency = abs(net) / path if path > 0 else 0.0
    trend = _sign(net) * efficiency
    swings = find_swings(frame) if "time" in frame.columns else []
    highs = [swing.price for swing in swings if swing.kind == "high"][-2:]
    lows = [swing.price for swing in swings if swing.kind == "low"][-2:]
    structure = 0
    if len(highs) == 2 and len(lows) == 2:
        if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
            structure = 1
        elif highs[-1] < highs[-2] and lows[-1] < lows[-2]:
            structure = -1
    return 0.6 * trend + 0.4 * structure


def _mtf_observation(higher_frames: dict[str, pd.DataFrame] | None) -> tuple[Observation | None, float, list[str]]:
    if not higher_frames:
        return None, 0.0, []
    votes: list[float] = []
    used: list[str] = []
    for label, higher in higher_frames.items():
        if higher is None or len(higher) < 30:
            continue
        vote = _core_vote(higher)
        if vote is None:
            continue
        votes.append(vote)
        used.append(label)
    if not votes:
        return None, 0.0, []
    agreement = sum(votes) / len(votes)
    direction = _sign(agreement) if abs(agreement) >= 0.34 else 0
    description = (
        f"Higher timeframes ({', '.join(used)}) agree on direction."
        if direction
        else f"Higher timeframes ({', '.join(used)}) disagree or are neutral."
    )
    return (
        Observation(
            key="mtf_agreement",
            label="Multi-timeframe agreement",
            direction=direction,
            weight=round(0.7 * abs(agreement), 4),
            description=description,
            value=agreement,
        ),
        agreement,
        used,
    )


def analyse_market_structure(
    frame: pd.DataFrame,
    *,
    pair: str,
    timeframe: str,
    higher_frames: dict[str, pd.DataFrame] | None = None,
) -> EngineAssessment:
    """Assess price behaviour on completed candles only.

    ``frame`` must contain ``open/high/low/close`` and, when available,
    ``time`` and ``atr14``. Missing indicators are recomputed causally here so
    the engine does not depend on the SMC enrichment step.
    """
    if len(frame) < MIN_BARS:
        return EngineAssessment(
            engine=ENGINE_NAME,
            version=ENGINE_VERSION,
            status="insufficient_data",
            direction="NONE",
            bias=0.0,
            confidence=0.0,
            notes=[f"Only {len(frame)} completed bars; {MIN_BARS} are required for behaviour analysis."],
            data_points=len(frame),
        )

    atr = _current_atr(frame)
    if atr <= 0:
        return EngineAssessment(
            engine=ENGINE_NAME,
            version=ENGINE_VERSION,
            status="insufficient_data",
            direction="NONE",
            bias=0.0,
            confidence=0.0,
            notes=["ATR is unavailable, so distances cannot be normalised."],
            data_points=len(frame),
        )

    observations: list[Observation] = []
    notes: list[str] = []
    features: dict[str, float] = {}

    swing_obs, swing_magnitude = _swing_observation(frame)
    if swing_obs is not None:
        observations.append(swing_obs)
    features["ms.swing_strength"] = round(swing_magnitude, 6)

    efficiency_obs, efficiency, distance = _efficiency_observation(frame)
    if efficiency_obs is not None:
        observations.append(efficiency_obs)
    features["ms.trend_efficiency"] = round(efficiency, 6)
    features["ms.trend_distance"] = round(distance, 6)

    breakout_obs, breakout_state = _breakout_observation(frame, atr)
    if breakout_obs is not None:
        observations.append(breakout_obs)
    features["ms.breakout_state"] = round(breakout_state, 6)

    range_obs, range_atr = _range_observation(frame, atr)
    if range_obs is not None:
        observations.append(range_obs)
    features["ms.range_atr"] = round(range_atr, 6)

    rejection_obs, rejection_direction = _rejection_observation(frame, atr)
    if rejection_obs is not None:
        observations.append(rejection_obs)
    features["ms.level_rejection"] = float(rejection_direction)

    pressure_obs, mean_clv, mean_body = _pressure_observation(frame)
    if pressure_obs is not None:
        observations.append(pressure_obs)
    features["ms.pressure"] = round(mean_clv, 6)
    features["ms.body_ratio"] = round(mean_body, 6)

    momentum_obs, momentum_fast, momentum_slow = _momentum_observation(frame, atr)
    if momentum_obs is not None:
        observations.append(momentum_obs)
    features["ms.momentum_fast"] = round(momentum_fast, 6)
    features["ms.momentum_slow"] = round(momentum_slow, 6)

    impulse_obs, impulse_ratio = _impulse_observation(frame)
    if impulse_obs is not None:
        observations.append(impulse_obs)
    features["ms.impulse_ratio"] = round(impulse_ratio, 6)

    volatility_obs, atr_ratio = _volatility_observation(frame, atr)
    if volatility_obs is not None:
        observations.append(volatility_obs)
    features["ms.atr_ratio"] = round(atr_ratio, 6)

    velocity_obs, velocity_ratio = _velocity_observation(frame, atr)
    if velocity_obs is not None:
        observations.append(velocity_obs)
    features["ms.velocity_ratio"] = round(velocity_ratio, 6)

    gap_obs, gap_bias = _gap_observation(frame, atr)
    if gap_obs is not None:
        observations.append(gap_obs)
    features["ms.gap_bias"] = round(gap_bias, 6)

    mtf_obs, mtf_agreement, mtf_used = _mtf_observation(higher_frames)
    if mtf_obs is not None:
        observations.append(mtf_obs)
        if not mtf_used:
            notes.append("No higher-timeframe series was long enough for comparison.")
    features["ms.mtf_agreement"] = round(mtf_agreement, 6)

    if range_atr and range_atr <= 6.0:
        notes.append("Compressed range: breakout follow-through is unproven until it expands.")
    if velocity_ratio >= 1.5:
        notes.append("Velocity is elevated; stops sized at average ATR may be tight.")

    assessment = combine(
        engine=ENGINE_NAME,
        version=ENGINE_VERSION,
        observations=observations,
        features=features,
        notes=notes,
        data_points=len(frame),
    )

    # A tight, low-efficiency range makes every directional observation a coin
    # flip. Say so instead of forcing a lean.
    if range_atr and range_atr <= 6.0 and efficiency < 0.3 and breakout_state == 0:
        assessment.direction = "NONE"
        assessment.bias = 0.0
        assessment.confidence = min(assessment.confidence, 0.15)
        assessment.notes.append(
            "Compressed range with low trend efficiency: no directional lean is justified."
        )

    assessment.features.update(
        {
            "ms.bias": round(assessment.bias, 6),
            "ms.confidence": round(assessment.confidence, 6),
        }
    )
    assessment.notes.append(
        f"Assessed {len(observations)} behaviour observations on {timeframe} for {pair}."
    )
    return assessment
