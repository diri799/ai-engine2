"""Engine D — market regime intelligence.

The regime engine answers a different question from the three directional
engines: *what kind of market is this?* It classifies trend quality,
volatility and structure, and it records how sure it is. When the evidence is
mixed it says ``uncertain`` instead of forcing a label.

The label is context, not a directional vote. ``trend_direction`` is exposed
for the decision layer, but the engine itself never returns BUY/SELL, so it
cannot double-count evidence already measured by engines A-C.

Suitability values are *transparent priors* describing which approaches
usually deserve weight in each regime. They are not learned performance and
must not be presented as such; the learning layer replaces them with measured
results once samples exist.

Rules, evaluated on completed candles only:
    * breakout — the last close clears the prior 20-bar range by >= 0.1 ATR
      after at least two closes inside it.
    * possible_reversal — extension, RSI extreme, failed breakout or an
      exhausted run combine to a reversal score >= 0.5.
    * strong_bull / strong_bear — EMA20/50/200 stacked, separation >= 0.5 ATR,
      efficiency >= 0.30 and the EMA20 slope agrees.
    * weak_bull / weak_bear — partial alignment with some directional
      efficiency or slope.
    * consolidation — range <= 4 ATR, efficiency <= 0.22, ATR not expanding.
    * sideways — little alignment and efficiency < 0.30 in a wider range.
    * high_volatility / low_volatility — ATR far from its 100-bar median with
      no structural label to describe the market.
    * uncertain — the top two labels are within 0.10, or no label is strong
      enough to claim the regime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from app.engines.base import Observation
from app.features.indicators import atr as atr_series
from app.features.indicators import ema, rsi

ENGINE_NAME = "regime"
ENGINE_VERSION = "regime-1.0.0"

MIN_BARS = 60
LOOKBACK = 20
STRONG_SEPARATION = 0.5
STRONG_EFFICIENCY = 0.30
WEAK_EFFICIENCY = 0.18
CONSOLIDATION_RANGE = 4.0
SIDEWAYS_RANGE = 8.0
HIGH_VOLATILITY = 1.5
LOW_VOLATILITY = 0.7
REVERSAL_THRESHOLD = 0.5
UNCERTAIN_FLOOR = 0.4
DECISION_MARGIN = 0.1

RegimeLabel = Literal[
    "strong_bull",
    "weak_bull",
    "strong_bear",
    "weak_bear",
    "sideways",
    "consolidation",
    "high_volatility",
    "low_volatility",
    "breakout",
    "possible_reversal",
    "uncertain",
]

ALL_LABELS: tuple[RegimeLabel, ...] = (
    "strong_bull",
    "weak_bull",
    "strong_bear",
    "weak_bear",
    "sideways",
    "consolidation",
    "high_volatility",
    "low_volatility",
    "breakout",
    "possible_reversal",
    "uncertain",
)

#: Transparent priors, not measured performance. Replaced by the learning
#: layer only after enough out-of-sample outcomes exist.
_PRIORS: dict[str, dict[str, float]] = {
    "strong_bull": {
        "trend_following": 0.90,
        "breakout": 0.70,
        "smc_structure": 0.80,
        "mean_reversion": 0.20,
        "reversal": 0.15,
        "statistical": 0.55,
    },
    "strong_bear": {
        "trend_following": 0.90,
        "breakout": 0.70,
        "smc_structure": 0.80,
        "mean_reversion": 0.20,
        "reversal": 0.15,
        "statistical": 0.55,
    },
    "weak_bull": {
        "trend_following": 0.65,
        "breakout": 0.60,
        "smc_structure": 0.75,
        "mean_reversion": 0.35,
        "reversal": 0.35,
        "statistical": 0.60,
    },
    "weak_bear": {
        "trend_following": 0.65,
        "breakout": 0.60,
        "smc_structure": 0.75,
        "mean_reversion": 0.35,
        "reversal": 0.35,
        "statistical": 0.60,
    },
    "sideways": {
        "trend_following": 0.25,
        "breakout": 0.35,
        "smc_structure": 0.55,
        "mean_reversion": 0.70,
        "reversal": 0.50,
        "statistical": 0.65,
    },
    "consolidation": {
        "trend_following": 0.15,
        "breakout": 0.35,
        "smc_structure": 0.50,
        "mean_reversion": 0.80,
        "reversal": 0.45,
        "statistical": 0.60,
    },
    "breakout": {
        "trend_following": 0.70,
        "breakout": 0.85,
        "smc_structure": 0.70,
        "mean_reversion": 0.25,
        "reversal": 0.30,
        "statistical": 0.55,
    },
    "possible_reversal": {
        "trend_following": 0.30,
        "breakout": 0.35,
        "smc_structure": 0.65,
        "mean_reversion": 0.45,
        "reversal": 0.85,
        "statistical": 0.55,
    },
    "high_volatility": {
        "trend_following": 0.30,
        "breakout": 0.40,
        "smc_structure": 0.50,
        "mean_reversion": 0.45,
        "reversal": 0.50,
        "statistical": 0.40,
    },
    "low_volatility": {
        "trend_following": 0.35,
        "breakout": 0.45,
        "smc_structure": 0.55,
        "mean_reversion": 0.70,
        "reversal": 0.40,
        "statistical": 0.60,
    },
    "uncertain": {
        "trend_following": 0.40,
        "breakout": 0.40,
        "smc_structure": 0.40,
        "mean_reversion": 0.40,
        "reversal": 0.40,
        "statistical": 0.40,
    },
}


@dataclass(frozen=True, slots=True)
class _Measurements:
    atr: float
    atr_ratio: float
    trend_score: float
    separation_atr: float
    slope_atr: float
    efficiency: float
    range_atr: float
    rsi14: float | None
    breakout: int
    breakout_fresh: bool
    failed_breakout: int
    failure_pierce_atr: float
    reversal_score: float
    trend_direction: int
    trend_strength: float
    has_slow_ema: bool


@dataclass
class RegimeIntelligence:
    label: RegimeLabel
    trend_direction: int
    volatility_regime: str
    confidence: float
    uncertainty: float
    trend_strength: float
    reversal_risk: float
    evidence: list[Observation] = field(default_factory=list)
    supporting: list[str] = field(default_factory=list)
    contradicting: list[str] = field(default_factory=list)
    suitability: dict[str, float] = field(default_factory=dict)
    suitability_basis: str = "prior"
    alternatives: list[dict[str, object]] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    data_points: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "trendDirection": self.trend_direction,
            "volatilityRegime": self.volatility_regime,
            "confidence": round(self.confidence, 4),
            "uncertainty": round(self.uncertainty, 4),
            "trendStrength": round(self.trend_strength, 4),
            "reversalRisk": round(self.reversal_risk, 4),
            "suitability": {
                key: round(value, 4) for key, value in self.suitability.items()
            },
            "suitabilityBasis": self.suitability_basis,
            "alternatives": list(self.alternatives),
            "evidence": [
                {
                    "key": item.key,
                    "label": item.label,
                    "value": round(item.value, 6) if item.value is not None else None,
                    "description": item.description,
                }
                for item in self.evidence
            ],
            "supporting": list(self.supporting),
            "contradicting": list(self.contradicting),
            "notes": list(self.notes),
            "dataPoints": self.data_points,
        }


def _finite(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _direction_with_deadzone(left: float, right: float, atr: float) -> int:
    """Sign of ``left - right``, ignoring differences smaller than 0.1 ATR.

    Without the dead zone, an EMA stack that differs by a fraction of a pip in
    a flat market still "aligns" and fabricates a trend.
    """
    if atr <= 0:
        return _sign(left - right)
    difference = left - right
    if abs(difference) < 0.1 * atr:
        return 0
    return _sign(difference)


def _atr_series(frame: pd.DataFrame) -> pd.Series:
    if "atr14" in frame.columns:
        series = frame["atr14"].dropna()
        if len(series) >= 20:
            return series
    return atr_series(frame).dropna()


def _efficiency(close: pd.Series, lookback: int = LOOKBACK) -> float:
    window = close.tail(lookback + 1)
    if len(window) < 3:
        return 0.0
    net = abs(float(window.iloc[-1]) - float(window.iloc[0]))
    path = float(window.diff().abs().sum())
    return _clamp(net / path) if path > 0 else 0.0


def _breakout_state(
    frame: pd.DataFrame, atr: float
) -> tuple[int, bool, int, float]:
    """(fresh breakout direction, is fresh, failure direction, pierce in ATR)."""
    if atr <= 0 or len(frame) < LOOKBACK + 4:
        return 0, False, 0, 0.0
    prior = frame.iloc[-(LOOKBACK + 3) : -3]
    prior_high = float(prior["high"].max())
    prior_low = float(prior["low"].min())
    close = frame["close"].astype(float)
    last = float(close.iloc[-1])
    buffer = 0.1 * atr
    previous_closes = close.iloc[-3:-1]
    stayed_inside = all(prior_low <= float(value) <= prior_high for value in previous_closes)
    if last > prior_high + buffer and stayed_inside:
        return 1, True, 0, 0.0
    if last < prior_low - buffer and stayed_inside:
        return -1, True, 0, 0.0
    # A failed breakout must be *back inside the range now*; a trend that
    # merely trades through the prior boundary has not failed.
    if prior_low <= last <= prior_high:
        for _, row in frame.iloc[-3:].iterrows():
            high = float(row["high"])
            low = float(row["low"])
            if high > prior_high:
                return 0, False, -1, (high - prior_high) / atr
            if low < prior_low:
                return 0, False, 1, (prior_low - low) / atr
    return 0, False, 0, 0.0


def _run_length(close: pd.Series) -> tuple[int, int]:
    """(run length, direction) of consecutive non-zero close-to-close changes."""
    changes = close.diff().dropna().tolist()
    direction = 0
    length = 0
    for change in reversed(changes):
        step = _sign(float(change))
        if step == 0:
            break
        if direction == 0:
            direction, length = step, 1
        elif step == direction:
            length += 1
        else:
            break
    return length, direction


def _reversal_score(
    frame: pd.DataFrame,
    *,
    last: float,
    ema20: float,
    atr: float,
    rsi_value: float | None,
    trend_direction: int,
    failed_breakout: int,
    failure_pierce_atr: float,
    efficiency: float,
) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    extension = abs(last - ema20) / atr if atr > 0 else 0.0
    if extension >= 2.0:
        score += min(0.35, 0.15 + (extension - 2.0) * 0.1)
        reasons.append(f"Price is {extension:.1f} ATR from EMA20.")
    if rsi_value is not None:
        if trend_direction > 0 and rsi_value >= 70:
            score += min(0.25, 0.10 + (rsi_value - 70) / 30 * 0.15)
            reasons.append(f"RSI(14) is {rsi_value:.0f} in an uptrend.")
        elif trend_direction < 0 and rsi_value <= 30:
            score += min(0.25, 0.10 + (30 - rsi_value) / 30 * 0.15)
            reasons.append(f"RSI(14) is {rsi_value:.0f} in a downtrend.")
    if failed_breakout and (trend_direction == 0 or failed_breakout == -trend_direction):
        score += 0.30 + 0.20 * _clamp(failure_pierce_atr)
        side = "upside" if failed_breakout < 0 else "downside"
        reasons.append(f"A {side} breakout failed and closed back inside the range.")
    elif failed_breakout:
        score += 0.15
        reasons.append("A range boundary was pierced and rejected.")
    run, run_direction = _run_length(frame["close"].astype(float))
    if run >= 6 and run_direction == trend_direction:
        score += 0.10
        reasons.append(f"{run} consecutive closes in the trend direction.")
    if trend_direction != 0 and efficiency < 0.2:
        score += 0.10
        reasons.append("Trend efficiency has fallen below 0.20.")
    return _clamp(score), reasons


def _measure(frame: pd.DataFrame) -> _Measurements:
    close = frame["close"].astype(float)
    atr_values = _atr_series(frame)
    atr = float(atr_values.iloc[-1]) if not atr_values.empty else 0.0
    median_atr = float(atr_values.tail(100).median()) if not atr_values.empty else 0.0
    atr_ratio = atr / median_atr if median_atr > 0 else 1.0

    ema20_series = ema(close, 20)
    ema50_series = ema(close, 50)
    ema200_series = ema(close, 200)
    ema20 = float(ema20_series.iloc[-1])
    ema50 = float(ema50_series.iloc[-1])
    slow_value = _finite(ema200_series.iloc[-1])
    last = float(close.iloc[-1])
    ema20_previous = float(ema20_series.iloc[-11]) if len(ema20_series) >= 11 else ema20

    components = [
        _direction_with_deadzone(last, ema20, atr),
        _direction_with_deadzone(ema20, ema50, atr),
    ]
    if slow_value is not None:
        components.append(_direction_with_deadzone(ema50, slow_value, atr))
    trend_score = sum(components) / len(components)

    if atr > 0:
        if slow_value is not None:
            separation = (
                max(ema20, ema50, slow_value) - min(ema20, ema50, slow_value)
            ) / atr
        else:
            separation = abs(ema20 - ema50) / atr
    else:
        separation = 0.0
    slope = (ema20 - ema20_previous) / atr if atr > 0 else 0.0
    efficiency = _efficiency(close)
    range_atr = (
        float(frame["high"].tail(LOOKBACK).max())
        - float(frame["low"].tail(LOOKBACK).min())
    ) / atr if atr > 0 else 0.0
    rsi_value = _finite(rsi(close, 14).iloc[-1])
    breakout, fresh, failed, pierce = _breakout_state(frame, atr)
    reversal, _ = _reversal_score(
        frame,
        last=last,
        ema20=ema20,
        atr=atr,
        rsi_value=rsi_value,
        trend_direction=_sign(trend_score),
        failed_breakout=failed,
        failure_pierce_atr=pierce,
        efficiency=efficiency,
    )
    trend_strength = _clamp(
        0.4 * abs(trend_score) + 0.3 * min(1.0, separation) + 0.3 * efficiency
    )
    return _Measurements(
        atr=atr,
        atr_ratio=atr_ratio,
        trend_score=trend_score,
        separation_atr=separation,
        slope_atr=slope,
        efficiency=efficiency,
        range_atr=range_atr,
        rsi14=rsi_value,
        breakout=breakout,
        breakout_fresh=fresh,
        failed_breakout=failed,
        failure_pierce_atr=pierce,
        reversal_score=reversal,
        trend_direction=_sign(trend_score),
        trend_strength=trend_strength,
        has_slow_ema=slow_value is not None,
    )


def _volatility_regime(atr_ratio: float) -> str:
    if atr_ratio >= HIGH_VOLATILITY:
        return "high"
    if atr_ratio <= LOW_VOLATILITY:
        return "low"
    return "normal"


def _label_scores(measure: _Measurements) -> dict[RegimeLabel, float]:
    scores: dict[RegimeLabel, float] = {label: 0.0 for label in ALL_LABELS}
    scores["uncertain"] = 0.2

    strong = (
        abs(measure.trend_score) >= 2 / 3
        and measure.separation_atr >= STRONG_SEPARATION
        and measure.efficiency >= STRONG_EFFICIENCY
        and measure.slope_atr * measure.trend_direction > 0
    )
    # At least two of the three alignment components must agree; one component
    # (e.g. price on one side of EMA20) is not a trend.
    weak = (
        abs(measure.trend_score) >= 2 / 3 - 1e-9
        and measure.efficiency >= WEAK_EFFICIENCY
        and measure.slope_atr * measure.trend_direction > 0
    )
    consolidation = (
        measure.range_atr <= CONSOLIDATION_RANGE
        and measure.efficiency <= 0.22
        and measure.atr_ratio <= 1.1
    )
    sideways = (
        abs(measure.trend_score) < 1 / 3
        and measure.efficiency < 0.30
        and measure.range_atr <= SIDEWAYS_RANGE
    )

    # A decisive failure means the old trend label is no longer the current
    # regime; the prevailing direction is still reported as context.
    decisive_failure = (
        measure.failed_breakout != 0 and measure.reversal_score >= REVERSAL_THRESHOLD
    )
    if measure.trend_direction > 0 and not decisive_failure:
        if strong:
            scores["strong_bull"] = 0.55 + 0.40 * measure.trend_strength
        elif weak:
            scores["weak_bull"] = 0.50 + 0.25 * measure.trend_strength
    elif measure.trend_direction < 0 and not decisive_failure:
        if strong:
            scores["strong_bear"] = 0.55 + 0.40 * measure.trend_strength
        elif weak:
            scores["weak_bear"] = 0.50 + 0.25 * measure.trend_strength

    if measure.breakout_fresh and measure.breakout != 0:
        scores["breakout"] = 0.80
    # Extension and RSI are reversal *risk*, not a reversal regime. A label
    # requires price action to have actually stalled or failed.
    structural_reversal = measure.failed_breakout != 0 or (
        measure.trend_direction != 0 and measure.efficiency < 0.2
    )
    if (
        measure.reversal_score >= REVERSAL_THRESHOLD
        and measure.trend_direction != 0
        and structural_reversal
    ):
        base = 0.75 if measure.failed_breakout != 0 else 0.50
        scores["possible_reversal"] = min(0.95, base + 0.20 * measure.reversal_score)

    structural = any(
        scores[label] > 0
        for label in (
            "strong_bull",
            "weak_bull",
            "strong_bear",
            "weak_bear",
            "breakout",
            "possible_reversal",
        )
    )
    if not structural:
        # Volatility extremes are the regime when there is no structure to
        # describe instead; they take precedence over a generic "sideways".
        if measure.atr_ratio >= HIGH_VOLATILITY:
            scores["high_volatility"] = 0.55 + 0.30 * _clamp(
                measure.atr_ratio - HIGH_VOLATILITY
            )
        elif consolidation:
            scores["consolidation"] = 0.70
        elif sideways:
            scores["sideways"] = 0.60
        elif measure.atr_ratio <= LOW_VOLATILITY:
            scores["low_volatility"] = 0.55 + 0.30 * _clamp(
                (LOW_VOLATILITY - measure.atr_ratio) / 0.3
            )
        else:
            scores["sideways"] = 0.35
    return scores


def _supporting(measure: _Measurements) -> list[str]:
    alignment = (
        f"EMA alignment scores {measure.trend_score:+.2f} with "
        f"{measure.separation_atr:.2f} ATR separation."
    )
    efficiency = f"Trend efficiency over {LOOKBACK} bars is {measure.efficiency:.2f}."
    volatility = f"ATR(14) is {measure.atr_ratio:.2f}x its 100-bar median."
    width = f"The {LOOKBACK}-bar range is {measure.range_atr:.1f} ATR wide."
    return [alignment, efficiency, volatility, width]


def _contradicting(measure: _Measurements, label: RegimeLabel) -> list[str]:
    items: list[str] = []
    directional = label in {
        "strong_bull",
        "weak_bull",
        "strong_bear",
        "weak_bear",
        "breakout",
        "possible_reversal",
    }
    if directional and measure.atr_ratio >= HIGH_VOLATILITY:
        items.append(
            f"Volatility is elevated at {measure.atr_ratio:.2f}x the median, which can "
            "invalidate a regime quickly."
        )
    if label == "possible_reversal":
        side = "up" if measure.trend_direction > 0 else "down"
        items.append(
            f"The prevailing {side} trend still has efficiency {measure.efficiency:.2f}; "
            "the reversal is not confirmed."
        )
    elif directional and measure.reversal_score >= REVERSAL_THRESHOLD:
        items.append(
            f"Reversal pressure scores {measure.reversal_score:.2f} against the "
            "prevailing direction."
        )
    if directional and label != "possible_reversal" and measure.efficiency < 0.25:
        items.append(
            f"Trend efficiency is only {measure.efficiency:.2f}: price is moving "
            "without much net progress."
        )
    if label in {"sideways", "consolidation"} and measure.breakout_fresh:
        items.append("A fresh breakout is underway, so the range may be ending.")
    return items


def _suitability(label: RegimeLabel) -> dict[str, float]:
    return dict(_PRIORS[label])


def analyse_regime(frame: pd.DataFrame) -> RegimeIntelligence:
    """Classify the market regime or decline to classify it."""
    if len(frame) < MIN_BARS:
        return RegimeIntelligence(
            label="uncertain",
            trend_direction=0,
            volatility_regime="unknown",
            confidence=0.0,
            uncertainty=1.0,
            trend_strength=0.0,
            reversal_risk=0.0,
            suitability=_suitability("uncertain"),
            notes=[
                f"Only {len(frame)} completed bars; {MIN_BARS} are required for a "
                "regime classification."
            ],
            data_points=len(frame),
        )

    measure = _measure(frame)
    if measure.atr <= 0:
        return RegimeIntelligence(
            label="uncertain",
            trend_direction=0,
            volatility_regime="unknown",
            confidence=0.0,
            uncertainty=1.0,
            trend_strength=0.0,
            reversal_risk=0.0,
            suitability=_suitability("uncertain"),
            notes=["ATR is zero or unavailable; the regime cannot be measured."],
            data_points=len(frame),
        )

    scores = _label_scores(measure)
    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], ALL_LABELS.index(item[0])),
    )
    top_label, top_score = ranked[0]
    second_score = ranked[1][1]

    notes: list[str] = [
        "Regime is context, not a directional vote; the decision layer combines it "
        "with the independent engines.",
        "Suitability values are transparent priors, not learned performance.",
    ]
    if not measure.has_slow_ema:
        notes.append(
            "EMA200 is still warming up; trend classification is preliminary and "
            "confidence is reduced."
        )
    if len(frame) < 120:
        notes.append("Limited history reduces regime confidence.")

    quality = 0.7 + 0.3 * min(1.0, len(frame) / 200.0)
    if not measure.has_slow_ema:
        quality *= 0.9

    if top_score < UNCERTAIN_FLOOR:
        label: RegimeLabel = "uncertain"
        confidence = min(0.35, top_score)
        notes.append("No regime label accumulated enough evidence.")
    elif top_score - second_score < DECISION_MARGIN:
        label = "uncertain"
        confidence = min(0.35, top_score * quality)
        notes.append(
            f"{top_label} ({top_score:.2f}) and {ranked[1][0]} ({second_score:.2f}) "
            "are too close to separate; the regime is left uncertain."
        )
    else:
        label = top_label
        confidence = _clamp(top_score * quality, 0.0, 0.9)

    if label == "possible_reversal":
        confidence = min(confidence, 0.75)
        notes.append(
            "A failed breakout or stalled trend is a warning, not a confirmed "
            "reversal; wait for follow-through."
        )

    uncertainty = _clamp(1.0 - confidence)
    volatility_regime = _volatility_regime(measure.atr_ratio)
    directional_labels = {
        "strong_bull",
        "weak_bull",
        "strong_bear",
        "weak_bear",
        "breakout",
        "possible_reversal",
    }
    context_direction = measure.trend_direction if label in directional_labels else 0
    alternatives = [
        {"label": name, "score": round(score, 4)}
        for name, score in ranked[:3]
        if score > 0
    ]

    evidence = [
        Observation(
            key="ema_alignment",
            label="EMA alignment",
            direction=0,
            weight=0.0,
            description=(
                f"EMA20, EMA50 and EMA200 alignment scores {measure.trend_score:+.2f} "
                f"over {measure.separation_atr:.2f} ATR."
            ),
            value=measure.trend_score,
            family="trend",
        ),
        Observation(
            key="trend_efficiency",
            label="Trend efficiency",
            direction=0,
            weight=0.0,
            description=(
                f"Net progress over {LOOKBACK} bars is {measure.efficiency:.2f} of the "
                "total distance travelled."
            ),
            value=measure.efficiency,
            family="trend",
        ),
        Observation(
            key="volatility",
            label="Volatility",
            direction=0,
            weight=0.0,
            description=(
                f"ATR(14) is {measure.atr_ratio:.2f}x its 100-bar median "
                f"({volatility_regime} volatility)."
            ),
            value=measure.atr_ratio,
            family="volatility",
        ),
        Observation(
            key="range_width",
            label="Range width",
            direction=0,
            weight=0.0,
            description=f"The last {LOOKBACK} bars span {measure.range_atr:.1f} ATR.",
            value=measure.range_atr,
            family="structure",
        ),
        Observation(
            key="reversal_risk",
            label="Reversal risk",
            direction=0,
            weight=0.0,
            description=(
                f"Reversal pressure scores {measure.reversal_score:.2f}."
            ),
            value=measure.reversal_score,
            family="reversal",
        ),
    ]
    if measure.breakout_fresh:
        evidence.append(
            Observation(
                key="breakout_state",
                label="Breakout",
                direction=0,
                weight=0.0,
                description=(
                    "Price closed "
                    f"{'above the prior high' if measure.breakout > 0 else 'below the prior low'}"
                    " by more than 0.1 ATR."
                ),
                value=float(measure.breakout),
                family="structure",
            )
        )
    elif measure.failed_breakout:
        evidence.append(
            Observation(
                key="failed_breakout",
                label="Failed breakout",
                direction=0,
                weight=0.0,
                description=(
                    "A range boundary was pierced and price closed back inside it."
                ),
                value=float(measure.failed_breakout),
                family="structure",
            )
        )

    features: dict[str, float] = {
        "regime.trend_score": round(measure.trend_score, 6),
        "regime.trend_strength": round(measure.trend_strength, 6),
        "regime.separation_atr": round(measure.separation_atr, 6),
        "regime.slope_atr": round(measure.slope_atr, 6),
        "regime.efficiency": round(measure.efficiency, 6),
        "regime.range_atr": round(measure.range_atr, 6),
        "regime.atr_ratio": round(measure.atr_ratio, 6),
        "regime.breakout": float(measure.breakout),
        "regime.reversal_score": round(measure.reversal_score, 6),
        "regime.confidence": round(confidence, 6),
        "regime.uncertainty": round(uncertainty, 6),
    }
    for name in ("low", "normal", "high"):
        features[f"regime.volatility.{name}"] = 1.0 if volatility_regime == name else 0.0
    for name in ALL_LABELS:
        features[f"regime.label.{name}"] = 1.0 if label == name else 0.0

    return RegimeIntelligence(
        label=label,
        trend_direction=context_direction,
        volatility_regime=volatility_regime,
        confidence=confidence,
        uncertainty=uncertainty,
        trend_strength=measure.trend_strength,
        reversal_risk=measure.reversal_score,
        evidence=evidence,
        supporting=_supporting(measure),
        contradicting=_contradicting(measure, label),
        suitability=_suitability(label),
        alternatives=alternatives,
        features=features,
        notes=notes,
        data_points=len(frame),
    )
