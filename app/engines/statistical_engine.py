"""Engine C — Technique-free statistical intelligence.

This engine uses no named trading technique. It asks what the data has
historically done after conditions like the current one, and how strong the
evidence is. Everything is computed from the candles it is given, strictly
causally: a historical bar's outcome is its *next* bar's return, which is only
used for bars whose next bar is already inside the frame.

Guardrails:

* A conditional statistic is only reported as directional when the sample is
  large enough (``MIN_CONDITIONAL_SAMPLES``) and the *90% Wilson bound* on the
  frequency still clears 50% by ``MIN_EDGE``. A raw frequency of 60% from 30
  bars does not qualify, because its interval straddles a coin flip. Below the
  threshold the observation is recorded with zero weight and its sample size,
  never a made-up probability.
* Frequencies are empirical counts, not model probabilities. They are labelled
  with their sample size wherever they appear.
* In a flat sample (no return variance, no repeatable transitions) the engine
  reports no direction rather than manufacturing one.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.engines.base import EngineAssessment, Observation, combine

ENGINE_NAME = "statistical"
ENGINE_VERSION = "statistical-1.0.0"

MIN_BARS = 80
#: Below this many comparable historical bars a conditional frequency is noise.
MIN_CONDITIONAL_SAMPLES = 30
#: Minimum distance from a coin flip before a frequency becomes directional.
MIN_EDGE = 0.06
#: One-sided normal quantile for the interval attached to a frequency.
INTERVAL_Z = 1.645
#: Autocorrelation magnitude that counts as persistence / mean reversion.
AUTOCORR_EDGE = 0.05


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


def _wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """90% Wilson score interval for a binomial frequency."""
    if total <= 0:
        return 0.0, 1.0
    z = INTERVAL_Z
    probability = successes / total
    denominator = 1.0 + z * z / total
    centre = probability + z * z / (2.0 * total)
    spread = z * math.sqrt(
        probability * (1.0 - probability) / total + z * z / (4.0 * total * total)
    )
    return max(0.0, (centre - spread) / denominator), min(1.0, (centre + spread) / denominator)


def _frequency_evidence(
    probability: float,
    sample: int,
    *,
    cap: float = 0.5,
) -> tuple[int, float]:
    """Direction and confidence weight from an empirical frequency.

    The interval, not the point estimate, decides direction: a 70% frequency
    from 20 bars has a lower bound near 50% and therefore no signal. Weights
    are capped because these are in-sample frequencies, not validated models.
    """
    if sample < MIN_CONDITIONAL_SAMPLES:
        return 0, 0.0
    successes = int(round(probability * sample))
    low, high = _wilson_interval(successes, sample)
    if low - 0.5 >= MIN_EDGE:
        return 1, round(min(cap, (low - 0.5) * 4.0), 4)
    if 0.5 - high >= MIN_EDGE:
        return -1, round(min(cap, (0.5 - high) * 4.0), 4)
    return 0, 0.0


def _volatility_bucket(ratio: float | None) -> str:
    if ratio is None:
        return "unknown"
    if ratio <= 0.8:
        return "low"
    if ratio > 1.3:
        return "high"
    return "normal"


def _atr_ratio(frame: pd.DataFrame) -> float | None:
    if "atr14" not in frame.columns:
        return None
    series = frame["atr14"].dropna()
    if len(series) < 20:
        return None
    median = _finite(series.tail(100).median())
    current = _finite(series.iloc[-1])
    if not median or not current or median <= 0:
        return None
    return current / median


def _state_series(frame: pd.DataFrame) -> pd.Series:
    """Causal state label per bar: trend sign plus volatility bucket."""
    close = frame["close"].astype(float)
    trend = np.sign(close - close.shift(20)).fillna(0.0)
    atr = frame["atr14"] if "atr14" in frame.columns else pd.Series(np.nan, index=frame.index)
    ratio = atr / atr.rolling(100, min_periods=20).median()
    bucket = pd.cut(
        ratio.to_numpy(dtype=float),
        bins=[-np.inf, 0.8, 1.3, np.inf],
        labels=["low", "normal", "high"],
    ).astype(object)
    bucket = pd.Series(bucket, index=frame.index).where(ratio.notna(), "unknown")
    labels = trend.map({1.0: "up", -1.0: "down", 0.0: "flat"}).astype(str)
    return labels + "|" + bucket.astype(str)


def _current_state(frame: pd.DataFrame) -> str:
    close = frame["close"].astype(float)
    trend = close.iloc[-1] - close.iloc[-21] if len(close) >= 21 else 0.0
    sign = "up" if trend > 0 else "down" if trend < 0 else "flat"
    return f"{sign}|{_volatility_bucket(_atr_ratio(frame))}"


def _conditional(
    frame: pd.DataFrame,
    state: str,
) -> tuple[float | None, int]:
    """Empirical P(next return > 0 | state), using completed pairs only."""
    if len(frame) < 22:
        return None, 0
    returns = frame["close"].astype(float).pct_change()
    future = returns.shift(-1)
    states = _state_series(frame)
    mask = (states == state) & future.notna()
    sample = future.loc[mask]
    sample = sample.dropna()
    if sample.empty:
        return None, 0
    return float((sample > 0).mean()), int(len(sample))


def _conditional_observation(
    frame: pd.DataFrame,
) -> tuple[Observation | None, float | None, int]:
    state = _current_state(frame)
    probability, sample = _conditional(frame, state)
    if probability is None or sample < MIN_CONDITIONAL_SAMPLES:
        return (
            Observation(
                key="conditional_frequency",
                label="Conditional frequency",
                direction=0,
                weight=0.0,
                description=(
                    f"State {state} has only {sample} comparable historical bars; "
                    f"no conditional frequency is used."
                ),
                value=None,
                family="conditional",
            ),
            probability,
            sample,
        )
    direction, weight = _frequency_evidence(probability, sample)
    low, high = _wilson_interval(int(round(probability * sample)), sample)
    detail = (
        f"its 90% interval {low:.0%}-{high:.0%} still clears a coin flip"
        if direction
        else f"its 90% interval {low:.0%}-{high:.0%} includes a coin flip"
    )
    return (
        Observation(
            key="conditional_frequency",
            label="Conditional frequency",
            direction=direction,
            weight=weight,
            description=(
                f"In {sample} historical bars with state {state}, the next bar rose "
                f"{probability:.0%} of the time; {detail}."
            ),
            value=probability,
            family="conditional",
        ),
        probability,
        sample,
    )


def _autocorrelation_observation(frame: pd.DataFrame) -> tuple[Observation | None, float]:
    returns = frame["close"].astype(float).pct_change().dropna()
    if len(returns) < 40:
        return None, 0.0
    window = returns.tail(120)
    autocorr = _finite(window.autocorr(lag=1))
    if autocorr is None:
        return None, 0.0
    recent = returns.tail(5).mean()
    if autocorr >= AUTOCORR_EDGE:
        direction = _sign(recent)
        regime = "persistent"
    elif autocorr <= -AUTOCORR_EDGE:
        direction = -_sign(returns.iloc[-1])
        regime = "mean-reverting"
    else:
        direction, regime = 0, "neutral"
    return (
        Observation(
            key="return_autocorrelation",
            label="Return persistence",
            direction=direction,
            weight=round(0.45 * min(1.0, abs(autocorr) / 0.15), 4) if direction else 0.0,
            description=(
                f"One-bar return autocorrelation over the last {len(window)} bars is "
                f"{autocorr:+.3f}: {regime} behaviour."
            ),
            value=autocorr,
            family="persistence",
        ),
        autocorr,
    )


def _mean_reversion_observation(frame: pd.DataFrame, autocorr: float) -> tuple[Observation | None, float]:
    close = frame["close"].astype(float)
    if len(close) < 40:
        return None, 0.0
    window = close.tail(20)
    mean = float(window.mean())
    std = float(window.std())
    if std <= 0:
        return None, 0.0
    z_score = (float(close.iloc[-1]) - mean) / std
    if abs(z_score) < 1.5:
        return (
            Observation(
                key="mean_reversion",
                label="Mean reversion",
                direction=0,
                weight=0.0,
                description=f"Price is {z_score:+.2f} standard deviations from its 20-bar mean.",
                value=z_score,
                family="persistence",
            ),
            z_score,
        )
    direction = -_sign(z_score)
    weight = 0.0
    if autocorr <= -AUTOCORR_EDGE:
        weight = round(0.45 * min(1.0, (abs(z_score) - 1.5) / 1.5 + 0.3), 4)
    return (
        Observation(
            key="mean_reversion",
            label="Mean reversion",
            direction=direction if weight else 0,
            weight=weight,
            description=(
                f"Price is {z_score:+.2f} standard deviations from its 20-bar mean"
                f"{'; mean-reverting returns favour a move back toward it' if weight else '; returns do not confirm reversion'}."
            ),
            value=z_score,
            family="persistence",
        ),
        z_score,
    )


def _candle_transition_observation(frame: pd.DataFrame) -> Observation | None:
    if len(frame) < 60:
        return None
    body = (frame["close"] - frame["open"]).abs()
    span = (frame["high"] - frame["low"]).replace(0.0, np.nan)
    body_ratio = (body / span).fillna(0.0)
    current = frame.iloc[-1]
    current_body = float(body_ratio.iloc[-1])
    current_direction = "bull" if float(current["close"]) >= float(current["open"]) else "bear"
    bucket = "indecision" if current_body < 0.3 else "strong" if current_body > 0.7 else "normal"
    labels = pd.Series(
        [
            f"{'bull' if close >= open_ else 'bear'}|{'indecision' if ratio < 0.3 else 'strong' if ratio > 0.7 else 'normal'}"
            for close, open_, ratio in zip(
                frame["close"].astype(float), frame["open"].astype(float), body_ratio
            )
        ],
        index=frame.index,
    )
    returns = frame["close"].astype(float).pct_change()
    future = returns.shift(-1)
    current_label = f"{current_direction}|{bucket}"
    mask = (labels == current_label) & future.notna()
    sample = future.loc[mask].dropna()
    if len(sample) < MIN_CONDITIONAL_SAMPLES:
        return Observation(
            key="candle_transition",
            label="Candle transition",
            direction=0,
            weight=0.0,
            description=(
                f"Only {len(sample)} historical {current_label} candles; "
                f"the transition frequency is not used."
            ),
            value=None,
            family="transition",
        )
    probability = float((sample > 0).mean())
    direction, weight = _frequency_evidence(probability, len(sample), cap=0.35)
    low, high = _wilson_interval(int(round(probability * len(sample))), len(sample))
    detail = (
        f"its 90% interval {low:.0%}-{high:.0%} still clears a coin flip"
        if direction
        else f"its 90% interval {low:.0%}-{high:.0%} includes a coin flip"
    )
    return Observation(
        key="candle_transition",
        label="Candle transition",
        direction=direction,
        weight=weight,
        description=(
            f"After {len(sample)} historical {current_label} candles, the next bar rose "
            f"{probability:.0%} of the time; {detail}."
        ),
        value=probability,
        family="transition",
    )


def _range_expansion_observation(frame: pd.DataFrame) -> tuple[Observation | None, float]:
    if len(frame) < 30:
        return None, 1.0
    close = frame["close"].astype(float)
    span = (frame["high"] - frame["low"]).astype(float)
    recent_range = float(span.tail(5).sum())
    baseline = float(span.tail(60).mean() * 5.0)
    if baseline <= 0:
        return None, 1.0
    ratio = recent_range / baseline
    net = float(close.iloc[-1] / close.iloc[-6] - 1.0) if len(close) >= 6 and close.iloc[-6] else 0.0
    direction = 0
    weight = 0.0
    if ratio >= 1.5:
        direction = _sign(net)
        weight = round(0.35 * min(1.0, ratio - 1.4), 4)
    side = "up" if net > 0 else "down"
    description = f"The last 5 bars span {ratio:.1f}x their usual range"
    if direction:
        description += f"; the expansion resolves toward the {side} side."
    else:
        description += "."
    return (
        Observation(
            key="range_expansion",
            label="Range expansion",
            direction=direction,
            weight=weight,
            description=description,
            value=ratio,
            family="displacement",
        ),
        ratio,
    )


def _displacement_observation(frame: pd.DataFrame) -> tuple[Observation | None, float]:
    close = frame["close"].astype(float)
    returns = close.pct_change().dropna()
    if len(returns) < 40:
        return None, 0.0
    recent = returns.tail(10)
    if recent.empty:
        return None, 0.0
    index = recent.abs().idxmax()
    magnitude = float(recent.loc[index])
    baseline = float(returns.abs().median())
    if baseline <= 0:
        return None, 0.0
    ratio = abs(magnitude) / baseline
    if ratio < 2.0:
        return (
            Observation(
                key="displacement",
                label="Price displacement",
                direction=0,
                weight=0.0,
                description="No unusual displacement in the last 10 bars.",
                value=ratio,
                family="displacement",
            ),
            ratio,
        )
    position = returns.index.get_loc(index)
    after = returns.iloc[position + 1 :]
    retrace = float(after.sum() / -magnitude) if magnitude != 0 else 0.0
    direction = _sign(magnitude)
    if retrace >= 0.38:
        direction = -direction
    return (
        Observation(
            key="displacement",
            label="Price displacement",
            direction=direction,
            weight=round(0.4 * min(1.0, ratio / 4.0), 4),
            description=(
                f"A {magnitude:+.2%} bar was {ratio:.1f}x the typical absolute return; "
                f"subsequent retracement is {retrace:.0%}."
            ),
            value=ratio,
            family="displacement",
        ),
        ratio,
    )


def _session_observation(frame: pd.DataFrame) -> tuple[Observation | None, float]:
    if "session" not in frame.columns or len(frame) < 80:
        return None, 0.0
    session = frame["session"].iloc[-1]
    if session is None or pd.isna(session):
        return None, 0.0
    returns = frame["close"].astype(float).pct_change()
    future = returns.shift(-1)
    mask = (frame["session"] == session) & future.notna()
    sample = future.loc[mask].dropna()
    if len(sample) < 50:
        return (
            Observation(
                key="session_effect",
                label="Session effect",
                direction=0,
                weight=0.0,
                description=(
                    f"Only {len(sample)} historical {session} bars; no session effect is used."
                ),
                value=None,
                family="session",
            ),
            0.0,
        )
    mean = float(sample.mean())
    std = float(sample.std())
    if std <= 0:
        return None, 0.0
    direction = _sign(mean) if abs(mean) > 0.15 * std else 0
    return (
        Observation(
            key="session_effect",
            label="Session effect",
            direction=direction,
            weight=round(0.25 * min(1.0, len(sample) / 200.0), 4) if direction else 0.0,
            description=(
                f"During {session} the average next-bar return is {mean:+.5%} over "
                f"{len(sample)} bars."
            ),
            value=mean,
            family="session",
        ),
        mean,
    )


def analyse_statistical(
    frame: pd.DataFrame,
    *,
    pair: str,
    timeframe: str,
) -> EngineAssessment:
    """Assess the same candles with empirical conditional statistics."""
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
    returns = frame["close"].astype(float).pct_change().dropna()
    if returns.empty or float(returns.std()) == 0.0:
        return EngineAssessment(
            engine=ENGINE_NAME,
            version=ENGINE_VERSION,
            status="insufficient_data",
            direction="NONE",
            bias=0.0,
            confidence=0.0,
            notes=["Returns have no variance; no statistical relationship can be estimated."],
            data_points=len(frame),
        )

    observations: list[Observation] = []
    features: dict[str, float] = {}

    conditional_obs, probability, sample = _conditional_observation(frame)
    if conditional_obs is not None:
        observations.append(conditional_obs)
    if conditional_obs is not None and conditional_obs.value is not None:
        features["stat.conditional_probability"] = round(float(conditional_obs.value), 6)
    features["stat.conditional_samples"] = float(sample)

    autocorr_obs, autocorr = _autocorrelation_observation(frame)
    if autocorr_obs is not None:
        observations.append(autocorr_obs)
    features["stat.return_autocorrelation"] = round(autocorr, 6)

    reversion_obs, z_score = _mean_reversion_observation(frame, autocorr)
    if reversion_obs is not None:
        observations.append(reversion_obs)
    features["stat.mean_reversion_z"] = round(z_score, 6)

    transition_obs = _candle_transition_observation(frame)
    if transition_obs is not None:
        observations.append(transition_obs)
    if transition_obs is not None and transition_obs.value is not None:
        features["stat.candle_transition_probability"] = round(float(transition_obs.value), 6)

    expansion_obs, expansion_ratio = _range_expansion_observation(frame)
    if expansion_obs is not None:
        observations.append(expansion_obs)
    features["stat.range_expansion_ratio"] = round(expansion_ratio, 6)

    displacement_obs, displacement_ratio = _displacement_observation(frame)
    if displacement_obs is not None:
        observations.append(displacement_obs)
    features["stat.displacement_ratio"] = round(displacement_ratio, 6)

    session_obs, session_mean = _session_observation(frame)
    if session_obs is not None:
        observations.append(session_obs)
    features["stat.session_mean_return"] = round(session_mean, 8)

    assessment = combine(
        engine=ENGINE_NAME,
        version=ENGINE_VERSION,
        observations=observations,
        features=features,
        notes=[],
        data_points=len(frame),
    )
    assessment.features.update(
        {
            "stat.bias": round(assessment.bias, 6),
            "stat.confidence": round(assessment.confidence, 6),
            "stat.samples": float(sample),
        }
    )
    assessment.notes.append(
        f"Frequencies are empirical counts with sample sizes, not model probabilities "
        f"({timeframe}, {pair})."
    )
    return assessment
