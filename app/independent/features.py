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

#: Unit of each feature, so consumers can format and compare values without
#: guessing. ``fraction`` features are dimensionless ratios (0.001 = 0.1%).
FEATURE_UNITS: dict[str, str] = {
    "ret_1": "fraction",
    "ret_3": "fraction",
    "ret_5": "fraction",
    "ret_10": "fraction",
    "ret_20": "fraction",
    "ema20_dist_atr": "atr",
    "ema50_dist_atr": "atr",
    "ema200_dist_atr": "atr",
    "ema_stack": "sign",
    "rsi14": "index_0_100",
    "rsi_distance": "index_0_100",
    "macd_hist_atr": "atr",
    "atr_pct": "fraction_of_price",
    "atr_ratio": "ratio",
    "realized_vol_20": "fraction",
    "range_expansion": "ratio",
    "body_ratio": "fraction",
    "upper_wick_ratio": "fraction",
    "lower_wick_ratio": "fraction",
    "trend_efficiency_20": "ratio_-1_1",
    "mtf_agreement": "fraction",
    "mtf_frames": "count",
    "htf_bias": "sign",
    "range_position": "fraction",
    "regime_trend": "flag_0_1",
    "regime_confidence": "fraction",
    "regime_uncertainty": "fraction",
    "regime_reversal_risk": "fraction",
    "session_london": "flag_0_1",
    "session_new_york": "flag_0_1",
    "session_overlap": "flag_0_1",
    "session_asia": "flag_0_1",
    "hour_utc": "hour_0_23",
    "day_of_week": "day_0_6",
}


def feature_schema() -> dict[str, object]:
    """The serialisable independent feature contract served to the backend."""
    return {
        "version": FEATURE_SCHEMA,
        "minBars": MIN_BARS,
        "features": [{"name": name, "unit": FEATURE_UNITS.get(name, "number")} for name in FEATURE_NAMES],
    }


@dataclass(frozen=True)
class IndependentFeatures:
    values: dict[str, float]
    ready: bool
    notes: list[str] = field(default_factory=list)
    #: Per-feature provenance: ``computed`` (measured from the inputs),
    #: ``fallback`` (a documented neutral substitute was used) or
    #: ``unavailable`` (the input was missing). A zero is never reported as
    #: measured when it was substituted.
    quality: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)


def _optional(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


#: Features every trustworthy training row must actually measure. They are all
#: derived from the bar series itself, so a substitute value means the row was
#: built from incomplete inputs and must not train a model silently.
#:
#: ``ema200_dist_atr`` is deliberately excluded: the engine accepts 60 bars,
#: but a 200-bar EMA cannot exist before 200 bars, so requiring it would
#: reject every row an otherwise usable short history can produce. It is still
#: tracked as a fallback in the feature-quality metadata.
REQUIRED_FEATURES: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "ema20_dist_atr",
    "ema50_dist_atr",
    "rsi14",
    "rsi_distance",
    "macd_hist_atr",
    "atr_pct",
    "atr_ratio",
    "realized_vol_20",
    "range_expansion",
    "body_ratio",
    "trend_efficiency_20",
)

COMPUTED = "computed"
FALLBACK = "fallback"
UNAVAILABLE = "unavailable"


def _return_over(close: pd.Series, bars: int) -> float | None:
    """Simple return over ``bars``; ``None`` when the window is unusable."""
    if len(close) <= bars:
        return None
    reference = _optional(close.iloc[-bars - 1])
    latest = _optional(close.iloc[-1])
    if reference is None or latest is None or reference <= 0:
        return None
    return latest / reference - 1.0


def _trend_efficiency(close: pd.Series, bars: int = 20) -> float | None:
    if len(close) <= bars:
        return None
    window = close.tail(bars + 1).astype(float)
    if bool(window.isna().any()):
        return None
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
        close = _optional(last.get("close"))
        ema50 = _optional(last.get("ema50"))
        atr_value = _optional(last.get("atr14"))
        if close is None or ema50 is None or atr_value is None or atr_value <= 0:
            continue
        votes.append(max(-1.0, min(1.0, (close - ema50) / atr_value)))
    if not votes:
        return 0.0, 0
    return sum(votes) / len(votes), len(votes)


def _last_session(structure: MarketStructure) -> str | None:
    return structure.session


def _metadata(quality: dict[str, str], values: dict[str, float], bars: int) -> dict[str, object]:
    fallback = sorted(name for name, status in quality.items() if status != COMPUTED)
    return {
        "featureSchemaVersion": FEATURE_SCHEMA,
        "featureCount": len(values),
        "computedCount": sum(1 for status in quality.values() if status == COMPUTED),
        "fallbackFeatures": fallback,
        "requiredFallback": [name for name in REQUIRED_FEATURES if quality.get(name) != COMPUTED],
        "zeroValued": sorted(name for name, value in values.items() if value == 0.0),
        "incomplete": any(quality.get(name) != COMPUTED for name in REQUIRED_FEATURES),
        "bars": bars,
        "units": {name: FEATURE_UNITS.get(name, "number") for name in values},
    }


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
            quality={name: UNAVAILABLE for name in FEATURE_NAMES},
            metadata={
                "featureSchemaVersion": FEATURE_SCHEMA,
                "featureCount": 0,
                "computedCount": 0,
                "fallbackFeatures": list(FEATURE_NAMES),
                "requiredFallback": list(REQUIRED_FEATURES),
                "zeroValued": [],
                "incomplete": True,
                "bars": len(frame),
                "units": {},
            },
        )

    close = frame["close"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    open_ = frame["open"].astype(float)
    last_close = _optional(close.iloc[-1])
    if last_close is None:
        return IndependentFeatures(
            values={},
            ready=False,
            notes=["The latest completed close was unavailable; features were not extracted."],
            quality={name: UNAVAILABLE for name in FEATURE_NAMES},
            metadata={
                "featureSchemaVersion": FEATURE_SCHEMA,
                "featureCount": 0,
                "computedCount": 0,
                "fallbackFeatures": list(FEATURE_NAMES),
                "requiredFallback": list(REQUIRED_FEATURES),
                "zeroValued": [],
                "incomplete": True,
                "bars": len(frame),
                "units": {},
            },
        )

    raw_atr = _optional(frame["atr14"].iloc[-1]) if "atr14" in frame else None
    atr_reliable = raw_atr is not None and raw_atr > 0
    atr_value = raw_atr if atr_reliable else max(last_close * 1e-4, 1e-9)
    if not atr_reliable:
        notes.append("ATR was unavailable; a price-scaled fallback was used.")

    quality: dict[str, str] = {}
    values: dict[str, float] = {}

    def store(name: str, value: float | None, fallback: float) -> None:
        if value is None:
            quality[name] = FALLBACK
            values[name] = fallback
        else:
            quality[name] = COMPUTED
            values[name] = value

    for bars in (1, 3, 5, 10, 20):
        store(f"ret_{bars}", _return_over(close, bars), 0.0)

    def ema_distance(column: str) -> float | None:
        if column not in frame:
            return None
        value = _optional(frame[column].iloc[-1])
        if value is None:
            return None
        return (last_close - value) / atr_value

    ema_distances = {
        "ema20_dist_atr": ema_distance("ema20"),
        "ema50_dist_atr": ema_distance("ema50"),
        "ema200_dist_atr": ema_distance("ema200"),
    }
    for name, value in ema_distances.items():
        # An EMA distance divided by a substituted ATR is not a measurement.
        store(name, value if atr_reliable else None, 0.0)

    if all(quality[name] == COMPUTED for name in ema_distances):
        ema20, ema50, ema200 = (values[name] for name in ema_distances)
        if ema20 > 0 and ema50 > 0 and ema200 > 0:
            store("ema_stack", 1.0, 0.0)
        elif ema20 < 0 and ema50 < 0 and ema200 < 0:
            store("ema_stack", -1.0, 0.0)
        else:
            store("ema_stack", 0.0, 0.0)
    else:
        store("ema_stack", None, 0.0)

    rsi_value = _optional(frame["rsi14"].iloc[-1]) if "rsi14" in frame else None
    store("rsi14", rsi_value, 50.0)
    store("rsi_distance", (rsi_value - 50.0) / 50.0 if rsi_value is not None else None, 0.0)

    macd_hist = _optional(frame["macd_hist"].iloc[-1]) if "macd_hist" in frame else None
    store("macd_hist_atr", macd_hist / atr_value if macd_hist is not None and atr_reliable else None, 0.0)

    store("atr_pct", atr_value / last_close if atr_reliable and last_close > 0 else None, 0.0)

    atr_series = frame["atr14"].astype(float).dropna() if "atr14" in frame else pd.Series(dtype=float)
    atr_median = _optional(atr_series.tail(100).median()) if len(atr_series) >= 20 else None
    store(
        "atr_ratio",
        atr_value / atr_median if atr_reliable and atr_median is not None and atr_median > 0 else None,
        1.0,
    )

    returns = close.pct_change().dropna()
    realized = _optional(returns.tail(20).std(ddof=0)) if len(returns) >= 20 else None
    store("realized_vol_20", realized, 0.0)

    ranges = (high - low).astype(float)
    median_range = _optional(ranges.tail(20).median()) if len(ranges) >= 20 else None
    last_range = _optional(ranges.iloc[-1])
    store(
        "range_expansion",
        last_range / median_range if last_range is not None and median_range is not None and median_range > 0 else None,
        0.0,
    )

    bar_close = _optional(close.iloc[-1])
    bar_open = _optional(open_.iloc[-1])
    bar_high = _optional(high.iloc[-1])
    bar_low = _optional(low.iloc[-1])
    bar_complete = None not in (bar_close, bar_open, bar_high, bar_low)
    if bar_complete:
        assert bar_close is not None and bar_open is not None
        assert bar_high is not None and bar_low is not None
        span = max(bar_high - bar_low, 1e-12)
        body = abs(bar_close - bar_open)
        upper_wick = max(0.0, bar_high - max(bar_open, bar_close))
        lower_wick = max(0.0, min(bar_open, bar_close) - bar_low)
        store("body_ratio", body / span, 0.0)
        store("upper_wick_ratio", upper_wick / span, 0.0)
        store("lower_wick_ratio", lower_wick / span, 0.0)
    else:
        store("body_ratio", None, 0.0)
        store("upper_wick_ratio", None, 0.0)
        store("lower_wick_ratio", None, 0.0)

    store("trend_efficiency_20", _trend_efficiency(close, 20), 0.0)

    mtf, mtf_frames = _mtf_agreement(higher_frames or {})
    store("mtf_agreement", mtf if mtf_frames > 0 else None, 0.0)
    store("mtf_frames", float(mtf_frames), 0.0)

    htf_ready = any(
        frame is not None
        and len(frame) >= 30
        and _optional(frame.iloc[-1].get("ema50")) is not None
        and _optional(frame.iloc[-1].get("ema200")) is not None
        for frame in (higher_frames or {}).values()
    )
    htf_value = (
        1.0
        if structure.htf_bias.value == "bullish"
        else -1.0
        if structure.htf_bias.value == "bearish"
        else 0.0
    )
    store("htf_bias", htf_value if htf_ready else None, 0.0)

    range_span = structure.range_high - structure.range_low
    store(
        "range_position",
        structure.range_position(last_close) if range_span > 0 else None,
        0.5,
    )

    store("regime_trend", float(regime.trend_direction), 0.0)
    store("regime_confidence", _optional(regime.confidence), 0.0)
    store("regime_uncertainty", _optional(regime.uncertainty), 0.0)
    store("regime_reversal_risk", _optional(regime.reversal_risk), 0.0)

    session = _last_session(structure)
    session_known = session is not None
    store("session_london", (1.0 if session == "london" else 0.0) if session_known else None, 0.0)
    store("session_new_york", (1.0 if session == "new_york" else 0.0) if session_known else None, 0.0)
    store(
        "session_overlap",
        (1.0 if session == "london_new_york" else 0.0) if session_known else None,
        0.0,
    )
    store(
        "session_asia",
        (1.0 if session in {"tokyo", "sydney"} else 0.0) if session_known else None,
        0.0,
    )

    timestamp = frame["time"].iloc[-1].to_pydatetime().astimezone(timezone.utc)
    store("hour_utc", float(timestamp.hour), 0.0)
    store("day_of_week", float(timestamp.weekday()), 0.0)

    ordered = {name: values[name] for name in FEATURE_NAMES if name in values}
    return IndependentFeatures(
        values=ordered,
        ready=True,
        notes=notes,
        quality={name: quality[name] for name in FEATURE_NAMES if name in quality},
        metadata=_metadata(quality, ordered, len(frame)),
    )
