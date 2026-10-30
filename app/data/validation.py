"""Candle validation, normalisation and data-quality reporting.

Rules enforced here:

* Only candles that are marked complete AND whose close time is at or before
  ``asOf`` may be used. This is the single guard that prevents look-ahead.
* Candles are deduplicated by open time (last ingest wins) and sorted.
* Structurally invalid OHLC rows are discarded and reported, never repaired.
* Gaps are reported, not filled. The strategy decides how to react.
* A stale feed never silently produces a signal: the pipeline sees
  ``quality.fresh == False`` and returns ``signal: null``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from app.config import (
    MAX_BARS,
    MIN_CONTEXT_CANDLES,
    MIN_TARGET_CANDLES,
    SCHEMA_VERSION,
    STALE_AFTER_MINUTES,
    get_settings,
)
from app.data.schemas import AnalysisRequest, DataQuality, MarketCandle, Timeframe

TIMEFRAME_MINUTES: dict[Timeframe, int] = {
    Timeframe.M5: 5,
    Timeframe.M15: 15,
    Timeframe.H1: 60,
    Timeframe.H4: 240,
    Timeframe.D1: 1440,
}

HTF_CONTEXT: dict[Timeframe, list[Timeframe]] = {
    Timeframe.M5: [Timeframe.M15, Timeframe.H1, Timeframe.H4],
    Timeframe.M15: [Timeframe.H1, Timeframe.H4, Timeframe.D1],
    Timeframe.H1: [Timeframe.H4, Timeframe.D1],
    Timeframe.H4: [Timeframe.D1],
    Timeframe.D1: [],
}


class DataValidationError(ValueError):
    """Raised when a request cannot be analysed at all."""


@dataclass
class PreparedData:
    pair: str
    timeframe: Timeframe
    as_of: datetime
    frames: dict[Timeframe, pd.DataFrame]
    quality: DataQuality
    warnings: list[str] = field(default_factory=list)

    def frame(self, timeframe: Timeframe) -> pd.DataFrame | None:
        return self.frames.get(timeframe)


def _to_frame(candles: list[MarketCandle]) -> pd.DataFrame:
    rows = [
        {
            "time": candle.time,
            "open": float(candle.open),
            "high": float(candle.high),
            "low": float(candle.low),
            "close": float(candle.close),
            "volume": float(candle.volume) if candle.volume is not None else float("nan"),
            "complete": candle.complete,
        }
        for candle in candles
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    frame = frame.sort_values("time", kind="stable")
    frame = frame.drop_duplicates(subset="time", keep="last")
    frame = frame.set_index("time", drop=False)
    return frame


def _sanitize(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    as_of: datetime,
) -> tuple[pd.DataFrame, int]:
    if frame.empty:
        return frame, 0
    minutes = TIMEFRAME_MINUTES[timeframe]
    close_time = frame["time"] + pd.Timedelta(minutes=minutes)
    mask = frame["complete"] & (close_time <= pd.Timestamp(as_of))
    clean = frame.loc[mask].copy()
    invalid = (
        (clean["high"] < clean[["open", "close"]].max(axis=1))
        | (clean["low"] > clean[["open", "close"]].min(axis=1))
        | (clean["high"] < clean["low"])
        | (clean[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    dropped = int(invalid.sum())
    clean = clean.loc[~invalid]
    if len(clean) > MAX_BARS:
        clean = clean.iloc[-MAX_BARS:]
    return clean, dropped


def _find_gaps(frame: pd.DataFrame, timeframe: Timeframe) -> list[dict[str, object]]:
    if len(frame) < 3:
        return []
    minutes = TIMEFRAME_MINUTES[timeframe]
    tolerance = timedelta(minutes=minutes * 1.5)
    # FX closes over the weekend; daily and 4h series legitimately skip days.
    if timeframe in (Timeframe.D1, Timeframe.H4):
        tolerance = timedelta(minutes=minutes * 4)
    times = list(frame["time"])
    gaps: list[dict[str, object]] = []
    for previous, current in zip(times, times[1:]):
        delta = current - previous
        if delta > tolerance:
            missing = max(int(delta.total_seconds() // (minutes * 60)) - 1, 1)
            gaps.append(
                {
                    "timeframe": timeframe.value,
                    "from": previous.isoformat(),
                    "to": current.isoformat(),
                    "missingCandles": missing,
                }
            )
    return gaps[-20:]


def prepare(request: AnalysisRequest) -> PreparedData:
    if request.schemaVersion != SCHEMA_VERSION:
        raise DataValidationError(
            f"Unsupported schemaVersion {request.schemaVersion!r}; expected {SCHEMA_VERSION!r}"
        )

    as_of = request.asOf.astimezone(timezone.utc)
    target_key = request.timeframe.value
    if target_key not in request.candles or not request.candles[target_key]:
        raise DataValidationError(f"No candles supplied for timeframe {target_key}")

    allowed = {timeframe.value for timeframe in Timeframe}
    for key in request.candles:
        if key not in allowed:
            raise DataValidationError(f"Unsupported timeframe key {key!r}")

    settings = get_settings()
    frames: dict[Timeframe, pd.DataFrame] = {}
    warnings: list[str] = []
    counts: dict[str, int] = {}
    gaps: list[dict[str, object]] = []
    last_candle_time: datetime | None = None

    timeframes = [request.timeframe, *HTF_CONTEXT[request.timeframe]]
    for timeframe in timeframes:
        key = timeframe.value
        raw = request.candles.get(key) or []
        if len(raw) > settings.max_candles_per_timeframe:
            raise DataValidationError(
                f"Too many candles for {key}: {len(raw)} > {settings.max_candles_per_timeframe}"
            )
        frame = _to_frame(raw)
        frame, dropped = _sanitize(frame, timeframe, as_of)
        if dropped:
            warnings.append(f"{key}: discarded {dropped} structurally invalid candle(s)")
        counts[key] = int(len(frame))
        if frame.empty:
            if timeframe == request.timeframe:
                raise DataValidationError(f"No usable completed candles for {key}")
            warnings.append(f"{key}: no completed candles available; higher-timeframe context omitted")
            continue
        frames[timeframe] = frame
        gaps.extend(_find_gaps(frame, timeframe))
        if timeframe == request.timeframe:
            last_candle_time = frame["time"].iloc[-1].to_pydatetime()

    target_frame = frames[request.timeframe]
    stale_minutes = STALE_AFTER_MINUTES[request.timeframe.value]
    if last_candle_time is not None:
        close_time = last_candle_time + timedelta(minutes=TIMEFRAME_MINUTES[request.timeframe])
        age_minutes = (as_of - close_time).total_seconds() / 60
    else:
        age_minutes = float("inf")

    fresh = True
    if len(target_frame) < MIN_TARGET_CANDLES:
        fresh = False
        warnings.append(
            f"insufficient history: {len(target_frame)} completed {request.timeframe.value} "
            f"candles, need {MIN_TARGET_CANDLES}"
        )
    if age_minutes > stale_minutes:
        fresh = False
        warnings.append(
            f"stale data: last completed candle closed {age_minutes:.0f} minutes before asOf "
            f"(limit {stale_minutes})"
        )
    for timeframe, frame in frames.items():
        if timeframe == request.timeframe:
            continue
        if len(frame) < MIN_CONTEXT_CANDLES:
            warnings.append(
                f"{timeframe.value}: only {len(frame)} candles; context treated as neutral"
            )

    quality = DataQuality(
        fresh=fresh,
        lastCandleTime=last_candle_time,
        candleCounts=counts,
        gaps=gaps,
        warnings=warnings,
    )
    return PreparedData(
        pair=request.pair,
        timeframe=request.timeframe,
        as_of=as_of,
        frames=frames,
        quality=quality,
        warnings=list(warnings),
    )
