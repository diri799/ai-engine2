"""Break of Structure, Change of Character and Market Structure Shift.

Definitions (documented, deterministic):
    * A BOS is a close beyond the most recent confirmed swing high (bullish)
      or low (bearish) while the prevailing structure trend is already in that
      direction.
    * A CHOCH is the first close beyond the most recent confirmed swing in the
      opposite direction while a trend is in force; it marks a character
      change.
    * An MSS is a CHOCH whose breakout candle closes more than 0.5 ATR beyond
      the broken level (a displacement shift).

Every event is confirmed at the close of the breakout candle, so it can only
be used from that bar onwards.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.strategies.smc.swings import Swing, find_swings


@dataclass(frozen=True, slots=True)
class StructureEvent:
    kind: str  # "BOS" | "CHOCH" | "MSS"
    direction: str  # "bullish" | "bearish"
    index: int
    time: pd.Timestamp
    level: float
    swing: Swing
    displacement: float


def detect_structure(frame: pd.DataFrame, swings: list[Swing] | None = None) -> list[StructureEvent]:
    swings = swings if swings is not None else find_swings(frame)
    if len(frame) < 5 or not swings:
        return []
    closes = frame["close"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    atr = frame["atr14"].to_numpy(dtype=float) if "atr14" in frame else None
    times = list(frame["time"])

    events: list[StructureEvent] = []
    broken: set[int] = set()
    trend = "neutral"
    by_confirmation: dict[int, list[Swing]] = {}
    for swing in swings:
        by_confirmation.setdefault(swing.confirmed_index, []).append(swing)

    for index in range(1, len(frame)):
        for swing in by_confirmation.get(index, []):
            # A level that price is already beyond at confirmation cannot be
            # traded as a future breakout.
            if swing.kind == "high" and closes[index] > swing.price:
                broken.add(swing.index)
            if swing.kind == "low" and closes[index] < swing.price:
                broken.add(swing.index)

        confirmed = [swing for swing in swings if swing.confirmed_index <= index]
        highs_confirmed = [s for s in confirmed if s.kind == "high" and s.index not in broken]
        lows_confirmed = [s for s in confirmed if s.kind == "low" and s.index not in broken]
        previous_close = closes[index - 1]

        if highs_confirmed:
            level = highs_confirmed[-1]
            if previous_close <= level.price < closes[index]:
                kind = "CHOCH" if trend == "bearish" else "BOS"
                displacement = (closes[index] - level.price) / atr[index] if atr is not None and atr[index] > 0 else 0.0
                events.append(
                    StructureEvent(kind, "bullish", index, times[index], level.price, level, float(displacement))
                )
                if kind == "CHOCH" and displacement > 0.5:
                    events.append(
                        StructureEvent("MSS", "bullish", index, times[index], level.price, level, float(displacement))
                    )
                trend = "bullish"
                broken.add(level.index)

        if lows_confirmed:
            level = lows_confirmed[-1]
            if previous_close >= level.price > closes[index]:
                kind = "CHOCH" if trend == "bullish" else "BOS"
                displacement = (level.price - closes[index]) / atr[index] if atr is not None and atr[index] > 0 else 0.0
                events.append(
                    StructureEvent(kind, "bearish", index, times[index], level.price, level, float(displacement))
                )
                if kind == "CHOCH" and displacement > 0.5:
                    events.append(
                        StructureEvent("MSS", "bearish", index, times[index], level.price, level, float(displacement))
                    )
                trend = "bearish"
                broken.add(level.index)

    return events


def latest_event(events: list[StructureEvent], kind: str | None = None) -> StructureEvent | None:
    candidates = [event for event in events if kind is None or event.kind == kind]
    return candidates[-1] if candidates else None


def trend_direction(events: list[StructureEvent]) -> str:
    directional = [event for event in events if event.kind in ("BOS", "CHOCH")]
    return directional[-1].direction if directional else "neutral"
