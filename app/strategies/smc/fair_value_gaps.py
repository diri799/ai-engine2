"""Fair Value Gap (FVG) detection.

Definition:
    A bullish FVG exists when ``low[i] > high[i-2]`` and the middle candle is
    bullish. The gap zone is ``[high[i-2], low[i]]`` and is confirmed at the
    close of bar i.
    A bearish FVG is the mirror: ``high[i] < low[i-2]`` with a bearish middle
    candle, zone ``[high[i], low[i-2]]``.

Gaps smaller than 10% of ATR are ignored as noise. A gap becomes *mitigated*
when price trades into it and *filled* when price trades through its far edge;
filled gaps are never offered as entries.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class FairValueGap:
    kind: str  # "bullish" | "bearish"
    index: int  # bar whose close confirmed the gap
    time: pd.Timestamp
    top: float
    bottom: float
    size: float
    mitigated_index: int | None = None
    filled_index: int | None = None

    @property
    def filled(self) -> bool:
        return self.filled_index is not None


def find_fvgs(frame: pd.DataFrame, min_atr_fraction: float = 0.10) -> list[FairValueGap]:
    if len(frame) < 3:
        return []
    opens = frame["open"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    times = list(frame["time"])
    atr = frame["atr14"].to_numpy(dtype=float) if "atr14" in frame else None
    gaps: list[FairValueGap] = []

    for index in range(2, len(frame)):
        threshold = 0.0
        if atr is not None and not pd.isna(atr[index]):
            threshold = float(atr[index]) * min_atr_fraction
        if lows[index] - highs[index - 2] > threshold and closes[index - 1] > opens[index - 1]:
            gaps.append(
                FairValueGap(
                    "bullish",
                    index,
                    times[index],
                    float(lows[index]),
                    float(highs[index - 2]),
                    float(lows[index] - highs[index - 2]),
                )
            )
        elif lows[index - 2] - highs[index] > threshold and closes[index - 1] < opens[index - 1]:
            gaps.append(
                FairValueGap(
                    "bearish",
                    index,
                    times[index],
                    float(lows[index - 2]),
                    float(highs[index]),
                    float(lows[index - 2] - highs[index]),
                )
            )

    updated: list[FairValueGap] = []
    for gap in gaps:
        mitigated: int | None = None
        filled: int | None = None
        for index in range(gap.index + 1, len(frame)):
            if gap.kind == "bullish":
                if filled is None and lows[index] <= gap.bottom:
                    filled = index
                    mitigated = mitigated if mitigated is not None else index
                    break
                if mitigated is None and lows[index] <= gap.top:
                    mitigated = index
            else:
                if filled is None and highs[index] >= gap.top:
                    filled = index
                    mitigated = mitigated if mitigated is not None else index
                    break
                if mitigated is None and highs[index] >= gap.bottom:
                    mitigated = index
        updated.append(
            FairValueGap(
                gap.kind,
                gap.index,
                gap.time,
                gap.top,
                gap.bottom,
                gap.size,
                mitigated_index=mitigated,
                filled_index=filled,
            )
        )
    return updated


def active_fvgs(gaps: list[FairValueGap], direction: str, last_index: int, within: int = 60) -> list[FairValueGap]:
    return [
        gap
        for gap in gaps
        if gap.kind == direction
        and not gap.filled
        and gap.index >= last_index - within
        and gap.index <= last_index
    ]
