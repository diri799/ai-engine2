"""Order-block candidates.

Definition:
    A bullish order block is the last bearish candle (close < open) in the
    ten bars before a bullish BOS/CHOCH. Its body defines the entry zone; if
    the body is smaller than 10% of ATR the full candle range is used.
    A bearish order block is the mirror image.

An order block is *mitigated* when price trades back into the zone after the
break, and *invalidated* when price closes through it against the intended
direction. Invalidated blocks are never offered as entries.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.strategies.smc.structure import StructureEvent


@dataclass(frozen=True, slots=True)
class OrderBlock:
    kind: str  # "bullish" | "bearish"
    index: int  # candle that forms the block
    time: pd.Timestamp
    top: float
    bottom: float
    structure_index: int
    mitigated_index: int | None = None
    invalidated_index: int | None = None

    @property
    def active(self) -> bool:
        return self.invalidated_index is None


def find_order_blocks(frame: pd.DataFrame, events: list[StructureEvent], lookback: int = 10) -> list[OrderBlock]:
    if frame.empty or not events:
        return []
    opens = frame["open"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    times = list(frame["time"])
    atr = frame["atr14"].to_numpy(dtype=float) if "atr14" in frame else None
    blocks: list[OrderBlock] = []
    seen: set[tuple[str, int]] = set()

    for event in events:
        if event.kind not in ("BOS", "CHOCH"):
            continue
        # The block's kind is the trade direction it supports: a bullish BOS
        # leaves a demand block formed by the last down candle.
        kind = event.direction
        want = "bearish" if kind == "bullish" else "bullish"
        for index in range(event.index - 1, max(event.index - 1 - lookback, -1), -1):
            is_down = closes[index] < opens[index]
            is_up = closes[index] > opens[index]
            if (want == "bearish" and not is_down) or (want == "bullish" and not is_up):
                continue
            top = max(opens[index], closes[index])
            bottom = min(opens[index], closes[index])
            if atr is not None and not pd.isna(atr[index]) and (top - bottom) < atr[index] * 0.1:
                top, bottom = float(highs[index]), float(lows[index])
            key = (kind, index)
            if key in seen:
                break
            seen.add(key)

            mitigated: int | None = None
            invalidated: int | None = None
            for later in range(event.index, len(frame)):
                if kind == "bullish":
                    if mitigated is None and lows[later] <= top:
                        mitigated = later
                    if closes[later] < bottom:
                        invalidated = later
                        break
                else:
                    if mitigated is None and highs[later] >= bottom:
                        mitigated = later
                    if closes[later] > top:
                        invalidated = later
                        break
            blocks.append(
                OrderBlock(
                    kind,
                    index,
                    times[index],
                    float(top),
                    float(bottom),
                    event.index,
                    mitigated_index=mitigated,
                    invalidated_index=invalidated,
                )
            )
            break
    return blocks


def active_blocks(blocks: list[OrderBlock], direction: str) -> list[OrderBlock]:
    return [block for block in blocks if block.kind == direction and block.active]
