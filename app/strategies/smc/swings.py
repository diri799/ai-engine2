"""Swing high / swing low detection.

Definition (documented, deterministic):
    A bar i is a swing high when ``high[i]`` is strictly greater than the
    highs of the ``lookback`` bars on each side (ties disqualify the bar).
    The swing is only *confirmed* once ``lookback`` bars have closed after it,
    i.e. at index ``i + lookback``. Signals may never reference a swing before
    its confirmation index.

Default lookback is 2 bars (a 5-bar fractal).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Swing:
    index: int
    time: pd.Timestamp
    price: float
    kind: str  # "high" | "low"
    confirmed_index: int

    @property
    def confirmed(self) -> bool:
        return True


def _is_fractal(values: np.ndarray, index: int, lookback: int, mode: str) -> bool:
    centre = values[index]
    left = values[index - lookback : index]
    right = values[index + 1 : index + lookback + 1]
    if mode == "high":
        return centre > np.max(left) and centre > np.max(right)
    return centre < np.min(left) and centre < np.min(right)


def find_swings(frame: pd.DataFrame, lookback: int = 2) -> list[Swing]:
    if len(frame) <= lookback * 2:
        return []
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    times = list(frame["time"])
    swings: list[Swing] = []
    for index in range(lookback, len(frame) - lookback):
        if _is_fractal(highs, index, lookback, "high"):
            swings.append(
                Swing(index, times[index], float(highs[index]), "high", index + lookback)
            )
        if _is_fractal(lows, index, lookback, "low"):
            swings.append(
                Swing(index, times[index], float(lows[index]), "low", index + lookback)
            )
    swings.sort(key=lambda swing: (swing.index, 0 if swing.kind == "high" else 1))
    return swings


def confirmed_at(swings: list[Swing], index: int) -> list[Swing]:
    return [swing for swing in swings if swing.confirmed_index <= index]


def last_high(swings: list[Swing], index: int) -> Swing | None:
    highs = [swing for swing in confirmed_at(swings, index) if swing.kind == "high"]
    return highs[-1] if highs else None


def last_low(swings: list[Swing], index: int) -> Swing | None:
    lows = [swing for swing in confirmed_at(swings, index) if swing.kind == "low"]
    return lows[-1] if lows else None


def swing_bias(swings: list[Swing]) -> str:
    """Compare the two most recent confirmed highs and lows."""
    highs = [swing for swing in swings if swing.kind == "high"][-2:]
    lows = [swing for swing in swings if swing.kind == "low"][-2:]
    if len(highs) < 2 or len(lows) < 2:
        return "neutral"
    higher_highs = highs[-1].price > highs[-2].price
    higher_lows = lows[-1].price > lows[-2].price
    if higher_highs and higher_lows:
        return "bullish"
    if not higher_highs and not higher_lows:
        return "bearish"
    return "neutral"
