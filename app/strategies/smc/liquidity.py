"""Liquidity pools and liquidity sweeps.

Definitions:
    * A buy-side liquidity pool is two or more confirmed swing highs whose
      prices fall within ``tolerance`` of each other. Sell-side pools are the
      mirror image using swing lows.
    * A sweep is a bar whose wick trades beyond a pool level but whose close
      returns back through the level. The sweep is confirmed at that close.
      Only pools created strictly before the sweep bar are eligible, so no
      future information is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.strategies.smc.swings import Swing


@dataclass(frozen=True, slots=True)
class LiquidityPool:
    kind: str  # "buy_side" | "sell_side"
    level: float
    touches: int
    created_index: int
    time: pd.Timestamp


@dataclass(frozen=True, slots=True)
class LiquiditySweep:
    kind: str  # "buy_side" | "sell_side"
    direction: str  # reversal direction implied: "bearish" | "bullish"
    index: int
    time: pd.Timestamp
    level: float
    close: float


def find_pools(
    frame: pd.DataFrame,
    swings: list[Swing],
    atr_value: float,
    tolerance: float | None = None,
) -> list[LiquidityPool]:
    tol = tolerance if tolerance is not None else max(atr_value * 0.15, 1e-9)
    pools: list[LiquidityPool] = []
    for kind, swing_kind in (("buy_side", "high"), ("sell_side", "low")):
        points = [swing for swing in swings if swing.kind == swing_kind]
        used: set[int] = set()
        for i, first in enumerate(points):
            if first.index in used:
                continue
            cluster = [first]
            for second in points[i + 1 :]:
                if abs(second.price - first.price) <= tol:
                    cluster.append(second)
            if len(cluster) < 2:
                continue
            for member in cluster:
                used.add(member.index)
            created = max(member.confirmed_index for member in cluster)
            level = max(member.price for member in cluster) if kind == "buy_side" else min(
                member.price for member in cluster
            )
            pools.append(
                LiquidityPool(kind, float(level), len(cluster), created, cluster[-1].time)
            )
    pools.sort(key=lambda pool: pool.created_index)
    return pools


def find_sweeps(
    frame: pd.DataFrame,
    pools: list[LiquidityPool],
    lookback_bars: int = 60,
) -> list[LiquiditySweep]:
    if frame.empty or not pools:
        return []
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    times = list(frame["time"])
    sweeps: list[LiquiditySweep] = []
    start = max(0, len(frame) - lookback_bars)
    swept: set[tuple[int, int]] = set()
    for index in range(start, len(frame)):
        for pool in pools:
            if pool.created_index >= index:
                continue
            key = (pool.created_index, index)
            if key in swept:
                continue
            if pool.kind == "buy_side" and highs[index] > pool.level and closes[index] < pool.level:
                sweeps.append(
                    LiquiditySweep("buy_side", "bearish", index, times[index], pool.level, float(closes[index]))
                )
                swept.add(key)
            elif pool.kind == "sell_side" and lows[index] < pool.level and closes[index] > pool.level:
                sweeps.append(
                    LiquiditySweep("sell_side", "bullish", index, times[index], pool.level, float(closes[index]))
                )
                swept.add(key)
    sweeps.sort(key=lambda sweep: sweep.index)
    return sweeps
