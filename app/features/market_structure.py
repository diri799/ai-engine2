"""Assembly of SMC evidence into a market-structure view.

This module is the single place that decides the higher-timeframe bias, the
dealing range, premium/discount position, and the human-readable structure
summary used in API responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from app.data.schemas import Bias, Timeframe
from app.features.indicators import format_price
from app.strategies.smc.fair_value_gaps import FairValueGap, find_fvgs
from app.strategies.smc.liquidity import LiquidityPool, LiquiditySweep, find_pools, find_sweeps
from app.strategies.smc.order_blocks import OrderBlock, find_order_blocks
from app.strategies.smc.structure import StructureEvent, detect_structure, latest_event
from app.strategies.smc.swings import Swing, find_swings, swing_bias


@dataclass
class MarketStructure:
    pair: str
    timeframe: Timeframe
    swings: list[Swing]
    events: list[StructureEvent]
    fvgs: list[FairValueGap]
    order_blocks: list[OrderBlock]
    pools: list[LiquidityPool]
    sweeps: list[LiquiditySweep]
    trend: str
    htf_bias: Bias
    htf_notes: str
    range_high: float
    range_low: float
    last_close: float
    atr_last: float
    summary: str
    session: str | None = None
    extras: dict[str, object] = field(default_factory=dict)

    @property
    def equilibrium(self) -> float:
        return (self.range_high + self.range_low) / 2.0

    def premium_discount(self, price: float) -> str:
        span = self.range_high - self.range_low
        if span <= 0:
            return "unknown"
        position = (price - self.range_low) / span
        if position >= 0.65:
            return "premium"
        if position <= 0.35:
            return "discount"
        return "equilibrium"

    def range_position(self, price: float) -> float:
        span = self.range_high - self.range_low
        if span <= 0:
            return 0.5
        return max(0.0, min(1.0, (price - self.range_low) / span))

    def events_payload(self, limit: int = 12) -> list[dict[str, object]]:
        payload: list[dict[str, object]] = []
        selected = self.events[-limit:]
        for event in selected:
            payload.append(
                {
                    "kind": event.kind.lower(),
                    "direction": "BUY" if event.direction == "bullish" else "SELL",
                    "timeframe": self.timeframe.value,
                    "occurredAt": event.time.to_pydatetime().isoformat(),
                    "price": format_price(self.pair, event.level),
                    "confirmed": True,
                    "description": (
                        f"{event.kind} {event.direction} at "
                        f"{format_price(self.pair, event.level)} "
                        f"(displacement {event.displacement:.2f} ATR)"
                    ),
                }
            )
        for swing in self.swings[-2:]:
            payload.append(
                {
                    "kind": "swing_high" if swing.kind == "high" else "swing_low",
                    "direction": "NEUTRAL",
                    "timeframe": self.timeframe.value,
                    "occurredAt": swing.time.to_pydatetime().isoformat(),
                    "price": format_price(self.pair, swing.price),
                    "confirmed": True,
                    "description": f"Confirmed swing {swing.kind} at {format_price(self.pair, swing.price)}",
                }
            )
        return payload


def _htf_bias(frame: pd.DataFrame | None) -> tuple[Bias, str]:
    if frame is None or len(frame) < 30:
        return Bias.NEUTRAL, "Insufficient higher-timeframe history; context treated as neutral."
    last = frame.iloc[-1]
    close = float(last["close"])
    ema50 = last.get("ema50")
    ema200 = last.get("ema200")
    if ema50 is None or ema200 is None or pd.isna(ema50) or pd.isna(ema200):
        return Bias.NEUTRAL, "Higher-timeframe EMAs not yet available."
    ema50 = float(ema50)
    ema200 = float(ema200)
    structure = swing_bias(find_swings(frame))
    if close > ema50 > ema200:
        return (
            Bias.BULLISH,
            f"Higher timeframe trades above EMA50 and EMA200; swing structure is {structure}.",
        )
    if close < ema50 < ema200:
        return (
            Bias.BEARISH,
            f"Higher timeframe trades below EMA50 and EMA200; swing structure is {structure}.",
        )
    return Bias.NEUTRAL, "Higher-timeframe EMAs are not aligned; no directional context."


def analyse(
    frame: pd.DataFrame,
    htf_frame: pd.DataFrame | None,
    pair: str,
    timeframe: Timeframe,
    range_window: int = 80,
) -> MarketStructure:
    swings = find_swings(frame)
    events = detect_structure(frame, swings)
    fvgs = find_fvgs(frame)
    order_blocks = find_order_blocks(frame, events)
    atr_series = frame["atr14"] if "atr14" in frame else None
    atr_last = float(atr_series.iloc[-1]) if atr_series is not None and not pd.isna(atr_series.iloc[-1]) else 0.0
    pools = find_pools(frame, swings, atr_last) if atr_last > 0 else []
    sweeps = find_sweeps(frame, pools)
    last = frame.iloc[-1]
    last_close = float(last["close"])
    recent = frame.tail(range_window)
    range_high = float(recent["high"].max())
    range_low = float(recent["low"].min())
    trend = events[-1].direction if events else "neutral"
    bias, notes = _htf_bias(htf_frame)
    session = str(last["session"]) if "session" in frame and not pd.isna(last["session"]) else None

    structure = MarketStructure(
        pair=pair,
        timeframe=timeframe,
        swings=swings,
        events=events,
        fvgs=fvgs,
        order_blocks=order_blocks,
        pools=pools,
        sweeps=sweeps,
        trend=trend,
        htf_bias=bias,
        htf_notes=notes,
        range_high=range_high,
        range_low=range_low,
        last_close=last_close,
        atr_last=atr_last,
        summary="",
        session=session,
    )

    last_event = latest_event(events)
    position = structure.premium_discount(last_close)
    pieces: list[str] = [
        f"Local structure is {trend}; higher-timeframe bias is {bias.value}.",
        f"Price at {format_price(pair, last_close)} sits in the {position} of the "
        f"{range_window}-bar dealing range {format_price(pair, range_low)}–{format_price(pair, range_high)}.",
    ]
    if last_event is not None:
        pieces.append(
            f"Most recent structural event: {last_event.kind} {last_event.direction} at "
            f"{format_price(pair, last_event.level)}."
        )
    if sweeps:
        latest_sweep = sweeps[-1]
        pieces.append(
            f"Latest liquidity sweep: {latest_sweep.kind} at {format_price(pair, latest_sweep.level)} "
            f"({latest_sweep.direction} reversal signal at the close)."
        )
    if structure.atr_last > 0:
        pieces.append(f"ATR(14) is {structure.atr_last / _pip(pair):.1f} pips.")
    structure.summary = " ".join(pieces)
    return structure


def _pip(pair: str) -> float:
    return 0.01 if pair.endswith("JPY") else 0.0001


def event_time(event: StructureEvent) -> datetime:
    return event.time.to_pydatetime()
