"""Candidate setup construction.

Each generator turns confirmed SMC evidence into a fully specified trading
idea: direction, entry condition/zone, stop, targets, invalidation and expiry.
Nothing here decides whether a signal is published — that is the job of
``filters.py``, ``scoring.py`` and the pipeline.

A candidate is only created from events confirmed at or before the last
completed candle. No future bars are consulted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd

from app.data.schemas import Direction, EvidenceKind, Evidence, SetupType, StrategyConfig, Timeframe
from app.data.validation import TIMEFRAME_MINUTES
from app.features.indicators import format_price
from app.features.market_structure import MarketStructure
from app.strategies.smc.fair_value_gaps import FairValueGap
from app.strategies.smc.liquidity import LiquiditySweep
from app.strategies.smc.order_blocks import OrderBlock
from app.strategies.smc.structure import StructureEvent


@dataclass
class Zone:
    low: float
    high: float
    source: str  # "fvg" | "order_block" | "structure_level" | "sweep"
    index: int
    reference: FairValueGap | OrderBlock | None = None


@dataclass
class Candidate:
    setup_type: SetupType
    direction: Direction
    entry_type: str
    entry_low: float
    entry_high: float
    entry_ref: float
    stop: float
    targets: list[float]
    reward_risk: float
    expires_at: datetime
    invalidation: list[str]
    evidence: list[Evidence]
    reasons: list[str]
    zone_source: str
    event_index: int
    score: float = 0.0
    rejections: list[str] = field(default_factory=list)
    eligible: bool = False
    features: dict[str, float] = field(default_factory=dict)
    probability: float | None = None
    model_version: str | None = None
    probability_horizon_minutes: int | None = None

    @property
    def risk(self) -> float:
        return abs(self.entry_ref - self.stop)

    def id(self) -> str:
        return f"{self.setup_type.value}:{self.direction.value}:{self.event_index}"


def _fmt(pair: str, value: float) -> str:
    return format_price(pair, value) or "0"


def _zone_from_fvg(gap: FairValueGap) -> Zone:
    return Zone(gap.bottom, gap.top, "fvg", gap.index, gap)


def _zone_from_block(block: OrderBlock) -> Zone:
    return Zone(block.bottom, block.top, "order_block", block.index, block)


def _select_zone(
    structure: MarketStructure,
    direction: Direction,
    close: float,
    atr: float,
    max_distance_atr: float = 3.5,
) -> Zone | None:
    if atr <= 0:
        return None
    zones: list[Zone] = []
    if direction == Direction.BUY:
        for gap in structure.fvgs:
            if gap.kind == "bullish" and not gap.filled and gap.top <= close + 0.05 * atr:
                zones.append(_zone_from_fvg(gap))
        for block in structure.order_blocks:
            if block.kind == "bullish" and block.active and block.top <= close + 0.05 * atr:
                zones.append(_zone_from_block(block))
        zones = [zone for zone in zones if close - zone.high <= max_distance_atr * atr]
        zones.sort(key=lambda zone: close - zone.high)
    else:
        for gap in structure.fvgs:
            if gap.kind == "bearish" and not gap.filled and gap.bottom >= close - 0.05 * atr:
                zones.append(_zone_from_fvg(gap))
        for block in structure.order_blocks:
            if block.kind == "bearish" and block.active and block.bottom >= close - 0.05 * atr:
                zones.append(_zone_from_block(block))
        zones = [zone for zone in zones if zone.low - close <= max_distance_atr * atr]
        zones.sort(key=lambda zone: zone.low - close)
    return zones[0] if zones else None


def _zone_from_level(level: float, atr: float) -> Zone:
    pad = max(atr * 0.1, 1e-6)
    return Zone(level - pad, level + pad, "structure_level", 0)


def _derive_levels(
    direction: Direction,
    zone: Zone,
    close: float,
    structure: MarketStructure,
    atr: float,
    pair: str,
    setup_type: SetupType,
    strategy: StrategyConfig,
    last_time: datetime,
    timeframe: Timeframe,
) -> Candidate | None:
    if atr <= 0:
        return None
    in_zone = zone.low <= close <= zone.high
    if direction == Direction.BUY:
        if close < zone.low:
            return None  # price already broke the zone; the idea is invalid
        entry_type = "market" if in_zone else "limit"
        entry_ref = close if in_zone else zone.high
        # Use the nearest confirmed swing below the zone (within 1.5 ATR) as
        # the structural stop reference; a distant origin swing would make
        # the stop unrealistically wide and the setup is rejected instead.
        swing_low = [
            swing.price
            for swing in structure.swings
            if swing.kind == "low"
            and swing.price < zone.low
            and zone.low - swing.price <= 1.5 * atr
        ]
        reference_low = max(swing_low) if swing_low else zone.low
        stop = min(zone.low, reference_low) - 0.25 * atr
    else:
        if close > zone.high:
            return None
        entry_type = "market" if in_zone else "limit"
        entry_ref = close if in_zone else zone.low
        swing_high = [
            swing.price
            for swing in structure.swings
            if swing.kind == "high"
            and swing.price > zone.high
            and swing.price - zone.high <= 1.5 * atr
        ]
        reference_high = min(swing_high) if swing_high else zone.high
        stop = max(zone.high, reference_high) + 0.25 * atr

    risk = abs(entry_ref - stop)
    if risk <= 0:
        return None
    first_r, second_r = strategy.targetRMultiples
    targets = [
        entry_ref + first_r * risk if direction == Direction.BUY else entry_ref - first_r * risk,
        entry_ref + second_r * risk if direction == Direction.BUY else entry_ref - second_r * risk,
    ]
    reward_risk = abs(targets[0] - entry_ref) / risk
    expires_at = last_time + timedelta(
        minutes=TIMEFRAME_MINUTES[timeframe] + strategy.expiryMinutes
    )

    if direction == Direction.BUY:
        invalidation = [
            f"A close below the invalidation level {_fmt(pair, stop)} invalidates the setup.",
            f"The setup expires at {expires_at.isoformat()} if price has not reached the entry zone.",
        ]
    else:
        invalidation = [
            f"A close above the invalidation level {_fmt(pair, stop)} invalidates the setup.",
            f"The setup expires at {expires_at.isoformat()} if price has not reached the entry zone.",
        ]

    evidence: list[Evidence] = [
        Evidence(
            kind=EvidenceKind.PREMIUM_DISCOUNT,
            label=(
                f"Price in {structure.premium_discount(entry_ref)}"
            ),
            description=(
                f"Entry sits at {structure.range_position(entry_ref):.0%} of the dealing range "
                f"{_fmt(pair, structure.range_low)}–{_fmt(pair, structure.range_high)}."
            ),
            confirmed=True,
            occurredAt=last_time,
            priceLow=format_price(pair, structure.range_low),
            priceHigh=format_price(pair, structure.range_high),
        )
    ]
    if isinstance(zone.reference, FairValueGap):
        evidence.append(
            Evidence(
                kind=EvidenceKind.FVG,
                label=f"{zone.source.replace('_', ' ').title()} entry zone",
                description=(
                    f"Unfilled {'bullish' if direction == Direction.BUY else 'bearish'} FVG between "
                    f"{_fmt(pair, zone.low)} and {_fmt(pair, zone.high)}."
                ),
                confirmed=True,
                occurredAt=zone.reference.time.to_pydatetime(),
                priceLow=format_price(pair, zone.low),
                priceHigh=format_price(pair, zone.high),
            )
        )
    elif isinstance(zone.reference, OrderBlock):
        evidence.append(
            Evidence(
                kind=EvidenceKind.ORDER_BLOCK,
                label=f"{zone.source.replace('_', ' ').title()} entry zone",
                description=(
                    f"Unmitigated order block between {_fmt(pair, zone.low)} and {_fmt(pair, zone.high)}."
                ),
                confirmed=True,
                occurredAt=zone.reference.time.to_pydatetime(),
                priceLow=format_price(pair, zone.low),
                priceHigh=format_price(pair, zone.high),
            )
        )
    elif zone.source == "structure_level":
        evidence.append(
            Evidence(
                kind=EvidenceKind.BOS if setup_type == SetupType.BOS_CONTINUATION else EvidenceKind.CHOCH,
                label="Structural level retest",
                description=(
                    f"Entry is a retest of the broken structure level at {_fmt(pair, (zone.low + zone.high) / 2)}."
                ),
                confirmed=True,
                occurredAt=last_time,
                priceLow=format_price(pair, zone.low),
                priceHigh=format_price(pair, zone.high),
            )
        )

    reasons = [
        f"{setup_type.value.replace('_', ' ')} setup in the {structure.trend} structure.",
        f"Entry zone {_fmt(pair, zone.low)}–{_fmt(pair, zone.high)} ({zone.source.replace('_', ' ')}).",
        f"Stop {_fmt(pair, stop)}, first target {_fmt(pair, targets[0])} "
        f"({reward_risk:.2f}R before costs).",
    ]
    return Candidate(
        setup_type=setup_type,
        direction=direction,
        entry_type=entry_type,
        entry_low=zone.low,
        entry_high=zone.high,
        entry_ref=entry_ref,
        stop=stop,
        targets=targets,
        reward_risk=reward_risk,
        expires_at=expires_at,
        invalidation=invalidation,
        evidence=evidence,
        reasons=reasons,
        zone_source=zone.source,
        event_index=zone.index,
    )


def _structure_evidence(event: StructureEvent, pair: str) -> Evidence:
    return Evidence(
        kind=EvidenceKind.BOS if event.kind == "BOS" else EvidenceKind.CHOCH,
        label=f"{event.kind} {event.direction}",
        description=(
            f"Close beyond the swing at {_fmt(pair, event.level)} "
            f"({event.displacement:.2f} ATR displacement)."
        ),
        confirmed=True,
        occurredAt=event.time.to_pydatetime(),
        priceLow=format_price(pair, event.level),
        priceHigh=format_price(pair, event.level),
        meta={"displacementAtr": round(event.displacement, 3)},
    )


def _sweep_evidence(sweep: LiquiditySweep, pair: str) -> Evidence:
    return Evidence(
        kind=EvidenceKind.LIQUIDITY_SWEEP,
        label=f"{sweep.kind.replace('_', ' ').title()} sweep",
        description=(
            f"Wick traded through {_fmt(pair, sweep.level)} and closed back at "
            f"{_fmt(pair, sweep.close)}."
        ),
        confirmed=True,
        occurredAt=sweep.time.to_pydatetime(),
        priceLow=format_price(pair, sweep.level),
        priceHigh=format_price(pair, sweep.level),
    )


def _last_event(events: list[StructureEvent], kinds: tuple[str, ...], max_age: int, last_index: int) -> StructureEvent | None:
    for event in reversed(events):
        if event.kind in kinds and last_index - event.index <= max_age:
            return event
    return None


def generate(
    frame: pd.DataFrame,
    structure: MarketStructure,
    strategy: StrategyConfig,
    pair: str,
    timeframe: Timeframe,
) -> list[Candidate]:
    last = frame.iloc[-1]
    close = float(last["close"])
    last_time = last["time"].to_pydatetime()
    atr = structure.atr_last
    if atr <= 0:
        return []
    last_index = len(frame) - 1
    candidates: list[Candidate] = []

    def add(candidate: Candidate | None, event: StructureEvent | None = None, sweep: LiquiditySweep | None = None) -> None:
        if candidate is None:
            return
        if event is not None:
            candidate.evidence.insert(0, _structure_evidence(event, pair))
            candidate.event_index = event.index
        if sweep is not None:
            candidate.evidence.insert(0, _sweep_evidence(sweep, pair))
            candidate.event_index = sweep.index
            candidate.reasons.insert(
                0, f"Liquidity sweep of {_fmt(pair, sweep.level)} precedes the setup."
            )
        candidates.append(candidate)

    # 1. BOS continuation -----------------------------------------------------
    bos = _last_event(structure.events, ("BOS",), 15, last_index)
    if bos is not None:
        direction = Direction.BUY if bos.direction == "bullish" else Direction.SELL
        zone = _select_zone(structure, direction, close, atr)
        if zone is None:
            zone = _zone_from_level(bos.level, atr)
            if abs(close - bos.level) > 3.5 * atr:
                zone = None
        if zone is not None:
            add(
                _derive_levels(
                    direction, zone, close, structure, atr, pair,
                    SetupType.BOS_CONTINUATION, strategy, last_time, timeframe,
                ),
                event=bos,
            )

    # 2. CHOCH / MSS reversal -------------------------------------------------
    choch = _last_event(structure.events, ("CHOCH", "MSS"), 10, last_index)
    if choch is not None:
        direction = Direction.BUY if choch.direction == "bullish" else Direction.SELL
        zone = _select_zone(structure, direction, close, atr, max_distance_atr=strategy.entryMaxDistanceAtr)
        if zone is not None:
            add(
                _derive_levels(
                    direction, zone, close, structure, atr, pair,
                    SetupType.CHOCH_REVERSAL, strategy, last_time, timeframe,
                ),
                event=choch,
            )

    # 3. Liquidity sweep reversal --------------------------------------------
    recent_sweeps = [sweep for sweep in structure.sweeps if last_index - sweep.index <= 6]
    if recent_sweeps:
        sweep = recent_sweeps[-1]
        direction = Direction.BUY if sweep.direction == "bullish" else Direction.SELL
        zone = _select_zone(structure, direction, close, atr, max_distance_atr=2.0)
        if zone is None:
            zone = Zone(
                float(frame["low"].iloc[sweep.index]),
                float(frame["high"].iloc[sweep.index]),
                "sweep",
                sweep.index,
            )
        add(
            _derive_levels(
                direction, zone, close, structure, atr, pair,
                SetupType.LIQUIDITY_SWEEP_REVERSAL, strategy, last_time, timeframe,
            ),
            sweep=sweep,
        )

    # 4. Order-block reaction -------------------------------------------------
    if structure.trend in ("bullish", "bearish"):
        direction = Direction.BUY if structure.trend == "bullish" else Direction.SELL
        blocks = [
            block
            for block in structure.order_blocks
            if block.active
            and block.kind == ("bullish" if direction == Direction.BUY else "bearish")
            and last_index - block.structure_index <= 30
        ]
        if blocks:
            zone = _select_zone(structure, direction, close, atr, max_distance_atr=strategy.entryMaxDistanceAtr)
            if zone is not None and zone.source == "order_block":
                add(
                    _derive_levels(
                        direction, zone, close, structure, atr, pair,
                        SetupType.ORDER_BLOCK_REACTION, strategy, last_time, timeframe,
                    )
                )

    # 5. FVG retracement ------------------------------------------------------
    if structure.trend in ("bullish", "bearish"):
        direction = Direction.BUY if structure.trend == "bullish" else Direction.SELL
        zone = _select_zone(structure, direction, close, atr, max_distance_atr=strategy.entryMaxDistanceAtr)
        if zone is not None and zone.source == "fvg":
            add(
                _derive_levels(
                    direction, zone, close, structure, atr, pair,
                    SetupType.FVG_RETRACEMENT, strategy, last_time, timeframe,
                )
            )

    return [candidate for candidate in candidates if candidate is not None]
