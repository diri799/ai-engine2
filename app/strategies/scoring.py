"""Deterministic setup-quality scoring.

The score is a 0-100 heuristic used to rank and gate setups. It is NOT a
probability and is never presented as one. Every component is documented and
computed only from information available at the signal timestamp.
"""

from __future__ import annotations

import pandas as pd

from app.data.schemas import Direction, MarketRegime, SetupType
from app.features.market_structure import MarketStructure
from app.strategies.candidates import Candidate

TREND_SETUPS = {
    SetupType.BOS_CONTINUATION,
    SetupType.FVG_RETRACEMENT,
    SetupType.ORDER_BLOCK_REACTION,
}
REVERSAL_SETUPS = {
    SetupType.CHOCH_REVERSAL,
    SetupType.LIQUIDITY_SWEEP_REVERSAL,
}


def score_candidate(
    candidate: Candidate,
    structure: MarketStructure,
    regime: MarketRegime,
    enriched: pd.DataFrame,
) -> tuple[float, list[str]]:
    last = enriched.iloc[-1]
    rsi = float(last["rsi14"]) if not pd.isna(last["rsi14"]) else 50.0
    macd_hist = float(last["macd_hist"]) if not pd.isna(last["macd_hist"]) else 0.0
    close = float(last["close"])
    atr = structure.atr_last or 0.0
    bars_since_event = max(len(enriched) - 1 - candidate.event_index, 0)
    reasons: list[str] = []
    total = 0.0

    # Higher-timeframe alignment — 20 points.
    aligned = (
        structure.htf_bias.value == "bullish" and candidate.direction == Direction.BUY
    ) or (structure.htf_bias.value == "bearish" and candidate.direction == Direction.SELL)
    if aligned:
        total += 20
        reasons.append("Aligned with the higher-timeframe bias (+20).")
    elif structure.htf_bias.value == "neutral":
        total += 10
        reasons.append("Higher-timeframe bias is neutral (+10).")
    else:
        reasons.append("Counter to the higher-timeframe bias (+0).")

    # Regime fit — 15 points.
    if regime in (MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN):
        trend_dir = "bullish" if regime == MarketRegime.TRENDING_UP else "bearish"
        if candidate.direction.value == ("BUY" if trend_dir == "bullish" else "SELL"):
            total += 15
            reasons.append("Setup follows the prevailing trend regime (+15).")
        else:
            reasons.append("Counter-trend setup inside a trending regime (+0).")
    elif regime == MarketRegime.RANGING and candidate.setup_type in REVERSAL_SETUPS:
        total += 10
        reasons.append("Reversal setup fits a ranging regime (+10).")
    elif regime == MarketRegime.VOLATILE:
        reasons.append("Volatile regime: no regime bonus (+0); stops may slip.")
    else:
        total += 5
        reasons.append("Neutral regime fit (+5).")

    # Zone quality — 15 points.
    zone_points = {"fvg": 15, "order_block": 12, "sweep": 10, "structure_level": 8}
    points = zone_points.get(candidate.zone_source, 5)
    total += points
    reasons.append(f"Entry zone type '{candidate.zone_source}' (+{points}).")

    # Freshness — 10 points.
    freshness = max(0.0, 10.0 - float(bars_since_event))
    total += freshness
    reasons.append(f"Structure event is {bars_since_event} bar(s) old (+{freshness:.0f}).")

    # RSI positioning — 10 points.
    if candidate.direction == Direction.BUY:
        rsi_points = 10 if 40 <= rsi <= 68 else 4 if rsi < 40 else 0
    else:
        rsi_points = 10 if 32 <= rsi <= 60 else 4 if rsi > 60 else 0
    total += rsi_points
    reasons.append(f"RSI(14) {rsi:.1f} (+{rsi_points}).")

    # MACD momentum — 10 points.
    if (candidate.direction == Direction.BUY and macd_hist > 0) or (
        candidate.direction == Direction.SELL and macd_hist < 0
    ):
        total += 10
        reasons.append("MACD histogram agrees with the direction (+10).")
    elif abs(macd_hist) < 1e-12:
        total += 5
        reasons.append("MACD histogram flat (+5).")
    else:
        reasons.append("MACD histogram disagrees with the direction (+0).")

    # Premium/discount location — 10 points.
    position = structure.premium_discount(candidate.entry_ref)
    wanted = "discount" if candidate.direction == Direction.BUY else "premium"
    if position == wanted:
        total += 10
        reasons.append(f"Entry in {position} (+10).")
    elif position == "equilibrium":
        total += 5
        reasons.append("Entry at equilibrium (+5).")
    else:
        reasons.append(f"Entry in {position}, away from the preferred side (+0).")

    # Sweep confluence — 10 points.
    if any(evidence.kind.value == "liquidity_sweep" for evidence in candidate.evidence):
        total += 10
        reasons.append("Liquidity sweep confluence (+10).")

    # A final sanity note: the entry must be near current price.
    if atr > 0 and abs(candidate.entry_ref - close) > 3.0 * atr:
        reasons.append("Entry is far from current price; treat the limit as restrictive.")

    return round(min(100.0, max(0.0, total)), 2), reasons
