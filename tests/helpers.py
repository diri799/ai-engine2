from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pandas as pd

from app.data.schemas import Direction, Evidence, EvidenceKind, SetupType
from app.strategies.candidates import Candidate

BASE = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)


def price_frame(closes: list[float], wick: float = 0.0001) -> pd.DataFrame:
    """Build causal OHLC candles from a deterministic close series.

    Strict fractal swings need unique highs and lows. Deriving the wick from
    the bar's own body keeps the peak bar strictly above its neighbour, so
    swing detection has something real to find instead of ties.
    """
    rows = []
    for index, close in enumerate(closes):
        previous = closes[index - 1] if index else close
        # A deterministic asymmetric wick avoids the tied highs/lows a purely
        # symmetric synthetic series produces, which no fractal detector can
        # resolve.
        noise = ((index * 2654435761) % 1000) / 1000.0
        reach = abs(close - previous) * 0.5 + wick
        high = max(previous, close) + reach * (1.0 + 0.6 * noise)
        low = min(previous, close) - reach * (1.6 - 0.6 * noise)
        rows.append(
            {
                "time": BASE + timedelta(hours=index),
                "open": previous,
                "high": high,
                "low": low,
                "close": close,
            }
        )
    return pd.DataFrame(rows)


def drifting_closes(
    drift: float,
    amplitude: float = 0.0009,
    period: float = 12.0,
    count: int = 220,
    start: float = 1.10,
) -> list[float]:
    return [
        start + drift * index + amplitude * math.sin(2.0 * math.pi * index / period)
        for index in range(count)
    ]


def make_frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """rows of (open, high, low, close) starting at BASE on 1h bars."""
    times = [BASE + timedelta(hours=i) for i in range(len(rows))]
    frame = pd.DataFrame(
        {
            "time": times,
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
        }
    )
    frame["atr14"] = 0.001
    return frame


def candle(open_time: datetime, price: float, complete: bool = True, spread: float = 0.001):
    return {
        "time": open_time.isoformat(),
        "open": f"{price:.5f}",
        "high": f"{price + spread:.5f}",
        "low": f"{price - spread:.5f}",
        "close": f"{price + 0.0002:.5f}",
        "complete": complete,
    }


def make_request(count: int = 80, timeframe: str = "1h", complete_last: bool = True):
    step = timedelta(hours=1)
    candles = [candle(BASE + i * step, 1.10 + i * 0.0001) for i in range(count)]
    candles[-1]["complete"] = complete_last
    as_of = (BASE + (count - 1) * step + step).isoformat()
    return {
        "schemaVersion": "1.0.0",
        "requestId": "test-request",
        "pair": "EUR/USD",
        "timeframe": timeframe,
        "asOf": as_of,
        "candles": {timeframe: candles},
        "strategy": {
            "version": "smc-hybrid-1.0.0",
            "minRewardRisk": 1.5,
            "minSetupScore": 50,
            "expiryMinutes": 120,
            "maxSpreadPips": 2,
            "setupTypes": [
                "bos_continuation",
                "choch_reversal",
                "liquidity_sweep_reversal",
                "order_block_reaction",
                "fvg_retracement",
            ],
        },
        "context": {"spreadPips": "0.8"},
    }


def make_candidate(
    *,
    entry_type: str = "market",
    entry_ref: float = 1.10,
    stop: float = 1.09,
    target: float = 1.12,
    entry_low: float = 1.099,
    entry_high: float = 1.101,
) -> Candidate:
    return Candidate(
        setup_type=SetupType.BOS_CONTINUATION,
        direction=Direction.BUY,
        entry_type=entry_type,
        entry_low=entry_low,
        entry_high=entry_high,
        entry_ref=entry_ref,
        stop=stop,
        targets=[target],
        reward_risk=abs(target - entry_ref) / abs(entry_ref - stop),
        expires_at=BASE + timedelta(days=1),
        invalidation=["close below stop"],
        evidence=[
            Evidence(
                kind=EvidenceKind.BOS,
                label="BOS bullish",
                description="test",
                confirmed=True,
            )
        ],
        reasons=["test"],
        zone_source="structure_level",
        event_index=0,
    )
