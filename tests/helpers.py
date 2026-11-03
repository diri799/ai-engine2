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


_TIMEFRAME_HOURS = {"5m": 1 / 12, "15m": 0.25, "1h": 1.0, "4h": 4.0, "1d": 24.0}


def candles_from_closes(
    closes: list[float],
    *,
    step_hours: float = 1.0,
    base: datetime = BASE,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    previous = closes[0]
    for index, close in enumerate(closes):
        noise = ((index * 2654435761) % 1000) / 1000.0
        reach = abs(close - previous) * 0.5 + 0.00015
        rows.append(
            {
                "time": (base + timedelta(hours=index * step_hours)).isoformat(),
                "open": f"{previous:.5f}",
                "high": f"{max(previous, close) + reach * (1.0 + 0.6 * noise):.5f}",
                "low": f"{min(previous, close) - reach * (1.6 - 0.6 * noise):.5f}",
                "close": f"{close:.5f}",
                "complete": True,
            }
        )
        previous = close
    return rows


def request_from_closes(
    closes: list[float],
    *,
    pair: str = "EUR/USD",
    timeframe: str = "1h",
    extra_candles: dict[str, list[float]] | None = None,
    spread_pips: str = "0.5",
    min_setup_score: float = 40,
    as_of: datetime | None = None,
) -> dict:
    """Build a valid analysis request where each timeframe is a close series."""
    step = _TIMEFRAME_HOURS[timeframe]
    candles: dict[str, list[dict[str, object]]] = {
        timeframe: candles_from_closes(closes, step_hours=step)
    }
    for other, other_closes in (extra_candles or {}).items():
        candles[other] = candles_from_closes(
            other_closes, step_hours=_TIMEFRAME_HOURS[other]
        )
    return {
        "schemaVersion": "1.0.0",
        "requestId": "independent-test",
        "pair": pair,
        "timeframe": timeframe,
        "asOf": (as_of or (BASE + timedelta(hours=len(closes) * step))).isoformat(),
        "candles": candles,
        "strategy": {
            "version": "smc-hybrid-1.0.0",
            "minRewardRisk": 1.5,
            "minSetupScore": min_setup_score,
            "expiryMinutes": 240,
            "maxSpreadPips": 2,
            "setupTypes": [
                "bos_continuation",
                "choch_reversal",
                "liquidity_sweep_reversal",
                "order_block_reaction",
                "fvg_retracement",
            ],
        },
        "context": {"spreadPips": spread_pips},
    }


def trending_closes(count: int = 260, *, drift: float = 0.0006, start: float = 1.10) -> list[float]:
    return [
        start + drift * index + 0.0006 * math.sin(2 * math.pi * index / 20)
        for index in range(count)
    ]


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
