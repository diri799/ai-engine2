"""Journal trades as a second, separately gated evidence channel.

A recorded trade is not a verified prediction. These records never enter the
prediction statistics, never change a probability, and never raise a global
threshold. They may only reinforce or contribute a conservative withhold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from app.independent.policy import policy_store_dir
from app.independent.store import atomic_write, read_json
from app.independent.thresholds import MIN_TRADE_EVIDENCE

TRADE_OUTCOMES = ("WIN", "LOSS", "BREAKEVEN")
TRADE_SOURCES = ("AUTO_TRACKED", "MANUAL")
MAX_TRADES = 5000


@dataclass(frozen=True)
class ExecutedTrade:
    trade_id: str
    prediction_id: str | None
    signal_id: str | None
    source: str
    pair: str
    direction: str
    regime: str | None
    timeframe: str | None
    outcome: str
    outcome_status: str | None
    realized_r: float | None
    opened_at: str | None
    closed_at: str | None
    fingerprint: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "tradeId": self.trade_id,
            "predictionId": self.prediction_id,
            "signalId": self.signal_id,
            "source": self.source,
            "pair": self.pair,
            "direction": self.direction,
            "regime": self.regime,
            "timeframe": self.timeframe,
            "outcome": self.outcome,
            "outcomeStatus": self.outcome_status,
            "realizedR": self.realized_r,
            "openedAt": self.opened_at,
            "closedAt": self.closed_at,
            "fingerprint": self.fingerprint,
        }


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def parse_trade(payload: dict[str, Any]) -> ExecutedTrade:
    if not isinstance(payload, dict):
        raise ValueError("trade must be an object")
    trade_id = str(payload.get("tradeId") or "").strip()
    if not trade_id:
        raise ValueError("tradeId is required")
    outcome = str(payload.get("outcome") or "").strip().upper()
    if outcome not in TRADE_OUTCOMES:
        raise ValueError(f"unsupported trade outcome {outcome!r}")
    source = str(payload.get("source") or "").strip().upper()
    if source not in TRADE_SOURCES:
        raise ValueError(f"unsupported trade source {source!r}")
    direction = str(payload.get("direction") or "").strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError(f"unsupported trade direction {direction!r}")
    raw_r = payload.get("realizedR")
    if raw_r is None:
        realized = None
    else:
        try:
            realized = float(raw_r)
        except (TypeError, ValueError) as error:
            raise ValueError("realizedR must be numeric or null") from error
        if not math.isfinite(realized):
            raise ValueError("realizedR must be finite")
    fingerprint = str(payload.get("fingerprint") or "").strip()
    if not fingerprint:
        raise ValueError("fingerprint is required")
    return ExecutedTrade(
        trade_id=trade_id,
        prediction_id=_optional_str(payload.get("predictionId")),
        signal_id=_optional_str(payload.get("signalId")),
        source=source,
        pair=str(payload.get("pair") or "").strip().upper(),
        direction=direction,
        regime=_optional_str(payload.get("regime")),
        timeframe=_optional_str(payload.get("timeframe")),
        outcome=outcome,
        outcome_status=_optional_str(payload.get("outcomeStatus")),
        realized_r=realized,
        opened_at=_optional_str(payload.get("openedAt")),
        closed_at=_optional_str(payload.get("closedAt")),
        fingerprint=fingerprint,
    )


def trade_path(directory: Path | None = None) -> Path:
    return policy_store_dir(directory) / "executed.json"


def load_trades(directory: Path | None = None) -> dict[str, ExecutedTrade]:
    raw = read_json(trade_path(directory), {})
    if not isinstance(raw, dict):
        return {}
    trades: dict[str, ExecutedTrade] = {}
    for key, value in raw.items():
        try:
            trades[str(key)] = parse_trade(value)
        except ValueError:
            continue
    return trades


def ingest_trades(
    incoming: Iterable[dict[str, Any]], directory: Path | None = None
) -> dict[str, int]:
    stored = load_trades(directory)
    ingested = unchanged = updated = rejected = 0
    for payload in incoming:
        try:
            trade = parse_trade(payload)
        except ValueError:
            rejected += 1
            continue
        existing = stored.get(trade.trade_id)
        if existing is None:
            stored[trade.trade_id] = trade
            ingested += 1
        elif existing.fingerprint == trade.fingerprint:
            unchanged += 1
        else:
            stored[trade.trade_id] = trade
            updated += 1
    atomic_write(trade_path(directory), {key: value.as_dict() for key, value in stored.items()})
    return {
        "ingested": ingested,
        "unchanged": unchanged,
        "updated": updated,
        "rejected": rejected,
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _stat(scope: str, key: str, rows: list[ExecutedTrade]) -> dict[str, Any]:
    wins = sum(1 for row in rows if row.outcome == "WIN")
    losses = sum(1 for row in rows if row.outcome == "LOSS")
    breakeven = sum(1 for row in rows if row.outcome == "BREAKEVEN")
    scored = wins + losses
    results = [row.realized_r for row in rows if row.realized_r is not None]
    return {
        "scope": scope,
        "key": key,
        "sample": len(rows),
        "wins": wins,
        "losses": losses,
        "breakeven": breakeven,
        "scored": scored,
        "winRate": round(wins / scored, 4) if scored else None,
        "expectancyR": _mean(results),
        "totalR": round(sum(results), 4) if results else None,
    }


def _group(rows: list[ExecutedTrade], scope: str, key_fn) -> list[dict[str, Any]]:
    buckets: dict[str, list[ExecutedTrade]] = {}
    for row in rows:
        key = key_fn(row)
        if not key:
            continue
        buckets.setdefault(key, []).append(row)
    return [_stat(scope, key, bucket) for key, bucket in sorted(buckets.items())]


def summarise_trades(records: Iterable[ExecutedTrade]) -> dict[str, Any]:
    rows = [row for row in records if row.outcome in TRADE_OUTCOMES]
    overall = _stat("overall", "all", rows)
    return {
        "overall": overall,
        "count": len(rows),
        "wins": overall["wins"],
        "losses": overall["losses"],
        "breakeven": overall["breakeven"],
        "winRate": overall["winRate"],
        "expectancyR": overall["expectancyR"],
        "minTradeEvidence": MIN_TRADE_EVIDENCE,
        "byPair": _group(rows, "pair", lambda row: row.pair),
        "byRegime": _group(rows, "regime", lambda row: row.regime),
        "byDirection": _group(rows, "direction", lambda row: row.direction),
        "bySource": {
            source: sum(1 for row in rows if row.source == source)
            for source in TRADE_SOURCES
        },
    }
