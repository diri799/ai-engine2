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

from app.independent.evidence import reliability_grade, wilson_lower
from app.independent.policy import policy_store_dir
from app.independent.store import atomic_write, read_json
from app.independent.thresholds import (
    MIN_EVIDENCE,
    MIN_TRADE_ADAPTATION_EVIDENCE,
    MIN_TRADE_EVIDENCE,
    WEAK_EXPECTANCY_R,
    WEAK_WIN_RATE,
)

TRADE_OUTCOMES = ("WIN", "LOSS", "BREAKEVEN")
TRADE_SOURCES = ("AUTO_TRACKED", "MANUAL", "BROKER_DEMO")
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
    evidence_source: str | None = None
    execution_environment: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = {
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
        if self.evidence_source is not None:
            payload["evidenceSource"] = self.evidence_source
        if self.execution_environment is not None:
            payload["executionEnvironment"] = self.execution_environment
        return payload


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
    evidence_source = _optional_str(payload.get("evidenceSource"))
    execution_environment = _optional_str(payload.get("executionEnvironment"))
    evidence_source = evidence_source.upper() if evidence_source else None
    execution_environment = (
        execution_environment.upper() if execution_environment else None
    )
    if source == "BROKER_DEMO":
        if (
            evidence_source != "BROKER_DEMO_TRADE"
            or execution_environment != "DEMO"
        ):
            raise ValueError(
                "BROKER_DEMO trades require evidenceSource=BROKER_DEMO_TRADE "
                "and executionEnvironment=DEMO"
            )
    elif evidence_source is not None or execution_environment is not None:
        raise ValueError("broker execution provenance is only valid for BROKER_DEMO trades")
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
        evidence_source=evidence_source,
        execution_environment=execution_environment,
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


# ---------------------------------------------------------------------------
# Conservative policy contribution
#
# These functions only ever nominate a *withhold*. They cannot raise or lower a
# floor, cannot unblock a scope, and see verified outcomes only to defer to
# them. A conflict is reported, never resolved in favour of the journal.
# ---------------------------------------------------------------------------

#: Maximum executed-trade insights kept in one report.
MAX_TRADE_INSIGHTS = 12


def _verified_is_strong(verified: dict[str, Any] | None) -> bool:
    if not verified:
        return False
    if int(verified.get("decisive") or 0) < MIN_EVIDENCE:
        return False
    win_rate = verified.get("winRate")
    if win_rate is None:
        return False
    expectancy = verified.get("expectancyR")
    weak = win_rate <= WEAK_WIN_RATE or (
        expectancy is not None and expectancy <= WEAK_EXPECTANCY_R
    )
    return not weak


def _trade_is_weak(stat: dict[str, Any]) -> bool:
    if stat["scored"] < MIN_TRADE_EVIDENCE or stat["winRate"] is None:
        return False
    expectancy = stat["expectancyR"]
    return stat["winRate"] <= WEAK_WIN_RATE or (
        expectancy is not None and expectancy <= WEAK_EXPECTANCY_R
    )


def trade_block_candidates(
    trades: list[ExecutedTrade],
    verified_summary: dict[str, Any],
    current,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    summary = summarise_trades(trades)
    verified_by_pair = {entry["key"]: entry for entry in verified_summary.get("byPair", [])}
    verified_by_regime = {entry["key"]: entry for entry in verified_summary.get("byRegime", [])}

    pairs: list[str] = []
    regimes: list[str] = []
    conflicts: list[dict[str, Any]] = []

    for scope, bucket, existing, verified_map, target in (
        ("pair", "byPair", current.pair_blocks, verified_by_pair, pairs),
        ("regime", "byRegime", current.regime_blocks, verified_by_regime, regimes),
    ):
        for stat in summary.get(bucket, []):
            key = stat["key"]
            if key in existing or not _trade_is_weak(stat):
                continue
            if stat["scored"] < MIN_TRADE_ADAPTATION_EVIDENCE:
                continue
            verified = verified_map.get(key)
            if _verified_is_strong(verified):
                conflicts.append(
                    {
                        "kind": "EVIDENCE_CONFLICT",
                        "scope": scope,
                        "key": key,
                        "source": "EXECUTED_TRADE",
                        "summary": (
                            f"{key}: recorded trades are weak over {stat['scored']} closed "
                            f"trades, but verified outcomes show "
                            f"{verified.get('wins')}W/{verified.get('losses')}L. "
                            "Policy left unchanged."
                        ),
                        "tradeScored": stat["scored"],
                        "tradeWinRate": stat["winRate"],
                        "verifiedDecisive": int(verified.get("decisive") or 0),
                        "verifiedWinRate": verified.get("winRate"),
                    }
                )
                continue
            target.append(key)
    return pairs, regimes, conflicts


def derive_trade_insights(
    trades: list[ExecutedTrade],
    verified_summary: dict[str, Any],
    current,
) -> list[dict[str, Any]]:
    summary = summarise_trades(trades)
    insights: list[dict[str, Any]] = []
    for bucket, scope in (("byPair", "pair"), ("byRegime", "regime")):
        for stat in summary.get(bucket, []):
            if stat["scored"] < MIN_TRADE_EVIDENCE or stat["winRate"] is None:
                continue
            if not _trade_is_weak(stat):
                continue
            summary_text = (
                f"{stat['key']} closed {stat['wins']}W/{stat['losses']}L "
                f"({stat['winRate']:.0%}) across {stat['scored']} recorded trades."
            )
            insights.append(
                {
                    "fingerprint": f"EXECUTED:{scope}:{stat['key']}",
                    "kind": f"EXECUTED_{scope.upper()}_WEAK",
                    "scope": scope,
                    "key": stat["key"],
                    "source": "EXECUTED_TRADE",
                    "summary": summary_text,
                    "description": (
                        f"{summary_text} Based on {stat['scored']} decisive recorded "
                        f"trades out of {stat['sample']} recorded trades. Recorded "
                        "trades are a separate evidence family; they may only "
                        "reinforce a withhold and never change a prediction."
                    ),
                    "evidence": {
                        "sample": stat["sample"],
                        "decisive": stat["scored"],
                        "wins": stat["wins"],
                        "losses": stat["losses"],
                        "breakeven": stat["breakeven"],
                        "entryReached": stat["sample"],
                        "entryNotReached": 0,
                        "expiredAfterEntry": 0,
                        "ambiguous": 0,
                        "winRate": stat["winRate"],
                        "expectancyR": stat["expectancyR"],
                        "profitFactor": None,
                        "periodStart": None,
                        "periodEnd": None,
                    },
                    "confidence": wilson_lower(stat["wins"], stat["scored"]),
                    "reliability": reliability_grade(stat["scored"]),
                    "descriptive": True,
                    "actionable": False,
                    "pair": stat["key"] if scope == "pair" else None,
                    "timeframe": None,
                    "regime": stat["key"] if scope == "regime" else None,
                    "strategy": "journal",
                    "adaptationFingerprint": None,
                    "adaptationStatus": None,
                    "sampleSize": stat["sample"],
                    "decisive": stat["scored"],
                    "winRate": stat["winRate"],
                    "expectancyR": stat["expectancyR"],
                    "evidenceStart": None,
                    "evidenceEnd": None,
                    "severity": abs(stat["expectancyR"] or 0.0) + (1.0 - stat["winRate"]),
                }
            )
    insights.sort(key=lambda item: item["severity"], reverse=True)
    return insights[:MAX_TRADE_INSIGHTS]
