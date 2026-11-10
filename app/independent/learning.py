"""Outcome-driven learning for the independent path.

The learning loop is intentionally narrow and evidence-gated. Verified
outcomes are ingested idempotently by prediction id, summarised by pair,
timeframe, regime, direction and session, and turned into insights only when
a scope has enough decisive results. Adaptations are then derived from the
weak scopes and applied through :mod:`app.independent.policy`, which can only
withhold a scope or raise a threshold.

Nothing here changes a probability, a price or a level, and no candidate model
is promoted. A candidate artifact still has to pass the existing chronological
promotion gates, and the registry refuses to activate independent-family
models at all.

The outcome store lives in the artifact directory. Because it can be rebuilt
from the backend's durable prediction/outcome tables, re-ingestion after a
restart is safe and produces the same report.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.engines.regime_engine import ALL_LABELS as REGIME_LABELS
from app.independent import executed
from app.independent.policy import (
    MAX_BIAS_FLOOR,
    MAX_CONFIDENCE_FLOOR,
    MIN_BIAS_FLOOR,
    MIN_CONFIDENCE_FLOOR,
    IndependentPolicy,
    load_policy,
    policy_store_dir,
    save_policy,
)
from app.independent.evidence import reliability_grade, wilson_lower
from app.independent.store import atomic_write, fingerprint, read_json
from app.independent.thresholds import (
    DRIFT_EXPECTANCY_DROP,
    MIN_ADAPTATION_EVIDENCE,
    MIN_DRIFT_EVIDENCE,
    MIN_EVIDENCE,
    MIN_TRADE_ADAPTATION_EVIDENCE,
    STRONG_EXPECTANCY_R,
    STRONG_WIN_RATE,
    WEAK_EXPECTANCY_R,
    WEAK_WIN_RATE,
)

MAX_INSIGHTS = 12

TERMINAL_STATUSES = (
    "TARGET_REACHED",
    "STOP_REACHED",
    "EXPIRED",
    "INVALIDATED",
    "AMBIGUOUS",
    "ENTRY_NOT_REACHED",
    "EXPIRED_AFTER_ENTRY",
    "DATA_INSUFFICIENT",
)

# A verdict that can decide a win or a loss. Expired-after-entry, ambiguous and
# data-insufficient rows are reported, but never scored as either.
DECISIVE_CLASSES = ("TARGET_REACHED", "STOP_REACHED")

_LOCK = threading.RLock()


@dataclass(frozen=True)
class VerifiedOutcome:
    prediction_id: str
    pair: str
    timeframe: str
    direction: str
    action: str
    regime: str
    session: str | None
    status: str
    realized_r: float | None
    resolved_at: str | None
    entry_reached: bool = True
    evaluation_version: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "predictionId": self.prediction_id,
            "pair": self.pair,
            "timeframe": self.timeframe,
            "direction": self.direction,
            "action": self.action,
            "regime": self.regime,
            "session": self.session,
            "status": self.status,
            "realizedR": self.realized_r,
            "resolvedAt": self.resolved_at,
            "entryReached": self.entry_reached,
            "evaluationVersion": self.evaluation_version,
        }


def parse_outcome(payload: dict[str, Any]) -> VerifiedOutcome:
    """Validate one outcome. Unknown statuses are rejected, not guessed."""
    if not isinstance(payload, dict):
        raise ValueError("outcome must be an object")
    prediction_id = str(payload.get("predictionId") or "").strip()
    if not prediction_id:
        raise ValueError("predictionId is required")
    status = str(payload.get("status") or "").strip().upper()
    if status not in TERMINAL_STATUSES:
        raise ValueError(f"unsupported outcome status {status!r}")
    direction = str(payload.get("direction") or "NONE").strip().upper()
    if direction not in {"BUY", "SELL", "NONE"}:
        raise ValueError(f"unsupported direction {direction!r}")
    action = str(payload.get("action") or "NO_TRADE").strip().upper()
    if action not in {"BUY", "SELL", "NO_TRADE", "WAIT"}:
        raise ValueError(f"unsupported action {action!r}")
    raw_r = payload.get("realizedR")
    realized: float | None
    if raw_r is None:
        realized = None
    else:
        try:
            realized = float(raw_r)
        except (TypeError, ValueError) as error:
            raise ValueError("realizedR must be numeric or null") from error
        if not math.isfinite(realized):
            raise ValueError("realizedR must be finite")
    session = payload.get("session")
    raw_version = payload.get("evaluationVersion")
    evaluation_version = str(raw_version).strip() if raw_version else None
    raw_entry = payload.get("entryReached")
    if raw_entry is None:
        # Only a verdict that cannot exist without a fill is assumed to be filled.
        entry_reached = status in {"TARGET_REACHED", "STOP_REACHED", "EXPIRED_AFTER_ENTRY"}
    elif isinstance(raw_entry, bool):
        entry_reached = raw_entry
    else:
        raise ValueError("entryReached must be a boolean or null")
    return VerifiedOutcome(
        prediction_id=prediction_id,
        pair=str(payload.get("pair") or "").strip().upper(),
        timeframe=str(payload.get("timeframe") or "").strip(),
        direction=direction,
        action=action,
        regime=str(payload.get("regime") or "unknown").strip(),
        session=str(session).strip() if session else None,
        status=status,
        realized_r=realized,
        resolved_at=str(payload.get("resolvedAt")) if payload.get("resolvedAt") else None,
        entry_reached=entry_reached,
        evaluation_version=evaluation_version,
    )


ENTERED_CLASSES = (
    "TARGET_REACHED",
    "STOP_REACHED",
    "EXPIRED_AFTER_ENTRY",
    "AMBIGUOUS",
)

UNKNOWN_REGIME = "unknown"
_KNOWN_REGIMES = frozenset(REGIME_LABELS)


def _normalise_regime(value: str | None) -> str:
    """Stable regime bucket key; empty labels are grouped under unknown."""
    label = (value or "").strip().lower()
    return label or UNKNOWN_REGIME


@dataclass(frozen=True)
class ScopeStat:
    scope: str
    key: str
    sample: int
    actionable: int
    decisive: int
    wins: int
    losses: int
    win_rate: float | None
    expectancy_r: float | None
    total_r: float | None
    entry_reached: int = 0
    entry_not_reached: int = 0
    invalidated: int = 0
    expired_after_entry: int = 0
    ambiguous: int = 0
    data_insufficient: int = 0
    median_r: float | None = None
    profit_factor: float | None = None
    period_start: str | None = None
    period_end: str | None = None
    insufficient: bool = True
    min_sample: int = MIN_EVIDENCE
    #: Only set for regime buckets: False when the label is outside the taxonomy.
    recognised: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "key": self.key,
            "recognised": self.recognised,
            "sample": self.sample,
            "actionable": self.actionable,
            "decisive": self.decisive,
            "wins": self.wins,
            "losses": self.losses,
            "entryReached": self.entry_reached,
            "entryNotReached": self.entry_not_reached,
            "invalidated": self.invalidated,
            "expiredAfterEntry": self.expired_after_entry,
            "ambiguous": self.ambiguous,
            "dataInsufficient": self.data_insufficient,
            "winRate": self.win_rate,
            "expectancyR": self.expectancy_r,
            "medianR": self.median_r,
            "totalR": self.total_r,
            "profitFactor": self.profit_factor,
            "periodStart": self.period_start,
            "periodEnd": self.period_end,
            "insufficient": self.insufficient,
            "minSample": self.min_sample,
        }

    @classmethod
    def from_dict(cls, entry: dict[str, Any]) -> "ScopeStat":
        wins = int(entry["wins"])
        losses = int(entry["losses"])
        # Summaries stored before the canonical taxonomy carried the same
        # information under loss* keys. Read them without rewriting history.
        expired = int(entry.get("expiredAfterEntry", entry.get("lossExpired", 0)))
        ambiguous = int(entry.get("ambiguous", entry.get("lossAmbiguous", 0)))
        return cls(
            scope=str(entry["scope"]),
            key=str(entry["key"]),
            sample=int(entry["sample"]),
            actionable=int(entry["actionable"]),
            decisive=int(entry.get("decisive", entry.get("scored", wins + losses))),
            wins=wins,
            losses=losses,
            win_rate=entry.get("winRate"),
            expectancy_r=entry.get("expectancyR"),
            total_r=entry.get("totalR"),
            entry_reached=int(
                entry.get("entryReached", wins + losses + expired + ambiguous)
            ),
            entry_not_reached=int(
                entry.get("entryNotReached", entry.get("notFilled", 0))
            ),
            invalidated=int(entry.get("invalidated", 0)),
            expired_after_entry=expired,
            ambiguous=ambiguous,
            data_insufficient=int(entry.get("dataInsufficient", 0)),
            median_r=entry.get("medianR"),
            profit_factor=entry.get("profitFactor"),
            period_start=entry.get("periodStart"),
            period_end=entry.get("periodEnd"),
            insufficient=bool(entry.get("insufficient", True)),
            min_sample=int(entry.get("minSample", MIN_EVIDENCE)),
            recognised=(
                entry["recognised"]
                if isinstance(entry.get("recognised"), bool)
                else None
            ),
        )


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def is_win(row: VerifiedOutcome) -> bool:
    return outcome_class(row) == "TARGET_REACHED"


def is_loss(row: VerifiedOutcome) -> bool:
    return outcome_class(row) == "STOP_REACHED"


def outcome_class(row: VerifiedOutcome) -> str | None:
    """Mirror of the backend's canonical outcome classifier.

    A barrier verdict is only decisive when a fill is recorded; otherwise the
    row is data-insufficient, never a win or a loss. Legacy ``EXPIRED`` rows are
    read by their entry flag. Decisions that were never trades return ``None``.
    """
    if row.action not in {"BUY", "SELL"}:
        return None
    status = row.status
    if status in DECISIVE_CLASSES:
        return status if row.entry_reached else "DATA_INSUFFICIENT"
    if status == "ENTRY_NOT_REACHED":
        return "ENTRY_NOT_REACHED"
    if status == "INVALIDATED":
        return "INVALIDATED"
    if status == "EXPIRED_AFTER_ENTRY":
        return "EXPIRED_AFTER_ENTRY" if row.entry_reached else "ENTRY_NOT_REACHED"
    if status == "DATA_INSUFFICIENT":
        return "DATA_INSUFFICIENT"
    if status in {"EXPIRED", "AMBIGUOUS"}:
        if row.entry_reached:
            return "EXPIRED_AFTER_ENTRY" if status == "EXPIRED" else "AMBIGUOUS"
        return "ENTRY_NOT_REACHED"
    return "DATA_INSUFFICIENT"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return round(ordered[middle], 4)
    return round((ordered[middle - 1] + ordered[middle]) / 2, 4)


def _stat(scope: str, key: str, rows: list[VerifiedOutcome]) -> ScopeStat:
    classes = [outcome_class(row) for row in rows]
    wins = sum(1 for cls in classes if cls == "TARGET_REACHED")
    losses = sum(1 for cls in classes if cls == "STOP_REACHED")
    # Only target and stop after a valid entry decide a win or a loss. Entered
    # expiries and ambiguous barriers are reported separately, never scored.
    scored = wins + losses
    decisive_rows = sorted(
        (
            row
            for row, cls in zip(rows, classes)
            if cls in DECISIVE_CLASSES and row.realized_r is not None
        ),
        key=lambda row: row.resolved_at or "",
    )
    results = [row.realized_r for row in decisive_rows if row.realized_r is not None]
    positive = sum(value for value in results if value > 0)
    negative = sum(value for value in results if value < 0)
    stamps = sorted(row.resolved_at for row in rows if row.resolved_at)
    return ScopeStat(
        scope=scope,
        key=key,
        sample=len(rows),
        actionable=sum(1 for row in rows if row.action not in {"NO_TRADE", "WAIT"}),
        decisive=scored,
        wins=wins,
        losses=losses,
        win_rate=round(wins / scored, 4) if scored else None,
        expectancy_r=_mean(results),
        median_r=_median(results),
        total_r=round(sum(results), 4) if results else None,
        profit_factor=round(positive / abs(negative), 4) if negative < 0 else None,
        entry_reached=sum(1 for cls in classes if cls in ENTERED_CLASSES),
        entry_not_reached=sum(1 for cls in classes if cls == "ENTRY_NOT_REACHED"),
        invalidated=sum(1 for cls in classes if cls == "INVALIDATED"),
        expired_after_entry=sum(
            1 for cls in classes if cls == "EXPIRED_AFTER_ENTRY"
        ),
        ambiguous=sum(1 for cls in classes if cls == "AMBIGUOUS"),
        data_insufficient=sum(1 for cls in classes if cls == "DATA_INSUFFICIENT"),
        period_start=stamps[0] if stamps else None,
        period_end=stamps[-1] if stamps else None,
        insufficient=scored < MIN_EVIDENCE,
        min_sample=MIN_EVIDENCE,
        recognised=(key in _KNOWN_REGIMES) if scope == "regime" else None,
    )


def _group(rows: Iterable[VerifiedOutcome], scope: str, key_fn) -> list[ScopeStat]:
    buckets: dict[str, list[VerifiedOutcome]] = {}
    for row in rows:
        key = key_fn(row)
        if not key:
            continue
        buckets.setdefault(key, []).append(row)
    return [_stat(scope, key, bucket) for key, bucket in sorted(buckets.items())]


def summarise(records: Iterable[VerifiedOutcome]) -> dict[str, Any]:
    rows = [row for row in records if row.status in TERMINAL_STATUSES]
    actionable = [row for row in rows if row.action not in {"NO_TRADE", "WAIT"}]
    return {
        "overall": _stat("overall", "all", rows).as_dict(),
        "byPair": [stat.as_dict() for stat in _group(rows, "pair", lambda row: row.pair)],
        "byTimeframe": [
            stat.as_dict() for stat in _group(rows, "timeframe", lambda row: row.timeframe)
        ],
        "byRegime": [
            stat.as_dict()
            for stat in _group(
                rows, "regime", lambda row: _normalise_regime(row.regime)
            )
        ],
        "byDirection": [
            stat.as_dict()
            for stat in _group(
                actionable,
                "direction",
                lambda row: row.direction if row.direction in {"BUY", "SELL"} else None,
            )
        ],
        "bySession": [
            stat.as_dict()
            for stat in _group(
                actionable, "session", lambda row: row.session or "unknown"
            )
        ],
        "declined": sum(1 for row in rows if row.action in {"NO_TRADE", "WAIT"}),
        "outcomeCount": len(rows),
    }


def _evidence_window(rows: list[VerifiedOutcome]) -> tuple[str | None, str | None]:
    stamps = sorted(row.resolved_at for row in rows if row.resolved_at)
    if not stamps:
        return None, None
    return stamps[0], stamps[-1]


def _dimensions(scope: str, key: str) -> dict[str, str | None]:
    return {
        "pair": key if scope == "pair" else None,
        "timeframe": key if scope == "timeframe" else None,
        "regime": key if scope == "regime" else None,
        "strategy": "independent",
    }


def _insight(
    *,
    kind: str,
    scope: str,
    key: str,
    summary: str,
    stat: ScopeStat,
    rows: list[VerifiedOutcome],
    severity: float,
    actionable: bool = False,
) -> dict[str, Any]:
    start, end = _evidence_window(rows)
    period_start = stat.period_start or start
    period_end = stat.period_end or end
    describable = (
        f"Between {period_start} and {period_end}."
        if period_start or period_end
        else "No evidence period is recorded."
    )
    return {
        "fingerprint": fingerprint(kind, scope, key),
        "kind": kind,
        "scope": scope,
        "key": key,
        "summary": summary,
        "description": (
            f"{summary} Based on {stat.decisive} decisive outcomes out of "
            f"{stat.sample} recorded predictions. {describable}"
        ),
        "evidence": {
            "sample": stat.sample,
            "decisive": stat.decisive,
            "wins": stat.wins,
            "losses": stat.losses,
            "entryReached": stat.entry_reached,
            "entryNotReached": stat.entry_not_reached,
            "expiredAfterEntry": stat.expired_after_entry,
            "ambiguous": stat.ambiguous,
            "winRate": stat.win_rate,
            "expectancyR": stat.expectancy_r,
            "profitFactor": stat.profit_factor,
            "periodStart": period_start,
            "periodEnd": period_end,
        },
        "confidence": wilson_lower(stat.wins, stat.decisive),
        "reliability": reliability_grade(stat.decisive),
        "descriptive": not actionable,
        "actionable": actionable,
        **_dimensions(scope, key),
        "adaptationFingerprint": None,
        "adaptationStatus": None,
        "sampleSize": stat.sample,
        "decisive": stat.decisive,
        "winRate": stat.win_rate,
        "expectancyR": stat.expectancy_r,
        "evidenceStart": start,
        "evidenceEnd": end,
        "severity": round(severity, 4),
    }


def _scope_rows(rows: list[VerifiedOutcome], scope: str, key: str) -> list[VerifiedOutcome]:
    selectors = {
        "pair": lambda row: row.pair,
        "timeframe": lambda row: row.timeframe,
        "regime": lambda row: row.regime,
        "session": lambda row: row.session or "unknown",
        "direction": lambda row: row.direction,
    }
    selector = selectors[scope]
    return [row for row in rows if selector(row) == key]


def _is_weak(stat: ScopeStat) -> bool:
    if stat.decisive < MIN_EVIDENCE or stat.win_rate is None:
        return False
    expectancy = stat.expectancy_r
    return stat.win_rate <= WEAK_WIN_RATE or (
        expectancy is not None and expectancy <= WEAK_EXPECTANCY_R
    )


def _is_strong(stat: ScopeStat) -> bool:
    if stat.decisive < MIN_EVIDENCE or stat.win_rate is None:
        return False
    expectancy = stat.expectancy_r
    return stat.win_rate >= STRONG_WIN_RATE and (
        expectancy is not None and expectancy >= STRONG_EXPECTANCY_R
    )


def _drift_insight(rows: list[VerifiedOutcome]) -> dict[str, Any] | None:
    resolved = [row for row in rows if row.realized_r is not None and row.resolved_at]
    resolved.sort(key=lambda row: row.resolved_at or "")
    decisive = [row for row in resolved if is_win(row) or is_loss(row)]
    if len(decisive) < MIN_DRIFT_EVIDENCE:
        return None
    recent_size = max(10, len(decisive) // 3)
    recent = decisive[-recent_size:]
    prior = decisive[:-recent_size]
    if len(prior) < MIN_EVIDENCE:
        return None
    recent_r = _mean([row.realized_r for row in recent if row.realized_r is not None])
    prior_r = _mean([row.realized_r for row in prior if row.realized_r is not None])
    if recent_r is None or prior_r is None:
        return None
    if recent_r > prior_r - DRIFT_EXPECTANCY_DROP or recent_r >= 0:
        return None
    start, end = _evidence_window(recent)
    total = len(recent) + len(prior)
    wins = sum(1 for row in decisive if is_win(row))
    losses = sum(1 for row in decisive if is_loss(row))
    summary = (
        f"Expectancy over the last {len(recent)} decisive outcomes is {recent_r:+.2f}R, "
        f"against {prior_r:+.2f}R over the prior {len(prior)}. Performance is deteriorating."
    )
    return {
        "fingerprint": fingerprint("PERFORMANCE_DRIFT", "overall", "all", round(recent_r, 2)),
        "kind": "PERFORMANCE_DRIFT",
        "scope": "overall",
        "key": "all",
        "summary": summary,
        "description": (
            f"{summary} The comparison is descriptive; it does not by itself change policy."
        ),
        "evidence": {
            "sample": total,
            "decisive": total,
            "wins": wins,
            "losses": losses,
            "entryReached": total,
            "entryNotReached": 0,
            "expiredAfterEntry": 0,
            "ambiguous": 0,
            "winRate": None,
            "expectancyR": recent_r,
            "profitFactor": None,
            "periodStart": start,
            "periodEnd": end,
            "recentDecisive": len(recent),
            "priorDecisive": len(prior),
            "priorExpectancyR": round(prior_r, 4),
        },
        "confidence": None,
        "reliability": reliability_grade(total),
        "descriptive": True,
        "actionable": False,
        **_dimensions("overall", "all"),
        "adaptationFingerprint": None,
        "adaptationStatus": None,
        "sampleSize": total,
        "decisive": total,
        "winRate": None,
        "expectancyR": recent_r,
        "evidenceStart": start,
        "evidenceEnd": end,
        "severity": round(abs(prior_r - recent_r), 4),
    }


def derive_insights(records: Iterable[VerifiedOutcome]) -> list[dict[str, Any]]:
    rows = [row for row in records if row.status in TERMINAL_STATUSES]
    summary = summarise(rows)
    overall = ScopeStat.from_dict(summary["overall"])
    if overall.decisive < MIN_EVIDENCE:
        return [
            _insight(
                kind="INSUFFICIENT_EVIDENCE",
                scope="overall",
                key="all",
                summary=(
                    f"Only {overall.decisive} decisive outcomes are recorded. "
                    f"{MIN_EVIDENCE} are required before strengths or weaknesses are reported."
                ),
                stat=overall,
                rows=rows,
                severity=0.0,
            )
        ]

    insights: list[dict[str, Any]] = []
    for scope, bucket_key in (
        ("pair", "byPair"),
        ("timeframe", "byTimeframe"),
        ("regime", "byRegime"),
        ("session", "bySession"),
    ):
        for entry in summary[bucket_key]:
            stat = ScopeStat.from_dict(entry)
            scope_rows = _scope_rows(rows, scope, stat.key)
            if _is_weak(stat):
                insights.append(
                    _insight(
                        kind=f"{scope.upper()}_WEAK",
                        scope=scope,
                        key=stat.key,
                        summary=(
                            f"{stat.key} has {stat.wins}W/{stat.losses}L "
                            f"({stat.win_rate:.0%} of {stat.decisive} decisive outcomes) "
                            f"with expectancy {stat.expectancy_r:+.2f}R."
                        )
                        if stat.win_rate is not None and stat.expectancy_r is not None
                        else f"{stat.key} shows weak measured results.",
                        stat=stat,
                        rows=scope_rows,
                        severity=abs(stat.expectancy_r or 0.0)
                        + (1.0 - (stat.win_rate or 0.0)),
                        actionable=(
                            scope in {"pair", "regime"}
                            and stat.decisive >= MIN_ADAPTATION_EVIDENCE
                        ),
                    )
                )
            elif _is_strong(stat):
                insights.append(
                    _insight(
                        kind=f"{scope.upper()}_STRONG",
                        scope=scope,
                        key=stat.key,
                        summary=(
                            f"{stat.key} has {stat.wins}W/{stat.losses}L "
                            f"({stat.win_rate:.0%} of {stat.decisive} decisive outcomes) "
                            f"with expectancy {stat.expectancy_r:+.2f}R."
                        )
                        if stat.win_rate is not None and stat.expectancy_r is not None
                        else f"{stat.key} shows measured strength.",
                        stat=stat,
                        rows=scope_rows,
                        severity=(stat.expectancy_r or 0.0) + (stat.win_rate or 0.0),
                    )
                )

    by_direction = {entry["key"]: ScopeStat.from_dict(entry) for entry in summary["byDirection"]}
    buy = by_direction.get("BUY")
    sell = by_direction.get("SELL")
    if (
        buy is not None
        and sell is not None
        and buy.decisive >= MIN_EVIDENCE
        and sell.decisive >= MIN_EVIDENCE
        and buy.win_rate is not None
        and sell.win_rate is not None
        and abs(buy.win_rate - sell.win_rate) >= 0.20
    ):
        stronger, weaker = (buy, sell) if buy.win_rate >= sell.win_rate else (sell, buy)
        insights.append(
            _insight(
                kind="DIRECTION_DIFFERENCE",
                scope="direction",
                key=stronger.key,
                summary=(
                    f"{stronger.key} decisions win {stronger.win_rate:.0%} of "
                    f"{stronger.decisive} decisive outcomes, while {weaker.key} wins "
                    f"{weaker.win_rate:.0%} of {weaker.decisive}."
                ),
                stat=stronger,
                rows=_scope_rows(rows, "direction", stronger.key),
                severity=abs(stronger.win_rate - weaker.win_rate),
            )
        )

    drift = _drift_insight(rows)
    if drift is not None:
        insights.append(drift)

    if not insights:
        insights.append(
            _insight(
                kind="NO_EDGE_FOUND",
                scope="overall",
                key="all",
                summary=(
                    f"{overall.decisive} decisive outcomes are recorded. No scope "
                    "passes the evidence bars for a strength or a weakness yet."
                ),
                stat=overall,
                rows=rows,
                severity=0.0,
            )
        )

    insights.sort(key=lambda item: item["severity"], reverse=True)
    return insights[:MAX_INSIGHTS]


def next_policy(
    records: Iterable[VerifiedOutcome],
    current: IndependentPolicy,
    trades: Iterable[executed.ExecutedTrade] = (),
) -> tuple[IndependentPolicy, list[dict[str, Any]]]:
    """Derive the next policy. Every field is monotonic: values never loosen."""
    rows = [row for row in records if row.status in TERMINAL_STATUSES]
    summary = summarise(rows)
    overall = ScopeStat.from_dict(summary["overall"])

    new_pairs = list(current.pair_blocks)
    new_regimes = list(current.regime_blocks)
    adaptations: list[dict[str, Any]] = []

    for entry in summary["byPair"]:
        stat = ScopeStat.from_dict(entry)
        if stat.key in new_pairs or not _is_weak(stat):
            continue
        if stat.decisive >= MIN_ADAPTATION_EVIDENCE:
            new_pairs.append(stat.key)
            adaptations.append(
                _adaptation(
                    kind="BLOCK_PAIR",
                    scope="pair",
                    key=stat.key,
                    from_value="allowed",
                    to_value="withheld",
                    stat=stat,
                )
            )

    for entry in summary["byRegime"]:
        stat = ScopeStat.from_dict(entry)
        if stat.key in new_regimes or not _is_weak(stat):
            continue
        if stat.decisive >= MIN_ADAPTATION_EVIDENCE:
            new_regimes.append(stat.key)
            adaptations.append(
                _adaptation(
                    kind="BLOCK_REGIME",
                    scope="regime",
                    key=stat.key,
                    from_value="allowed",
                    to_value="withheld",
                    stat=stat,
                )
            )

    trade_records = list(trades)
    trade_summary = executed.summarise_trades(trade_records)
    trade_scores = {
        (entry_scope, entry["key"]): entry["scored"]
        for entry_scope, bucket in (("pair", "byPair"), ("regime", "byRegime"))
        for entry in trade_summary.get(bucket, [])
    }
    trade_pairs, trade_regimes, _conflicts = executed.trade_block_candidates(
        trade_records, summary, current
    )
    for key in trade_pairs:
        if key in new_pairs:
            continue
        new_pairs.append(key)
        adaptations.append(
            {
                "fingerprint": fingerprint("BLOCK_PAIR", "pair", key, "journal"),
                "kind": "BLOCK_PAIR",
                "scope": "pair",
                "key": key,
                "fromValue": "allowed",
                "toValue": "withheld",
                "sampleSize": trade_scores.get(("pair", key), 0),
                "decisive": trade_scores.get(("pair", key), 0),
                "winRate": None,
                "expectancyR": None,
                "reason": (
                    f"{key} produced weak results across journal trades; "
                    "verified evidence was insufficient to contradict them."
                ),
                "source": "EXECUTED_TRADE",
            }
        )
    for key in trade_regimes:
        if key in new_regimes:
            continue
        new_regimes.append(key)
        adaptations.append(
            {
                "fingerprint": fingerprint("BLOCK_REGIME", "regime", key, "journal"),
                "kind": "BLOCK_REGIME",
                "scope": "regime",
                "key": key,
                "fromValue": "allowed",
                "toValue": "withheld",
                "sampleSize": trade_scores.get(("regime", key), 0),
                "decisive": trade_scores.get(("regime", key), 0),
                "winRate": None,
                "expectancyR": None,
                "reason": (
                    f"{key} produced weak results across journal trades; "
                    "verified evidence was insufficient to contradict them."
                ),
                "source": "EXECUTED_TRADE",
            }
        )

    target_bias = current.min_bias
    target_confidence = current.min_confidence
    if (
        overall.decisive >= 2 * MIN_EVIDENCE
        and overall.expectancy_r is not None
        and overall.expectancy_r <= WEAK_EXPECTANCY_R
    ):
        steps = overall.decisive // (2 * MIN_EVIDENCE)
        target_bias = max(
            current.min_bias,
            min(MAX_BIAS_FLOOR, MIN_BIAS_FLOOR + 0.05 * steps),
        )
        target_confidence = max(
            current.min_confidence,
            min(MAX_CONFIDENCE_FLOOR, MIN_CONFIDENCE_FLOOR + 0.05 * steps),
        )
    if (target_bias, target_confidence) != (current.min_bias, current.min_confidence):
        adaptations.append(
            {
                "fingerprint": fingerprint(
                    "RAISE_FLOORS",
                    "overall",
                    "all",
                    round(target_bias, 4),
                    round(target_confidence, 4),
                ),
                "kind": "RAISE_FLOORS",
                "scope": "overall",
                "key": "all",
                "fromValue": f"{current.min_bias:.2f}/{current.min_confidence:.2f}",
                "toValue": f"{target_bias:.2f}/{target_confidence:.2f}",
                "sampleSize": overall.sample,
                "decisive": overall.decisive,
                "expectancyR": overall.expectancy_r,
                "winRate": overall.win_rate,
                "reason": (
                    f"{overall.decisive} decisive outcomes show expectancy "
                    f"{overall.expectancy_r:+.2f}R, so new entries require stronger evidence."
                ),
            }
        )

    policy = IndependentPolicy(
        version=current.version,
        pair_blocks=tuple(new_pairs),
        regime_blocks=tuple(new_regimes),
        min_bias=target_bias,
        min_confidence=target_confidence,
        derived_from=(
            max(overall.decisive, current.derived_from)
            if adaptations
            else current.derived_from
        ),
    )
    return policy, adaptations


def _adaptation(
    *,
    kind: str,
    scope: str,
    key: str,
    from_value: str,
    to_value: str,
    stat: ScopeStat,
) -> dict[str, Any]:
    win_rate = f"{stat.win_rate:.0%}" if stat.win_rate is not None else "unknown"
    expectancy = f"{stat.expectancy_r:+.2f}R" if stat.expectancy_r is not None else "unknown"
    return {
        "fingerprint": fingerprint(kind, scope, key, to_value),
        "kind": kind,
        "scope": scope,
        "key": key,
        "fromValue": from_value,
        "toValue": to_value,
        "sampleSize": stat.sample,
        "decisive": stat.decisive,
        "winRate": stat.win_rate,
        "expectancyR": stat.expectancy_r,
        "reason": (
            f"{key} produced {stat.wins}W/{stat.losses}L ({win_rate}) with expectancy "
            f"{expectancy} over {stat.decisive} decisive outcomes."
        ),
    }


# ---------------------------------------------------------------------------
# Persistent store
# ---------------------------------------------------------------------------


def outcomes_path(directory: Path | None = None) -> Path:
    return policy_store_dir(directory) / "outcomes.json"


def learning_path(directory: Path | None = None) -> Path:
    return policy_store_dir(directory) / "learning.json"


def adaptations_path(directory: Path | None = None) -> Path:
    return policy_store_dir(directory) / "adaptations.json"


def load_outcomes(directory: Path | None = None) -> dict[str, VerifiedOutcome]:
    raw = read_json(outcomes_path(directory), {})
    if not isinstance(raw, dict):
        return {}
    outcomes: dict[str, VerifiedOutcome] = {}
    for key, value in raw.items():
        try:
            outcomes[str(key)] = parse_outcome(value)
        except ValueError:
            continue
    return outcomes


def load_history(limit: int = 50, directory: Path | None = None) -> list[dict[str, Any]]:
    raw = read_json(adaptations_path(directory), [])
    if not isinstance(raw, list):
        return []
    return list(reversed(raw))[: max(0, limit)]


def load_report(directory: Path | None = None) -> dict[str, Any]:
    raw = read_json(learning_path(directory), {})
    return raw if isinstance(raw, dict) else {}


def _utc_now(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).isoformat()


ADAPTATION_FOR_INSIGHT = {
    "PAIR_WEAK": "BLOCK_PAIR",
    "REGIME_WEAK": "BLOCK_REGIME",
}


def _link_adaptations(
    insights: list[dict[str, Any]],
    history: list[dict[str, Any]],
    applied: set[str],
) -> None:
    """Attach the adaptation a weak-scope insight produced, if any exists.

    Only weak pair and regime insights have a policy lever today. Every other
    insight stays descriptive with no adaptation link instead of pretending a
    change was made.
    """
    for insight in insights:
        kind = ADAPTATION_FOR_INSIGHT.get(insight.get("kind"))
        if kind is None:
            continue
        for item in reversed(history):
            if not isinstance(item, dict):
                continue
            if (
                item.get("kind") == kind
                and item.get("scope") == insight.get("scope")
                and item.get("key") == insight.get("key")
            ):
                fingerprint_value = item.get("fingerprint")
                insight["adaptationFingerprint"] = fingerprint_value
                insight["adaptationStatus"] = (
                    "APPLIED" if fingerprint_value in applied else "ALREADY_APPLIED"
                )
                break


def ingest(
    incoming: Iterable[dict[str, Any]],
    *,
    trades: Iterable[dict[str, Any]] = (),
    now: datetime | None = None,
    directory: Path | None = None,
) -> dict[str, Any]:
    """Merge verified outcomes idempotently, then recompute learning state.

    A repeated payload for the same prediction changes nothing. A stored
    terminal outcome may have its ``entryReached`` corrected, because rows
    written before that field existed carry a status-derived default. A
    terminal verdict is otherwise only replaced when the payload carries the
    evaluator version that produced it: the backend records an auditable
    correction before re-sending, so mirrored rows follow the durable record
    instead of silently keeping a superseded verdict. Any other difference is
    counted as a conflict and the original record is kept.
    """
    with _LOCK:
        stored = load_outcomes(directory)
        accepted = 0
        unchanged = 0
        conflicts = 0
        rejected = 0
        for payload in incoming:
            try:
                outcome = parse_outcome(payload)
            except ValueError:
                rejected += 1
                continue
            existing = stored.get(outcome.prediction_id)
            if existing is None:
                stored[outcome.prediction_id] = outcome
                accepted += 1
                continue
            same_classification = (
                existing.status == outcome.status
                and existing.realized_r == outcome.realized_r
                and existing.entry_reached == outcome.entry_reached
            )
            if same_classification:
                unchanged += 1
                continue
            if existing.status in TERMINAL_STATUSES:
                if (
                    existing.status == outcome.status
                    and existing.realized_r == outcome.realized_r
                ):
                    # A pre-change row carries a status-derived entry_reached
                    # default. Permit that one field to be corrected.
                    stored[outcome.prediction_id] = outcome
                    accepted += 1
                    continue
                if outcome.evaluation_version:
                    stored[outcome.prediction_id] = outcome
                    accepted += 1
                    continue
                conflicts += 1
                unchanged += 1
                continue
            stored[outcome.prediction_id] = outcome
            accepted += 1

        atomic_write(
            outcomes_path(directory),
            {key: value.as_dict() for key, value in stored.items()},
        )

        trade_result = executed.ingest_trades(list(trades), directory)
        trade_records = list(executed.load_trades(directory).values())

        records = list(stored.values())
        summary = summarise(records)
        insights = derive_insights(records)
        current = load_policy(directory)
        trade_insights = executed.derive_trade_insights(trade_records, summary, current)
        policy, adaptations = next_policy(records, current, trades=trade_records)
        timestamp = _utc_now(now)

        history = read_json(adaptations_path(directory), [])
        if not isinstance(history, list):
            history = []
        known = {item.get("fingerprint") for item in history if isinstance(item, dict)}
        applied: list[dict[str, Any]] = []
        for adaptation in adaptations:
            if adaptation["fingerprint"] in known:
                continue
            applied.append({**adaptation, "status": "APPLIED", "appliedAt": timestamp})
            history.append(applied[-1])
            known.add(adaptation["fingerprint"])

        if applied:
            policy = IndependentPolicy(
                version=f"policy-{timestamp[:10]}-{len(history)}",
                pair_blocks=policy.pair_blocks,
                regime_blocks=policy.regime_blocks,
                min_bias=policy.min_bias,
                min_confidence=policy.min_confidence,
                derived_from=policy.derived_from,
            )
            save_policy(policy, directory)
            atomic_write(adaptations_path(directory), history)

        _link_adaptations(
            insights,
            history,
            {item["fingerprint"] for item in applied},
        )

        report = {
            "generatedAt": timestamp,
            "minEvidence": MIN_EVIDENCE,
            "minAdaptationEvidence": MIN_ADAPTATION_EVIDENCE,
            "outcomeCount": overall_count(records),
            "summary": summary,
            "insights": insights,
            "adaptations": [
                {**adaptation, "status": "APPLIED"}
                if adaptation["fingerprint"] in {item["fingerprint"] for item in applied}
                else {**adaptation, "status": "ALREADY_APPLIED"}
                for adaptation in adaptations
            ],
            "executed": {
                **executed.summarise_trades(trade_records),
                "insights": trade_insights,
                "conflicts": executed.trade_block_candidates(
                    trade_records, summary, current
                )[2],
                "executedCount": len(trade_records),
                "minTradeAdaptationEvidence": MIN_TRADE_ADAPTATION_EVIDENCE,
            },
            "executedCount": len(trade_records),
            "policy": policy.as_dict(),
        }
        atomic_write(learning_path(directory), report)
        return {
            "ingested": accepted,
            "unchanged": unchanged,
            "conflicts": conflicts,
            "rejected": rejected,
            "applied": len(applied),
            "report": report,
            "tradesIngested": trade_result["ingested"],
            "tradesUnchanged": trade_result["unchanged"],
            "tradesUpdated": trade_result["updated"],
            "tradesRejected": trade_result["rejected"],
        }


def overall_count(records: Iterable[VerifiedOutcome]) -> int:
    return sum(1 for row in records if row.status in TERMINAL_STATUSES)
