from __future__ import annotations

from pathlib import Path

import pytest

from app.independent import executed, learning
from app.independent.policy import DEFAULT_POLICY
from app.independent.thresholds import MIN_TRADE_ADAPTATION_EVIDENCE
from app.independent.thresholds import MIN_TRADE_EVIDENCE as MIN_TRADE_EVIDENCE_FOR_INSIGHT


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return tmp_path / "independent"


def _trade(index: int, *, pair: str = "EUR/USD", outcome: str = "LOSS", source: str = "MANUAL"):
    return executed.parse_trade(
        {
            "tradeId": f"t-{index}",
            "predictionId": None,
            "signalId": None,
            "source": source,
            "pair": pair,
            "direction": "BUY",
            "regime": None,
            "timeframe": None,
            "outcome": outcome,
            "outcomeStatus": None,
            "realizedR": 1.0 if outcome == "WIN" else -1.0,
            "openedAt": "2026-01-01T00:00:00+00:00",
            "closedAt": "2026-01-01T01:00:00+00:00",
            "fingerprint": f"fp-{index}-{outcome}",
        }
    )


def _regime_trade(index: int, *, regime: str = "trending_up", outcome: str = "LOSS"):
    return executed.parse_trade(
        {
            "tradeId": f"r-{index}",
            "predictionId": None,
            "signalId": None,
            "source": "MANUAL",
            "pair": f"PAIR{index}/USD",
            "direction": "BUY",
            "regime": regime,
            "timeframe": None,
            "outcome": outcome,
            "outcomeStatus": None,
            "realizedR": 1.0 if outcome == "WIN" else -1.0,
            "openedAt": "2026-01-01T00:00:00+00:00",
            "closedAt": "2026-01-01T01:00:00+00:00",
            "fingerprint": f"rfp-{index}-{regime}-{outcome}",
        }
    )


def _verified_summary(wins: int, losses: int, pair: str = "EUR/USD"):
    return {
        "byPair": [
            {
                "scope": "pair",
                "key": pair,
                "sample": wins + losses,
                "actionable": wins + losses,
                "decisive": wins + losses,
                "wins": wins,
                "losses": losses,
                "winRate": wins / (wins + losses) if wins + losses else None,
                "expectancyR": 1.0 if wins else -1.0,
                "totalR": 0.0,
            }
        ],
        "byRegime": [],
    }


def test_below_the_trade_gate_nothing_changes():
    trades = [_trade(i) for i in range(MIN_TRADE_ADAPTATION_EVIDENCE - 1)]
    pairs, regimes, conflicts = executed.trade_block_candidates(
        trades, _verified_summary(0, 0), DEFAULT_POLICY
    )
    assert (pairs, regimes, conflicts) == ([], [], [])


def test_weak_trades_without_verified_evidence_withhold_the_pair():
    trades = [_trade(i) for i in range(MIN_TRADE_ADAPTATION_EVIDENCE)]
    pairs, regimes, conflicts = executed.trade_block_candidates(
        trades, _verified_summary(0, 0), DEFAULT_POLICY
    )
    assert pairs == ["EUR/USD"]
    assert regimes == []
    assert conflicts == []


def test_strong_verified_evidence_overrides_weak_trades():
    trades = [_trade(i) for i in range(MIN_TRADE_ADAPTATION_EVIDENCE)]
    pairs, regimes, conflicts = executed.trade_block_candidates(
        trades, _verified_summary(16, 6), DEFAULT_POLICY
    )
    assert pairs == []
    assert conflicts[0]["key"] == "EUR/USD"
    assert conflicts[0]["source"] == "EXECUTED_TRADE"


def test_already_blocked_pair_is_not_blocked_twice():
    trades = [_trade(i) for i in range(MIN_TRADE_ADAPTATION_EVIDENCE)]
    from app.independent.policy import IndependentPolicy

    current = IndependentPolicy(
        version="policy-test",
        pair_blocks=("EUR/USD",),
        regime_blocks=(),
        min_bias=DEFAULT_POLICY.min_bias,
        min_confidence=DEFAULT_POLICY.min_confidence,
        derived_from=30,
    )
    pairs, _, _ = executed.trade_block_candidates(trades, _verified_summary(0, 0), current)
    assert pairs == []


def test_trade_insights_carry_their_source():
    trades = [_trade(i) for i in range(MIN_TRADE_EVIDENCE_FOR_INSIGHT)]
    insights = executed.derive_trade_insights(trades, _verified_summary(0, 0), DEFAULT_POLICY)
    assert insights
    assert all(item["source"] == "EXECUTED_TRADE" for item in insights)
    assert insights[0]["fingerprint"].startswith("EXECUTED:")


def test_trade_insight_carries_structured_evidence():
    trades = [_trade(i) for i in range(MIN_TRADE_EVIDENCE_FOR_INSIGHT)]
    insights = executed.derive_trade_insights(trades, _verified_summary(0, 0), DEFAULT_POLICY)
    insight = insights[0]
    assert "separate evidence family" in insight["description"]
    assert insight["evidence"]["decisive"] == insight["decisive"]
    assert insight["confidence"] is not None and 0.0 <= insight["confidence"] <= 1.0
    assert insight["reliability"] == "LOW"
    assert insight["descriptive"] is True
    assert insight["actionable"] is False
    assert insight["pair"] == "EUR/USD"
    assert insight["strategy"] == "journal"
    assert insight["adaptationFingerprint"] is None
    assert insight["adaptationStatus"] is None


def test_trade_evidence_never_raises_floors():
    records = []  # no verified outcomes
    trades = [_trade(i) for i in range(200)]
    policy, _ = learning.next_policy(records, DEFAULT_POLICY, trades=trades)
    assert policy.min_bias == DEFAULT_POLICY.min_bias
    assert policy.min_confidence == DEFAULT_POLICY.min_confidence


def test_journal_adaptations_do_not_reset_derived_from():
    from app.independent.policy import IndependentPolicy

    current = IndependentPolicy(
        version="policy-test",
        pair_blocks=(),
        regime_blocks=(),
        min_bias=DEFAULT_POLICY.min_bias,
        min_confidence=DEFAULT_POLICY.min_confidence,
        derived_from=45,
    )
    trades = [_trade(i) for i in range(MIN_TRADE_ADAPTATION_EVIDENCE)]
    policy, adaptations = learning.next_policy([], current, trades=trades)
    assert policy.pair_blocks == ("EUR/USD",)
    assert any(item.get("source") == "EXECUTED_TRADE" for item in adaptations)
    assert policy.derived_from == 45


def test_weak_regime_trades_withhold_the_regime():
    trades = [_regime_trade(i) for i in range(MIN_TRADE_ADAPTATION_EVIDENCE)]
    pairs, regimes, conflicts = executed.trade_block_candidates(
        trades, {"byPair": [], "byRegime": []}, DEFAULT_POLICY
    )
    assert pairs == []
    assert regimes == ["trending_up"]
    assert conflicts == []


def test_regime_insight_is_emitted():
    trades = [_regime_trade(i, regime="ranging") for i in range(MIN_TRADE_EVIDENCE_FOR_INSIGHT)]
    insights = executed.derive_trade_insights(trades, {"byPair": [], "byRegime": []}, DEFAULT_POLICY)
    assert any(item["kind"] == "EXECUTED_REGIME_WEAK" for item in insights)
    assert all(item["source"] == "EXECUTED_TRADE" for item in insights)


def test_journal_adaptations_include_a_regime_block():
    trades = [_regime_trade(i) for i in range(MIN_TRADE_ADAPTATION_EVIDENCE)]
    policy, adaptations = learning.next_policy([], DEFAULT_POLICY, trades=trades)
    assert "trending_up" in policy.regime_blocks
    assert any(
        item["kind"] == "BLOCK_REGIME" and item.get("source") == "EXECUTED_TRADE"
        for item in adaptations
    )


def test_ingest_persists_trades_and_reports_them(store: Path):
    payloads = [
        {
            "tradeId": f"t-{i}",
            "predictionId": None,
            "signalId": None,
            "source": "MANUAL",
            "pair": "EUR/USD",
            "direction": "BUY",
            "regime": None,
            "timeframe": None,
            "outcome": "WIN" if i % 2 else "LOSS",
            "outcomeStatus": None,
            "realizedR": 1.0 if i % 2 else -1.0,
            "openedAt": "2026-01-01T00:00:00+00:00",
            "closedAt": "2026-01-01T01:00:00+00:00",
            "fingerprint": f"fp-{i}",
        }
        for i in range(4)
    ]
    result = learning.ingest([], trades=payloads, directory=store)
    assert result["tradesIngested"] == 4
    assert result["report"]["executedCount"] == 4
    assert result["report"]["executed"]["count"] == 4
    assert len(executed.load_trades(store)) == 4
