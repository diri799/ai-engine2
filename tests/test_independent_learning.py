"""Tests for outcome-driven independent learning.

The loop must be evidence-gated, idempotent and one-directional: it may
withhold a scope or raise a threshold, never loosen one or invent a result.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.independent import learning
from app.independent.policy import (
    DEFAULT_POLICY,
    IndependentPolicy,
    load_policy,
    save_policy,
)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    yield target / "independent"
    get_settings.cache_clear()


def _outcome(
    index: int,
    *,
    pair: str = "EUR/USD",
    status: str = "TARGET_REACHED",
    realized: float | None = 2.0,
    regime: str = "trending_bull",
    session: str = "london",
    direction: str = "BUY",
    action: str = "BUY",
    resolved_at: datetime | None = None,
) -> dict[str, object]:
    stamp = resolved_at or datetime(2026, 10, 1, tzinfo=timezone.utc) + timedelta(hours=index)
    return {
        "predictionId": f"pred-{pair.replace('/', '')}-{index:03d}",
        "pair": pair,
        "timeframe": "1h",
        "direction": direction,
        "action": action,
        "regime": regime,
        "session": session,
        "status": status,
        "realizedR": realized,
        "resolvedAt": stamp.isoformat(),
    }


def _weak_pair(index: int) -> dict[str, object]:
    win = index % 4 == 0
    return _outcome(
        index,
        status="TARGET_REACHED" if win else "STOP_REACHED",
        realized=2.0 if win else -1.0,
    )


# ---------------------------------------------------------------------------
# Validation and summary
# ---------------------------------------------------------------------------


def test_an_unknown_outcome_status_is_rejected_not_guessed():
    with pytest.raises(ValueError, match="unsupported outcome status"):
        learning.parse_outcome({**_outcome(1), "status": "MAYBE"})


def test_pending_rows_are_excluded_from_actionable_counts():
    records = [
        learning.parse_outcome(_outcome(1, action="WAIT", status="EXPIRED", realized=None)),
        learning.parse_outcome(_outcome(2, action="NO_TRADE", status="EXPIRED", realized=None)),
        learning.parse_outcome(_outcome(3)),
    ]
    summary = learning.summarise(records)

    assert summary["outcomeCount"] == 3
    assert summary["declined"] == 2
    assert summary["overall"]["actionable"] == 1
    assert summary["overall"]["decisive"] == 1
    assert summary["overall"]["winRate"] == 1.0


def test_summary_groups_by_pair_timeframe_regime_direction_and_session():
    records = [
        learning.parse_outcome(_outcome(1)),
        learning.parse_outcome(_outcome(2, pair="GBP/USD", direction="SELL", action="SELL")),
    ]
    summary = learning.summarise(records)

    assert {entry["key"] for entry in summary["byPair"]} == {"EUR/USD", "GBP/USD"}
    assert {entry["key"] for entry in summary["byDirection"]} == {"BUY", "SELL"}
    assert {entry["key"] for entry in summary["bySession"]} == {"london"}
    assert [entry["decisive"] for entry in summary["byRegime"]] == [2]


def test_regime_buckets_are_normalised_and_flagged_by_taxonomy():
    records = [
        learning.parse_outcome(_outcome(1, regime=" Strong_Bull ")),
        learning.parse_outcome(_outcome(2, regime="trending_bull")),
        learning.parse_outcome(_outcome(3, regime="")),
    ]
    stats = {entry["key"]: entry for entry in learning.summarise(records)["byRegime"]}

    assert set(stats) == {"strong_bull", "trending_bull", "unknown"}
    assert stats["strong_bull"]["recognised"] is True
    assert stats["trending_bull"]["recognised"] is False
    assert stats["unknown"]["recognised"] is False


# ---------------------------------------------------------------------------
# Evidence gates
# ---------------------------------------------------------------------------


def test_a_small_sample_yields_only_an_insufficient_evidence_insight():
    records = [learning.parse_outcome(_weak_pair(index)) for index in range(10)]
    insights = learning.derive_insights(records)

    assert [insight["kind"] for insight in insights] == ["INSUFFICIENT_EVIDENCE"]
    policy, adaptations = learning.next_policy(records, DEFAULT_POLICY)
    assert adaptations == []
    assert policy == DEFAULT_POLICY


def test_twenty_decisive_outcomes_identify_a_weak_pair_but_do_not_adapt_yet():
    records = [learning.parse_outcome(_weak_pair(index)) for index in range(20)]
    insights = learning.derive_insights(records)

    assert any(insight["kind"] == "PAIR_WEAK" and insight["key"] == "EUR/USD" for insight in insights)
    policy, adaptations = learning.next_policy(records, DEFAULT_POLICY)
    assert adaptations == []
    assert policy.pair_blocks == ()


def test_thirty_decisive_outcomes_withhold_the_weak_pair():
    records = [learning.parse_outcome(_weak_pair(index)) for index in range(30)]
    policy, adaptations = learning.next_policy(records, DEFAULT_POLICY)

    assert policy.pair_blocks == ("EUR/USD",)
    assert [item["kind"] for item in adaptations] == ["BLOCK_PAIR", "BLOCK_REGIME"]
    assert adaptations[0]["decisive"] == 30
    # A single weak regime is withheld too, because every decisive sample sits in it.
    assert policy.regime_blocks == ("trending_bull",)


def test_enough_poor_overall_evidence_raises_the_floors_but_never_lowers_them():
    records = [learning.parse_outcome(_weak_pair(index)) for index in range(40)]
    policy, adaptations = learning.next_policy(records, DEFAULT_POLICY)

    assert policy.min_bias > DEFAULT_POLICY.min_bias
    assert policy.min_confidence > DEFAULT_POLICY.min_confidence
    assert any(item["kind"] == "RAISE_FLOORS" for item in adaptations)

    raised, again = learning.next_policy(records, policy)
    assert again == []
    assert raised.min_bias == policy.min_bias
    assert raised.min_confidence == policy.min_confidence


def test_deteriorating_expectancy_is_flagged_as_drift():
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    records = [
        learning.parse_outcome(
            _outcome(
                index,
                status="TARGET_REACHED" if index < 20 else "STOP_REACHED",
                realized=2.0 if index < 20 else -1.0,
                resolved_at=start + timedelta(hours=index),
            )
        )
        for index in range(30)
    ]
    insights = learning.derive_insights(records)

    drift = [insight for insight in insights if insight["kind"] == "PERFORMANCE_DRIFT"]
    assert len(drift) == 1
    assert drift[0]["expectancyR"] == -1.0


def test_every_insight_carries_structured_evidence_and_dimensions():
    records = [learning.parse_outcome(_weak_pair(index)) for index in range(20)]
    weak = next(
        insight
        for insight in learning.derive_insights(records)
        if insight["kind"] == "PAIR_WEAK"
    )

    assert weak["description"].startswith(weak["summary"])
    assert weak["evidence"]["decisive"] == 20
    assert weak["evidence"]["wins"] == 5
    assert weak["evidence"]["losses"] == 15
    assert weak["evidence"]["periodStart"] is not None
    assert weak["evidence"]["periodEnd"] is not None
    assert weak["reliability"] == "LOW"
    assert weak["confidence"] is not None
    assert 0.0 <= weak["confidence"] <= 1.0
    assert weak["pair"] == "EUR/USD"
    assert weak["timeframe"] is None
    assert weak["regime"] is None
    assert weak["strategy"] == "independent"


def test_a_weak_pair_is_actionable_only_at_the_adaptation_threshold():
    twenty = [learning.parse_outcome(_weak_pair(index)) for index in range(20)]
    thirty = [learning.parse_outcome(_weak_pair(index)) for index in range(30)]
    early = next(
        insight for insight in learning.derive_insights(twenty) if insight["kind"] == "PAIR_WEAK"
    )
    ready = next(
        insight for insight in learning.derive_insights(thirty) if insight["kind"] == "PAIR_WEAK"
    )

    assert early["actionable"] is False
    assert early["descriptive"] is True
    assert ready["actionable"] is True
    assert ready["descriptive"] is False


def test_a_strong_scope_insight_stays_descriptive():
    records = [learning.parse_outcome(_outcome(index)) for index in range(40)]
    strong = next(
        insight
        for insight in learning.derive_insights(records)
        if insight["kind"] == "PAIR_STRONG"
    )

    assert strong["descriptive"] is True
    assert strong["actionable"] is False
    assert strong["adaptationFingerprint"] is None


def test_an_insight_links_to_the_adaptation_it_produced(store: Path):
    payload = [_weak_pair(index) for index in range(30)]

    first = learning.ingest(payload, directory=store)
    weak = next(item for item in first["report"]["insights"] if item["kind"] == "PAIR_WEAK")
    assert weak["actionable"] is True
    assert weak["adaptationFingerprint"]
    assert weak["adaptationStatus"] == "APPLIED"

    again = learning.ingest(payload, directory=store)
    weak_again = next(
        item for item in again["report"]["insights"] if item["kind"] == "PAIR_WEAK"
    )
    assert weak_again["adaptationFingerprint"] == weak["adaptationFingerprint"]
    assert weak_again["adaptationStatus"] == "ALREADY_APPLIED"


# ---------------------------------------------------------------------------
# Persistence and idempotency
# ---------------------------------------------------------------------------


def test_ingestion_is_idempotent_and_applies_an_adaptation_once(store: Path):
    payload = [_weak_pair(index) for index in range(30)]

    first = learning.ingest(payload, directory=store)
    assert first["ingested"] == 30
    assert first["applied"] == 2

    second = learning.ingest(payload, directory=store)
    assert second["ingested"] == 0
    assert second["unchanged"] == 30
    assert second["applied"] == 0
    assert len(learning.load_history(100, store)) == 2

    policy = load_policy(store)
    assert policy.pair_blocks == ("EUR/USD",)
    assert policy.regime_blocks == ("trending_bull",)
    assert learning.load_report(store)["outcomeCount"] == 30


def test_a_terminal_outcome_is_never_overwritten_by_a_different_terminal(store: Path):
    learning.ingest([_outcome(1)], directory=store)
    result = learning.ingest(
        [
            {
                **_outcome(1),
                "status": "STOP_REACHED",
                "realizedR": -1.0,
            }
        ],
        directory=store,
    )

    assert result["conflicts"] == 1
    assert result["ingested"] == 0
    stored = learning.load_outcomes(store)["pred-EURUSD-001"]
    assert stored.status == "TARGET_REACHED"
    assert stored.realized_r == 2.0


def test_an_invalid_payload_is_rejected_without_writing_a_result(store: Path):
    result = learning.ingest([{"predictionId": "x", "status": "NOPE"}], directory=store)

    assert result["rejected"] == 1
    assert result["ingested"] == 0
    assert learning.load_outcomes(store) == {}


def test_learning_survives_a_new_process_by_reading_the_store(store: Path):
    learning.ingest([_weak_pair(index) for index in range(30)], directory=store)

    reloaded = learning.load_outcomes(store)
    report = learning.load_report(store)
    assert len(reloaded) == 30
    assert report["policy"]["pairBlocks"] == ["EUR/USD"]


# ---------------------------------------------------------------------------
# Policy safety
# ---------------------------------------------------------------------------


def test_a_corrupt_policy_file_falls_back_to_defaults(store: Path):
    store.mkdir(parents=True, exist_ok=True)
    (store / "policy.json").write_text("{not json", encoding="utf-8")

    assert load_policy(store) == DEFAULT_POLICY


def test_a_stored_policy_cannot_drop_below_the_coded_floors(store: Path):
    store.mkdir(parents=True, exist_ok=True)
    (store / "policy.json").write_text(
        json.dumps({"minBias": 0.0, "minConfidence": 0.0, "pairBlocks": []}),
        encoding="utf-8",
    )

    assert load_policy(store) == DEFAULT_POLICY


def test_a_policy_round_trips(store: Path):
    policy = IndependentPolicy(
        version="policy-test",
        pair_blocks=("GBP/USD",),
        regime_blocks=("sideways",),
        min_bias=0.35,
        min_confidence=0.3,
        derived_from=45,
    )
    save_policy(policy, store)

    assert load_policy(store) == policy


# ---------------------------------------------------------------------------
# Internal HTTP contract
# ---------------------------------------------------------------------------


def test_the_learning_endpoint_requires_the_service_token(store: Path):
    from app.main import app

    with TestClient(app) as client:
        response = client.post("/independent/learn", json={"outcomes": [_outcome(1)]})
        assert response.status_code == 401

        response = client.post(
            "/independent/learn",
            json={"outcomes": [_outcome(1)]},
            headers={"x-service-token": "wrong"},
        )
        assert response.status_code == 401


def test_the_learning_endpoint_returns_the_applied_policy(store: Path):
    from app.main import app

    with TestClient(app) as client:
        response = client.post(
            "/independent/learn",
            json={"outcomes": [_weak_pair(index) for index in range(30)]},
            headers={"x-service-token": "test-service-token"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["ingested"] == 30
        assert body["report"]["policy"]["pairBlocks"] == ["EUR/USD"]
        assert body["report"]["insights"]

        state = client.get(
            "/independent/learning",
            headers={"x-service-token": "test-service-token"},
        )
        assert state.status_code == 200
        assert state.json()["outcomeCount"] == 30
