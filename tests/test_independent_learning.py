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
    assert weak["adaptationStatus"] == "PROPOSED"

    activated = learning.activate(
        str(weak["adaptationFingerprint"]), approved_by="operator-1", directory=store
    )
    active = next(
        item for item in activated["report"]["insights"] if item["kind"] == "PAIR_WEAK"
    )
    assert active["adaptationStatus"] == "ACTIVE"

    again = learning.ingest(payload, directory=store)
    weak_again = next(
        item for item in again["report"]["insights"] if item["kind"] == "PAIR_WEAK"
    )
    assert weak_again["adaptationFingerprint"] == weak["adaptationFingerprint"]
    assert weak_again["adaptationStatus"] == "ACTIVE"


# ---------------------------------------------------------------------------
# Persistence and idempotency
# ---------------------------------------------------------------------------


def test_ingestion_is_idempotent_and_proposes_without_applying(store: Path):
    payload = [_weak_pair(index) for index in range(30)]

    first = learning.ingest(payload, directory=store)
    assert first["ingested"] == 30
    assert first["applied"] == 0
    assert first["proposed"] == 2
    # A proposal is inert: the live policy has not moved yet.
    assert load_policy(store) == DEFAULT_POLICY

    second = learning.ingest(payload, directory=store)
    assert second["ingested"] == 0
    assert second["unchanged"] == 30
    assert second["applied"] == 0
    assert second["proposed"] == 0

    history = learning.load_history(100, store)
    assert len(history) == 2
    assert {item["status"] for item in history} == {"PROPOSED"}

    pair_block = next(item for item in history if item["kind"] == "BLOCK_PAIR")
    learning.activate(
        str(pair_block["fingerprint"]), approved_by="operator-1", directory=store
    )

    policy = load_policy(store)
    # Only the approved proposal applies; the unapproved regime block stays inert.
    assert policy.pair_blocks == ("EUR/USD",)
    assert policy.regime_blocks == ()
    assert learning.load_report(store)["outcomeCount"] == 30
    assert len(learning.load_policy_history(10, store)) == 1


def test_activation_refuses_a_proposal_that_no_longer_meets_the_evidence_gate(store: Path):
    learning.ingest([_weak_pair(index) for index in range(30)], directory=store)
    path = learning.adaptations_path(store)
    raw = json.loads(path.read_text(encoding="utf-8"))
    target = next(item for item in raw if item["kind"] == "BLOCK_PAIR")
    target["decisive"] = 5
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="evidence gate"):
        learning.activate(str(target["fingerprint"]), directory=store)
    assert load_policy(store) == DEFAULT_POLICY


def test_activation_records_the_new_version_and_retains_the_previous_config(store: Path):
    learning.ingest([_weak_pair(index) for index in range(40)], directory=store)
    history = learning.load_history(100, store)
    floors = next(item for item in history if item["kind"] == "RAISE_FLOORS")

    activated = learning.activate(
        str(floors["fingerprint"]), approved_by="operator-7", directory=store
    )
    applied = next(
        item for item in activated["history"] if item["fingerprint"] == floors["fingerprint"]
    )
    assert applied["status"] == "ACTIVE"
    assert applied["approvedByUserId"] == "operator-7"
    assert applied["activatedAt"]
    assert applied["policyVersion"].startswith("policy-")
    assert applied["previousPolicyVersion"] == DEFAULT_POLICY.version
    assert applied["previousPolicy"]["minBias"] == DEFAULT_POLICY.min_bias
    assert applied["previousPolicy"]["minConfidence"] == DEFAULT_POLICY.min_confidence

    policy = load_policy(store)
    assert policy.version == applied["policyVersion"]
    assert policy.min_bias > DEFAULT_POLICY.min_bias
    assert policy.min_confidence > DEFAULT_POLICY.min_confidence

    snapshots = learning.load_policy_history(10, store)
    assert len(snapshots) == 1
    assert snapshots[0]["version"] == policy.version
    assert snapshots[0]["previousVersion"] == DEFAULT_POLICY.version
    assert snapshots[0]["adaptationFingerprint"] == floors["fingerprint"]


def test_rollback_restores_the_retained_configuration_and_never_reproposes(store: Path):
    payload = [_weak_pair(index) for index in range(30)]
    learning.ingest(payload, directory=store)
    pair = next(
        item for item in learning.load_history(100, store) if item["kind"] == "BLOCK_PAIR"
    )
    active = learning.activate(str(pair["fingerprint"]), directory=store)
    assert active["report"]["policy"]["pairBlocks"] == ["EUR/USD"]

    rolled = learning.rollback(
        str(pair["fingerprint"]), rolled_back_by="operator-2", directory=store
    )
    assert rolled["report"]["policy"]["pairBlocks"] == []
    restored = load_policy(store)
    assert restored.pair_blocks == ()
    assert restored.regime_blocks == ()
    record = next(
        item for item in rolled["history"] if item["fingerprint"] == pair["fingerprint"]
    )
    assert record["status"] == "ROLLED_BACK"
    assert record["rolledBackByUserId"] == "operator-2"
    assert record["rolledBackToVersion"] == restored.version

    repeated = learning.ingest(payload, directory=store)
    # The rollback is remembered: the same evidence does not propose the block again.
    assert repeated["proposed"] == 0
    assert len(learning.load_history(100, store)) == 2
    assert learning.load_policy(store).pair_blocks == ()

    snapshots = learning.load_policy_history(10, store)
    assert [snapshot["version"] for snapshot in snapshots][:2] == [
        restored.version,
        active["report"]["policy"]["version"],
    ]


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
    pair = next(
        item for item in learning.load_history(100, store) if item["kind"] == "BLOCK_PAIR"
    )
    learning.activate(str(pair["fingerprint"]), directory=store)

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


def test_the_learning_endpoint_returns_a_proposal_without_changing_the_policy(store: Path):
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
        assert body["applied"] == 0
        assert body["proposed"] == 2
        assert body["report"]["policy"]["pairBlocks"] == []
        assert body["report"]["insights"]

        state = client.get(
            "/independent/learning",
            headers={"x-service-token": "test-service-token"},
        )
        assert state.status_code == 200
        assert state.json()["outcomeCount"] == 30


def test_an_adaptation_can_be_approved_and_rolled_back_over_http(store: Path):
    from app.main import app

    headers = {"x-service-token": "test-service-token"}
    with TestClient(app) as client:
        ingested = client.post(
            "/independent/learn",
            json={"outcomes": [_weak_pair(index) for index in range(30)]},
            headers=headers,
        )
        fingerprint = next(
            item["adaptationFingerprint"]
            for item in ingested.json()["report"]["insights"]
            if item["kind"] == "PAIR_WEAK"
        )
        approved = client.post(
            f"/independent/adaptations/{fingerprint}/approve",
            json={"approvedByUserId": "operator-1"},
            headers=headers,
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["report"]["policy"]["pairBlocks"] == ["EUR/USD"]

        rolled = client.post(
            f"/independent/adaptations/{fingerprint}/rollback",
            json={"actorUserId": "operator-1"},
            headers=headers,
        )
        assert rolled.status_code == 200
        assert rolled.json()["report"]["policy"]["pairBlocks"] == []

        missing = client.post(
            "/independent/adaptations/deadbeef/approve", json={}, headers=headers
        )
        assert missing.status_code == 400


# ---------------------------------------------------------------------------
# Realized versus mark-to-market R
# ---------------------------------------------------------------------------


def test_a_legacy_expiry_value_is_moved_out_of_realized_r():
    record = learning.parse_outcome(
        _outcome(1, status="EXPIRED_AFTER_ENTRY", realized=0.4)
    )

    # Older rows stored mark-to-market R in realizedR. It is not a close.
    assert record.realized_r is None
    assert record.unrealized_r == 0.4


def test_an_expiry_keeps_an_explicit_unrealized_value():
    record = learning.parse_outcome(
        {
            **_outcome(2, status="EXPIRED_AFTER_ENTRY", realized=None),
            "unrealizedR": -0.25,
        }
    )

    assert record.realized_r is None
    assert record.unrealized_r == -0.25


def test_expired_mark_to_market_is_reported_separately_from_decisive_r():
    records = [
        learning.parse_outcome(_outcome(1, realized=2.0)),
        learning.parse_outcome(_outcome(2, status="STOP_REACHED", realized=-1.0)),
        learning.parse_outcome(
            {
                **_outcome(3, status="EXPIRED_AFTER_ENTRY", realized=None),
                "unrealizedR": 0.4,
            }
        ),
        learning.parse_outcome(
            {
                **_outcome(4, status="EXPIRED_AFTER_ENTRY", realized=None),
                "unrealizedR": -0.2,
            }
        ),
    ]
    overall = learning.summarise(records)["overall"]

    assert overall["decisive"] == 2
    assert overall["wins"] == 1
    assert overall["losses"] == 1
    assert overall["expectancyR"] == pytest.approx(0.5)
    assert overall["totalR"] == pytest.approx(1.0)
    assert overall["expiredAfterEntry"] == 2
    assert overall["expiredMarkToMarketR"] == pytest.approx(0.1)


def test_a_profitable_mark_to_market_never_becomes_a_win():
    records = [
        learning.parse_outcome(
            {
                **_outcome(1, status="EXPIRED_AFTER_ENTRY", realized=None),
                "unrealizedR": 1.5,
            }
        ),
        learning.parse_outcome(
            {
                **_outcome(2, status="EXPIRED_AFTER_ENTRY", realized=None),
                "unrealizedR": 0.5,
            }
        ),
    ]
    overall = learning.summarise(records)["overall"]

    assert overall["decisive"] == 0
    assert overall["wins"] == 0
    assert overall["losses"] == 0
    assert overall["winRate"] is None
    assert overall["expectancyR"] is None
    assert overall["totalR"] is None
    assert overall["insufficient"] is True
    assert overall["expiredMarkToMarketR"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Durable restoration of approved adaptations
# ---------------------------------------------------------------------------


def _active_record(store: Path, kind: str = "BLOCK_PAIR") -> dict[str, object]:
    learning.ingest([_weak_pair(index) for index in range(30)], directory=store)
    proposal = next(
        item for item in learning.load_history(100, store) if item["kind"] == kind
    )
    activated = learning.activate(
        str(proposal["fingerprint"]), approved_by="operator-1", directory=store
    )
    return next(
        item
        for item in activated["history"]
        if item["fingerprint"] == proposal["fingerprint"]
    )


def test_an_approved_adaptation_is_restored_after_the_engine_store_is_lost(
    store: Path,
):
    approved = _active_record(store)
    version = str(approved["policyVersion"])
    assert version.startswith("policy-")

    # A restart on a host without a persistent volume loses every artifact.
    for path in store.glob("*.json"):
        path.unlink()

    restored = learning.ingest([], approved_adaptations=[approved], directory=store)
    assert restored["restoredAdaptations"] == 1
    policy = load_policy(store)
    assert policy.pair_blocks == ("EUR/USD",)
    assert policy.version == version
    # The second sync is idempotent: nothing is applied twice.
    again = learning.ingest([], approved_adaptations=[approved], directory=store)
    assert again["restoredAdaptations"] == 0
    assert load_policy(store).pair_blocks == ("EUR/USD",)


def test_a_rolled_back_or_unapproved_adaptation_is_never_revived(store: Path):
    approved = _active_record(store)
    for path in store.glob("*.json"):
        path.unlink()

    for status in ("ROLLED_BACK", "PROPOSED"):
        result = learning.ingest(
            [],
            approved_adaptations=[{**approved, "status": status}],
            directory=store,
        )
        assert result["restoredAdaptations"] == 0
        assert load_policy(store) == DEFAULT_POLICY


def test_restoring_a_tampered_floor_record_is_clamped_to_the_coded_limits(
    store: Path,
):
    record = {
        "fingerprint": "raise-floors-tampered",
        "kind": "RAISE_FLOORS",
        "scope": "overall",
        "key": "all",
        "source": "PREDICTION",
        "fromValue": "0.25/0.20",
        "toValue": "0.99/0.99",
        "decisive": 60,
        "status": "ACTIVE",
        "activatedAt": "2026-11-10T00:00:00+00:00",
        "policyVersion": "policy-2026-11-10-7",
    }

    result = learning.ingest([], approved_adaptations=[record], directory=store)

    assert result["restoredAdaptations"] == 1
    policy = load_policy(store)
    assert policy.min_bias == 0.60
    assert policy.min_confidence == 0.50
    assert policy.pair_blocks == ()
