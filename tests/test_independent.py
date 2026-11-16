"""Acceptance tests for the independent trade-generation path.

These tests prove the property the project exists to demonstrate: the
independent model can produce BUY or SELL when the rule path produces no
signal, and it can refuse a trade even when a rule engine is recommending one.
"""

from __future__ import annotations

import math
from datetime import timedelta

import pytest

from app.config import get_settings
from app.data.schemas import AnalysisRequest
from app.data.validation import HTF_CONTEXT, prepare
from app.engines.base import EngineAssessment
from app.engines.regime_engine import analyse_regime
from app.features.indicators import add_indicators, session_for
from app.features.market_structure import analyse
from app.independent import decide_independent, learning
from app.independent.policy import IndependentPolicy, load_policy
from app.strategies.pipeline import run_analysis
from tests.helpers import BASE, request_from_closes, trending_closes

FEATURE_SCHEMA = "independent-features-v1"


def _prepared(payload: dict):
    prepared = prepare(AnalysisRequest(**payload))
    enriched = {}
    for timeframe, frame in prepared.frames.items():
        working = frame.copy()
        working["session"] = [session_for(ts.to_pydatetime()) for ts in working["time"]]
        enriched[timeframe] = add_indicators(working)
    target = enriched[prepared.timeframe]
    contexts = [tf for tf in HTF_CONTEXT[prepared.timeframe] if tf in enriched]
    htf_frame = enriched[contexts[0]] if contexts else None
    structure = analyse(target, htf_frame, prepared.pair, prepared.timeframe)
    regime = analyse_regime(target)
    return prepared, target, structure, regime, enriched


def _assessment(
    engine: str,
    direction: str,
    bias: float,
    confidence: float,
) -> EngineAssessment:
    return EngineAssessment(
        engine=engine,
        version="test",
        status="ok",
        direction=direction,  # type: ignore[arg-type]
        bias=bias,
        confidence=confidence,
        data_points=260,
    )


def _decide(payload: dict, assessments: list[EngineAssessment], policy=None):
    prepared, target, structure, regime, enriched = _prepared(payload)
    higher = {
        timeframe.value: enriched[timeframe]
        for timeframe in HTF_CONTEXT[prepared.timeframe]
        if timeframe in enriched
    }
    return decide_independent(
        request_id=payload["requestId"],
        frame=target,
        higher_frames=higher or None,
        structure=structure,
        regime=regime,
        assessments=assessments,
        quality=prepared.quality,
        pair=prepared.pair,
        timeframe=prepared.timeframe,
        expiry_minutes=240,
        max_spread_pips=2,
        spread_pips=0.5,
        policy=policy,
    )


def _up_payload() -> dict:
    return request_from_closes(trending_closes())


def _down_payload() -> dict:
    return request_from_closes(trending_closes(start=1.25, drift=-0.0006))


def _choppy_payload() -> dict:
    return request_from_closes(
        [1.1000 + 0.0004 * math.sin(2 * math.pi * index / 16) for index in range(260)]
    )


@pytest.fixture
def learning_store(tmp_path, monkeypatch):
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    get_settings.cache_clear()
    yield target / "independent"
    get_settings.cache_clear()


def _weak_outcome(index: int) -> dict:
    win = index % 4 == 0
    return {
        "predictionId": f"pred-EURUSD-{index:03d}",
        "pair": "EUR/USD",
        "timeframe": "1h",
        "direction": "BUY",
        "action": "BUY",
        "regime": "trending_bull",
        "session": "london",
        "status": "TARGET_REACHED" if win else "STOP_REACHED",
        "realizedR": 2.0 if win else -1.0,
        "resolvedAt": f"2026-10-{1 + index // 24:02d}T{index % 24:02d}:00:00+00:00",
    }


# ---------------------------------------------------------------------------
# The defining independence test
# ---------------------------------------------------------------------------


def test_independent_buy_when_the_rule_path_publishes_nothing():
    response = run_analysis(AnalysisRequest(**_up_payload()))

    assert response.signal is None
    assert response.decision is not None
    assert response.decision.action == "NO_TRADE"
    assert response.noSetupReason is not None

    independent = response.independent
    assert independent is not None
    assert independent.action == "BUY"
    assert independent.direction == "BUY"
    assert independent.source == "independent_ai"
    assert independent.levels is not None
    assert independent.calibrated is False
    assert independent.experimental is True
    assert independent.modelVersion
    assert independent.featureSchemaVersion == FEATURE_SCHEMA


def test_independent_sell_when_the_rule_path_publishes_nothing():
    response = run_analysis(AnalysisRequest(**_down_payload()))

    assert response.signal is None
    assert response.noSetupReason is not None

    independent = response.independent
    assert independent is not None
    assert independent.action == "SELL"
    assert independent.direction == "SELL"
    assert independent.levels is not None


def test_independent_waits_in_choppy_conditions():
    response = run_analysis(AnalysisRequest(**_choppy_payload()))

    independent = response.independent
    assert independent is not None
    assert independent.action == "WAIT"
    assert independent.levels is None
    assert independent.vetoes
    assert any("uncertain" in veto or "sideways" in veto for veto in independent.vetoes)


def test_independent_refuses_when_rules_recommend_buy_but_its_own_engines_are_neutral():
    payload = _up_payload()
    decision = _decide(
        payload,
        [
            _assessment("market_structure", "NONE", 0.0, 0.0),
            _assessment("statistical", "NONE", 0.0, 0.0),
            _assessment("techniques", "BUY", 1.0, 0.9),
        ],
    )

    assert decision.action == "NO_TRADE"
    assert decision.direction == "NONE"
    assert decision.levels is None
    assert "techniques" not in decision.engines
    assert any("no directional lean" in veto for veto in decision.vetoes)


def test_independent_buys_even_when_the_rule_engine_recommends_sell():
    payload = _up_payload()
    decision = _decide(
        payload,
        [
            _assessment("market_structure", "BUY", 0.8, 0.7),
            _assessment("statistical", "BUY", 0.5, 0.5),
            _assessment("techniques", "SELL", 1.0, 0.9),
        ],
    )

    assert decision.action == "BUY"
    assert decision.levels is not None
    assert "techniques" not in decision.engines


def test_independent_operates_without_any_rule_engine_context():
    payload = _up_payload()
    with_rules = _decide(
        payload,
        [
            _assessment("market_structure", "BUY", 0.8, 0.7),
            _assessment("statistical", "BUY", 0.5, 0.5),
            _assessment("techniques", "SELL", 1.0, 0.9),
        ],
    )
    without_rules = _decide(
        payload,
        [
            _assessment("market_structure", "BUY", 0.8, 0.7),
            _assessment("statistical", "BUY", 0.5, 0.5),
        ],
    )

    assert without_rules.action == with_rules.action == "BUY"
    assert without_rules.prediction_id == with_rules.prediction_id
    assert without_rules.levels == with_rules.levels


# ---------------------------------------------------------------------------
# Data quality and fail-closed behaviour
# ---------------------------------------------------------------------------


def test_stale_data_blocks_an_independent_trade():
    payload = request_from_closes(
        trending_closes(),
        as_of=BASE + timedelta(hours=260 + 600),
    )
    response = run_analysis(AnalysisRequest(**payload))

    independent = response.independent
    assert independent is not None
    assert independent.action == "NO_TRADE"
    assert independent.levels is None
    assert any("Data-quality gate failed" in veto for veto in independent.vetoes)


def test_excessive_spread_makes_the_independent_model_wait():
    response = run_analysis(
        AnalysisRequest(**request_from_closes(trending_closes(), spread_pips="9"))
    )

    independent = response.independent
    assert independent is not None
    assert independent.action == "WAIT"
    assert independent.levels is None
    assert any("Spread" in veto for veto in independent.vetoes)


def test_insufficient_history_returns_no_trade_without_features():
    response = run_analysis(
        AnalysisRequest(**request_from_closes(trending_closes(count=40)))
    )

    independent = response.independent
    assert independent is not None
    assert independent.action == "NO_TRADE"
    assert independent.levels is None
    assert independent.features == {}
    assert independent.vetoes


def test_features_are_finite_and_versioned():
    response = run_analysis(AnalysisRequest(**_up_payload()))
    independent = response.independent
    assert independent is not None

    assert independent.featureSchemaVersion == FEATURE_SCHEMA
    assert "ret_20" in independent.features
    assert "atr_ratio" in independent.features
    for name, value in independent.features.items():
        assert math.isfinite(value), name


def test_higher_timeframe_disagreement_is_recorded():
    payload = request_from_closes(
        trending_closes(count=900),
        extra_candles={"4h": [1.30 - 0.002 * index for index in range(225)]},
    )
    response = run_analysis(AnalysisRequest(**payload))

    independent = response.independent
    assert independent is not None
    assert independent.features["mtf_agreement"] < 0
    assert independent.features["htf_bias"] == -1
    if independent.action == "BUY":
        assert any(
            "Higher timeframes lean the opposite way" in item
            for item in independent.contradictions
        )


# ---------------------------------------------------------------------------
# Independently derived levels
# ---------------------------------------------------------------------------


def test_levels_are_internally_consistent_and_volatility_sized():
    response = run_analysis(AnalysisRequest(**_up_payload()))
    independent = response.independent
    assert independent is not None and independent.levels is not None
    levels = independent.levels

    entry = float(levels.entryPrice)
    stop = float(levels.stopLoss)
    targets = [float(target) for target in levels.takeProfits]
    atr = entry * independent.features["atr_pct"]

    assert float(levels.entryZone["low"]) <= entry <= float(levels.entryZone["high"])
    assert stop < entry < targets[0] < targets[1]
    assert levels.rewardRisk == "2.00"
    assert levels.holdingHorizonBars >= 1
    assert levels.holdingHorizonMinutes >= 60
    assert levels.expiresAt == (
        response.independent.dataTimestamp + timedelta(hours=1, minutes=240)
    )
    assert pytest.approx((targets[0] - entry) / (entry - stop), abs=0.01) == 2.0
    assert 0.6 - 1e-6 <= (entry - stop) / atr <= 2.5 + 1e-6


def test_sell_levels_are_mirrored():
    response = run_analysis(AnalysisRequest(**_down_payload()))
    independent = response.independent
    assert independent is not None and independent.levels is not None
    levels = independent.levels

    entry = float(levels.entryPrice)
    stop = float(levels.stopLoss)
    targets = [float(target) for target in levels.takeProfits]

    assert stop > entry > targets[0] > targets[1]
    assert pytest.approx((entry - targets[0]) / (stop - entry), abs=0.01) == 2.0


def test_a_published_independent_trade_names_its_invalidation():
    response = run_analysis(AnalysisRequest(**_up_payload()))
    independent = response.independent
    assert independent is not None and independent.levels is not None
    assert independent.invalidation
    assert any(
        independent.levels.stopLoss in item for item in independent.invalidation
    )


# ---------------------------------------------------------------------------
# Reproducibility and honesty
# ---------------------------------------------------------------------------


def test_independent_output_is_deterministic():
    payload = _up_payload()
    first = run_analysis(AnalysisRequest(**payload)).independent
    second = run_analysis(AnalysisRequest(**payload)).independent
    assert first is not None and second is not None
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_independent_never_claims_a_calibrated_probability():
    response = run_analysis(AnalysisRequest(**_up_payload()))
    independent = response.independent
    assert independent is not None
    assert independent.calibrated is False
    assert independent.experimental is True
    dumped = independent.model_dump(mode="json")
    assert dumped["probability"] is None
    assert dumped["probabilityHorizonMinutes"] is None
    assert any("uncalibrated" in note.lower() for note in independent.limitations)


def test_independent_decision_is_exposed_on_the_analysis_contract():
    response = run_analysis(AnalysisRequest(**_up_payload()))
    dumped = response.model_dump(mode="json")
    assert dumped["independent"]["source"] == "independent_ai"
    assert dumped["independent"]["action"] in {"BUY", "SELL", "WAIT", "NO_TRADE"}
    assert dumped["independent"]["featureSchemaVersion"] == FEATURE_SCHEMA


def test_independent_engines_exclude_rule_techniques():
    response = run_analysis(AnalysisRequest(**_up_payload()))
    independent = response.independent
    assert independent is not None
    assert set(independent.engines) == {"market_structure", "statistical"}


# ---------------------------------------------------------------------------
# Learning policy (conservative adaptation)
# ---------------------------------------------------------------------------


def test_wait_is_a_valid_stand_aside_that_publishes_no_levels():
    policy = IndependentPolicy(version="test", min_bias=0.60, min_confidence=0.50)
    decision = _decide(
        _up_payload(),
        [
            _assessment("market_structure", "BUY", 0.1, 0.2),
            _assessment("statistical", "BUY", 0.1, 0.2),
        ],
        policy,
    )

    assert decision.action == "WAIT"
    assert decision.direction == "BUY"
    assert decision.levels is None
    assert decision.confidence > 0
    assert any("floor" in veto for veto in decision.vetoes)


def test_learning_policy_withholds_a_pair_with_measured_negative_expectancy():
    policy = IndependentPolicy(version="test", pair_blocks=("EUR/USD",))
    decision = _decide(
        _up_payload(),
        [
            _assessment("market_structure", "BUY", 0.8, 0.7),
            _assessment("statistical", "BUY", 0.5, 0.5),
        ],
        policy,
    )

    assert decision.action == "NO_TRADE"
    assert decision.direction == "NONE"
    assert decision.levels is None
    assert any("learning policy" in veto for veto in decision.vetoes)


def test_learning_policy_withholds_a_regime_with_measured_negative_expectancy():
    prepared, _, _, regime, _ = _prepared(_up_payload())
    policy = IndependentPolicy(version="test", regime_blocks=(regime.label,))
    decision = _decide(
        _up_payload(),
        [
            _assessment("market_structure", "BUY", 0.8, 0.7),
            _assessment("statistical", "BUY", 0.5, 0.5),
        ],
        policy,
    )

    assert decision.action == "NO_TRADE"
    assert decision.levels is None
    assert any(regime.label in veto for veto in decision.vetoes)


def test_only_an_approved_adaptation_changes_the_next_independent_decision(learning_store):
    payload = _up_payload()
    assessments = [
        _assessment("market_structure", "BUY", 0.8, 0.7),
        _assessment("statistical", "BUY", 0.5, 0.5),
    ]
    baseline = _decide(payload, assessments, load_policy(learning_store))
    assert baseline.action == "BUY"

    learning.ingest(
        [_weak_outcome(index) for index in range(30)], directory=learning_store
    )
    # A proposal on its own changes nothing about how the next prediction is made.
    proposed = load_policy(learning_store)
    assert proposed.pair_blocks == ()
    assert _decide(payload, assessments, proposed).action == "BUY"

    fingerprint = next(
        str(item["fingerprint"])
        for item in learning.load_history(100, learning_store)
        if item["kind"] == "BLOCK_PAIR"
    )
    learning.activate(
        fingerprint, approved_by="operator-1", directory=learning_store
    )
    approved = load_policy(learning_store)
    assert approved.pair_blocks == ("EUR/USD",)
    assert approved.version != proposed.version

    after = _decide(payload, assessments, approved)
    assert after.action == "NO_TRADE"
    assert after.direction == "NONE"
    assert any("learning policy" in veto for veto in after.vetoes)
    # The prediction records the exact configuration that produced it.
    assert after.policy_version == approved.version
    provenance = after.as_dict()
    assert provenance.policyVersion == approved.version
    assert provenance.featureSchemaVersion == FEATURE_SCHEMA
    assert provenance.modelVersion

    learning.rollback(fingerprint, rolled_back_by="operator-1", directory=learning_store)
    restored = load_policy(learning_store)
    assert restored.pair_blocks == ()
    assert restored.version not in {proposed.version, approved.version}
    final = _decide(payload, assessments, restored)
    # The reversal reaches the next decision too, not just the stored policy.
    assert final.action == "BUY"
    assert final.policy_version == restored.version
