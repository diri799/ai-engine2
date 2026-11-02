from __future__ import annotations

import pytest

from app.data.schemas import DataQuality, Direction
from app.engines.base import EngineAssessment
from app.engines.decision import BASE_WEIGHTS, decide
from app.engines.regime_engine import RegimeIntelligence
from tests.helpers import make_candidate


def _engine(
    name: str,
    direction: str,
    confidence: float,
    *,
    status: str = "ok",
    contradicting: list[str] | None = None,
) -> EngineAssessment:
    bias = 1.0 if direction == "BUY" else -1.0 if direction == "SELL" else 0.0
    return EngineAssessment(
        engine=name,
        version="test-1",
        status=status,  # type: ignore[arg-type]
        direction=direction,  # type: ignore[arg-type]
        bias=bias,
        confidence=confidence,
        supporting=[f"{name} supports {direction}"],
        contradicting=list(contradicting or []),
        data_points=120,
    )


def _regime(
    label: str = "strong_bull",
    trend_direction: int = 1,
    confidence: float = 0.8,
) -> RegimeIntelligence:
    return RegimeIntelligence(
        label=label,  # type: ignore[arg-type]
        trend_direction=trend_direction,
        volatility_regime="normal",
        confidence=confidence,
        uncertainty=1 - confidence,
        trend_strength=0.8,
        reversal_risk=0.1,
        suitability={"trend_following": 0.9},
        data_points=220,
    )


def _quality(fresh: bool = True) -> DataQuality:
    return DataQuality(
        fresh=fresh,
        lastCandleTime=None,
        candleCounts={"1h": 220},
        gaps=[],
        warnings=[] if fresh else ["stale data"],
    )


def _buy_candidate(eligible: bool = True, score: float = 75.0):
    candidate = make_candidate()
    candidate.eligible = eligible
    candidate.score = score
    return candidate


def test_consensus_with_matching_candidate_trades():
    decision = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.70),
            _engine("techniques", "BUY", 0.55),
            _engine("statistical", "BUY", 0.40),
        ],
        regime=_regime(),
        candidates=[_buy_candidate()],
        quality=_quality(),
        atr=0.001,
    )

    assert decision.action == "BUY"
    assert decision.traded
    assert decision.candidate is not None
    assert decision.confidence > 0.5
    assert decision.agreement == pytest.approx(1.0)
    assert decision.expected_move == pytest.approx(0.02)
    assert decision.risk_distance == pytest.approx(0.01)
    assert decision.holding_horizon_bars == 20
    assert any("Selected" in reason for reason in decision.reasons)


def test_engine_disagreement_forces_no_trade():
    decision = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.70),
            _engine("techniques", "SELL", 0.70, contradicting=["bearish structure"]),
            _engine("statistical", "BUY", 0.20),
        ],
        regime=_regime(label="uncertain", trend_direction=0),
        candidates=[_buy_candidate()],
        quality=_quality(),
    )

    assert decision.action == "NO_TRADE"
    assert not decision.traded
    assert any("disagree" in veto for veto in decision.vetoes)
    assert "bearish structure" in decision.contradictions


def test_single_directional_engine_is_not_enough():
    decision = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.90),
            _engine("techniques", "NONE", 0.0),
            _engine("statistical", "NONE", 0.0),
        ],
        regime=_regime(),
        candidates=[_buy_candidate()],
        quality=_quality(),
    )

    assert decision.action == "NO_TRADE"
    assert any("at least two" in veto for veto in decision.vetoes)


def test_counter_trend_against_a_strong_regime_is_vetoed():
    decision = decide(
        assessments=[
            _engine("market_structure", "SELL", 0.70),
            _engine("techniques", "SELL", 0.60),
            _engine("statistical", "SELL", 0.50),
        ],
        regime=_regime(label="strong_bull", trend_direction=1),
        candidates=[_buy_candidate()],
        quality=_quality(),
    )

    assert decision.action == "NO_TRADE"
    assert any("Counter-trend" in veto for veto in decision.vetoes)


def test_no_candidate_in_the_consensus_direction():
    short = make_candidate()
    short.direction = Direction.SELL
    short.eligible = True
    short.score = 80.0

    decision = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.70),
            _engine("techniques", "BUY", 0.60),
            _engine("statistical", "BUY", 0.50),
        ],
        regime=_regime(),
        candidates=[short],
        quality=_quality(),
    )

    assert decision.action == "NO_TRADE"
    assert any("no eligible BUY setup" in veto for veto in decision.vetoes)


def test_stale_quality_vetoes_before_anything_else():
    decision = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.70),
            _engine("techniques", "BUY", 0.60),
            _engine("statistical", "BUY", 0.50),
        ],
        regime=_regime(),
        candidates=[_buy_candidate()],
        quality=_quality(fresh=False),
    )

    assert decision.action == "NO_TRADE"
    assert any("Data-quality gate failed" in veto for veto in decision.vetoes)


def test_regime_tilt_renormalises_weights():
    trend = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.70),
            _engine("techniques", "BUY", 0.60),
            _engine("statistical", "BUY", 0.50),
        ],
        regime=_regime(),
        candidates=[_buy_candidate()],
        quality=_quality(),
    )
    quiet = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.70),
            _engine("techniques", "BUY", 0.60),
            _engine("statistical", "BUY", 0.50),
        ],
        regime=_regime(label="consolidation", trend_direction=0),
        candidates=[_buy_candidate()],
        quality=_quality(),
    )

    assert sum(trend.weights.values()) == pytest.approx(1.0)
    assert sum(quiet.weights.values()) == pytest.approx(1.0)
    assert trend.weights["market_structure"] > trend.weights["statistical"]
    # The tilt shifts relative influence, but does not override the base weights.
    assert (
        quiet.weights["statistical"] / quiet.weights["market_structure"]
        > trend.weights["statistical"] / trend.weights["market_structure"]
    )
    assert (
        quiet.weights["market_structure"] / quiet.weights["statistical"]
        < trend.weights["market_structure"] / trend.weights["statistical"]
    )
    assert set(BASE_WEIGHTS) == set(trend.weights)


def test_probability_takes_precedence_over_score_within_a_direction():
    high_score = _buy_candidate(score=95.0)
    model_backed = _buy_candidate(score=60.0)
    model_backed.event_index = 4
    model_backed.probability = 0.66

    decision = decide(
        assessments=[
            _engine("market_structure", "BUY", 0.70),
            _engine("techniques", "BUY", 0.60),
            _engine("statistical", "BUY", 0.50),
        ],
        regime=_regime(),
        candidates=[high_score, model_backed],
        quality=_quality(),
    )

    assert decision.candidate is model_backed


def test_decision_is_deterministic_and_serialisable():
    def run():
        return decide(
            assessments=[
                _engine("market_structure", "BUY", 0.70),
                _engine("techniques", "BUY", 0.60),
                _engine("statistical", "BUY", 0.50),
            ],
            regime=_regime(),
            candidates=[_buy_candidate()],
            quality=_quality(),
        )

    first, second = run(), run()
    assert first.as_dict() == second.as_dict()
    payload = first.as_dict()
    assert payload["action"] == "BUY"
    assert payload["engines"] == ["market_structure", "techniques", "statistical"]
    assert payload["candidateId"]
    assert payload["limitations"]
