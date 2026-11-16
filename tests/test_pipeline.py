from __future__ import annotations

import math
from datetime import timedelta

import pytest

from app.data.schemas import AnalysisRequest, Evidence, EvidenceKind
from app.evaluation.walk_forward import make_folds
from app.strategies.pipeline import run_analysis
from tests.helpers import BASE, make_request


def _request_from_closes(closes: list[float]) -> dict:
    """Build a valid API request from a deterministic close series."""
    candles = []
    previous = closes[0]
    for index, close in enumerate(closes):
        noise = ((index * 2654435761) % 1000) / 1000.0
        reach = abs(close - previous) * 0.5 + 0.00015
        candles.append(
            {
                "time": (BASE + timedelta(hours=index)).isoformat(),
                "open": f"{previous:.5f}",
                "high": f"{max(previous, close) + reach * (1.0 + 0.6 * noise):.5f}",
                "low": f"{min(previous, close) - reach * (1.6 - 0.6 * noise):.5f}",
                "close": f"{close:.5f}",
                "complete": True,
            }
        )
        previous = close
    return {
        "schemaVersion": "1.0.0",
        "requestId": "signal-request",
        "pair": "EUR/USD",
        "timeframe": "1h",
        "asOf": (BASE + timedelta(hours=len(closes))).isoformat(),
        "candles": {"1h": candles},
        "strategy": {
            "version": "smc-hybrid-1.0.0",
            "minRewardRisk": 1.5,
            "minSetupScore": 40,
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
        "context": {"spreadPips": "0.5"},
    }


def _signal_request() -> dict:
    closes = [1.1000 + 0.004 * math.sin(2 * math.pi * index / 16) for index in range(220)]
    closes.extend(1.1005 + 0.00075 * index for index in range(12))
    closes.extend(1.1090 - 0.0004 * index for index in range(4))
    return _request_from_closes(closes)


def test_pipeline_returns_a_contract_valid_response_on_realistic_data():
    payload = make_request(count=260)
    response = run_analysis(AnalysisRequest(**payload))
    assert response.schemaVersion == "1.0.0"
    assert response.requestId == payload["requestId"]
    assert response.dataQuality.candleCounts["1h"] == 260
    assert response.dataQuality.fresh is True
    assert response.timingsMs.total >= 0
    assert response.noSetupReason is None or isinstance(response.noSetupReason, str)
    if response.signal is not None:
        assert len(response.signal.takeProfits) >= 1
        assert response.signal.dedupeKey


def test_evidence_omits_unset_optional_fields():
    dumped = Evidence(
        kind=EvidenceKind.INDICATOR,
        label="RSI",
        description="test",
        confirmed=True,
    ).model_dump(mode="json")
    assert set(dumped) == {"kind", "label", "description", "confirmed"}


def test_walk_forward_folds_are_chronological_with_embargo():
    folds = make_folds(n_samples=1000, n_folds=4, embargo=12)
    assert len(folds) == 4
    for fold in folds:
        assert fold.train_start == 0
        assert fold.train_end + 12 <= fold.test_start
        assert fold.test_start < fold.test_end
    assert folds[-1].test_end == 1000


def test_pipeline_exposes_independent_engines_and_a_decision():
    response = run_analysis(AnalysisRequest(**make_request(count=260)))

    assert [engine.engine for engine in response.engines] == [
        "market_structure",
        "techniques",
        "statistical",
    ]
    assert all(engine.status == "ok" for engine in response.engines)
    assert response.regimeIntelligence is not None
    assert response.regimeIntelligence.label in {
        "strong_bull",
        "weak_bull",
        "strong_bear",
        "weak_bear",
        "sideways",
        "consolidation",
        "high_volatility",
        "low_volatility",
        "breakout",
        "possible_reversal",
        "uncertain",
    }
    assert response.decision is not None
    assert response.decision.action in {"BUY", "SELL", "NO_TRADE"}
    assert sum(response.decision.weights.values()) == pytest.approx(1.0)
    assert response.decision.limitations


def test_a_decision_veto_is_explained_when_no_signal_is_published():
    response = run_analysis(AnalysisRequest(**make_request(count=260)))

    assert response.signal is None
    assert response.decision.action == "NO_TRADE"
    assert response.noSetupReason is not None
    assert response.noSetupReason.startswith("Decision layer withheld a signal:")
    for veto in response.decision.vetoes:
        assert veto in response.noSetupReason


def test_published_signal_carries_engine_attribution_and_decision_context():
    response = run_analysis(AnalysisRequest(**_signal_request()))

    assert response.signal is not None
    assert response.decision.action == response.signal.direction.value
    assert response.noSetupReason is None
    assert response.signal.engines == response.decision.engines
    assert response.signal.engineWeights
    assert sum(response.signal.engineWeights.values()) == pytest.approx(1.0, abs=1e-3)
    assert response.signal.decisionConfidence == pytest.approx(response.decision.confidence, abs=1e-4)
    assert response.signal.holdingHorizonBars == response.decision.holdingHorizonBars
    assert response.signal.holdingHorizonBars is not None
    assert response.signal.holdingHorizonBars >= 1
    assert response.signal.limitations
    assert response.signal.supportingEvidence
    assert any("Engine consensus" in reason for reason in response.signal.reasons)


def test_pipeline_output_is_deterministic_with_the_engine_layer():
    first = run_analysis(AnalysisRequest(**_signal_request()))
    second = run_analysis(AnalysisRequest(**_signal_request()))

    first_payload = first.model_dump(mode="json")
    second_payload = second.model_dump(mode="json")
    first_payload.pop("timingsMs")
    second_payload.pop("timingsMs")
    assert first_payload == second_payload


def test_no_active_model_keeps_rule_based_decisions_and_withholds_probability(
    monkeypatch: pytest.MonkeyPatch,
):
    from app.strategies import pipeline

    class NoModelService:
        active = None
        active_independent = None

        def load(self):
            return None

    monkeypatch.setattr(pipeline, "model_service", NoModelService())
    response = run_analysis(AnalysisRequest(**_signal_request()))

    # The decision still comes from the rule engines, but no machine-learning
    # probability is attached because no validated model is active.
    assert response.decision is not None
    assert response.decision.action in {"BUY", "SELL", "NO_TRADE"}
    assert response.signal is not None
    assert response.signal.probability is None
    assert any(
        "no calibrated model is active" in warning for warning in response.signal.warnings
    )
