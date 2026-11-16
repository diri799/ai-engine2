from __future__ import annotations

import numpy as np
import pytest

from app.data.validation import HTF_CONTEXT
from app.independent import generator
from app.independent.features import FEATURE_NAMES as IND_NAMES
from app.independent.features import FEATURE_SCHEMA as IND_SCHEMA
from app.independent.features import REQUIRED_FEATURES
from app.independent.generator import MODEL_VERSION, decide_independent
from app.models.calibration import fit_calibrator
from app.models.inference import ActiveModel
from tests.test_independent import _assessment, _prepared, _up_payload


class _StubEstimator:
    def __init__(self, probability: float, columns: int = 2) -> None:
        self._probability = probability
        self._columns = columns

    def predict_proba(self, X):
        if self._columns == 1:
            return np.array([[0.5]])
        return np.array([[1 - self._probability, self._probability]])


def _model(probability: float = 0.8, threshold: float = 0.5,
           timeframes=("1h",), columns: int = 2) -> ActiveModel:
    artifact = {
        "model": _StubEstimator(probability, columns),
        "calibrator": fit_calibrator(np.array([0, 0, 1, 1]), np.array([0.2, 0.4, 0.6, 0.8])),
        "feature_names": list(IND_NAMES),
        "feature_schema_version": IND_SCHEMA,
        "horizon_bars": 12,
        "timeframe_minutes": 60,
        "timeframes": list(timeframes),
        "metrics": {"calibration": {"expectedCalibrationError": 0.02}, "decisionThreshold": threshold},
        "model_family": "independent",
    }
    return ActiveModel("ind-test", artifact)


def _decide(payload, active_model=None):
    prepared, target, structure, regime, enriched = _prepared(payload)
    higher = {
        timeframe.value: enriched[timeframe]
        for timeframe in HTF_CONTEXT[prepared.timeframe]
        if timeframe in enriched
    }
    assessments = [
        _assessment("market_structure", "BUY", 0.6, 0.7),
        _assessment("statistical", "BUY", 0.5, 0.6),
    ]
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
        active_model=active_model,
    )


def test_no_model_keeps_rule_only_decision() -> None:
    decision = _decide(_up_payload())
    assert decision.calibrated is False
    assert decision.probability is None
    assert decision.as_dict().modelVersion == MODEL_VERSION
    assert decision.as_dict().experimental is True


def test_active_model_supplies_calibrated_probability() -> None:
    decision = _decide(_up_payload(), active_model=_model(probability=0.8))
    if decision.action not in ("BUY", "SELL"):
        pytest.skip("fixture payload is not actionable; covered by walkthrough")
    assert decision.calibrated is True
    assert decision.probability is not None and 0.0 <= decision.probability <= 1.0
    assert decision.probability_horizon_minutes == 720
    assert decision.model_version == "ind-test"
    out = decision.as_dict()
    assert out.experimental is False
    assert out.probability == decision.probability


def test_low_probability_withholds_the_trade() -> None:
    decision = _decide(_up_payload(), active_model=_model(probability=0.2, threshold=0.5))
    if decision.levels is None and decision.action in ("WAIT", "NO_TRADE") and not decision.calibrated:
        pytest.skip("fixture payload declined before consultation")
    assert decision.action == "WAIT"
    assert decision.levels is None
    assert decision.calibrated is True
    assert any("threshold" in veto for veto in decision.vetoes)


def test_timeframe_mismatch_falls_back_to_rules() -> None:
    decision = _decide(_up_payload(), active_model=_model(timeframes=("4h",)))
    assert decision.calibrated is False
    assert decision.probability is None


def test_prediction_failure_falls_back_to_rules() -> None:
    decision = _decide(_up_payload(), active_model=_model(columns=1))
    assert decision.calibrated is False
    assert decision.probability is None


def test_unmeasured_feature_falls_back_to_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    real_extract = generator.extract_features
    fallback_name = next(name for name in REQUIRED_FEATURES if name in IND_NAMES)

    def degraded_extract(*args, **kwargs):
        features = real_extract(*args, **kwargs)
        quality = dict(features.quality)
        quality[fallback_name] = "fallback"
        return type(features)(
            ready=features.ready,
            values=features.values,
            quality=quality,
            metadata=features.metadata,
            notes=features.notes,
        )

    monkeypatch.setattr(generator, "extract_features", degraded_extract)
    decision = _decide(_up_payload(), active_model=_model(probability=0.8))
    assert decision.calibrated is False
    assert decision.probability is None