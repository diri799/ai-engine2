from __future__ import annotations

import math

import pytest

from app.data.schemas import Timeframe
from app.engines.base import Observation
from app.engines.technique_engine import (
    ENGINE_VERSION,
    FAMILY_BUDGET,
    MIN_BARS,
    _family_observations,
    analyse_techniques,
)
from app.features.indicators import add_indicators
from app.features.market_structure import analyse
from tests.helpers import drifting_closes, price_frame


def prepared(drift: float):
    frame = add_indicators(price_frame(drifting_closes(drift)))
    frame["session"] = ["london"] * len(frame)
    structure = analyse(frame, None, "EUR/USD", Timeframe.H1)
    return frame, structure


def test_insufficient_history_is_reported_not_guessed():
    frame, structure = prepared(0.0004)
    assessment = analyse_techniques(
        frame.head(MIN_BARS - 1), structure, pair="EUR/USD", timeframe="1h"
    )

    assert assessment.status == "insufficient_data"
    assert assessment.direction == "NONE"
    assert assessment.observations == []


def test_uptrend_is_bullish_and_names_the_techniques():
    frame, structure = prepared(0.0004)
    assessment = analyse_techniques(frame, structure, pair="EUR/USD", timeframe="1h")

    assert assessment.status == "ok"
    assert assessment.direction == "BUY"
    assert assessment.bias > 0.2
    keys = {observation.key for observation in assessment.observations}
    assert {"smc_structure", "ema_stack", "rsi", "macd"} <= keys
    assert any("EMA20 > EMA50 > EMA200" in item for item in assessment.supporting)


def test_downtrend_is_bearish():
    frame, structure = prepared(-0.0004)
    assessment = analyse_techniques(frame, structure, pair="EUR/USD", timeframe="1h")

    assert assessment.direction == "SELL"
    assert assessment.bias < -0.2


def test_every_observation_declares_a_known_family():
    frame, structure = prepared(0.0004)
    assessment = analyse_techniques(frame, structure, pair="EUR/USD", timeframe="1h")

    assert assessment.observations
    for observation in assessment.observations:
        assert observation.family in FAMILY_BUDGET
        assert observation.direction in (-1, 0, 1)
        assert 0.0 <= observation.weight <= 1.0
        if observation.value is not None:
            assert math.isfinite(observation.value)


def test_fibonacci_is_recorded_but_not_scored():
    frame, structure = prepared(0.0004)
    assessment = analyse_techniques(frame, structure, pair="EUR/USD", timeframe="1h")

    fibonacci = next(
        (item for item in assessment.observations if item.key == "fibonacci"), None
    )
    assert fibonacci is not None
    assert fibonacci.weight == 0.0
    assert fibonacci.direction == 0
    assert "recorded for validation" in fibonacci.description


def test_correlated_techniques_cannot_exceed_their_family_budget():
    techniques = [
        Observation("ema", "EMA", 1, 0.9, "ema", family="momentum"),
        Observation("rsi", "RSI", 1, 0.9, "rsi", family="momentum"),
        Observation("macd", "MACD", 1, 0.9, "macd", family="momentum"),
    ]
    families = _family_observations(techniques)

    assert len(families) == 1
    assert families[0].family == "momentum"
    assert families[0].direction == 1
    assert families[0].weight == pytest.approx(FAMILY_BUDGET["momentum"])


def test_disagreeing_families_reduce_confidence():
    frame, structure = prepared(0.0004)
    assessment = analyse_techniques(frame, structure, pair="EUR/USD", timeframe="1h")

    assert assessment.contradicting
    # Agreement and coverage both discount confidence below the raw lean.
    assert assessment.confidence <= abs(assessment.bias) + 1e-9
    assert assessment.features["tech.technique_count"] > 0


def test_assessment_is_deterministic():
    frame, structure = prepared(0.0004)
    first = analyse_techniques(frame, structure, pair="EUR/USD", timeframe="1h")
    second = analyse_techniques(frame.copy(), structure, pair="EUR/USD", timeframe="1h")

    assert first.as_dict() == second.as_dict()
    assert first.version == ENGINE_VERSION
