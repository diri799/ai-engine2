from __future__ import annotations

import math
from datetime import datetime, timedelta

import pandas as pd
import pytest

from app.engines.base import Observation, combine
from app.engines.market_structure_engine import (
    ENGINE_VERSION,
    MIN_BARS,
    _breakout_observation,
    analyse_market_structure,
)
from tests.helpers import BASE, drifting_closes, price_frame


def test_uptrend_is_classified_bullish():
    assessment = analyse_market_structure(
        price_frame(drifting_closes(0.0006)), pair="EUR/USD", timeframe="1h"
    )

    assert assessment.status == "ok"
    assert assessment.direction == "BUY"
    assert assessment.bias > 0.2
    assert assessment.confidence > 0.1
    assert assessment.supporting
    assert assessment.version == ENGINE_VERSION


def test_downtrend_is_classified_bearish():
    assessment = analyse_market_structure(
        price_frame(drifting_closes(-0.0006)), pair="EUR/USD", timeframe="1h"
    )

    assert assessment.direction == "SELL"
    assert assessment.bias < -0.2


def test_flat_market_has_no_direction():
    assessment = analyse_market_structure(
        price_frame(drifting_closes(0.0)), pair="EUR/USD", timeframe="1h"
    )

    assert assessment.status == "ok"
    assert assessment.direction == "NONE"
    assert abs(assessment.bias) < 0.2
    assert assessment.observations


def test_observation_bounds_and_features_are_finite():
    assessment = analyse_market_structure(
        price_frame(drifting_closes(0.0004)), pair="EUR/USD", timeframe="1h"
    )

    for observation in assessment.observations:
        assert observation.direction in (-1, 0, 1)
        assert 0.0 <= observation.weight <= 1.0
        if observation.value is not None:
            assert math.isfinite(observation.value)
    for value in assessment.features.values():
        assert math.isfinite(value)
    assert -1.0 <= assessment.bias <= 1.0
    assert 0.0 <= assessment.confidence <= 1.0


def test_assessment_is_deterministic():
    frame = price_frame(drifting_closes(0.0004))
    first = analyse_market_structure(frame, pair="EUR/USD", timeframe="1h")
    second = analyse_market_structure(frame.copy(), pair="EUR/USD", timeframe="1h")

    assert first.as_dict() == second.as_dict()


def test_insufficient_history_declines_to_judge():
    frame = price_frame(drifting_closes(0.0006, count=MIN_BARS - 1))
    assessment = analyse_market_structure(frame, pair="EUR/USD", timeframe="1h")

    assert assessment.status == "insufficient_data"
    assert assessment.direction == "NONE"
    assert assessment.confidence == 0.0
    assert assessment.data_points == MIN_BARS - 1


def test_higher_timeframe_disagreement_is_recorded():
    primary = price_frame(drifting_closes(0.0006))
    bearish = price_frame(drifting_closes(-0.0008, count=80), wick=0.0004)

    assessment = analyse_market_structure(
        primary,
        pair="EUR/USD",
        timeframe="1h",
        higher_frames={"4h": bearish},
    )

    assert any(item.key == "mtf_agreement" for item in assessment.observations)
    assert assessment.contradicting
    assert any("Higher timeframes" in item for item in assessment.contradicting)


def test_higher_timeframe_agreement_supports_the_direction():
    primary = price_frame(drifting_closes(0.0006))
    bullish = price_frame(drifting_closes(0.0008, count=80), wick=0.0004)

    assessment = analyse_market_structure(
        primary,
        pair="EUR/USD",
        timeframe="1h",
        higher_frames={"4h": bullish},
    )

    assert assessment.direction == "BUY"
    mtf = next(item for item in assessment.observations if item.key == "mtf_agreement")
    assert mtf.direction == 1
    assert mtf.value is not None and mtf.value > 0.34


def test_failed_upside_breakout_reads_bearish():
    rows = [
        {"time": BASE + timedelta(hours=i), "open": 1.1000, "high": 1.1010, "low": 1.0995, "close": 1.1005}
        for i in range(25)
    ]
    # Last bar wicks above the range high but closes back inside it.
    rows.append(
        {
            "time": BASE + timedelta(hours=25),
            "open": 1.1005,
            "high": 1.1025,
            "low": 1.0998,
            "close": 1.1002,
        }
    )
    observation, state = _breakout_observation(pd.DataFrame(rows), atr=0.0010)

    assert observation is not None
    assert observation.direction == -1
    assert state == 0.5


def test_combine_rewards_agreement_and_punishes_contradiction():
    agreed = combine(
        engine="test",
        version="1",
        observations=[
            Observation("a", "A", 1, 0.8, "a"),
            Observation("b", "B", 1, 0.6, "b"),
        ],
        data_points=100,
    )
    contested = combine(
        engine="test",
        version="1",
        observations=[
            Observation("a", "A", 1, 0.8, "a"),
            Observation("b", "B", -1, 0.8, "b"),
        ],
        data_points=100,
    )

    assert agreed.direction == "BUY"
    assert agreed.confidence == pytest.approx(0.7)
    assert contested.direction == "NONE"
    assert contested.confidence == 0.0


def test_combine_ignores_context_only_observations():
    assessment = combine(
        engine="test",
        version="1",
        observations=[Observation("range", "Range", 0, 0.0, "range")],
        data_points=100,
    )

    assert assessment.direction == "NONE"
    assert assessment.bias == 0.0
