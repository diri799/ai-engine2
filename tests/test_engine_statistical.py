from __future__ import annotations

import math

from app.engines.statistical_engine import (
    MIN_BARS,
    MIN_CONDITIONAL_SAMPLES,
    _frequency_evidence,
    _wilson_interval,
    analyse_statistical,
)
from tests.helpers import drifting_closes, price_frame


def _assess(closes):
    return analyse_statistical(price_frame(closes), pair="EUR/USD", timeframe="1h")


def _observation(assessment, key):
    return next(item for item in assessment.observations if item.key == key)


def test_insufficient_history_declines_to_judge():
    assessment = _assess(drifting_closes(0.0006, count=MIN_BARS - 1))

    assert assessment.status == "insufficient_data"
    assert assessment.direction == "NONE"
    assert assessment.confidence == 0.0
    assert assessment.data_points == MIN_BARS - 1


def test_zero_variance_sample_declines():
    assessment = _assess([1.10] * 120)

    assert assessment.status == "insufficient_data"
    assert assessment.direction == "NONE"
    assert any("no variance" in note for note in assessment.notes)


def test_weak_interval_is_never_directional():
    # 60% from 30 bars has a confidence interval that straddles a coin flip.
    assert _frequency_evidence(0.60, MIN_CONDITIONAL_SAMPLES) == (0, 0.0)
    low, high = _wilson_interval(6, 10)
    assert low < 0.5 < high
    assert _wilson_interval(95, 100)[0] > 0.85


def test_small_state_sample_is_recorded_but_not_scored():
    closes = [1.10 + (0.0003 if index % 2 else 0.0) for index in range(75)]
    closes += [1.10 + 0.0002 * (index + 1) for index in range(25)]
    assessment = _assess(closes)

    conditional = _observation(assessment, "conditional_frequency")
    assert conditional.direction == 0
    assert conditional.weight == 0.0
    assert conditional.value is None
    assert "no conditional frequency is used" in conditional.description
    assert assessment.features["stat.conditional_samples"] < MIN_CONDITIONAL_SAMPLES
    assert "stat.conditional_probability" not in assessment.features


def test_uptrend_turns_empirical_frequency_bullish():
    assessment = _assess(drifting_closes(0.0008))

    assert assessment.status == "ok"
    assert assessment.direction == "BUY"
    conditional = _observation(assessment, "conditional_frequency")
    assert conditional.direction == 1
    assert conditional.weight > 0.0
    assert conditional.value is not None and conditional.value > 0.5
    assert "90% interval" in conditional.description
    assert assessment.features["stat.conditional_samples"] >= MIN_CONDITIONAL_SAMPLES


def test_downtrend_turns_empirical_frequency_bearish():
    assessment = _assess(drifting_closes(-0.0008))

    assert assessment.direction == "SELL"
    assert _observation(assessment, "conditional_frequency").direction == -1


def test_mean_reverting_returns_fade_the_last_move():
    closes = [1.10 + 0.001 * (index % 2) for index in range(120)]
    assessment = _assess(closes)

    persistence = _observation(assessment, "return_autocorrelation")
    assert "mean-reverting" in persistence.description
    assert persistence.value is not None and persistence.value < 0
    # The final bar closed up, so reversion points down.
    assert persistence.direction == -1
    assert assessment.direction == "SELL"


def test_flat_market_reports_no_direction():
    assessment = _assess(drifting_closes(0.0))

    assert assessment.direction == "NONE"
    assert assessment.confidence < 0.25


def test_features_and_observations_are_finite_and_bounded():
    assessment = _assess(drifting_closes(0.0006))

    for name, value in assessment.features.items():
        assert math.isfinite(value), name
    for observation in assessment.observations:
        assert -1 <= observation.direction <= 1
        assert 0.0 <= observation.weight <= 1.0
        assert observation.value is None or math.isfinite(observation.value)
    assert 0.0 <= assessment.confidence <= 1.0
    assert -1.0 <= assessment.bias <= 1.0


def test_assessment_is_deterministic():
    closes = drifting_closes(0.0006)
    first = analyse_statistical(price_frame(closes), pair="EUR/USD", timeframe="1h")
    second = analyse_statistical(price_frame(closes), pair="EUR/USD", timeframe="1h")

    assert first.as_dict() == second.as_dict()


def test_session_effect_is_skipped_without_session_column():
    assessment = _assess(drifting_closes(0.0006))

    assert all(item.key != "session_effect" for item in assessment.observations)
    assert assessment.features["stat.session_mean_return"] == 0.0
