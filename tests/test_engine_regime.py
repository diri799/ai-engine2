from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd

from app.engines.regime_engine import ALL_LABELS, MIN_BARS, analyse_regime
from tests.helpers import drifting_closes, price_frame

SUITABILITY_KEYS = {
    "trend_following",
    "breakout",
    "smc_structure",
    "mean_reversion",
    "reversal",
    "statistical",
}


def _assess(closes):
    return analyse_regime(price_frame(closes))


def _failed_breakout_frame(closes, pierce=0.0020, drop=0.0012):
    frame = price_frame(closes)
    prior_high = float(frame["high"].iloc[-23:-3].max())
    last_close = float(frame["close"].iloc[-2])
    failed_bar = {
        "time": frame["time"].iloc[-1] + timedelta(hours=1),
        "open": last_close,
        "high": prior_high + pierce,
        "low": last_close - 0.0002,
        "close": min(last_close - drop, prior_high - 0.0001),
    }
    return pd.concat([frame, pd.DataFrame([failed_bar])], ignore_index=True)


def _range_closes(count=180, width=0.0002, period=10):
    return [1.10 + width * ((index % period) - period / 2) / (period / 2) for index in range(count)]


def _volatility_expansion():
    quiet = [1.10 + 0.0002 * ((index % 10) - 5) / 5 for index in range(160)]
    closes = list(quiet)
    base = closes[-1]
    for index in range(60):
        base += 0.004 if index % 2 == 0 else -0.004
        closes.append(base)
    return closes


def _volatility_contraction():
    noisy = [1.10 + 0.003 * ((index % 8) - 4) / 4 for index in range(160)]
    closes = list(noisy)
    base = closes[-1]
    for index in range(60):
        base += 0.0001 if index % 2 == 0 else -0.0001
        closes.append(base)
    return closes


def test_insufficient_history_is_uncertain():
    regime = _assess(drifting_closes(0.0006, count=MIN_BARS - 1))

    assert regime.label == "uncertain"
    assert regime.confidence == 0.0
    assert regime.uncertainty == 1.0
    assert regime.trend_direction == 0
    assert regime.data_points == MIN_BARS - 1
    assert any("required" in note for note in regime.notes)


def test_uptrend_is_strong_bull():
    regime = _assess(drifting_closes(0.0008))

    assert regime.label == "strong_bull"
    assert regime.trend_direction == 1
    assert regime.confidence >= 0.70
    assert regime.suitability["trend_following"] > regime.suitability["mean_reversion"]


def test_downtrend_is_strong_bear():
    regime = _assess(drifting_closes(-0.0008))

    assert regime.label == "strong_bear"
    assert regime.trend_direction == -1
    assert regime.suitability["trend_following"] > regime.suitability["mean_reversion"]


def test_quiet_range_is_consolidation_without_direction():
    regime = _assess([1.10 + 0.00015 * (index % 3) for index in range(200)])

    assert regime.label == "consolidation"
    assert regime.trend_direction == 0
    assert regime.suitability["mean_reversion"] > regime.suitability["trend_following"]


def test_ambiguous_market_refuses_to_classify():
    regime = _assess(drifting_closes(0.0))

    assert regime.label == "uncertain"
    assert regime.confidence <= 0.35
    assert regime.trend_direction == 0


def test_volatility_expansion_is_flagged():
    regime = _assess(_volatility_expansion())

    assert regime.volatility_regime == "high"
    assert regime.label == "high_volatility"
    assert regime.features["regime.atr_ratio"] > 1.5


def test_volatility_contraction_is_reported():
    regime = _assess(_volatility_contraction())

    assert regime.volatility_regime == "low"
    assert regime.label in {"consolidation", "low_volatility", "sideways"}
    assert regime.features["regime.atr_ratio"] <= 0.7


def test_fresh_upside_breakout_is_labelled():
    regime = _assess(_range_closes() + [1.1040])

    assert regime.label == "breakout"
    assert regime.trend_direction == 1
    assert regime.features["regime.breakout"] == 1.0
    assert regime.suitability["breakout"] > regime.suitability["mean_reversion"]


def test_fresh_downside_breakout_is_labelled():
    regime = _assess(_range_closes() + [1.0960])

    assert regime.label == "breakout"
    assert regime.trend_direction == -1
    assert regime.features["regime.breakout"] == -1.0


def test_failed_breakout_raises_a_possible_reversal():
    frame = _failed_breakout_frame(drifting_closes(0.0005, count=200, amplitude=0.0015))
    regime = analyse_regime(frame)

    assert regime.label == "possible_reversal"
    # The prevailing direction is still reported as context.
    assert regime.trend_direction == 1
    assert regime.reversal_risk >= 0.5
    assert regime.confidence <= 0.75
    assert any("not a confirmed reversal" in note for note in regime.notes)
    assert regime.suitability["reversal"] > regime.suitability["trend_following"]


def test_suitability_is_explicitly_a_prior():
    regime = _assess(drifting_closes(0.0008))

    assert regime.suitability_basis == "prior"
    assert set(regime.suitability) == SUITABILITY_KEYS
    for value in regime.suitability.values():
        assert 0.0 <= value <= 1.0


def test_features_and_confidence_are_bounded():
    regime = _assess(drifting_closes(0.0006))

    for name, value in regime.features.items():
        assert math.isfinite(value), name
    assert 0.0 <= regime.confidence <= 1.0
    assert 0.0 <= regime.uncertainty <= 1.0
    assert regime.confidence + regime.uncertainty == 1.0
    one_hot = [
        value for name, value in regime.features.items() if name.startswith("regime.label.")
    ]
    assert len(one_hot) == len(ALL_LABELS)
    assert sum(one_hot) == 1.0


def test_assessment_is_deterministic():
    closes = drifting_closes(0.0006)
    first = analyse_regime(price_frame(closes))
    second = analyse_regime(price_frame(closes))

    assert first.as_dict() == second.as_dict()
