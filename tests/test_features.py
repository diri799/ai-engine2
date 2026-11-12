from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from app.config import FEATURE_SCHEMA_VERSION
from app.data.schemas import Bias, Direction, SetupType, Timeframe
from app.features.feature_builder import (
    FEATURE_NAMES,
    build_features,
    build_features_with_quality,
    vector,
)
from app.features.market_structure import MarketStructure
from app.strategies.candidates import Candidate

STAMP = datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc)


def structure(**overrides) -> MarketStructure:
    values = {
        "pair": "EUR/USD",
        "timeframe": Timeframe.H1,
        "swings": [],
        "events": [],
        "fvgs": [],
        "order_blocks": [],
        "pools": [],
        "sweeps": [],
        "trend": "bullish",
        "htf_bias": Bias.BULLISH,
        "htf_notes": "",
        "range_high": 1.12,
        "range_low": 1.08,
        "last_close": 1.10,
        "atr_last": 0.001,
        "summary": "",
    }
    values.update(overrides)
    return MarketStructure(**values)


def frame(**overrides) -> pd.DataFrame:
    row = {
        "time": STAMP,
        "open": 1.0990,
        "high": 1.1010,
        "low": 1.0980,
        "close": 1.1000,
        "atr14": 0.001,
        "rsi14": 60.0,
        "macd_hist": 0.0002,
        "ema20": 1.1010,
        "ema50": 1.1020,
        "ema200": 1.1050,
        "volatility_pct": 0.12,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def candidate(**overrides) -> Candidate:
    values = {
        "setup_type": SetupType.BOS_CONTINUATION,
        "direction": Direction.BUY,
        "entry_type": "limit",
        "entry_low": 1.0990,
        "entry_high": 1.1010,
        "entry_ref": 1.1000,
        "stop": 1.0980,
        "targets": [1.1040],
        "reward_risk": 2.0,
        "expires_at": STAMP,
        "invalidation": [],
        "evidence": [],
        "reasons": [],
        "zone_source": "structure_level",
        "event_index": 10,
        "score": 70.0,
    }
    values.update(overrides)
    return Candidate(**values)


def test_feature_names_and_vector_order_are_stable():
    features = build_features(frame(), structure(), "trending_up", candidate(), STAMP)
    assert list(features) == FEATURE_NAMES
    values = vector(features)
    assert values == [features[name] for name in FEATURE_NAMES]


def test_known_inputs_produce_known_feature_values():
    features = build_features(frame(), structure(), "trending_up", candidate(), STAMP)

    assert features["htf_alignment"] == 1.0
    assert features["local_trend"] == 1.0
    assert features["direction_buy"] == 1.0
    assert features["setup_bos"] == 1.0
    assert features["entry_distance_atr"] == pytest.approx(0.0)
    assert features["stop_distance_atr"] == pytest.approx(2.0)
    assert features["rsi_centered"] == pytest.approx(0.2)
    assert features["macd_hist_atr"] == pytest.approx(0.2)
    assert features["atr_pct"] == pytest.approx(0.12)
    assert features["ema20_dist_atr"] == pytest.approx(-1.0)
    assert features["ema50_dist_atr"] == pytest.approx(-2.0)
    assert features["ema200_dist_atr"] == pytest.approx(-5.0)
    assert features["ema_stack_atr"] == pytest.approx(-1.0)
    assert features["session_london"] == 1.0


def test_measured_inputs_are_reported_as_complete():
    _, quality = build_features_with_quality(frame(), structure(), "trending_up", candidate(), STAMP)
    assert quality == {
        "schemaVersion": FEATURE_SCHEMA_VERSION,
        "fallbackInputs": [],
        "complete": True,
    }


def test_missing_inputs_are_reported_instead_of_hidden():
    broken = frame(rsi14=None, ema50=float("nan"), volatility_pct=float("inf"))
    features, quality = build_features_with_quality(
        broken, structure(), "trending_up", candidate(), STAMP
    )

    assert quality["complete"] is False
    assert quality["fallbackInputs"] == ["ema50", "rsi14", "volatility_pct"]
    # Each substitute is a neutral value; the point of the test is that it is
    # reported, so a dataset builder can drop the sample.
    assert features["rsi_centered"] == pytest.approx(0.0)
    assert features["atr_pct"] == pytest.approx(0.0)
    assert features["ema50_dist_atr"] == pytest.approx(0.0)
    assert features["ema20_dist_atr"] == pytest.approx(-1.0)


def test_a_missing_atr_is_reported_and_never_silently_used():
    no_atr = structure(atr_last=None)
    features, quality = build_features_with_quality(
        frame(), no_atr, "trending_up", candidate(), STAMP
    )
    assert "atr14" in quality["fallbackInputs"]
    assert quality["complete"] is False
    # Guarded against division by zero, not presented as a measured ATR.
    assert all(value == value for value in features.values())
