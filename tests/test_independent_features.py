"""Exact-feature tests for the independent path.

These tests build a deterministic candle series whose closes are known, so the
expected feature values can be computed by hand. They also pin the extraction
provenance contract: a substituted value must never be reported as measured.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.data.schemas import Timeframe
from app.engines.regime_engine import analyse_regime
from app.features.indicators import add_indicators, session_for
from app.features.market_structure import analyse
from app.independent.features import (
    COMPUTED,
    FALLBACK,
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    FEATURE_UNITS,
    REQUIRED_FEATURES,
    UNAVAILABLE,
    extract_features,
    feature_schema,
)

STEP = 0.0001
START = 1.1000


def _frame(count: int = 260) -> pd.DataFrame:
    times = [datetime(2026, 3, 2, tzinfo=timezone.utc) + timedelta(minutes=5 * i) for i in range(count)]
    closes = np.array([START + STEP * i for i in range(count)], dtype=float)
    opens = closes - STEP / 2
    highs = closes + STEP / 4
    lows = closes - STEP * 3 / 4
    frame = pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(count, 1000.0),
        }
    )
    frame["session"] = [session_for(ts) for ts in times]
    return add_indicators(frame)


def _extract(frame: pd.DataFrame, higher: dict[str, pd.DataFrame] | None = None):
    structure = analyse(frame, None, "EURUSD", Timeframe("5m"))
    regime = analyse_regime(frame)
    return extract_features(frame, structure, regime, higher), structure


def test_known_candles_produce_the_expected_feature_values():
    frame = _frame()
    features, structure = _extract(frame)

    assert features.ready is True
    close = frame["close"].to_numpy(dtype=float)
    assert features.values["ret_1"] == pytest.approx(STEP / close[-2])
    assert features.values["ret_5"] == pytest.approx((close[-1] - close[-6]) / close[-6])
    assert features.values["ret_20"] == pytest.approx((close[-1] - close[-21]) / close[-21])
    assert features.values["body_ratio"] == pytest.approx(0.5, abs=1e-9)
    assert features.values["upper_wick_ratio"] == pytest.approx(0.25, abs=1e-9)
    assert features.values["lower_wick_ratio"] == pytest.approx(0.25, abs=1e-9)
    assert features.values["trend_efficiency_20"] == pytest.approx(1.0, abs=1e-9)
    assert features.values["atr_pct"] == pytest.approx(
        frame["atr14"].iloc[-1] / close[-1], rel=1e-9
    )
    span = structure.range_high - structure.range_low
    assert features.values["range_position"] == pytest.approx(
        (close[-1] - structure.range_low) / span, abs=1e-9
    )
    # Every named feature is present, finite and carries the documented unit.
    assert tuple(features.values) == FEATURE_NAMES
    for name, value in features.values.items():
        assert math.isfinite(value), name
        assert name in FEATURE_UNITS, name


def test_measured_features_are_labelled_computed_and_optional_context_is_not():
    frame = _frame()
    features, _ = _extract(frame)

    for name in REQUIRED_FEATURES:
        assert features.quality[name] == COMPUTED, name
    # No higher-timeframe data was supplied, so the context features are marked
    # as substitutes instead of pretending a neutral reading was measured.
    assert features.quality["mtf_agreement"] == FALLBACK
    assert features.quality["htf_bias"] == FALLBACK
    assert features.metadata["requiredFallback"] == []
    assert features.metadata["incomplete"] is False
    assert features.metadata["featureSchemaVersion"] == FEATURE_SCHEMA
    assert features.metadata["computedCount"] == sum(
        1 for status in features.quality.values() if status == COMPUTED
    )


def test_a_missing_required_input_is_reported_not_zero_filled():
    frame = _frame().drop(columns=["rsi14"])
    features, _ = _extract(frame)

    assert features.ready is True
    assert features.quality["rsi14"] == FALLBACK
    assert features.quality["rsi_distance"] == FALLBACK
    assert features.values["rsi14"] == 50.0
    assert "rsi14" in features.metadata["requiredFallback"]
    assert features.metadata["incomplete"] is True


def test_an_absent_atr_marks_every_atr_scaled_feature_as_a_substitute():
    frame = _frame()
    frame["atr14"] = np.nan
    features, _ = _extract(frame)

    for name in ("atr_pct", "atr_ratio", "macd_hist_atr", "ema20_dist_atr", "ema50_dist_atr"):
        assert features.quality[name] == FALLBACK, name
    assert features.metadata["incomplete"] is True
    assert any("ATR was unavailable" in note for note in features.notes)


def test_insufficient_history_has_no_values_and_no_optimistic_quality():
    frame = _frame(count=59)
    features = extract_features(
        frame,
        analyse(frame, None, "EURUSD", Timeframe("5m")),
        analyse_regime(frame),
    )

    assert features.ready is False
    assert features.values == {}
    assert set(features.quality.values()) == {UNAVAILABLE}
    assert features.metadata["incomplete"] is True
    assert features.metadata["featureCount"] == 0


def test_the_served_schema_matches_the_extraction_contract():
    schema = feature_schema()

    assert schema["version"] == FEATURE_SCHEMA
    assert schema["minBars"] >= 1
    served = [(item["name"], item["unit"]) for item in schema["features"]]  # type: ignore[index]
    assert [name for name, _ in served] == list(FEATURE_NAMES)
    assert served == [(name, FEATURE_UNITS[name]) for name in FEATURE_NAMES]
    assert all(unit and unit != "number" for _, unit in served)
    assert set(FEATURE_UNITS) == set(FEATURE_NAMES)
