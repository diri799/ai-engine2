from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from app.features.indicators import (
    add_indicators,
    atr,
    ema,
    format_price,
    macd,
    pip_size,
    rsi,
    session_for,
)


def test_ema_requires_full_period_and_matches_constant_series():
    series = pd.Series([5.0] * 10)
    values = ema(series, 5)
    assert values.iloc[:4].isna().all()
    assert values.iloc[4:].tolist() == [5.0] * 6


def test_rsi_is_100_for_an_uninterrupted_uptrend():
    series = pd.Series([float(i) for i in range(1, 40)])
    values = rsi(series, 14)
    assert values.iloc[-1] == pytest.approx(100.0)


def test_rsi_is_zero_for_an_uninterrupted_downtrend():
    series = pd.Series([float(40 - i) for i in range(40)])
    values = rsi(series, 14)
    assert values.iloc[-1] == pytest.approx(0.0)


def test_macd_histogram_is_line_minus_signal():
    series = pd.Series([1.0 + i * 0.01 for i in range(60)])
    line, signal, hist = macd(series)
    assert (hist.dropna() - (line - signal).dropna()).abs().max() < 1e-12


def test_atr_on_constant_range_candles():
    frame = pd.DataFrame(
        {
            "open": [1.0] * 40,
            "high": [1.001] * 40,
            "low": [1.000] * 40,
            "close": [1.0005] * 40,
        }
    )
    values = atr(frame, 5)
    assert values.iloc[-1] == pytest.approx(0.001)


def test_add_indicators_is_causal():
    frame = pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=220, freq="h", tz="UTC"),
            "open": [1.10 + i * 0.0001 for i in range(220)],
            "high": [1.101 + i * 0.0001 for i in range(220)],
            "low": [1.099 + i * 0.0001 for i in range(220)],
            "close": [1.1005 + i * 0.0001 for i in range(220)],
        }
    )
    full = add_indicators(frame)
    truncated = add_indicators(frame.iloc[:150])
    pd.testing.assert_series_equal(
        full.iloc[:150]["ema20"], truncated["ema20"], check_names=False
    )


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (8, "london"),
        (14, "london_new_york"),
        (19, "new_york"),
        (3, "tokyo"),
        (23, "sydney"),
        (5, "tokyo"),
    ],
)
def test_session_labels(hour: int, expected: str):
    stamp = datetime(2026, 1, 5, hour, 0, tzinfo=timezone.utc)
    assert session_for(stamp) == expected


def test_pip_size_and_formatting_per_pair():
    assert pip_size("USD/JPY") == pytest.approx(0.01)
    assert pip_size("EUR/USD") == pytest.approx(0.0001)
    assert format_price("EUR/USD", 1.1) == "1.10000"
    assert format_price("USD/JPY", 155.123) == "155.123"
