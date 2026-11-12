from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.api import analysis as analysis_api
from app.data.schemas import AnalysisRequest, Timeframe
from app.data.validation import DataValidationError, prepare
from tests.helpers import BASE, make_request


def test_prepare_keeps_only_completed_candles():
    payload = make_request(count=80, complete_last=False)
    prepared = prepare(AnalysisRequest(**payload))
    assert prepared.quality.candleCounts["1h"] == 79
    assert all(frame["time"].is_monotonic_increasing for frame in prepared.frames.values())


def test_prepare_rejects_future_candles():
    payload = make_request(count=80)
    future = dict(payload["candles"]["1h"][-1])
    future["time"] = (BASE + timedelta(hours=200)).isoformat()
    payload["candles"]["1h"].append(future)
    prepared = prepare(AnalysisRequest(**payload))
    assert prepared.quality.candleCounts["1h"] == 80


def test_prepare_flags_stale_data():
    payload = make_request(count=80)
    payload["asOf"] = (BASE + timedelta(hours=200)).isoformat()
    prepared = prepare(AnalysisRequest(**payload))
    assert prepared.quality.fresh is False
    assert any("stale" in warning for warning in prepared.quality.warnings)


def test_prepare_rejects_schema_mismatch():
    payload = make_request(count=80)
    payload["schemaVersion"] = "2.0.0"
    with pytest.raises(DataValidationError):
        prepare(AnalysisRequest(**payload))


def test_prepare_requires_target_timeframe():
    payload = make_request(count=80)
    payload["candles"] = {"4h": payload["candles"]["1h"]}
    with pytest.raises(DataValidationError):
        prepare(AnalysisRequest(**payload))


def test_prepare_deduplicates_repeated_candles_keeping_the_latest():
    payload = make_request(count=80)
    repeated = dict(payload["candles"]["1h"][-2])
    # Inside the bar's own high/low, so only the duplicate rule can act on it.
    repeated["close"] = "1.10850"
    payload["candles"]["1h"].append(repeated)

    prepared = prepare(AnalysisRequest(**payload))

    assert prepared.quality.candleCounts["1h"] == 80
    frame = prepared.frames[Timeframe.H1]
    assert frame["time"].is_unique
    selected = frame.loc[frame["time"] == pd.Timestamp(repeated["time"]), "close"]
    assert selected.iloc[0] == pytest.approx(1.1085)


def test_prepare_discards_invalid_ohlc_and_reports_it():
    payload = make_request(count=80)
    inconsistent = dict(payload["candles"]["1h"][10])
    inconsistent["high"] = "1.00000"
    payload["candles"]["1h"][10] = inconsistent
    zero = dict(payload["candles"]["1h"][11])
    zero["open"] = "0"
    zero["low"] = "0"
    zero["close"] = "0"
    payload["candles"]["1h"][11] = zero

    prepared = prepare(AnalysisRequest(**payload))

    assert prepared.quality.candleCounts["1h"] == 78
    assert any("discarded 2 structurally invalid" in w for w in prepared.quality.warnings)


def test_prepare_reports_gaps_without_filling_them():
    payload = make_request(count=80)
    del payload["candles"]["1h"][40]

    prepared = prepare(AnalysisRequest(**payload))

    assert prepared.quality.candleCounts["1h"] == 79
    gaps = [gap for gap in prepared.quality.gaps if gap["timeframe"] == "1h"]
    assert len(gaps) == 1
    assert gaps[0]["missingCandles"] == 1
    # The frame still holds only bars the provider actually sent.
    assert len(prepared.frames[Timeframe.H1]) == 79


def test_prepare_normalises_offset_timestamps_to_utc():
    payload = make_request(count=80)
    last = payload["candles"]["1h"][-1]
    utc_time = datetime.fromisoformat(last["time"])
    # Same instant, written with a +02:00 offset.
    last["time"] = utc_time.astimezone(timezone(timedelta(hours=2))).isoformat()

    prepared = prepare(AnalysisRequest(**payload))

    assert prepared.quality.candleCounts["1h"] == 80
    assert prepared.frames[Timeframe.H1]["time"].iloc[-1] == pd.Timestamp(utc_time)
    assert prepared.quality.lastCandleTime == utc_time


def test_prepare_drops_a_bar_that_closes_after_as_of():
    payload = make_request(count=80)
    as_of = datetime.fromisoformat(payload["asOf"])

    # The last bar closes exactly at asOf and is still usable.
    assert prepare(AnalysisRequest(**payload)).quality.candleCounts["1h"] == 80

    payload["asOf"] = (as_of - timedelta(seconds=1)).isoformat()

    assert prepare(AnalysisRequest(**payload)).quality.candleCounts["1h"] == 79


def test_inconsistent_pair_naming_is_rejected_at_the_boundary():
    for pair in ("eur/usd", "EURUSD", "EUR/US", " EUR/USD"):
        payload = make_request(count=80)
        payload["pair"] = pair
        with pytest.raises(ValidationError):
            AnalysisRequest(**payload)


def test_service_token_is_required(monkeypatch):
    monkeypatch.setattr(
        analysis_api, "get_settings", lambda: SimpleNamespace(service_token="secret")
    )
    with pytest.raises(HTTPException) as missing:
        analysis_api.require_service_token(None)
    assert missing.value.status_code == 401

    with pytest.raises(HTTPException) as wrong:
        analysis_api.require_service_token("wrong")
    assert wrong.value.status_code == 401

    assert analysis_api.require_service_token("secret") is None


def test_service_token_unconfigured_returns_503(monkeypatch):
    monkeypatch.setattr(
        analysis_api, "get_settings", lambda: SimpleNamespace(service_token="")
    )
    with pytest.raises(HTTPException) as error:
        analysis_api.require_service_token("anything")
    assert error.value.status_code == 503
