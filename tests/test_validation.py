from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api import analysis as analysis_api
from app.data.schemas import AnalysisRequest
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
