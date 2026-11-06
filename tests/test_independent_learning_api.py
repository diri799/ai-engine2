from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

# The service-token dependency reads the ``x-service-token`` header
# (``require_service_token(x_service_token=Header(...))``), matching the rest of
# the engine's internal contract; an ``Authorization: Bearer`` header is ignored.
HEADERS = {"x-service-token": "test-service-token"}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    yield TestClient(app)
    get_settings.cache_clear()


def _trade(i: int) -> dict:
    return {
        "tradeId": f"t-{i}",
        "predictionId": None,
        "signalId": None,
        "source": "MANUAL",
        "pair": "EUR/USD",
        "direction": "SELL",
        "regime": None,
        "timeframe": None,
        "outcome": "WIN",
        "outcomeStatus": None,
        "realizedR": 1.5,
        "openedAt": "2026-01-01T00:00:00+00:00",
        "closedAt": "2026-01-01T01:00:00+00:00",
        "fingerprint": f"fp-{i}",
    }


def test_trades_only_batch_is_accepted(client: TestClient):
    response = client.post(
        "/independent/learn", json={"executedTrades": [_trade(1)]}, headers=HEADERS
    )
    assert response.status_code == 200
    body = response.json()
    assert body["tradesIngested"] == 1
    assert body["report"]["executedCount"] == 1


def test_empty_batch_is_still_rejected(client: TestClient):
    response = client.post("/independent/learn", json={}, headers=HEADERS)
    assert response.status_code == 400


def test_learning_state_exposes_executed_section(client: TestClient):
    client.post("/independent/learn", json={"executedTrades": [_trade(1)]}, headers=HEADERS)
    response = client.get("/independent/learning", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["executedCount"] == 1
    assert body["executed"]["wins"] == 1
    assert body["executed"]["minTradeAdaptationEvidence"] == 30


def test_empty_learning_state_matches_the_executed_shape(client: TestClient):
    response = client.get("/independent/learning", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["executedCount"] == 0
    assert body["executed"]["overall"]["scored"] == 0
    assert set(body["executed"]) >= {
        "overall", "count", "wins", "losses", "breakeven", "winRate",
        "expectancyR", "minTradeEvidence", "minTradeAdaptationEvidence",
        "byPair", "byRegime", "byDirection", "bySource", "insights",
        "conflicts", "executedCount",
    }


def test_malformed_trade_is_counted_not_fatal(client: TestClient):
    bad = _trade(2)
    bad["outcome"] = "MAYBE"
    response = client.post(
        "/independent/learn", json={"executedTrades": [bad]}, headers=HEADERS
    )
    assert response.status_code == 200
    assert response.json()["tradesRejected"] == 1
    assert response.json()["tradesIngested"] == 0
