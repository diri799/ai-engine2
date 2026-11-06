from __future__ import annotations

from pathlib import Path

import pytest

from app.independent import executed


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return tmp_path / "independent"


def _trade(trade_id: str = "t-1", **overrides):
    payload = {
        "tradeId": trade_id,
        "predictionId": "p-1",
        "signalId": None,
        "source": "AUTO_TRACKED",
        "pair": "EUR/USD",
        "direction": "BUY",
        "regime": "trending",
        "timeframe": "1h",
        "outcome": "WIN",
        "outcomeStatus": "TARGET_REACHED",
        "realizedR": 2.0,
        "openedAt": "2026-01-01T00:00:00+00:00",
        "closedAt": "2026-01-01T04:00:00+00:00",
        "fingerprint": "fp-1",
    }
    payload.update(overrides)
    return payload


def test_ingest_is_idempotent(store: Path):
    first = executed.ingest_trades([_trade()], directory=store)
    second = executed.ingest_trades([_trade()], directory=store)
    assert (first["ingested"], first["rejected"]) == (1, 0)
    assert (second["ingested"], second["unchanged"], second["updated"]) == (0, 1, 0)
    assert len(executed.load_trades(store)) == 1


def test_changed_fingerprint_replaces_the_record(store: Path):
    executed.ingest_trades([_trade()], directory=store)
    result = executed.ingest_trades(
        [_trade(outcome="LOSS", outcomeStatus="STOP_REACHED", realizedR=-1.0, fingerprint="fp-2")],
        directory=store,
    )
    assert result["updated"] == 1
    stored = executed.load_trades(store)["t-1"]
    assert stored.outcome == "LOSS"
    assert stored.realized_r == -1.0


def test_open_and_unknown_outcomes_are_rejected(store: Path):
    result = executed.ingest_trades(
        [_trade("a", outcome="OPEN"), _trade("b", outcome="MAYBE")], directory=store
    )
    assert result["rejected"] == 2
    assert executed.load_trades(store) == {}


def test_non_finite_r_is_rejected(store: Path):
    result = executed.ingest_trades([_trade(realizedR=float("inf"))], directory=store)
    assert result["rejected"] == 1


def test_summary_separates_sources_and_excludes_breakeven_from_hit_rate():
    records = [
        executed.parse_trade(_trade("a", realizedR=1.0)),
        executed.parse_trade(_trade("b", outcome="LOSS", outcomeStatus="STOP_REACHED", realizedR=-1.0)),
        executed.parse_trade(_trade("c", outcome="BREAKEVEN", outcomeStatus=None, realizedR=0.0, source="MANUAL")),
    ]
    summary = executed.summarise_trades(records)
    assert (summary["wins"], summary["losses"], summary["breakeven"]) == (1, 1, 1)
    assert summary["winRate"] == 0.5
    assert summary["bySource"] == {"AUTO_TRACKED": 2, "MANUAL": 1}
    assert summary["byPair"][0]["key"] == "EUR/USD"
    assert summary["byPair"][0]["sample"] == 3
