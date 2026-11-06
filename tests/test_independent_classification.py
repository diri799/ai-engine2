from __future__ import annotations

from app.independent import learning
from app.independent.learning import VerifiedOutcome, _drift_insight, _stat
from app.independent.thresholds import MIN_DRIFT_EVIDENCE, MIN_EVIDENCE


def _row(status: str, entry_reached: bool, realized_r: float | None = 0.0) -> VerifiedOutcome:
    return VerifiedOutcome(
        prediction_id=f"p-{status}-{entry_reached}",
        pair="EUR/USD",
        timeframe="1h",
        direction="BUY",
        action="BUY",
        regime="trending",
        session="london",
        status=status,
        realized_r=realized_r,
        resolved_at="2026-01-01T00:00:00+00:00",
        entry_reached=entry_reached,
    )


def test_target_is_a_win():
    stat = _stat("pair", "EUR/USD", [_row("TARGET_REACHED", True)])
    assert (stat.wins, stat.losses, stat.decisive) == (1, 0, 1)


def test_stop_is_a_loss():
    stat = _stat("pair", "EUR/USD", [_row("STOP_REACHED", True, -1.0)])
    assert (stat.wins, stat.losses, stat.decisive) == (0, 1, 1)


def test_expired_with_entry_is_a_loss():
    stat = _stat("pair", "EUR/USD", [_row("EXPIRED", True, -0.2)])
    assert (stat.wins, stat.losses, stat.not_filled) == (0, 1, 0)
    assert stat.loss_expired == 1


def test_expired_without_entry_is_not_filled():
    stat = _stat("pair", "EUR/USD", [_row("EXPIRED", False, None)])
    assert (stat.wins, stat.losses, stat.not_filled) == (0, 0, 1)


def test_ambiguous_with_entry_is_a_loss_without_expectancy():
    stat = _stat("pair", "EUR/USD", [_row("AMBIGUOUS", True, None)])
    assert (stat.losses, stat.loss_ambiguous, stat.expectancy_r) == (1, 1, None)


def test_ambiguous_without_entry_is_not_filled():
    stat = _stat("pair", "EUR/USD", [_row("AMBIGUOUS", False, None)])
    assert (stat.losses, stat.not_filled) == (0, 1)


def test_invalidated_is_not_filled():
    stat = _stat("pair", "EUR/USD", [_row("INVALIDATED", False, None)])
    assert (stat.losses, stat.not_filled) == (0, 1)


def test_loss_breakdown_and_scored():
    stat = _stat(
        "pair",
        "EUR/USD",
        [_row("STOP_REACHED", True), _row("EXPIRED", True), _row("AMBIGUOUS", True), _row("TARGET_REACHED", True)],
    )
    assert (stat.loss_stop, stat.loss_expired, stat.loss_ambiguous) == (1, 1, 1)
    assert (stat.wins, stat.losses, stat.scored) == (1, 3, 4)
    assert stat.win_rate == 0.25


def test_old_record_without_entry_reached_defaults_by_status():
    outcome = learning.parse_outcome(
        {
            "predictionId": "old-1",
            "pair": "EUR/USD",
            "timeframe": "1h",
            "direction": "BUY",
            "action": "BUY",
            "regime": "trending",
            "status": "EXPIRED",
            "realizedR": -0.3,
        }
    )
    assert outcome.entry_reached is False
    target = learning.parse_outcome(
        {
            "predictionId": "old-2",
            "pair": "EUR/USD",
            "timeframe": "1h",
            "direction": "BUY",
            "action": "BUY",
            "regime": "trending",
            "status": "TARGET_REACHED",
            "realizedR": 2.0,
        }
    )
    assert target.entry_reached is True


def test_ingest_corrects_entry_reached_on_stored_expiry(tmp_path):
    from app.independent import learning

    legacy = {
        "predictionId": "legacy-1",
        "pair": "EUR/USD",
        "timeframe": "1h",
        "direction": "BUY",
        "action": "BUY",
        "regime": "trending",
        "status": "EXPIRED",
        "realizedR": -0.3,
    }

    first = learning.ingest([legacy], directory=tmp_path)
    assert first["ingested"] == 1
    assert learning.load_outcomes(tmp_path)["legacy-1"].entry_reached is False

    corrected = {**legacy, "entryReached": True}
    second = learning.ingest([corrected], directory=tmp_path)
    assert second["ingested"] == 1
    stored = learning.load_outcomes(tmp_path)["legacy-1"]
    assert stored.entry_reached is True
    assert learning.summarise([stored])["overall"]["losses"] == 1


def test_ingest_keeps_a_different_terminal_outcome(tmp_path):
    from app.independent import learning

    base = {
        "predictionId": "conflict-1", "pair": "EUR/USD", "timeframe": "1h",
        "direction": "BUY", "action": "BUY", "regime": "trending",
        "status": "STOP_REACHED", "realizedR": -1.0, "entryReached": True,
    }
    learning.ingest([base], directory=tmp_path)
    result = learning.ingest([{**base, "status": "TARGET_REACHED", "realizedR": 2.0}], directory=tmp_path)
    assert result["conflicts"] == 1
    assert learning.load_outcomes(tmp_path)["conflict-1"].status == "STOP_REACHED"


def test_non_boolean_entry_reached_is_rejected():
    import pytest
    from app.independent import learning

    with pytest.raises(ValueError):
        learning.parse_outcome(
            {
                "predictionId": "bad-1", "pair": "EUR/USD", "timeframe": "1h",
                "direction": "BUY", "action": "BUY", "regime": "trending",
                "status": "EXPIRED", "entryReached": 1,
            }
        )


def test_legacy_scope_stat_loads_with_zeroed_counters():
    from app.independent.learning import ScopeStat

    stat = ScopeStat.from_dict(
        {"scope": "pair", "key": "EUR/USD", "sample": 3, "actionable": 3,
         "decisive": 2, "wins": 1, "losses": 1, "winRate": 0.5,
         "expectancyR": 0.2, "totalR": 0.4}
    )
    assert (stat.not_filled, stat.loss_stop, stat.loss_expired, stat.loss_ambiguous, stat.scored) == (0, 0, 0, 0, 0)


def _drift_row(index: int, status: str, realized_r: float) -> VerifiedOutcome:
    return VerifiedOutcome(
        prediction_id=f"drift-{index}",
        pair="EUR/USD",
        timeframe="1h",
        direction="BUY",
        action="BUY",
        regime="trending",
        session="london",
        status=status,
        realized_r=realized_r,
        resolved_at=f"2026-01-01T00:{index:02d}:00+00:00",
    )


def test_drift_ignores_a_not_filled_expiry():
    from dataclasses import replace

    # A flat recent window, so only the not-filled row below could push drift.
    total = MIN_DRIFT_EVIDENCE + MIN_EVIDENCE
    scored = [
        _drift_row(index, "TARGET_REACHED", 1.0 if index < total - 16 else 0.0)
        for index in range(total)
    ]
    not_filled = VerifiedOutcome(
        prediction_id="drift-not-filled",
        pair="EUR/USD",
        timeframe="1h",
        direction="BUY",
        action="BUY",
        regime="trending",
        session="london",
        status="EXPIRED",
        realized_r=-5.0,
        resolved_at="2026-01-01T00:59:00+00:00",
        entry_reached=False,
    )

    assert _stat("overall", "all", scored).scored == 50
    # The not-filled expiry is the only negative value, so it cannot move drift.
    assert _drift_insight([*scored, not_filled]) is None
    # Control: the same row, once entered, is a real loss and does move drift.
    filled = replace(not_filled, entry_reached=True)
    assert _drift_insight([*scored, filled]) is not None
