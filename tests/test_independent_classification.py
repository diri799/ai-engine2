from __future__ import annotations

from app.independent import learning
from app.independent.learning import VerifiedOutcome, _stat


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
