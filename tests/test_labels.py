from __future__ import annotations

from app.evaluation.labels import label_candidate
from tests.helpers import make_candidate, make_frame


def test_market_entry_target_label():
    frame = make_frame(
        [
            (1.100, 1.101, 1.099, 1.100),
            (1.100, 1.130, 1.100, 1.120),
            (1.120, 1.125, 1.118, 1.122),
        ]
    )
    result = label_candidate(frame, 0, make_candidate(), horizon_bars=3)
    assert (result.label, result.outcome, result.entry_index) == (1, "target", 0)


def test_same_bar_stop_and_target_is_ambiguous_and_excluded():
    frame = make_frame(
        [
            (1.100, 1.101, 1.099, 1.100),
            (1.100, 1.130, 1.080, 1.100),
            (1.100, 1.105, 1.098, 1.102),
        ]
    )
    result = label_candidate(frame, 0, make_candidate(), horizon_bars=3)
    assert result.label is None
    assert result.outcome == "ambiguous"


def test_stop_before_target_labels_zero():
    frame = make_frame(
        [
            (1.100, 1.101, 1.099, 1.100),
            (1.100, 1.102, 1.085, 1.090),
            (1.090, 1.095, 1.088, 1.092),
        ]
    )
    result = label_candidate(frame, 0, make_candidate(), horizon_bars=3)
    assert (result.label, result.outcome) == (0, "stop")


def test_neither_barrier_labels_expired_zero():
    frame = make_frame(
        [
            (1.100, 1.101, 1.099, 1.100),
            (1.100, 1.105, 1.095, 1.100),
            (1.100, 1.106, 1.096, 1.101),
        ]
    )
    result = label_candidate(frame, 0, make_candidate(), horizon_bars=2)
    assert (result.label, result.outcome) == (0, "expired")


def test_limit_entry_scans_for_fill_after_the_signal_bar():
    frame = make_frame(
        [
            (1.100, 1.101, 1.099, 1.100),
            (1.100, 1.102, 1.094, 1.096),
            (1.096, 1.130, 1.095, 1.120),
        ]
    )
    candidate = make_candidate(
        entry_type="limit",
        entry_low=1.090,
        entry_high=1.095,
        entry_ref=1.095,
        stop=1.080,
        target=1.120,
    )
    result = label_candidate(frame, 0, candidate, horizon_bars=3)
    assert result.outcome == "target"
    assert result.entry_index == 1
    assert result.label == 1


def test_limit_entry_never_filled_is_excluded():
    frame = make_frame(
        [
            (1.100, 1.101, 1.099, 1.100),
            (1.100, 1.105, 1.097, 1.103),
            (1.103, 1.108, 1.100, 1.105),
        ]
    )
    candidate = make_candidate(
        entry_type="limit",
        entry_low=1.090,
        entry_high=1.095,
        entry_ref=1.095,
        stop=1.080,
        target=1.120,
    )
    result = label_candidate(frame, 0, candidate, horizon_bars=3)
    assert result.label is None
    assert result.outcome == "no_entry"
