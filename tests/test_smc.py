from __future__ import annotations

import pandas as pd

from app.strategies.smc.fair_value_gaps import active_fvgs, find_fvgs
from app.strategies.smc.liquidity import find_pools, find_sweeps
from app.strategies.smc.order_blocks import find_order_blocks
from app.strategies.smc.structure import detect_structure, latest_event
from app.strategies.smc.swings import confirmed_at, find_swings

from tests.helpers import make_frame


def test_swing_confirmation_requires_right_hand_bars():
    frame = make_frame(
        [
            (1.0, 1.0, 0.9, 1.0),
            (1.0, 1.1, 1.0, 1.05),
            (1.2, 1.5, 1.2, 1.4),
            (1.1, 1.1, 1.0, 1.05),
            (0.95, 1.0, 0.9, 0.95),
        ]
    )
    swings = find_swings(frame)
    high = next(s for s in swings if s.kind == "high")
    assert high.index == 2
    assert high.price == 1.5
    assert high.confirmed_index == 4
    assert confirmed_at(swings, 3) == []
    assert confirmed_at(swings, 4) == [high]


def test_bos_emits_only_at_the_confirming_close():
    frame = make_frame(
        [
            (1.0, 1.0, 0.9, 1.0),
            (1.0, 1.1, 1.0, 1.05),
            (1.2, 1.5, 1.2, 1.4),
            (1.1, 1.1, 1.0, 1.05),
            (0.95, 1.0, 0.9, 0.95),
            (0.96, 1.02, 0.95, 1.0),
            (1.0, 1.2, 0.99, 1.15),
            (1.15, 1.6, 1.14, 1.55),
        ]
    )
    events = detect_structure(frame)
    bos = latest_event(events, "BOS")
    assert bos is not None
    assert bos.direction == "bullish"
    assert bos.level == 1.5
    assert bos.index == 7
    assert all(event.index <= 7 for event in events)


def test_pre_broken_level_does_not_generate_a_later_bos():
    frame = make_frame(
        [
            (1.0, 1.0, 0.9, 1.0),
            (1.0, 1.1, 1.0, 1.05),
            (1.2, 1.5, 1.2, 1.4),
            (1.1, 1.1, 1.0, 1.05),
            (1.5, 1.56, 1.45, 1.55),
            (1.55, 1.58, 1.5, 1.56),
            (1.55, 1.6, 1.5, 1.58),
        ]
    )
    assert detect_structure(frame) == []


def test_fvg_detection_is_deterministic():
    frame = make_frame(
        [
            (1.00, 1.00, 0.99, 1.00),
            (1.00, 1.10, 1.00, 1.08),
            (1.12, 1.15, 1.12, 1.14),
        ]
    )
    gaps = find_fvgs(frame)
    assert len(gaps) == 1
    gap = gaps[0]
    assert (gap.kind, gap.bottom, gap.top) == ("bullish", 1.00, 1.12)
    assert active_fvgs(gaps, "bullish", last_index=2) == gaps


def test_liquidity_pool_and_sweep():
    frame = make_frame([(1.45, 1.48, 1.44, 1.46) for _ in range(12)])
    frame.loc[10, "high"] = 1.52
    frame.loc[10, "close"] = 1.48

    swings = [
        type("S", (), {"index": 2, "time": frame["time"][2], "price": 1.50, "kind": "high", "confirmed_index": 4})(),
        type("S", (), {"index": 6, "time": frame["time"][6], "price": 1.50, "kind": "high", "confirmed_index": 8})(),
    ]
    pools = find_pools(frame, swings, atr_value=0.001)
    assert len(pools) == 1
    assert (pools[0].kind, pools[0].level, pools[0].touches) == ("buy_side", 1.50, 2)

    sweeps = find_sweeps(frame, pools)
    assert len(sweeps) == 1
    assert (sweeps[0].direction, sweeps[0].index, sweeps[0].level) == ("bearish", 10, 1.50)


def test_order_block_uses_last_opposite_candle_before_the_break():
    frame = make_frame(
        [
            (1.00, 1.01, 0.99, 1.00),
            (1.00, 1.03, 1.00, 1.02),
            (1.02, 1.04, 1.01, 1.03),
            (1.03, 1.05, 1.02, 1.04),
            (1.04, 1.06, 1.03, 1.05),
            (1.04, 1.05, 0.98, 0.99),
            (0.98, 1.00, 0.97, 0.98),
        ]
    )
    swing = type(
        "S", (), {"index": 4, "time": frame["time"][4], "price": 1.05, "kind": "low", "confirmed_index": 6}
    )()
    event = type(
        "E", (), {"kind": "BOS", "direction": "bearish", "index": 5, "time": frame["time"][5], "level": 1.05, "swing": swing, "displacement": 0.5}
    )()
    blocks = find_order_blocks(frame, [event])
    assert len(blocks) == 1
    block = blocks[0]
    assert block.kind == "bearish"
    assert block.top == 1.05
    assert block.bottom == 1.04
    assert block.structure_index == 5


def test_no_look_ahead_truncation_invariance():
    rows = []
    for i in range(80):
        base = 1.10 + 0.002 * (i % 10) - 0.001 * (i % 3)
        rows.append((base, base + 0.0015, base - 0.0015, base + 0.0004))
    frame = make_frame(rows)
    cut = 60
    full = [s for s in find_swings(frame) if s.confirmed_index <= cut - 1]
    partial = find_swings(frame.iloc[:cut])
    assert [(s.index, s.kind, s.price, s.confirmed_index) for s in full] == [
        (s.index, s.kind, s.price, s.confirmed_index) for s in partial
    ]
