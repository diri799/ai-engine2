"""Triple-barrier labels for independently generated trades.

The independent path derives its own entry, stop and first target. This module
labels those levels against later completed bars using the same conservative
conventions as ``app.evaluation.labels``:

* a market entry fills at the signal close;
* the first target must be reached before the stop, within ``horizon_bars``;
* a single bar touching both barriers is AMBIGUOUS and is excluded;
* neither barrier inside the horizon is a loss (label 0);
* no spread, slippage or commission is modelled.

Nothing here reads SMC setups, rule strategies or future bars as features.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

VALID_DIRECTIONS = {"BUY", "SELL"}


@dataclass(frozen=True)
class IndependentLabel:
    label: int | None
    outcome: str  # "target" | "stop" | "expired" | "ambiguous" | "no_entry"
    bars_to_resolve: int | None
    entry_index: int | None
    mfe_r: float | None
    mae_r: float | None


def label_independent_trade(
    frame: pd.DataFrame,
    signal_index: int,
    *,
    direction: str,
    entry: float,
    stop: float,
    target: float,
    horizon_bars: int,
) -> IndependentLabel:
    if horizon_bars <= 0 or signal_index >= len(frame) - 1:
        return IndependentLabel(None, "no_entry", None, None, None, None)
    if direction not in VALID_DIRECTIONS:
        return IndependentLabel(None, "no_entry", None, None, None, None)

    is_buy = direction == "BUY"
    risk = abs(entry - stop)
    if risk <= 0:
        return IndependentLabel(None, "no_entry", None, None, None, None)

    entry_index = signal_index
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    max_favourable = 0.0
    max_adverse = 0.0
    end = min(len(frame), entry_index + horizon_bars + 1)
    for index in range(entry_index + 1, end):
        if is_buy:
            favourable = (highs[index] - entry) / risk
            adverse = (entry - lows[index]) / risk
            hit_target = highs[index] >= target
            hit_stop = lows[index] <= stop
        else:
            favourable = (entry - lows[index]) / risk
            adverse = (highs[index] - entry) / risk
            hit_target = lows[index] <= target
            hit_stop = highs[index] >= stop
        max_favourable = max(max_favourable, favourable)
        max_adverse = max(max_adverse, adverse)
        if hit_target and hit_stop:
            return IndependentLabel(
                None,
                "ambiguous",
                index - entry_index,
                entry_index,
                round(max_favourable, 4),
                round(max_adverse, 4),
            )
        if hit_stop:
            return IndependentLabel(
                0,
                "stop",
                index - entry_index,
                entry_index,
                round(max_favourable, 4),
                round(max_adverse, 4),
            )
        if hit_target:
            return IndependentLabel(
                1,
                "target",
                index - entry_index,
                entry_index,
                round(max_favourable, 4),
                round(max_adverse, 4),
            )
    return IndependentLabel(
        0,
        "expired",
        end - entry_index,
        entry_index,
        round(max_favourable, 4),
        round(max_adverse, 4),
    )
