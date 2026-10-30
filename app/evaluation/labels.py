"""Triple-barrier labelling for supervised training.

Prediction target (documented):
    Given an eligible setup published at the close of bar *t*, with its
    specified entry zone, stop and first target, estimate the probability that
    the first target is reached before the stop within ``horizon_bars`` bars,
    under these conservative rules:

    * a limit entry fills at the near edge of the entry zone (BUY: zone high,
      SELL: zone low);
    * a market entry fills at the signal close;
    * if a single bar touches both target and stop the outcome is AMBIGUOUS
      and the sample is excluded from training;
    * if neither barrier is hit within the horizon the label is 0 (the target
      was not reached first);
    * no spread, slippage or commission is modelled in labels. Costs must be
      accounted for when interpreting any result.

Labels are built from future bars and are therefore never features.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from app.strategies.candidates import Candidate


@dataclass(frozen=True)
class LabelResult:
    label: int | None
    outcome: str  # "target" | "stop" | "expired" | "ambiguous" | "no_entry"
    bars_to_resolve: int | None
    entry_index: int | None
    mfe_r: float | None
    mae_r: float | None


def label_candidate(
    frame: pd.DataFrame,
    signal_index: int,
    candidate: Candidate,
    horizon_bars: int,
) -> LabelResult:
    if horizon_bars <= 0 or signal_index >= len(frame) - 1:
        return LabelResult(None, "no_entry", None, None, None, None)

    is_buy = candidate.direction.value == "BUY"
    entry = candidate.entry_ref
    stop = candidate.stop
    target = candidate.targets[0]
    risk = abs(entry - stop)
    if risk <= 0:
        return LabelResult(None, "no_entry", None, None, None, None)

    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    entry_index: int | None = None

    if candidate.entry_type == "market":
        entry_index = signal_index
    else:
        zone_high = candidate.entry_high
        zone_low = candidate.entry_low
        for index in range(signal_index + 1, min(len(frame), signal_index + horizon_bars + 1)):
            if is_buy and lows[index] <= zone_high:
                entry_index = index
                entry = zone_high
                break
            if not is_buy and highs[index] >= zone_low:
                entry_index = index
                entry = zone_low
                break
        if entry_index is None:
            return LabelResult(None, "no_entry", None, None, None, None)
        risk = abs(entry - stop)

    start = entry_index + 1
    end = min(len(frame), entry_index + horizon_bars + 1)
    max_favourable = 0.0
    max_adverse = 0.0
    for index in range(start, end):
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
            return LabelResult(
                None,
                "ambiguous",
                index - entry_index,
                entry_index,
                round(max_favourable, 4),
                round(max_adverse, 4),
            )
        if hit_stop:
            return LabelResult(
                0,
                "stop",
                index - entry_index,
                entry_index,
                round(max_favourable, 4),
                round(max_adverse, 4),
            )
        if hit_target:
            return LabelResult(
                1,
                "target",
                index - entry_index,
                entry_index,
                round(max_favourable, 4),
                round(max_adverse, 4),
            )
    return LabelResult(
        0,
        "expired",
        end - entry_index,
        entry_index,
        round(max_favourable, 4),
        round(max_adverse, 4),
    )
