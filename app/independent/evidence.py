"""Shared statistical helpers for evidence-based insight records.

Both insight families, verified prediction outcomes and executed journal
trades, describe a measured win rate. These helpers keep the confidence bound
and the sample-size grade identical across both, so a number shown next to an
insight has one definition.
"""

from __future__ import annotations

import math

from app.independent.thresholds import MIN_EVIDENCE


def wilson_lower(wins: int, decisive: int, z: float = 1.96) -> float | None:
    """Lower bound of the 95% Wilson interval for a win rate.

    This is a real statistical bound on the observed win rate, not a claim that
    the strategy has an edge. It is None when there is no decisive outcome.
    """
    if decisive <= 0:
        return None
    p = wins / decisive
    denominator = 1.0 + z * z / decisive
    centre = (p + z * z / (2 * decisive)) / denominator
    margin = (
        z
        * math.sqrt((p * (1.0 - p) + z * z / (4 * decisive)) / decisive)
        / denominator
    )
    return round(max(0.0, centre - margin), 4)


def reliability_grade(decisive: int) -> str:
    """Sample-size grade. It describes evidence volume, not statistical proof."""
    if decisive < MIN_EVIDENCE:
        return "INSUFFICIENT"
    if decisive < 2 * MIN_EVIDENCE:
        return "LOW"
    if decisive < 4 * MIN_EVIDENCE:
        return "MODERATE"
    return "HIGH"
