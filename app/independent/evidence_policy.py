"""Versioned evidence-source policy (approved Fork B).

Only LIVE_PAPER_TRADE and REAL_USER_TRADE evidence counts toward promotion
gates. HISTORICAL_BACKTEST is research-only: it may train a candidate for
study but never qualifies a model for promotion. The policy is surfaced in
evaluation reports and the dashboard. Pure; no I/O.
"""

from __future__ import annotations

EVIDENCE_POLICY_VERSION = "evidence-policy-1.0.0"

PROMOTION_ELIGIBLE_SOURCES: tuple[str, ...] = ("LIVE_PAPER_TRADE", "REAL_USER_TRADE")
RESEARCH_ONLY_SOURCES: tuple[str, ...] = ("HISTORICAL_BACKTEST",)
_ALL_SOURCES: tuple[str, ...] = PROMOTION_ELIGIBLE_SOURCES + RESEARCH_ONLY_SOURCES


def counts_toward_promotion(source: str) -> bool:
    return source in PROMOTION_ELIGIBLE_SOURCES


def qualifies_for_training(source: str) -> bool:
    """Any documented source may build a training dataset; promotion is separate."""
    return source in _ALL_SOURCES


def describe_policy() -> dict[str, object]:
    return {
        "version": EVIDENCE_POLICY_VERSION,
        "promotionEligible": list(PROMOTION_ELIGIBLE_SOURCES),
        "researchOnly": list(RESEARCH_ONLY_SOURCES),
        "note": (
            "Historical backtest evidence is research-only and never qualifies a "
            "model for promotion. Live-paper and real-user evidence count toward "
            "the unchanged readiness thresholds."
        ),
    }