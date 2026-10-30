"""Mandatory eligibility filters.

Filters are applied after scoring and before publication. They cannot be
overridden by the model: a high predicted probability does not rescue a setup
that fails data-quality, spread, reward-to-risk or risk-distance checks.
"""

from __future__ import annotations

from datetime import datetime

from app.data.schemas import DataQuality, StrategyConfig
from app.features.market_structure import MarketStructure
from app.strategies.candidates import Candidate


def apply_filters(
    candidate: Candidate,
    *,
    quality: DataQuality,
    strategy: StrategyConfig,
    structure: MarketStructure,
    now: datetime,
    spread_pips: float | None,
) -> list[str]:
    rejections: list[str] = []
    atr = structure.atr_last
    risk = candidate.risk

    if not quality.fresh:
        rejections.append("Market data is stale or incomplete; no signal is published.")
    if candidate.setup_type not in strategy.setupTypes:
        rejections.append(f"Setup type {candidate.setup_type.value} is disabled in settings.")
    if candidate.score < strategy.minSetupScore:
        rejections.append(
            f"Setup score {candidate.score:.1f} is below the configured minimum {strategy.minSetupScore:.1f}."
        )
    if candidate.reward_risk < strategy.minRewardRisk:
        rejections.append(
            f"Reward-to-risk {candidate.reward_risk:.2f} is below the configured minimum "
            f"{strategy.minRewardRisk:.2f}."
        )
    if atr > 0:
        if risk < 0.25 * atr:
            rejections.append("Stop distance is tighter than 0.25 ATR; noise could invalidate it.")
        if risk > 3.0 * atr:
            rejections.append("Stop distance exceeds 3 ATR; position risk is too wide.")
    if spread_pips is not None and spread_pips > strategy.maxSpreadPips:
        rejections.append(
            f"Spread {spread_pips:.1f} pips exceeds the configured maximum {strategy.maxSpreadPips:.1f}."
        )
    if candidate.expires_at <= now:
        rejections.append("Signal expiry is in the past.")
    if strategy.minProbability is not None:
        if candidate.probability is None:
            rejections.append(
                "A probability threshold is configured but no calibrated model is available; "
                "the setup cannot be verified."
            )
        elif candidate.probability < strategy.minProbability:
            rejections.append(
                f"Calibrated probability {candidate.probability:.2f} is below the configured "
                f"minimum {strategy.minProbability:.2f}."
            )
    return rejections
