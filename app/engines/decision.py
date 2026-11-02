"""Independent decision and trade-discovery layer.

The engines deliberately do not know about each other. This module is the only
place where their assessments are compared. It answers three questions:

1. Do independent engines agree on a direction strongly enough to trade?
2. Does the regime make that direction unsafe?
3. Is there a qualifying setup *in that direction*, and what are its risks?

The weights below are fixed and visible. They are not learned, not tuned to
recent wins, and not a substitute for the calibrated model, which is only ever
reported when a validated model supplies it. A disagreement, a thin sample, a
stale feed or a counter-trend conflict produces ``NO_TRADE`` rather than a
compromise signal.

The layer never invents an entry: it filters and ranks candidate setups that
the strategy has already constructed from structure rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from app.data.schemas import DataQuality, Direction
from app.engines.base import EngineAssessment
from app.engines.regime_engine import RegimeIntelligence
from app.strategies.candidates import Candidate

DecisionAction = Literal["BUY", "SELL", "NO_TRADE"]

#: Transparent base weights. Engine B overlaps Engine A on structure, so the
#: total is deliberately split rather than summed.
BASE_WEIGHTS: dict[str, float] = {
    "market_structure": 0.40,
    "techniques": 0.35,
    "statistical": 0.25,
}

#: Regime-dependent tilts applied before normalisation. ``statistical`` is
#: favoured in quiet markets, ``market_structure`` in directional ones.
REGIME_TILT: dict[str, dict[str, float]] = {
    "strong_bull": {"market_structure": 1.15, "techniques": 1.0, "statistical": 0.85},
    "strong_bear": {"market_structure": 1.15, "techniques": 1.0, "statistical": 0.85},
    "weak_bull": {"market_structure": 1.05, "techniques": 1.0, "statistical": 1.0},
    "weak_bear": {"market_structure": 1.05, "techniques": 1.0, "statistical": 1.0},
    "breakout": {"market_structure": 1.10, "techniques": 1.0, "statistical": 0.95},
    "possible_reversal": {"market_structure": 1.10, "techniques": 1.0, "statistical": 0.90},
    "sideways": {"market_structure": 0.85, "techniques": 1.0, "statistical": 1.20},
    "consolidation": {"market_structure": 0.80, "techniques": 1.0, "statistical": 1.25},
    "high_volatility": {"market_structure": 0.90, "techniques": 0.90, "statistical": 0.90},
    "low_volatility": {"market_structure": 0.90, "techniques": 1.0, "statistical": 1.10},
    "uncertain": {"market_structure": 0.90, "techniques": 0.90, "statistical": 0.90},
}

MIN_AGREEMENT = 0.60
MIN_ABSOLUTE_BIAS = 0.15
MIN_CONFIDENCE = 0.20
MAX_CONFIDENCE = 0.90
MIN_DIRECTIONAL_ENGINES = 2
STRONG_REGIMES = {"strong_bull", "strong_bear"}


@dataclass
class Decision:
    action: DecisionAction
    confidence: float
    agreement: float
    bias: float
    weights: dict[str, float]
    engines: list[str]
    reasons: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    vetoes: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    candidate: Candidate | None = None
    expected_move: float | None = None
    risk_distance: float | None = None
    holding_horizon_bars: int | None = None

    @property
    def direction(self) -> str:
        return self.action if self.action in ("BUY", "SELL") else "NONE"

    @property
    def traded(self) -> bool:
        return self.action in ("BUY", "SELL") and self.candidate is not None

    def as_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "direction": self.direction,
            "confidence": round(self.confidence, 4),
            "agreement": round(self.agreement, 4),
            "bias": round(self.bias, 4),
            "weights": {name: round(value, 4) for name, value in self.weights.items()},
            "engines": list(self.engines),
            "reasons": list(self.reasons),
            "contradictions": list(self.contradictions),
            "vetoes": list(self.vetoes),
            "limitations": list(self.limitations),
            "candidateId": self.candidate.id() if self.candidate is not None else None,
            "expectedMove": round(self.expected_move, 6)
            if self.expected_move is not None
            else None,
            "riskDistance": round(self.risk_distance, 6)
            if self.risk_distance is not None
            else None,
            "holdingHorizonBars": self.holding_horizon_bars,
        }


def _engine_weights(
    assessments: list[EngineAssessment],
    regime: RegimeIntelligence,
) -> dict[str, float]:
    tilt = REGIME_TILT.get(regime.label, REGIME_TILT["uncertain"])
    raw = {
        assessment.engine: BASE_WEIGHTS.get(assessment.engine, 0.0)
        * tilt.get(assessment.engine, 1.0)
        for assessment in assessments
        if assessment.status == "ok"
    }
    total = sum(raw.values())
    if total <= 0:
        return {}
    return {name: value / total for name, value in raw.items()}


def _decision_limitations() -> list[str]:
    return [
        "Engine weights are fixed and transparent; they are not learned from "
        "outcomes and may be wrong for this pair or session.",
        "Engine A (structure) and Engine B (techniques) share structural inputs; "
        "agreement between them is not fully independent confirmation.",
        "Holding horizon is an ATR-based estimate, not a measured outcome.",
        "No machine-learning probability is reported unless a validated, "
        "approved model supplies one.",
    ]


def _no_trade(
    vetoes: list[str],
    weights: dict[str, float],
    engines: list[str],
    limitations: list[str],
) -> Decision:
    return Decision(
        action="NO_TRADE",
        confidence=0.0,
        agreement=0.0,
        bias=0.0,
        weights=weights,
        engines=engines,
        vetoes=list(vetoes),
        limitations=list(limitations),
    )


def decide(
    *,
    assessments: list[EngineAssessment],
    regime: RegimeIntelligence,
    candidates: list[Candidate],
    quality: DataQuality,
    atr: float | None = None,
) -> Decision:
    """Compare independent engines and choose at most one setup.

    The caller must already have applied the strategy filters to ``candidates``;
    only ``eligible`` candidates are considered here.
    """
    engines = [assessment.engine for assessment in assessments]
    weights = _engine_weights(assessments, regime)
    limitations = _decision_limitations()
    unavailable = [
        assessment.engine for assessment in assessments if assessment.status != "ok"
    ]
    if unavailable:
        limitations.append(
            f"Engine(s) {', '.join(unavailable)} did not produce an assessment; "
            "the remaining weights were renormalised."
        )

    if not quality.fresh:
        details = "; ".join(quality.warnings) or "data is stale or incomplete"
        return _no_trade(
            [f"Data-quality gate failed: {details}"], weights, engines, limitations
        )

    directional = [
        assessment
        for assessment in assessments
        if assessment.status == "ok" and assessment.direction != "NONE"
    ]
    if len(directional) < MIN_DIRECTIONAL_ENGINES:
        return _no_trade(
            [
                f"Only {len(directional)} independent engine(s) produced a directional "
                "lean; at least two are required."
            ],
            weights,
            engines,
            limitations,
        )

    strength = {
        assessment.engine: weights.get(assessment.engine, 0.0) * assessment.confidence
        for assessment in directional
    }
    total_strength = sum(strength.values())
    if total_strength <= 0:
        return _no_trade(
            ["Directional engines carried no confidence weight."],
            weights,
            engines,
            limitations,
        )

    signed = sum(
        strength[assessment.engine]
        * (1 if assessment.direction == "BUY" else -1)
        for assessment in directional
    )
    bias = signed / total_strength
    dominant = 1 if bias > 0 else -1 if bias < 0 else 0
    agreeing = sum(
        strength[assessment.engine]
        for assessment in directional
        if (1 if assessment.direction == "BUY" else -1) == dominant
    )
    agreement = agreeing / total_strength if total_strength else 0.0
    confidence = min(MAX_CONFIDENCE, abs(bias) * agreement)

    reasons = [
        "Engine consensus "
        f"{'BUY' if dominant > 0 else 'SELL' if dominant < 0 else 'NONE'} with bias "
        f"{bias:+.2f} and weighted agreement {agreement:.2f}."
    ]
    reasons.extend(
        f"{assessment.engine}: {assessment.direction} (bias {assessment.bias:+.2f}, "
        f"confidence {assessment.confidence:.2f})."
        for assessment in directional
    )
    contradictions = [
        item
        for assessment in assessments
        for item in assessment.contradicting
    ]

    vetoes: list[str] = []
    if agreement < MIN_AGREEMENT:
        vetoes.append(
            f"Engines disagree: weighted agreement {agreement:.2f} is below "
            f"{MIN_AGREEMENT:.2f}."
        )
    if abs(bias) < MIN_ABSOLUTE_BIAS:
        vetoes.append(
            f"Bias {bias:+.2f} is too close to neutral to justify a trade."
        )
    if confidence < MIN_CONFIDENCE:
        vetoes.append(
            f"Decision confidence {confidence:.2f} is below the {MIN_CONFIDENCE:.2f} floor."
        )

    if regime.label == "strong_bull" and dominant < 0:
        vetoes.append("Counter-trend against a strong bullish regime.")
    if regime.label == "strong_bear" and dominant > 0:
        vetoes.append("Counter-trend against a strong bearish regime.")

    def rejected(extra_vetoes: list[str]) -> Decision:
        decision = _no_trade(extra_vetoes, weights, engines, limitations)
        decision.agreement = agreement
        decision.bias = bias
        decision.reasons = reasons
        decision.contradictions = contradictions
        return decision

    if vetoes:
        return rejected(vetoes)

    direction = Direction.BUY if dominant > 0 else Direction.SELL
    matching = [
        candidate
        for candidate in candidates
        if candidate.eligible and candidate.direction == direction
    ]
    if not matching:
        vetoes.append(
            f"Engine consensus is {direction.value}, but no eligible "
            f"{direction.value} setup survived the strategy filters."
        )
        return rejected(vetoes)

    chosen = max(
        matching,
        key=lambda candidate: (candidate.probability or 0.0, candidate.score),
    )
    entry = float(chosen.entry_ref)
    risk_distance = abs(entry - float(chosen.stop))
    expected_move = abs(float(chosen.targets[0]) - entry)
    horizon: int | None = None
    if atr and atr > 0 and expected_move > 0:
        ratio = expected_move / atr
        nearest = round(ratio)
        bars = (
            int(nearest)
            if math.isclose(ratio, nearest, rel_tol=0.0, abs_tol=1e-9)
            else int(math.ceil(ratio))
        )
        horizon = max(1, min(500, bars))

    reasons.append(
        f"Selected {chosen.setup_type.value} setup {chosen.id()} with score "
        f"{chosen.score:.0f} and reward:risk {chosen.reward_risk:.2f}."
    )
    reasons.append(
        f"Regime is {regime.label} (confidence {regime.confidence:.2f}); "
        f"{'the direction fits' if regime.trend_direction in (0, dominant) else 'the direction conflicts with'} "
        "the regime context."
    )
    if regime.trend_direction not in (0, dominant):
        contradictions.append(
            f"The regime's trend direction ({regime.trend_direction:+d}) opposes the "
            "chosen trade."
        )

    return Decision(
        action="BUY" if dominant > 0 else "SELL",
        confidence=confidence,
        agreement=agreement,
        bias=bias,
        weights=weights,
        engines=engines,
        reasons=reasons,
        contradictions=contradictions,
        vetoes=[],
        limitations=limitations,
        candidate=chosen,
        expected_move=expected_move,
        risk_distance=risk_distance,
        holding_horizon_bars=horizon,
    )
