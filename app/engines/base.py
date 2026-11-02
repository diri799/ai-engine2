"""Shared vocabulary for the independent analysis engines.

Each engine looks at the same candle data and returns an ``EngineAssessment``:
a directional lean, the observations that produced it, the evidence that
contradicts it, and a feature vector suitable for later learning. The engines
never see each other's output; combining them is the decision layer's job.

Nothing here decides whether a trade is published.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EngineStatus = Literal["ok", "insufficient_data", "unavailable"]
EngineDirection = Literal["BUY", "SELL", "NONE"]

#: |bias| below this is treated as no directional lean.
DIRECTION_THRESHOLD = 0.2
#: Directional evidence below this total weight cannot justify a lean.
MIN_DIRECTIONAL_WEIGHT = 0.5
#: Total directional weight at which confidence stops being discounted.
FULL_EVIDENCE_WEIGHT = 2.0
#: Confidence is capped because no single engine is ever near-certain.
MAX_CONFIDENCE = 0.9


@dataclass(frozen=True, slots=True)
class Observation:
    """One measurable piece of price behaviour.

    ``direction`` is +1 for bullish, -1 for bearish, 0 for context-only
    observations (volatility, range width, velocity). ``weight`` is the
    reliability assigned to the measurement itself; it does not depend on the
    direction chosen, so a contradicting strong observation lowers confidence.
    """

    key: str
    label: str
    direction: int
    weight: float
    description: str
    value: float | None = None
    #: Technique family, used to avoid double-counting correlated evidence.
    family: str = ""


@dataclass
class EngineAssessment:
    engine: str
    version: str
    status: EngineStatus
    direction: EngineDirection
    bias: float
    confidence: float
    observations: list[Observation] = field(default_factory=list)
    supporting: list[str] = field(default_factory=list)
    contradicting: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    data_points: int = 0

    @property
    def usable(self) -> bool:
        return self.status == "ok" and self.direction != "NONE"

    def as_dict(self) -> dict[str, object]:
        return {
            "engine": self.engine,
            "version": self.version,
            "status": self.status,
            "direction": self.direction,
            "bias": round(self.bias, 4),
            "confidence": round(self.confidence, 4),
            "supporting": list(self.supporting),
            "contradicting": list(self.contradicting),
            "observations": [
                {
                    "key": observation.key,
                    "label": observation.label,
                    "family": observation.family,
                    "direction": observation.direction,
                    "weight": round(observation.weight, 4),
                    "value": round(observation.value, 6)
                    if observation.value is not None
                    else None,
                    "description": observation.description,
                }
                for observation in self.observations
            ],
            "notes": list(self.notes),
            "features": {
                name: round(float(value), 6) for name, value in self.features.items()
            },
            "dataPoints": self.data_points,
        }


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def combine(
    engine: str,
    version: str,
    observations: list[Observation],
    *,
    features: dict[str, float] | None = None,
    notes: list[str] | None = None,
    data_points: int,
    status: EngineStatus = "ok",
    full_weight: float = FULL_EVIDENCE_WEIGHT,
    min_weight: float = MIN_DIRECTIONAL_WEIGHT,
) -> EngineAssessment:
    """Aggregate weighted observations into a directional assessment.

    The bias is the weight-normalised sum of directional observations in
    [-1, 1]. Confidence additionally requires *agreement*: two equally strong
    observations pointing opposite ways produce bias 0 and confidence 0 even
    though a naive average might look decisive.
    """
    directional = [
        observation
        for observation in observations
        if observation.direction != 0 and observation.weight > 0
    ]
    if not directional:
        return EngineAssessment(
            engine=engine,
            version=version,
            status=status,
            direction="NONE",
            bias=0.0,
            confidence=0.0,
            observations=list(observations),
            notes=list(notes or []) + ["No directional observation carried enough weight."],
            features=dict(features or {}),
            data_points=data_points,
        )

    total_weight = sum(observation.weight for observation in directional)
    bias = sum(observation.direction * observation.weight for observation in directional)
    bias = bias / total_weight if total_weight else 0.0
    dominant = _sign(bias)
    dominant_weight = sum(
        observation.weight
        for observation in directional
        if observation.direction == dominant
    )
    agreement = dominant_weight / total_weight if total_weight else 0.0
    agreement_factor = max(0.0, 2.0 * agreement - 1.0)
    # Thin evidence must not look decisive just because it happens to agree.
    coverage = min(1.0, total_weight / full_weight) if full_weight > 0 else 1.0
    confidence = min(MAX_CONFIDENCE, abs(bias) * agreement_factor * coverage)

    direction: EngineDirection = "NONE"
    if total_weight < min_weight:
        # A thin sample cannot express a lean, however one-sided it looks.
        bias = 0.0
        dominant = 0
    elif dominant > 0 and abs(bias) >= DIRECTION_THRESHOLD:
        direction = "BUY"
    elif dominant < 0 and abs(bias) >= DIRECTION_THRESHOLD:
        direction = "SELL"

    ordered = sorted(directional, key=lambda observation: observation.weight, reverse=True)
    supporting = [
        observation.description
        for observation in ordered
        if observation.direction == dominant
    ][:4]
    contradicting = [
        observation.description
        for observation in ordered
        if observation.direction == -dominant
    ][:4]

    return EngineAssessment(
        engine=engine,
        version=version,
        status=status,
        direction=direction,
        bias=bias,
        confidence=confidence,
        observations=list(observations),
        supporting=supporting,
        contradicting=contradicting,
        features=dict(features or {}),
        notes=list(notes or []),
        data_points=data_points,
    )
