"""Independent market intelligence and trade generation.

This package is deliberately separate from ``app.strategies`` (the rule-based
SMC path). It reads the same validated candles but forms its own market view
and derives its own trade levels. Nothing here consumes SMC candidates, SMC
zones, indicator rule outputs or the techniques engine.
"""

from app.independent.generator import IndependentDecision, decide_independent
from app.independent.reading import MarketNarrative, build_narrative

__all__ = [
    "IndependentDecision",
    "MarketNarrative",
    "build_narrative",
    "decide_independent",
]
