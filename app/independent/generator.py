"""Independent trade generation.

This is the only place in the engine that turns a market reading into a trade
decision. It deliberately never imports or consumes ``app.strategies`` output:
no SMC candidate, no SMC zone, no indicator rule, and not the techniques
engine. Its inputs are the raw completed candles, the independent feature
vector, the regime assessment and the two technique-free engines
(``market_structure`` and ``statistical``).

The generator is fail-closed. A trade exists only when:

* the data-quality gate passes and enough history is present,
* ATR is available so a stop can be sized,
* at least one independent engine produced a directional lean,
* the independent engine's direction and the independent feature reading agree,
* the consensus clears the bias and confidence floors,
* the regime is not strongly opposed, and
* the spread is within the configured limit.

Levels are derived here from price, ATR and confirmed swings. They are never
copied from a rule strategy. No calibrated probability is emitted: the
decision is labelled experimental and uncalibrated until a model passes the
existing promotion gates.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd

from app.config import DEFAULT_INDEPENDENT_TARGET_R_MULTIPLES, get_settings
from app.data.schemas import (
    DataQuality,
    IndependentDecisionOut,
    IndependentLevelsOut,
    MarketNarrativeOut,
    Timeframe,
)
from app.data.validation import TIMEFRAME_MINUTES
from app.engines.base import EngineAssessment
from app.engines.regime_engine import RegimeIntelligence
from app.features.indicators import format_price
from app.features.market_structure import MarketStructure
from app.independent.features import (
    FEATURE_SCHEMA,
    REQUIRED_FEATURES,
    IndependentFeatures,
    extract_features,
)
from app.independent.policy import DEFAULT_POLICY, IndependentPolicy
from app.independent.reading import MarketNarrative, build_narrative, direction_score
from app.models.inference import ActiveModel

#: Identifies the transparent scoring model. It is not a trained artifact.
MODEL_VERSION = "independent-transparent-1.0.0"

#: Only these engines may vote on an independent trade. Engine B
#: (techniques) is a rule strategy and is deliberately excluded.
INDEPENDENT_ENGINES: tuple[str, ...] = ("market_structure", "statistical")
ENGINE_WEIGHTS: dict[str, float] = {"market_structure": 0.55, "statistical": 0.45}

MIN_ENGINE_CONFIDENCE = 0.15
MIN_BIAS = 0.25
MIN_CONFIDENCE = 0.20
MAX_CONFIDENCE = 0.90

STOP_FLOOR_ATR = 0.60
STOP_CEILING_ATR = 2.50
STOP_BUFFER_ATR = 0.15
DEFAULT_STOP_ATR = 1.20
TARGET_R_MULTIPLES: tuple[float, ...] = DEFAULT_INDEPENDENT_TARGET_R_MULTIPLES
MAX_HORIZON_BARS = 200
ENTRY_ZONE_ATR = 0.10


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _format(pair: str, value: float) -> str:
    formatted = format_price(pair, value)
    return formatted if formatted is not None else f"{value:.5f}"


def _unique(items) -> list[str]:  # type: ignore[no-untyped-def]
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _stop_price(
    direction: str,
    entry: float,
    atr: float,
    structure: MarketStructure,
) -> tuple[float, str]:
    """Place the stop behind the nearest confirmed swing, else default ATR."""
    floor = STOP_FLOOR_ATR * atr
    ceiling = STOP_CEILING_ATR * atr
    buffer = STOP_BUFFER_ATR * atr
    if direction == "BUY":
        lower = entry - (ceiling - buffer)
        upper = entry - (floor + buffer)
        candidates = [
            swing.price
            for swing in structure.swings
            if swing.kind == "low" and lower <= swing.price <= upper
        ]
        if candidates:
            level = max(candidates)
            return level - buffer, "confirmed swing low"
    else:
        lower = entry + (floor + buffer)
        upper = entry + (ceiling - buffer)
        candidates = [
            swing.price
            for swing in structure.swings
            if swing.kind == "high" and lower <= swing.price <= upper
        ]
        if candidates:
            level = min(candidates)
            return level + buffer, "confirmed swing high"
    offset = DEFAULT_STOP_ATR * atr
    return (entry - offset if direction == "BUY" else entry + offset), "ATR distance"


def _prediction_id(
    request_id: str,
    pair: str,
    timeframe: Timeframe,
    action: str,
    timestamp: datetime,
    detail: str,
    model_version: str | None = None,
) -> str:
    raw = "|".join(
        [
            "independent",
            request_id,
            pair,
            timeframe.value,
            action,
            timestamp.astimezone().isoformat(),
            FEATURE_SCHEMA,
            model_version or MODEL_VERSION,
            detail,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class IndependentDecision:
    prediction_id: str
    action: str
    direction: str
    confidence: float
    bias: float
    agreement: float
    engines: list[str]
    regime: str
    narrative: MarketNarrative
    levels: IndependentLevelsOut | None
    reasons: list[str]
    contradictions: list[str]
    vetoes: list[str]
    invalidation: list[str]
    supporting: list[str]
    features: dict[str, float]
    data_timestamp: datetime
    limitations: list[str]
    policy_version: str
    feature_quality: dict[str, str] = field(default_factory=dict)
    feature_metadata: dict[str, object] = field(default_factory=dict)
    probability: float | None = None
    probability_horizon_minutes: int | None = None
    model_version: str | None = None
    calibrated: bool = False

    def as_dict(self) -> IndependentDecisionOut:
        return IndependentDecisionOut(
            predictionId=self.prediction_id,
            action=self.action,  # type: ignore[arg-type]
            direction=self.direction,  # type: ignore[arg-type]
            confidence=round(self.confidence, 4),
            calibrated=self.calibrated,
            experimental=not self.calibrated,
            probability=self.probability,
            probabilityHorizonMinutes=self.probability_horizon_minutes,
            modelVersion=self.model_version or MODEL_VERSION,
            bias=round(self.bias, 4),
            agreement=round(self.agreement, 4),
            engines=list(self.engines),
            regime=self.regime,
            policyVersion=self.policy_version,
            narrative=MarketNarrativeOut(
                summary=self.narrative.summary,
                whatHappened=self.narrative.what_happened,
                whatChanged=self.narrative.what_changed,
                direction=self.narrative.direction,
                momentum=self.narrative.momentum,
                volatility=self.narrative.volatility,
                structureState=self.narrative.structure_state,
                mtfState=self.narrative.mtf_state,
                expectation=self.narrative.expectation,
                invalidation=list(self.narrative.invalidation),
                uncertainty=self.narrative.uncertainty,
                observations=list(self.narrative.observations),
            ),
            levels=self.levels,
            reasons=list(self.reasons),
            contradictions=list(self.contradictions),
            vetoes=list(self.vetoes),
            invalidation=list(self.invalidation),
            supportingEvidence=list(self.supporting),
            features={
                name: round(float(value), 6)
                for name, value in self.features.items()
                if math.isfinite(float(value))
            },
            featureSchemaVersion=FEATURE_SCHEMA,
            featureQuality={
                **self.feature_metadata,
                "provenance": dict(self.feature_quality),
            },
            dataTimestamp=self.data_timestamp,
            limitations=list(self.limitations),
        )


def _limitations(calibrated: bool = False) -> list[str]:
    if calibrated:
        return [
            "A validated independent model supplies the calibrated probability; "
            "the confidence value remains a separate, uncalibrated ranking score.",
            "The probability is an out-of-sample estimate for the model's horizon, "
            "not a guarantee; the model can only rank or withhold, never override filters.",
            "Entry, stop and targets are derived from price, ATR and confirmed swings, "
            "not from SMC or indicator rules.",
            "Analysis only: no orders are placed and no broker execution occurs.",
        ]
    return [
        "The independent model is a fixed, transparent scoring model. It has not "
        "been validated out of sample and is experimental.",
        "No calibrated probability is reported; the confidence value is an "
        "uncalibrated score and must not be read as a win rate.",
        "Entry, stop and targets are derived from price, ATR and confirmed swings, "
        "not from SMC or indicator rules.",
        "Analysis only: no orders are placed and no broker execution occurs.",
    ]


def _assessments_for_independent(
    assessments: list[EngineAssessment],
) -> list[EngineAssessment]:
    return [a for a in assessments if a.engine in INDEPENDENT_ENGINES]


def _engine_consensus(
    assessments: list[EngineAssessment],
) -> tuple[int, float, float, list[str], list[str]]:
    """Signed bias, confidence and per-engine reasons for the independent engines."""
    available = [a for a in assessments if a.engine in INDEPENDENT_ENGINES and a.status == "ok"]
    directional = [a for a in available if a.direction != "NONE"]
    if not directional:
        return 0, 0.0, 0.0, [], []
    total_weight = sum(ENGINE_WEIGHTS[a.engine] for a in directional)
    if total_weight <= 0:
        return 0, 0.0, 0.0, [], []
    bias = sum(ENGINE_WEIGHTS[a.engine] * a.bias for a in directional) / total_weight
    confidence = (
        sum(ENGINE_WEIGHTS[a.engine] * a.confidence for a in directional)
        / total_weight
    )
    direction = _sign(bias)
    reasons = [
        f"{a.engine}: {a.direction} (bias {a.bias:+.2f}, confidence {a.confidence:.2f})."
        for a in directional
    ]
    conflicts = [
        f"{a.engine} leans the opposite way ({a.direction}, bias {a.bias:+.2f})."
        for a in directional
        if _sign(a.bias) == -direction
    ]
    return direction, bias, confidence, reasons, conflicts


def decide_independent(
    *,
    request_id: str,
    frame: pd.DataFrame,
    higher_frames: dict[str, pd.DataFrame] | None,
    structure: MarketStructure,
    regime: RegimeIntelligence,
    assessments: list[EngineAssessment],
    quality: DataQuality,
    pair: str,
    timeframe: Timeframe,
    expiry_minutes: int,
    max_spread_pips: float,
    spread_pips: float | None,
    policy: IndependentPolicy | None = None,
    active_model: ActiveModel | None = None,
) -> IndependentDecision:
    policy = policy or DEFAULT_POLICY
    min_bias = max(MIN_BIAS, policy.min_bias)
    min_confidence = max(MIN_CONFIDENCE, policy.min_confidence)

    features: IndependentFeatures = extract_features(
        frame, structure, regime, higher_frames
    )
    narrative = build_narrative(
        pair=pair,
        timeframe=timeframe.value,
        structure=structure,
        regime=regime,
        features=features,
    )
    data_timestamp = frame["time"].iloc[-1].to_pydatetime()
    last_close = structure.last_close
    atr_value = 0.0
    if "atr14" in frame:
        raw_atr = frame["atr14"].iloc[-1]
        if not pd.isna(raw_atr):
            atr_value = float(raw_atr)
    if not math.isfinite(atr_value) or atr_value <= 0:
        atr_value = 0.0

    independent_engines = _assessments_for_independent(assessments)
    engine_names = [a.engine for a in independent_engines]
    engine_direction, engine_bias, engine_confidence, engine_reasons, conflicts = (
        _engine_consensus(assessments)
    )
    feature_score = direction_score(features) if features.ready else 0.0
    feature_direction = _sign(feature_score)

    # Blockers make a decision impossible; waits mean a directional lean
    # exists but the setup is not yet confirmed. WAIT is a valid outcome and
    # never carries levels, so it cannot be mistaken for a trade.
    blockers: list[str] = []
    waits: list[str] = []
    if not features.ready:
        blockers.extend(features.notes or ["Insufficient completed history."])
    if not quality.fresh:
        details = "; ".join(quality.warnings) or "data is stale or incomplete"
        blockers.append(f"Data-quality gate failed: {details}")
    if atr_value <= 0:
        blockers.append("ATR is unavailable, so a defensible stop cannot be sized.")
    if last_close <= 0 or not math.isfinite(last_close):
        blockers.append("The last close is not a usable price.")
    if len(independent_engines) < len(INDEPENDENT_ENGINES):
        missing = sorted(set(INDEPENDENT_ENGINES) - set(engine_names))
        blockers.append(
            f"Independent engine(s) {', '.join(missing)} did not report, so consensus "
            "cannot be established."
        )
    if engine_direction == 0 or not any(
        a.direction != "NONE" for a in independent_engines
    ):
        blockers.append("The independent engines produced no directional lean.")
    if conflicts:
        blockers.extend(conflicts)
    if engine_direction != 0 and feature_direction != 0 and engine_direction != feature_direction:
        blockers.append(
            "The independent engine consensus and the independent feature reading "
            "point in opposite directions."
        )
    if spread_pips is not None and spread_pips > max_spread_pips:
        waits.append(
            f"Spread {spread_pips:.2f} pips exceeds the {max_spread_pips:.2f} pip limit."
        )

    direction = "BUY" if engine_direction > 0 else "SELL" if engine_direction < 0 else "NONE"
    if direction != "NONE" and regime.label == "strong_bull" and direction == "SELL":
        blockers.append("Counter-trend against a strong bullish regime.")
    if direction != "NONE" and regime.label == "strong_bear" and direction == "BUY":
        blockers.append("Counter-trend against a strong bearish regime.")
    if direction != "NONE":
        efficiency = abs(features.values.get("trend_efficiency_20", 0.0))
        if regime.label == "consolidation":
            blockers.append(
                "The regime is consolidating; independent trades require directional structure."
            )
        if regime.label == "sideways" and efficiency < 0.22:
            waits.append(
                f"The regime is sideways with trend efficiency {efficiency:.2f}; "
                "the independent model waits for directional structure."
            )
        if regime.label == "uncertain" and efficiency < 0.30:
            waits.append(
                f"The regime is uncertain and trend efficiency {efficiency:.2f} is too "
                "low for a directional independent trade."
            )
        if (
            regime.label == "possible_reversal"
            and regime.reversal_risk >= 0.5
            and regime.trend_direction != 0
            and _sign(float(regime.trend_direction)) == engine_direction
        ):
            waits.append(
                "A possible reversal against the prevailing direction is flagged; "
                "the independent model waits for confirmation."
            )
        if pair in policy.pair_blocks:
            blockers.append(
                f"The learning policy withholds {pair} after measured negative expectancy."
            )
        if regime.label in policy.regime_blocks:
            blockers.append(
                f"The learning policy withholds the {regime.label} regime after measured "
                "negative expectancy."
            )

    bias = _clamp(0.5 * engine_bias + 0.5 * feature_score, -1.0, 1.0)
    confidence = min(
        MAX_CONFIDENCE,
        0.5 * engine_confidence + 0.5 * abs(feature_score),
    )
    if engine_direction != 0 and feature_direction == engine_direction:
        agreement = 1.0
    elif engine_direction != 0 and feature_direction == 0:
        agreement = 0.5
    else:
        agreement = 0.0
    if feature_direction == 0:
        waits.append("The independent feature reading is directionally neutral.")
    if abs(bias) < min_bias:
        waits.append(
            f"Independent bias {bias:+.2f} is below the {min_bias:.2f} floor."
        )
    if confidence < min_confidence:
        waits.append(
            f"Independent confidence {confidence:.2f} is below the "
            f"{min_confidence:.2f} floor."
        )
    if engine_confidence < MIN_ENGINE_CONFIDENCE:
        waits.append(
            f"Engine confidence {engine_confidence:.2f} is below the "
            f"{MIN_ENGINE_CONFIDENCE:.2f} floor."
        )

    vetoes = blockers + waits

    contradictions = _unique(
        [item for assessment in independent_engines for item in assessment.contradicting]
        + list(conflicts)
        + [
            f"The {regime.label} regime does not confirm the {direction} reading."
            for _ in [0]
            if direction != "NONE"
            and regime.trend_direction != 0
            and _sign(regime.trend_direction) != engine_direction
        ]
        + [
            "Higher timeframes lean the opposite way to the independent reading."
            for _ in [0]
            if direction != "NONE"
            and _sign(features.values.get("mtf_agreement", 0.0)) == -engine_direction
        ]
    )
    supporting = _unique(
        [item for assessment in independent_engines for item in assessment.supporting]
    )[:8]

    reasons = list(engine_reasons)
    if features.ready:
        reasons.append(
            f"Independent feature direction is {narrative.direction} "
            f"(score {feature_score:+.2f})."
        )
    reasons.append(
        f"Regime {regime.label} with trend direction {regime.trend_direction:+d} "
        f"and uncertainty {regime.uncertainty:.2f}."
    )
    reasons.extend(narrative.observations[:3])

    if blockers or waits or direction == "NONE":
        action = "NO_TRADE" if blockers or direction == "NONE" else "WAIT"
        invalidation = list(narrative.invalidation)
        limitations = _limitations()
        if action == "WAIT":
            reasons.append(
                f"Independent {direction} setup is not confirmed, so the model waits. "
                "No entry, stop or target is published."
            )
            limitations = [
                "WAIT is not a trade: no entry, stop or target exists until the "
                "listed conditions confirm.",
                *limitations,
            ]
        if not features.ready:
            limitations = [
                "No independent trade was generated because history is insufficient."
            ] + limitations
        prediction_id = _prediction_id(
            request_id,
            pair,
            timeframe,
            action,
            data_timestamp,
            "|".join(vetoes),
        )
        return IndependentDecision(
            prediction_id=prediction_id,
            action=action,
            direction="NONE" if action == "NO_TRADE" else direction,
            confidence=confidence if direction != "NONE" else 0.0,
            bias=bias if direction != "NONE" else 0.0,
            agreement=agreement,
            engines=engine_names,
            regime=regime.label,
            narrative=narrative,
            levels=None,
            reasons=reasons,
            contradictions=contradictions,
            vetoes=vetoes,
            invalidation=invalidation,
            supporting=supporting,
            features=features.values,
            feature_quality=dict(features.quality),
            feature_metadata=dict(features.metadata),
            data_timestamp=data_timestamp,
            limitations=limitations,
            policy_version=policy.version,
        )

    stop, stop_basis = _stop_price(direction, last_close, atr_value, structure)
    risk = abs(last_close - stop)
    if risk <= 0 or not math.isfinite(risk):
        # Defensive: never emit a level set without a positive risk distance.
        prediction_id = _prediction_id(
            request_id, pair, timeframe, "NO_TRADE", data_timestamp, "non-positive risk"
        )
        return IndependentDecision(
            prediction_id=prediction_id,
            action="NO_TRADE",
            direction="NONE",
            confidence=0.0,
            bias=0.0,
            agreement=0.0,
            engines=engine_names,
            regime=regime.label,
            narrative=narrative,
            levels=None,
            reasons=reasons,
            contradictions=contradictions,
            vetoes=["Risk distance is not positive; no defensible stop exists."],
            invalidation=list(narrative.invalidation),
            supporting=supporting,
            features=features.values,
            feature_quality=dict(features.quality),
            feature_metadata=dict(features.metadata),
            data_timestamp=data_timestamp,
            limitations=_limitations(),
            policy_version=policy.version,
        )

    sign = 1.0 if direction == "BUY" else -1.0
    target_multiples = get_settings().independent_target_r_multiples
    targets = [last_close + sign * multiple * risk for multiple in target_multiples]
    expected_move = abs(targets[-1] - last_close)
    horizon_bars = _clamp(
        int(math.ceil(expected_move / atr_value)) if atr_value > 0 else 1,
        1,
        MAX_HORIZON_BARS,
    )
    horizon_minutes = horizon_bars * TIMEFRAME_MINUTES[timeframe]
    expires_at = data_timestamp + timedelta(
        minutes=TIMEFRAME_MINUTES[timeframe] + expiry_minutes
    )
    entry_low = last_close - ENTRY_ZONE_ATR * atr_value
    entry_high = last_close + ENTRY_ZONE_ATR * atr_value

    levels = IndependentLevelsOut(
        entryType="market",
        entryPrice=_format(pair, last_close),
        entryZone={
            "low": _format(pair, entry_low),
            "high": _format(pair, entry_high),
        },
        stopLoss=_format(pair, stop),
        takeProfits=[_format(pair, target) for target in targets],
        rewardRisk=f"{target_multiples[0]:.2f}",
        holdingHorizonBars=int(horizon_bars),
        holdingHorizonMinutes=int(horizon_minutes),
        expiresAt=expires_at,
    )

    probability: float | None = None
    probability_horizon: int | None = None
    model_version: str | None = None
    calibrated = False
    if (
        active_model is not None
        and active_model.model_family == "independent"
        and features.ready
        and all(features.quality.get(name) == "computed" for name in REQUIRED_FEATURES)
        and active_model.timeframes == [timeframe.value]
    ):
        prediction = active_model.predict(features.values)
        if prediction is not None:
            probability = prediction.value
            probability_horizon = prediction.horizon_minutes
            model_version = prediction.model_version
            calibrated = True
            if probability < active_model.decision_threshold:
                reasons.append(
                    f"Calibrated probability {probability:.2f} from model {model_version} "
                    f"is below the decision threshold {active_model.decision_threshold:.2f}; "
                    "the trade is withheld."
                )
                prediction_id = _prediction_id(
                    request_id, pair, timeframe, "WAIT", data_timestamp,
                    "model-withheld", model_version=model_version,
                )
                return IndependentDecision(
                    prediction_id=prediction_id,
                    action="WAIT",
                    direction=direction,
                    confidence=confidence,
                    bias=bias,
                    agreement=agreement,
                    engines=engine_names,
                    regime=regime.label,
                    narrative=narrative,
                    levels=None,
                    reasons=reasons,
                    contradictions=contradictions,
                    vetoes=[
                        f"Calibrated probability {probability:.2f} is below the model's "
                        f"decision threshold {active_model.decision_threshold:.2f}."
                    ],
                    invalidation=list(narrative.invalidation),
                    supporting=supporting,
                    features=features.values,
                    feature_quality=dict(features.quality),
                    feature_metadata=dict(features.metadata),
                    data_timestamp=data_timestamp,
                    limitations=_limitations(calibrated=True),
                    policy_version=policy.version,
                    probability=probability,
                    probability_horizon_minutes=probability_horizon,
                    model_version=model_version,
                    calibrated=True,
                )

    reasons.append(
        f"Independent {direction} at {_format(pair, last_close)} with stop "
        f"{_format(pair, stop)} ({risk / atr_value:.2f} ATR from the {stop_basis}) "
        f"and targets {', '.join(_format(pair, target) for target in targets)}."
    )
    if calibrated:
        reasons.append(
            f"Calibrated probability {probability:.2f} from model {model_version} "
            f"(horizon {probability_horizon} minutes); confidence {confidence:.2f} "
            "remains an uncalibrated score."
        )
    else:
        reasons.append(
            f"Uncalibrated confidence {confidence:.2f}; this is not a win probability."
        )
    invalidation = [
        f"A completed close beyond the stop at {_format(pair, stop)} invalidates the trade.",
        *narrative.invalidation,
    ]
    prediction_id = _prediction_id(
        request_id,
        pair,
        timeframe,
        direction,
        data_timestamp,
        "|".join(
            [
                _format(pair, last_close),
                _format(pair, stop),
                *(_format(pair, target) for target in targets),
            ]
        ),
        model_version=model_version,
    )
    return IndependentDecision(
        prediction_id=prediction_id,
        action=direction,
        direction=direction,
        confidence=confidence,
        bias=bias,
        agreement=agreement,
        engines=engine_names,
        regime=regime.label,
        narrative=narrative,
        levels=levels,
        reasons=reasons,
        contradictions=contradictions,
        vetoes=[],
        invalidation=_unique(invalidation),
        supporting=supporting,
        features=features.values,
        feature_quality=dict(features.quality),
        feature_metadata=dict(features.metadata),
        data_timestamp=data_timestamp,
        limitations=_limitations(calibrated=calibrated),
        policy_version=policy.version,
        probability=probability,
        probability_horizon_minutes=probability_horizon,
        model_version=model_version,
        calibrated=calibrated,
    )
