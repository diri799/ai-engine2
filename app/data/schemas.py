"""Pydantic models for the analysis contract shared with the Node backend.

Field names are camelCase to match ``shared/contracts`` exactly. Every price
crosses this boundary as a decimal string; conversions to float happen only
inside the analysis code, never at the boundary.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer

DecimalStr = Annotated[str, Field(pattern=r"^-?\d+(\.\d+)?$")]


class Timeframe(str, Enum):
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


class Direction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class SetupType(str, Enum):
    BOS_CONTINUATION = "bos_continuation"
    CHOCH_REVERSAL = "choch_reversal"
    LIQUIDITY_SWEEP_REVERSAL = "liquidity_sweep_reversal"
    ORDER_BLOCK_REACTION = "order_block_reaction"
    FVG_RETRACEMENT = "fvg_retracement"


class MarketRegime(str, Enum):
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    RANGING = "ranging"
    VOLATILE = "volatile"
    UNKNOWN = "unknown"


class EvidenceKind(str, Enum):
    SWING_HIGH = "swing_high"
    SWING_LOW = "swing_low"
    BOS = "bos"
    CHOCH = "choch"
    MSS = "mss"
    LIQUIDITY_SWEEP = "liquidity_sweep"
    FVG = "fvg"
    ORDER_BLOCK = "order_block"
    PREMIUM_DISCOUNT = "premium_discount"
    INDICATOR = "indicator"
    SESSION = "session"


class Bias(str, Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class MarketCandle(BaseModel):
    model_config = ConfigDict(extra="ignore")

    time: datetime
    open: DecimalStr
    high: DecimalStr
    low: DecimalStr
    close: DecimalStr
    volume: DecimalStr | None = None
    complete: bool = True

    @field_validator("time")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class StrategyConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: str = Field(min_length=1, max_length=100)
    minRewardRisk: float = Field(ge=0.5, le=20)
    minSetupScore: float = Field(ge=0, le=100)
    expiryMinutes: int = Field(ge=5, le=10080)
    maxSpreadPips: float = Field(ge=0, le=100)
    setupTypes: list[SetupType]
    minProbability: float | None = Field(default=None, ge=0, le=1)
    #: First and second target R-multiples. The default preserves the historical
    #: 2.0R / 3.2R technique targets; payloads that omit it behave exactly as before.
    targetRMultiples: list[float] = Field(default_factory=lambda: [2.0, 3.2])
    #: Maximum entry-zone distance in ATR for retracement setups (CHOCH, order
    #: block, FVG). The default preserves the historical 2.5 ATR gate.
    entryMaxDistanceAtr: float = Field(default=2.5, gt=0, le=20)

    @field_validator("targetRMultiples")
    @classmethod
    def _two_ascending_targets(cls, value: list[float]) -> list[float]:
        if len(value) != 2:
            raise ValueError("targetRMultiples must contain exactly two R-multiples")
        if any(not math.isfinite(item) or item <= 0 for item in value):
            raise ValueError("targetRMultiples must be positive and finite")
        if value[1] <= value[0]:
            raise ValueError("the second target R-multiple must exceed the first")
        return value


class AnalysisContext(BaseModel):
    model_config = ConfigDict(extra="ignore")

    spreadPips: DecimalStr | None = None


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schemaVersion: str
    requestId: str = Field(min_length=1, max_length=120)
    pair: str = Field(pattern=r"^[A-Z]{3}/[A-Z]{3}$")
    timeframe: Timeframe
    asOf: datetime
    candles: dict[str, list[MarketCandle]]
    strategy: StrategyConfig
    context: AnalysisContext = Field(default_factory=AnalysisContext)

    @field_validator("asOf")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class IndicatorSnapshot(BaseModel):
    ema20: DecimalStr | None
    ema50: DecimalStr | None
    ema200: DecimalStr | None
    rsi14: float | None
    macd: dict[Literal["line", "signal", "histogram"], float | None]
    atr14: DecimalStr | None
    atrPips: float | None
    volatilityPct: float | None
    session: str | None


class Evidence(BaseModel):
    kind: EvidenceKind
    label: str
    description: str
    confirmed: bool
    occurredAt: datetime | None = None
    priceLow: DecimalStr | None = None
    priceHigh: DecimalStr | None = None
    meta: dict[str, object] | None = None

    @model_serializer(mode="wrap")
    def _drop_unset(self, handler):  # type: ignore[no-untyped-def]
        # Optional evidence fields are omitted rather than sent as null: the
        # shared contract marks them optional and the backend rejects null.
        data = handler(self)
        return {key: value for key, value in data.items() if value is not None}


class SignalProbability(BaseModel):
    value: float = Field(ge=0, le=1)
    calibrated: Literal[True] = True
    modelVersion: str
    horizonMinutes: int = Field(gt=0)


class HtfContext(BaseModel):
    timeframe: Timeframe
    bias: str
    notes: str


class SignalPayload(BaseModel):
    dedupeKey: str = Field(min_length=8)
    pair: str
    timeframe: Timeframe
    direction: Direction
    setupType: SetupType
    entryType: Literal["market", "limit"]
    entryCondition: str
    entryPrice: DecimalStr | None
    entryZone: dict[Literal["low", "high"], DecimalStr]
    stopLoss: DecimalStr
    takeProfits: list[DecimalStr] = Field(min_length=1)
    rewardRisk: DecimalStr
    invalidation: list[str] = Field(min_length=1)
    expiresAt: datetime
    dataTimestamp: datetime
    htfContext: list[HtfContext]
    evidence: list[Evidence] = Field(min_length=1)
    indicators: IndicatorSnapshot
    regime: MarketRegime
    probability: SignalProbability | None = None
    reasons: list[str]
    warnings: list[str]
    strategyVersion: str
    modelVersion: str | None = None
    # Additive decision-layer attribution. These are optional so a signal
    # produced without the engine layer still satisfies the contract.
    engines: list[str] = Field(default_factory=list)
    engineWeights: dict[str, float] = Field(default_factory=dict)
    decisionConfidence: float | None = None
    holdingHorizonBars: int | None = None
    limitations: list[str] = Field(default_factory=list)
    supportingEvidence: list[str] = Field(default_factory=list)
    contradictingEvidence: list[str] = Field(default_factory=list)


class DataGap(BaseModel):
    timeframe: Timeframe
    from_: datetime = Field(alias="from")
    to: datetime
    missingCandles: int

    model_config = ConfigDict(populate_by_name=True)


class DataQuality(BaseModel):
    fresh: bool
    lastCandleTime: datetime | None
    candleCounts: dict[str, int]
    gaps: list[dict[str, object]]
    warnings: list[str]


class RegimeAssessment(BaseModel):
    label: MarketRegime
    confidence: float | None
    reasons: list[str]


class StructureSummary(BaseModel):
    htfBias: Bias
    summary: str
    events: list[dict[str, object]]


class CandidateOut(BaseModel):
    id: str
    setupType: SetupType
    direction: Direction
    eligible: bool
    score: float
    reasons: list[str]
    rejections: list[str]


class EngineObservationOut(BaseModel):
    key: str
    label: str
    family: str = ""
    direction: int
    weight: float
    value: float | None = None
    description: str


class EngineAssessmentOut(BaseModel):
    engine: str
    version: str
    status: Literal["ok", "insufficient_data", "unavailable"]
    direction: Literal["BUY", "SELL", "NONE"]
    bias: float
    confidence: float
    supporting: list[str]
    contradicting: list[str]
    observations: list[EngineObservationOut]
    notes: list[str]
    features: dict[str, float]
    dataPoints: int


class RegimeEvidenceOut(BaseModel):
    key: str
    label: str
    value: float | None = None
    description: str


class RegimeIntelligenceOut(BaseModel):
    label: str
    trendDirection: int
    volatilityRegime: str
    confidence: float
    uncertainty: float
    trendStrength: float
    reversalRisk: float
    evidence: list[RegimeEvidenceOut]
    supporting: list[str]
    contradicting: list[str]
    suitability: dict[str, float]
    suitabilityBasis: str
    alternatives: list[dict[str, object]]
    notes: list[str]
    dataPoints: int


class DecisionOut(BaseModel):
    action: Literal["BUY", "SELL", "NO_TRADE"]
    direction: Literal["BUY", "SELL", "NONE"]
    confidence: float
    agreement: float
    bias: float
    weights: dict[str, float]
    engines: list[str]
    reasons: list[str]
    contradictions: list[str]
    vetoes: list[str]
    limitations: list[str]
    candidateId: str | None
    expectedMove: float | None
    riskDistance: float | None
    holdingHorizonBars: int | None


class MarketNarrativeOut(BaseModel):
    summary: str
    whatHappened: str
    whatChanged: str
    direction: str
    momentum: str
    volatility: str
    structureState: str
    mtfState: str
    expectation: str
    invalidation: list[str]
    uncertainty: float
    observations: list[str]


class IndependentLevelsOut(BaseModel):
    entryType: Literal["market", "limit"]
    entryPrice: DecimalStr | None
    entryZone: dict[Literal["low", "high"], DecimalStr]
    stopLoss: DecimalStr
    takeProfits: list[DecimalStr] = Field(min_length=1)
    rewardRisk: DecimalStr
    holdingHorizonBars: int = Field(gt=0)
    holdingHorizonMinutes: int = Field(gt=0)
    expiresAt: datetime


class IndependentDecisionOut(BaseModel):
    """An independently generated trade decision.

    This is not a rule signal. ``calibrated`` is true only when a promoted
    independent model supplied the probability; otherwise the decision is
    experimental and uncalibrated. The level fields are independently derived
    from volatility and structure, never copied from SMC zones.
    """

    predictionId: str = Field(min_length=8)
    source: Literal["independent_ai"] = "independent_ai"
    action: Literal["BUY", "SELL", "WAIT", "NO_TRADE"]
    direction: Literal["BUY", "SELL", "NONE"]
    confidence: float = Field(ge=0, le=1)
    calibrated: bool = False
    experimental: bool = True
    probability: float | None = Field(default=None, ge=0, le=1)
    probabilityHorizonMinutes: int | None = Field(default=None, gt=0)
    modelVersion: str | None = None
    #: Version of the learned decision policy that produced this prediction.
    policyVersion: str | None = None
    bias: float
    agreement: float
    engines: list[str]
    regime: str
    narrative: MarketNarrativeOut
    levels: IndependentLevelsOut | None = None
    reasons: list[str]
    contradictions: list[str]
    vetoes: list[str]
    invalidation: list[str]
    supportingEvidence: list[str]
    features: dict[str, float]
    featureSchemaVersion: str
    #: How each feature was produced (``computed`` / ``fallback`` /
    #: ``unavailable``) plus counts, zero-valued names and whether a required
    #: feature had to be substituted. Absent only for legacy payloads.
    featureQuality: dict[str, object] = Field(default_factory=dict)
    dataTimestamp: datetime
    limitations: list[str]


class Timings(BaseModel):
    total: float
    features: float
    smc: float
    model: float


class AnalysisResponse(BaseModel):
    schemaVersion: str
    requestId: str
    pair: str
    timeframe: Timeframe
    asOf: datetime
    strategyVersion: str
    featureSchemaVersion: str
    dataQuality: DataQuality
    marketRegime: RegimeAssessment
    structure: StructureSummary
    indicators: IndicatorSnapshot
    candidates: list[CandidateOut]
    signal: SignalPayload | None
    noSetupReason: str | None
    timingsMs: Timings
    engines: list[EngineAssessmentOut] = Field(default_factory=list)
    regimeIntelligence: RegimeIntelligenceOut | None = None
    decision: DecisionOut | None = None
    independent: IndependentDecisionOut | None = None


class ModelEvaluation(BaseModel):
    kind: Literal["WALK_FORWARD", "OUT_OF_SAMPLE", "BASELINE", "FORWARD"]
    windowStart: str | None
    windowEnd: str | None
    sampleSize: int
    metrics: dict[str, float | str | None]


class ModelArtifactInfo(BaseModel):
    version: str
    algorithm: str
    featureSchemaVersion: str
    artifactPath: str
    trainedAt: str
    trainingWindowStart: str | None
    trainingWindowEnd: str | None
    sampleCount: int | None
    metrics: dict[str, float | str | None]
    datasetVersion: str | None = None
    evaluations: list[ModelEvaluation] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=list)
    modelFamily: str | None = None
    predictionSource: str | None = None
    evidenceSource: str | None = None
    executionEnvironment: Literal["DEMO", "SIMULATED"] | None = None
    executionAssumptionsVersion: str | None = None
    promotionGates: dict[str, bool | str] | None = None
    activationBlocked: bool | None = None
    activationBlockedReason: str | None = None


class DatasetInfo(BaseModel):
    version: str
    path: str
    sampleCount: int
    pairCount: int
    windowStart: str | None
    windowEnd: str | None
    featureSchemaVersion: str
    labelDefinition: str
    checksum: str
    createdAt: str
    decisiveCount: int | None = None
    pairs: list[str] = Field(default_factory=list)
    timeframes: list[str] = Field(default_factory=list)
    labelCounts: dict[str, int] = Field(default_factory=dict)
    strategyVersion: str | None = None
    modelFamily: str | None = None
    predictionSource: str | None = None
    evidenceSource: str | None = None
    executionEnvironment: Literal["DEMO", "SIMULATED"] | None = None
    executionAssumptionsVersion: str | None = None
    qualityChecks: dict[str, Any] | None = None
    exclusions: dict[str, Any] | None = None
    validatedAt: str | None = None


class ModelRegistryResponse(BaseModel):
    activeVersion: str | None
    activeTechnique: str | None = None
    activeIndependent: str | None = None
    models: list[ModelArtifactInfo]
    datasets: list[DatasetInfo] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    activeModel: str | None
    activeIndependentModel: str | None = None
    uptimeSeconds: float
    featureSchemaVersion: str
    independentFeatureSchemaVersion: str
