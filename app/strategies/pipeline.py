"""End-to-end analysis pipeline.

1. validate and normalise candles (no look-ahead),
2. compute indicators,
3. detect market structure (swings, BOS/CHOCH/MSS, liquidity, FVG, OB),
4. classify the regime,
5. generate candidate setups,
6. score them, attach calibrated probability when a valid model exists,
7. apply mandatory filters,
8. publish at most one signal, or explain why none was published.
"""

from __future__ import annotations

import hashlib
import time
from datetime import timedelta

import pandas as pd

from app.config import FEATURE_SCHEMA_VERSION, SCHEMA_VERSION, STRATEGY_VERSION
from app.data.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    CandidateOut,
    DataQuality,
    Direction,
    Evidence,
    EvidenceKind,
    HtfContext,
    IndicatorSnapshot,
    SignalPayload,
    SignalProbability,
    StructureSummary,
    Timeframe,
    Timings,
)
from app.data.validation import HTF_CONTEXT, TIMEFRAME_MINUTES, PreparedData, prepare
from app.engines.base import EngineAssessment
from app.engines.decision import decide
from app.engines.market_structure_engine import analyse_market_structure
from app.engines.regime_engine import analyse_regime
from app.engines.statistical_engine import analyse_statistical
from app.engines.technique_engine import analyse_techniques
from app.features.feature_builder import build_features
from app.features.indicators import add_indicators, format_price, session_for, snapshot
from app.features.market_structure import MarketStructure, analyse
from app.independent import decide_independent
from app.independent.policy import load_policy
from app.models.inference import model_service
from app.strategies.candidates import Candidate, generate
from app.strategies.filters import apply_filters
from app.strategies.regime import classify
from app.strategies.scoring import score_candidate


def _prepare_frames(prepared: PreparedData) -> dict[Timeframe, pd.DataFrame]:
    enriched: dict[Timeframe, pd.DataFrame] = {}
    for timeframe, frame in prepared.frames.items():
        working = frame.copy()
        working["session"] = [session_for(ts.to_pydatetime()) for ts in working["time"]]
        enriched[timeframe] = add_indicators(working)
    return enriched


def _htf_payload(
    enriched: dict[Timeframe, pd.DataFrame], timeframe: Timeframe, pair: str
) -> list[HtfContext]:
    payload: list[HtfContext] = []
    for htf in HTF_CONTEXT[timeframe]:
        frame = enriched.get(htf)
        if frame is None or len(frame) < 20:
            continue
        structure = analyse(frame, None, pair, htf)
        bias = structure.htf_bias.value
        notes = (
            f"{htf.value} bias {bias}; EMA20/50/200 "
            f"{'stacked bullishly' if bias == 'bullish' else 'stacked bearishly' if bias == 'bearish' else 'unclear'}."
        )
        payload.append(HtfContext(timeframe=htf, bias=bias, notes=notes))
    return payload


def _dedupe_key(pair: str, timeframe: Timeframe, candidate: Candidate, data_timestamp: str) -> str:
    raw = "|".join(
        [
            pair,
            timeframe.value,
            candidate.setup_type.value,
            candidate.direction.value,
            f"{candidate.entry_low:.5f}",
            f"{candidate.entry_high:.5f}",
            f"{candidate.stop:.5f}",
            data_timestamp,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _indicator_evidence(pair: str, indicators: IndicatorSnapshot, session: str | None) -> list[Evidence]:
    evidence: list[Evidence] = []
    if indicators.rsi14 is not None:
        evidence.append(
            Evidence(
                kind=EvidenceKind.INDICATOR,
                label=f"RSI(14) {indicators.rsi14:.1f}",
                description=(
                    f"RSI is {indicators.rsi14:.1f}; MACD histogram "
                    f"{indicators.macd.get('histogram') if indicators.macd else 'n/a'}."
                ),
                confirmed=True,
            )
        )
    if session:
        evidence.append(
            Evidence(
                kind=EvidenceKind.SESSION,
                label=f"{session.replace('_', ' ').title()} session",
                description=f"The signal is generated during the {session.replace('_', ' ')} session.",
                confirmed=True,
            )
        )
    return evidence


def _run_engines(
    target: pd.DataFrame,
    enriched: dict[Timeframe, pd.DataFrame],
    structure: MarketStructure,
    *,
    pair: str,
    timeframe: Timeframe,
) -> list[EngineAssessment]:
    higher = {
        htf.value: enriched[htf]
        for htf in HTF_CONTEXT[timeframe]
        if htf in enriched
    }
    return [
        analyse_market_structure(
            target,
            pair=pair,
            timeframe=timeframe.value,
            higher_frames=higher or None,
        ),
        analyse_techniques(target, structure, pair=pair, timeframe=timeframe.value),
        analyse_statistical(target, pair=pair, timeframe=timeframe.value),
    ]


def _unique(items) -> list[str]:  # type: ignore[no-untyped-def]
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _no_setup_reason(
    quality: DataQuality,
    candidates: list[Candidate],
) -> str:
    if not quality.fresh:
        details = "; ".join(quality.warnings) or "data is stale or incomplete"
        return f"Data-quality gate failed: {details}"
    if not candidates:
        return (
            "No confirmed SMC setup met the structural requirements at the latest completed candle."
        )
    reasons: list[str] = []
    for candidate in candidates:
        for rejection in candidate.rejections:
            if rejection not in reasons:
                reasons.append(rejection)
    return "All candidate setups were rejected: " + " ".join(reasons[:6])


def run_analysis(request: AnalysisRequest) -> AnalysisResponse:
    start = time.perf_counter()
    prepared = prepare(request)
    enriched = _prepare_frames(prepared)
    target = enriched[request.timeframe]
    features_ms = (time.perf_counter() - start) * 1000

    smc_start = time.perf_counter()
    htf_timeframes = [tf for tf in HTF_CONTEXT[request.timeframe] if tf in enriched]
    htf_frame = enriched[htf_timeframes[0]] if htf_timeframes else None
    structure = analyse(target, htf_frame, request.pair, request.timeframe)
    regime = classify(target)
    regime_intelligence = analyse_regime(target)
    indicators = snapshot(target, request.pair, structure.session)
    candidates = generate(target, structure, request.strategy, request.pair, request.timeframe)
    engines = _run_engines(
        target,
        enriched,
        structure,
        pair=request.pair,
        timeframe=request.timeframe,
    )
    smc_ms = (time.perf_counter() - smc_start) * 1000

    model_start = time.perf_counter()
    active = model_service.active or model_service.load()
    last = target.iloc[-1]
    close = float(last["close"])
    last_time = last["time"].to_pydatetime()
    spread_raw = request.context.spreadPips
    spread = float(spread_raw) if spread_raw is not None else None

    for candidate in candidates:
        score, score_reasons = score_candidate(candidate, structure, regime.label, target)
        candidate.score = score
        candidate.reasons.extend(score_reasons)
        candidate.features = build_features(
            target, structure, regime.label, candidate, last_time
        )
        if active is not None:
            prediction = active.predict(candidate.features)
            if prediction is not None:
                candidate.probability = prediction.value
                candidate.model_version = prediction.model_version
                candidate.probability_horizon_minutes = prediction.horizon_minutes
        candidate.rejections = apply_filters(
            candidate,
            quality=prepared.quality,
            strategy=request.strategy,
            structure=structure,
            now=prepared.as_of,
            spread_pips=spread,
        )
        candidate.eligible = not candidate.rejections
    model_ms = (time.perf_counter() - model_start) * 1000

    decision = decide(
        assessments=engines,
        regime=regime_intelligence,
        candidates=candidates,
        quality=prepared.quality,
        atr=structure.atr_last,
    )
    independent = decide_independent(
        request_id=request.requestId,
        frame=target,
        higher_frames={
            htf.value: enriched[htf] for htf in htf_timeframes
        }
        or None,
        structure=structure,
        regime=regime_intelligence,
        assessments=engines,
        quality=prepared.quality,
        pair=request.pair,
        timeframe=request.timeframe,
        expiry_minutes=request.strategy.expiryMinutes,
        max_spread_pips=request.strategy.maxSpreadPips,
        spread_pips=spread,
        policy=load_policy(),
        active_model=model_service.active_independent,
    )
    chosen = decision.candidate if decision.traded else None

    signal: SignalPayload | None = None
    if chosen is not None:
        data_timestamp = last_time
        data_iso = data_timestamp.isoformat()
        expires_at = last_time + timedelta(
            minutes=TIMEFRAME_MINUTES[request.timeframe] + request.strategy.expiryMinutes
        )
        evidence = list(chosen.evidence)
        evidence.extend(_indicator_evidence(request.pair, indicators, structure.session))
        probability = (
            SignalProbability(
                value=round(chosen.probability, 4),
                calibrated=True,
                modelVersion=chosen.model_version or "",
                horizonMinutes=chosen.probability_horizon_minutes or 0,
            )
            if chosen.probability is not None
            and chosen.model_version
            and chosen.probability_horizon_minutes
            else None
        )
        warnings = list(prepared.quality.warnings)
        if probability is None:
            warnings.append(
                "Rule-based analysis only: no calibrated model is active, so no probability is shown."
            )
        else:
            warnings.append(
                "The probability is a calibrated historical estimate, not a guarantee of the outcome."
            )
        warnings.append(
            "Signals are analysis only. No orders are placed and no broker execution occurs."
        )
        signal = SignalPayload(
            dedupeKey=_dedupe_key(request.pair, request.timeframe, chosen, data_iso),
            pair=request.pair,
            timeframe=request.timeframe,
            direction=chosen.direction,
            setupType=chosen.setup_type,
            entryType=chosen.entry_type,
            entryCondition=(
                f"{'Buy' if chosen.direction == Direction.BUY else 'Sell'} on a "
                f"{'market fill at the current close' if chosen.entry_type == 'market' else 'limit at the entry zone'}"
                f" after a {chosen.setup_type.value.replace('_', ' ')} setup."
            ),
            entryPrice=(
                format_price(request.pair, chosen.entry_ref)
                if chosen.entry_type == "market"
                else None
            ),
            entryZone={
                "low": format_price(request.pair, chosen.entry_low) or "0",
                "high": format_price(request.pair, chosen.entry_high) or "0",
            },
            stopLoss=format_price(request.pair, chosen.stop) or "0",
            takeProfits=[format_price(request.pair, target) or "0" for target in chosen.targets],
            rewardRisk=f"{chosen.reward_risk:.2f}",
            invalidation=chosen.invalidation,
            expiresAt=expires_at,
            dataTimestamp=data_timestamp,
            htfContext=_htf_payload(enriched, request.timeframe, request.pair),
            evidence=evidence[:12],
            indicators=indicators,
            regime=regime.label,
            probability=probability,
            reasons=[*decision.reasons, *chosen.reasons][:20],
            warnings=warnings,
            strategyVersion=request.strategy.version or STRATEGY_VERSION,
            modelVersion=chosen.model_version,
            engines=decision.engines,
            engineWeights={
                name: round(value, 4) for name, value in decision.weights.items()
            },
            decisionConfidence=round(decision.confidence, 4),
            holdingHorizonBars=decision.holding_horizon_bars,
            limitations=decision.limitations,
            supportingEvidence=_unique(
                item for engine in engines for item in engine.supporting
            )[:8],
            contradictingEvidence=_unique(
                item for engine in engines for item in engine.contradicting
            )[:8],
        )

    if signal is not None:
        no_setup_reason: str | None = None
    elif decision.vetoes:
        no_setup_reason = (
            "Decision layer withheld a signal: " + " ".join(decision.vetoes)
        )
    else:
        no_setup_reason = _no_setup_reason(prepared.quality, candidates)

    candidates_out = [
        CandidateOut(
            id=candidate.id(),
            setupType=candidate.setup_type,
            direction=candidate.direction,
            eligible=candidate.eligible,
            score=candidate.score,
            reasons=candidate.reasons[:12],
            rejections=candidate.rejections,
        )
        for candidate in sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    ]

    total_ms = (time.perf_counter() - start) * 1000
    return AnalysisResponse(
        schemaVersion=SCHEMA_VERSION,
        requestId=request.requestId,
        pair=request.pair,
        timeframe=request.timeframe,
        asOf=prepared.as_of,
        strategyVersion=request.strategy.version or STRATEGY_VERSION,
        featureSchemaVersion=FEATURE_SCHEMA_VERSION,
        dataQuality=prepared.quality,
        marketRegime=regime,
        structure=StructureSummary(
            htfBias=structure.htf_bias,
            summary=structure.summary,
            events=structure.events_payload(),
        ),
        indicators=indicators,
        candidates=candidates_out,
        signal=signal,
        noSetupReason=no_setup_reason,
        timingsMs=Timings(
            total=round(total_ms, 2),
            features=round(features_ms, 2),
            smc=round(smc_ms, 2),
            model=round(model_ms, 2),
        ),
        engines=[engine.as_dict() for engine in engines],
        regimeIntelligence=regime_intelligence.as_dict(),
        decision=decision.as_dict(),
        independent=independent.as_dict(),
    )
