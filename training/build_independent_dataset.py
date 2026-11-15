"""Build a supervised dataset from the independent AI path.

Unlike ``training.build_dataset``, which samples only bars where an SMC setup
was generated, this builder samples **every completed bar** (subject to an
optional stride and cap) and asks the independent engine what it would do with
only its own features, its own market reading and its own trade levels. SMC
candidates, SMC zones, indicator rules and the techniques engine are never
consulted.

For each bar the builder:

1. slices completed candles up to and including that bar (and higher-timeframe
   candles that had already closed);
2. runs the two technique-free engines (market structure + statistical);
3. runs ``decide_independent`` for the same inputs the live path uses;
4. labels an actionable BUY/SELL against later bars with
   ``app.independent.labels``.

Bars where the independent engine says NO_TRADE are counted but not labelled:
there is no trade to score, and treating a refusal as a loss would be false.

Outputs:
    artifacts/datasets/dsi-<timestamp>.csv.gz
    artifacts/datasets/dsi-<timestamp>.meta.json
and registers the dataset in artifacts/registry.json.

The ``dsi-`` prefix keeps independent datasets out of ``training.train``'s
``ds-*`` glob, so the two model families cannot be trained on each other's data
by accident.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.config import get_settings
from app.data.schemas import DataQuality, Timeframe
from app.engines.market_structure_engine import analyse_market_structure
from app.engines.regime_engine import analyse_regime
from app.engines.statistical_engine import analyse_statistical
from app.evaluation.dataset_quality import assess_dataset_quality
from app.features.indicators import add_indicators, session_for
from app.features.market_structure import analyse
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA, MIN_BARS, REQUIRED_FEATURES
from app.independent.evidence_policy import EVIDENCE_POLICY_VERSION
from app.independent.generator import MODEL_VERSION, decide_independent
from app.independent.labels import label_independent_trade
from app.models import registry
from training.common import (
    HTF_FOR,
    dataset_checksum,
    describe_partitions,
    load_exports_with_skips,
    timeframe_minutes,
)

EXPIRY_MINUTES = 240
MAX_SPREAD_PIPS = 5.0

LABEL_DEFINITION = (
    "1 = the independent trade's first target is reached before its stop within "
    "its own holding horizon after a market entry at the signal close; 0 = stop "
    "first, or neither barrier inside the horizon; ambiguous same-bar barrier "
    "touches are excluded. NO_TRADE decisions carry no label. Spread, slippage "
    "and commission are not modelled in labels."
)

#: Replay resamples historical candles; it is research-only evidence (Fork B).
EVIDENCE_SOURCE = "HISTORICAL_BACKTEST"


def _enrich(frame: pd.DataFrame) -> pd.DataFrame:
    working = frame.copy()
    working["session"] = [session_for(ts.to_pydatetime()) for ts in working["time"]]
    return add_indicators(working)


def _context_windows(
    enriched: dict[tuple[str, str], pd.DataFrame],
    pair: str,
    timeframe: str,
    as_of: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    htf = HTF_FOR.get(timeframe)
    if htf is None:
        return {}
    frame = enriched.get((pair, htf))
    if frame is None:
        return {}
    minutes = timeframe_minutes(htf)
    closes = frame["time"] + pd.Timedelta(minutes=minutes)
    window = frame.loc[closes <= as_of]
    if len(window) < 30:
        return {}
    return {htf: window}


def _veto_bucket(veto: str) -> str:
    return veto.split(":", 1)[0].strip()[:90]


def build(
    exports_dir: Path,
    output_dir: Path,
    timeframes: list[str],
    pairs: list[str] | None,
    stride: int,
    max_bars: int,
    warmup: int,
) -> Path:
    if warmup < MIN_BARS:
        registry.record_failed_dataset(
            {
                "modelFamily": "independent",
                "featureSchemaVersion": FEATURE_SCHEMA,
                "reason": f"warmup must be at least {MIN_BARS} bars",
                "warmupBars": warmup,
                "exportsDir": str(exports_dir),
            }
        )
        raise SystemExit(
            f"warmup must be at least {MIN_BARS} bars so independent features are ready."
        )
    exports, skipped_exports = load_exports_with_skips(exports_dir)
    if not exports:
        registry.record_failed_dataset(
            {
                "modelFamily": "independent",
                "featureSchemaVersion": FEATURE_SCHEMA,
                "reason": f"No candle exports found in {exports_dir}",
                "exportsDir": str(exports_dir),
                "requestedTimeframes": list(timeframes),
                "requestedPairs": list(pairs) if pairs else None,
                "skippedExports": skipped_exports,
            }
        )
        raise SystemExit(
            f"No candle exports found in {exports_dir}. Run `npm run export:candles -w backend` first."
        )

    enriched: dict[tuple[str, str], pd.DataFrame] = {
        key: _enrich(export.candles) for key, export in exports.items()
    }

    rows: list[dict[str, object]] = []
    source_series: list[dict[str, object]] = []
    skipped_frames: list[dict[str, str]] = []
    bars_considered = 0
    actionable = 0
    declined = 0
    unresolved = 0
    excluded_for_features = 0
    feature_fallbacks: Counter[str] = Counter()
    feature_exclusions: Counter[str] = Counter()
    veto_counts: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    horizon_bounds: list[int] = []

    for (pair, timeframe), export in sorted(exports.items()):
        if timeframes and timeframe not in timeframes:
            continue
        if pairs and pair not in pairs:
            continue
        frame = export.candles
        if len(frame) < warmup + 2:
            skipped_frames.append(
                {
                    "pair": pair,
                    "timeframe": timeframe,
                    "reason": f"only {len(frame)} candles (needs {warmup + 2})",
                }
            )
            continue
        source_series.append(
            {
                "pair": pair,
                "timeframe": timeframe,
                "candles": int(len(frame)),
                "windowStart": pd.Timestamp(frame["time"].iloc[0]).isoformat(),
                "windowEnd": pd.Timestamp(frame["time"].iloc[-1]).isoformat(),
                "provider": export.provider,
                "providerMode": export.provider_mode,
                "exportedAt": export.exported_at,
                "completeness": export.completeness,
                "targetBars": export.target_bars,
                "warnings": export.warnings or [],
                "sourceFile": export.source_file,
                "sourceChecksum": export.source_checksum,
            }
        )

        series = enriched[(pair, timeframe)]
        start = max(warmup, len(series) - max_bars) if max_bars > 0 else warmup
        for index in range(start, len(series) - 1, max(stride, 1)):
            bars_considered += 1
            target = series.iloc[: index + 1]
            as_of = pd.Timestamp(target["time"].iloc[-1])
            contexts = _context_windows(enriched, pair, timeframe, as_of)
            structure = analyse(
                target,
                next(iter(contexts.values())) if contexts else None,
                pair,
                Timeframe(timeframe),
            )
            regime = analyse_regime(target)
            assessments = [
                analyse_market_structure(
                    target,
                    pair=pair,
                    timeframe=timeframe,
                    higher_frames=contexts or None,
                ),
                analyse_statistical(target, pair=pair, timeframe=timeframe),
            ]
            quality = DataQuality(
                fresh=True,
                lastCandleTime=as_of.to_pydatetime(),
                candleCounts={timeframe: index + 1},
                gaps=[],
                warnings=[],
            )
            decision = decide_independent(
                request_id=f"dataset|{pair}|{timeframe}|{as_of.isoformat()}",
                frame=target,
                higher_frames=contexts or None,
                structure=structure,
                regime=regime,
                assessments=assessments,
                quality=quality,
                pair=pair,
                timeframe=Timeframe(timeframe),
                expiry_minutes=EXPIRY_MINUTES,
                max_spread_pips=MAX_SPREAD_PIPS,
                spread_pips=None,
            )
            levels = decision.levels
            if decision.action not in {"BUY", "SELL"} or levels is None:
                declined += 1
                for veto in decision.vetoes:
                    veto_counts[_veto_bucket(veto)] += 1
                continue
            actionable += 1

            label = label_independent_trade(
                frame,
                index,
                direction=decision.direction,
                entry=float(levels.entryPrice),
                stop=float(levels.stopLoss),
                target=float(levels.takeProfits[0]),
                horizon_bars=levels.holdingHorizonBars,
            )
            outcome_counts[label.outcome] += 1
            if label.label is None:
                unresolved += 1
                continue
            horizon_bounds.append(levels.holdingHorizonBars)

            row: dict[str, object] = {
                "pair": pair,
                "timeframe": timeframe,
                "signalTime": as_of.isoformat(),
                "horizonBars": int(levels.holdingHorizonBars),
                "horizonMinutes": int(levels.holdingHorizonMinutes),
                "action": decision.action,
                "direction": decision.direction,
                "confidence": round(decision.confidence, 6),
                "bias": round(decision.bias, 6),
                "agreement": round(decision.agreement, 6),
                "regime": decision.regime,
                "entryPrice": levels.entryPrice,
                "stopLoss": levels.stopLoss,
                "target1": levels.takeProfits[0],
                "rewardRisk": levels.rewardRisk,
                "label": label.label,
                "outcome": label.outcome,
                "barsToResolve": label.bars_to_resolve,
                "mfeR": label.mfe_r,
                "maeR": label.mae_r,
            }
            provenance = dict(decision.feature_quality or {})
            if not provenance:
                excluded_for_features += 1
                feature_exclusions["missing_provenance"] += 1
                continue
            absent = [name for name in FEATURE_NAMES if name not in decision.features]
            unmeasured = [
                name for name in REQUIRED_FEATURES if provenance.get(name) != "computed"
            ]
            if absent or unmeasured:
                # A substituted or missing required input is not a measurement.
                # Dropping the row is the only honest option: zero-filling it
                # would teach the model from numbers the market never produced.
                excluded_for_features += 1
                for name in absent:
                    feature_exclusions[f"missing:{name}"] += 1
                for name in unmeasured:
                    feature_exclusions[f"fallback:{name}"] += 1
                continue
            for name in FEATURE_NAMES:
                row[name] = float(decision.features[name])
                if provenance.get(name) != "computed":
                    feature_fallbacks[name] += 1
            rows.append(row)

    if not rows:
        registry.record_failed_dataset(
            {
                "modelFamily": "independent",
                "featureSchemaVersion": FEATURE_SCHEMA,
                "reason": "No labelled independent samples were produced",
                "exportsDir": str(exports_dir),
                "requestedTimeframes": list(timeframes),
                "requestedPairs": list(pairs) if pairs else None,
                "usableExports": len(exports),
                "skippedExports": skipped_exports,
                "skippedSeries": skipped_frames,
                "barsConsidered": bars_considered,
                "actionableDecisions": actionable,
                "declinedNoTrade": declined,
                "unresolvedLabels": unresolved,
                "excludedForUnmeasuredFeatures": excluded_for_features,
                "noTradeReasons": dict(veto_counts.most_common(12)),
            }
        )
        raise SystemExit(
            "No labelled independent samples were produced; the series may be too short, "
            "too choppy, or the warmup may be too large."
        )

    dataset = pd.DataFrame(rows).sort_values("signalTime").reset_index(drop=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    version = f"dsi-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{version}.csv.gz"
    # mtime=0 and no embedded filename keep identical datasets byte-identical,
    # so a recorded checksum can be reproduced from the same inputs.
    with path.open("wb") as raw, gzip.GzipFile(
        fileobj=raw, mode="wb", mtime=0, filename=""
    ) as handle:
        handle.write(dataset.to_csv(index=False).encode("utf-8"))

    label_counts = {
        str(key): int(value) for key, value in dataset["label"].value_counts().items()
    }
    ambiguous = int(outcome_counts.get("ambiguous", 0))
    exclusions = {
        "total": declined + unresolved + excluded_for_features,
        "byReason": {
            "declined_no_trade": declined,
            "ambiguous_label": ambiguous,
            "unresolved_label": unresolved - ambiguous,
            "unmeasured_features": excluded_for_features,
            "skipped_series": len(skipped_frames),
            "skipped_exports": len(skipped_exports),
        },
        "featureExclusions": dict(feature_exclusions.most_common()),
        "noTradeReasons": dict(veto_counts.most_common(12)),
        "series": skipped_frames,
        "skippedExports": skipped_exports,
    }
    settings = get_settings()
    quality = assess_dataset_quality(
        dataset,
        feature_names=FEATURE_NAMES,
        dataset_feature_schema=FEATURE_SCHEMA,
        served_feature_schema=FEATURE_SCHEMA,
        label_counts=label_counts,
        exclusions=exclusions,
        min_samples=settings.train_min_samples,
        min_decisive=settings.train_min_decisive,
        duplicate_keys=("pair", "timeframe", "signalTime"),
        core_features=REQUIRED_FEATURES,
    )

    meta = {
        "version": version,
        "path": str(path.relative_to(settings.artifact_dir))
        if path.is_relative_to(settings.artifact_dir)
        else str(path),
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        "evidenceSource": EVIDENCE_SOURCE,
        "evidencePolicyVersion": EVIDENCE_POLICY_VERSION,
        "modelVersionBasis": MODEL_VERSION,
        "sampleCount": int(len(dataset)),
        "decisiveCount": quality["decisiveCount"],
        "labelCounts": label_counts,
        "pairCount": int(dataset["pair"].nunique()),
        "pairs": sorted(dataset["pair"].unique().tolist()),
        "timeframes": sorted(dataset["timeframe"].unique().tolist()),
        "windowStart": str(dataset["signalTime"].iloc[0]),
        "windowEnd": str(dataset["signalTime"].iloc[-1]),
        "featureSchemaVersion": FEATURE_SCHEMA,
        "featureNames": list(FEATURE_NAMES),
        "labelDefinition": LABEL_DEFINITION,
        "horizonBars": {
            "min": int(min(horizon_bounds)),
            "max": int(max(horizon_bounds)),
            "note": "Each row carries the horizon its own decision produced.",
        },
        "horizonMinutes": sorted(dataset["horizonMinutes"].unique().tolist()),
        "checksum": dataset_checksum(path),
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "sampling": {
            "mode": "every-bar-independent",
            "strideBars": max(stride, 1),
            "maxBarsPerSeries": max_bars,
            "warmupBars": warmup,
            "barsConsidered": bars_considered,
            "actionableDecisions": actionable,
            "declinedNoTrade": declined,
            "unresolvedLabels": unresolved,
            "excludedForUnmeasuredFeatures": excluded_for_features,
            "optionalFallbacksUsed": dict(feature_fallbacks.most_common()),
            "candidateFiltering": "none",
            "techniquesEngineUsed": False,
            "ruleEngineUsed": False,
            "spreadModelled": False,
            "dataQuality": (
                "Completed exported candles only; freshness is not meaningful for "
                "historical sampling and no gap is filled synthetically."
            ),
            "noTradeReasons": dict(veto_counts.most_common(12)),
            "skippedFrames": skipped_frames,
        },
        "outcomeCounts": dict(outcome_counts),
        "exclusions": exclusions,
        "partitions": describe_partitions(dataset, 0),
        "qualityChecks": quality,
        "composition": _composition(dataset),
        "sourceSeries": source_series,
        "featureAudit": quality["featureAudit"],
    }
    meta_path = output_dir / f"{version}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    registry.upsert_dataset(
        {
            "version": version,
            "path": meta["path"],
            "sampleCount": meta["sampleCount"],
            "decisiveCount": meta["decisiveCount"],
            "pairCount": meta["pairCount"],
            "pairs": meta["pairs"],
            "timeframes": meta["timeframes"],
            "windowStart": meta["windowStart"],
            "windowEnd": meta["windowEnd"],
            "featureSchemaVersion": FEATURE_SCHEMA,
            "labelDefinition": LABEL_DEFINITION,
            "labelCounts": label_counts,
            "modelVersionBasis": MODEL_VERSION,
            "modelFamily": "independent",
            "predictionSource": "INDEPENDENT_AI",
            "evidenceSource": EVIDENCE_SOURCE,
            "checksum": meta["checksum"],
            "createdAt": meta["createdAt"],
            "qualityChecks": quality,
            "exclusions": exclusions,
            "partitions": meta["partitions"],
            "validatedAt": quality["validatedAt"],
        }
    )
    print(
        f"independent dataset {version}: {len(dataset)} samples, "
        f"label counts {meta['labelCounts']}"
    )
    print(
        "dataset quality: "
        f"{quality['status']} ({', '.join(quality['blockers']) or 'no blockers'})"
    )
    print(
        "sampling: "
        f"{bars_considered} bars considered, {actionable} actionable, "
        f"{declined} declined, {unresolved} unresolved labels"
    )
    print(f"written to {path}")
    return path


def _composition(dataset: pd.DataFrame) -> dict[str, object]:
    def summary(group: pd.DataFrame) -> dict[str, object]:
        return {
            "samples": int(len(group)),
            "labelCounts": {str(key): int(value) for key, value in group["label"].value_counts().items()},
            "windowStart": str(group["signalTime"].iloc[0]),
            "windowEnd": str(group["signalTime"].iloc[-1]),
        }

    return {
        "byTimeframe": {str(tf): summary(group) for tf, group in dataset.groupby("timeframe")},
        "byPair": {str(pair): summary(group) for pair, group in dataset.groupby("pair")},
        "byPairTimeframe": {
            f"{pair}|{timeframe}": summary(group)
            for (pair, timeframe), group in dataset.groupby(["pair", "timeframe"])
        },
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build a labelled independent-AI dataset")
    parser.add_argument("--exports", type=Path, default=settings.artifact_dir / "exports")
    parser.add_argument("--output", type=Path, default=settings.artifact_dir / "datasets")
    parser.add_argument("--timeframes", nargs="*", default=["1h", "4h"], choices=["5m", "15m", "1h", "4h", "1d"])
    parser.add_argument("--pairs", nargs="*", default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--max-bars",
        type=int,
        default=0,
        help="Cap bars considered per series; 0 means every bar after warmup.",
    )
    parser.add_argument("--warmup", type=int, default=120)
    args = parser.parse_args()
    build(
        exports_dir=args.exports,
        output_dir=args.output,
        timeframes=args.timeframes,
        pairs=args.pairs,
        stride=args.stride,
        max_bars=args.max_bars,
        warmup=args.warmup,
    )


if __name__ == "__main__":
    main()
