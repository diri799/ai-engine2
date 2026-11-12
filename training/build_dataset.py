"""Build a versioned supervised dataset from exported candles.

Usage:
    ./.venv/bin/python -m training.build_dataset \
        --exports artifacts/exports --timeframes 1h 4h --horizon 12

Every sample is generated **as of bar t**, using only candles up to and
including t (plus higher-timeframe candles that closed by that time). The
label then looks forward using ``app.evaluation.labels``. Signals and labels
are stored together so the exact assumptions are auditable.

Outputs:
    artifacts/datasets/ds-<timestamp>.csv.gz
    artifacts/datasets/ds-<timestamp>.meta.json
and registers the dataset in artifacts/registry.json.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.config import FEATURE_SCHEMA_VERSION, STRATEGY_VERSION, get_settings
from app.data.schemas import StrategyConfig, Timeframe
from app.evaluation.dataset_quality import assess_dataset_quality
from app.evaluation.labels import label_candidate
from app.features.feature_builder import FEATURE_NAMES, build_features_with_quality
from app.features.indicators import add_indicators, session_for
from app.features.market_structure import analyse
from app.models import registry
from app.strategies.candidates import generate
from app.strategies.regime import classify
from app.strategies.scoring import score_candidate
from training.common import (
    dataset_checksum,
    describe_partitions,
    htf_window,
    load_exports_with_skips,
    timeframe_minutes,
)

DEFAULT_STRATEGY = StrategyConfig(
    version=STRATEGY_VERSION,
    minRewardRisk=1.0,
    minSetupScore=0.0,
    expiryMinutes=1440,
    maxSpreadPips=5.0,
    setupTypes=[
        "bos_continuation",
        "choch_reversal",
        "liquidity_sweep_reversal",
        "order_block_reaction",
        "fvg_retracement",
    ],
    minProbability=None,
)

LABEL_DEFINITION = (
    "1 = first target reached before stop within horizon bars after entry; "
    "0 = stop first, or neither barrier within the horizon; ambiguous same-bar "
    "barrier touches are excluded. Limit entries fill at the near zone edge; "
    "market entries at the signal close. No costs modelled."
)


def build(
    exports_dir: Path,
    output_dir: Path,
    timeframes: list[str],
    pairs: list[str] | None,
    horizon: int,
    stride: int,
    max_bars: int,
    warmup: int,
) -> Path:
    exports, skipped_exports = load_exports_with_skips(exports_dir)
    if not exports:
        registry.record_failed_dataset(
            {
                "modelFamily": "technique",
                "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
                "reason": f"No candle exports found in {exports_dir}",
                "exportsDir": str(exports_dir),
                "requestedTimeframes": list(timeframes),
                "requestedPairs": list(pairs) if pairs else None,
                "skippedExports": skipped_exports,
            }
        )
        raise SystemExit(f"No candle exports found in {exports_dir}. Run `npm run export:candles -w backend` first.")

    rows: list[dict[str, object]] = []
    source_series: list[dict[str, object]] = []
    skipped_frames: list[dict[str, str]] = []
    scored = 0
    below_min_score = 0
    unresolved = 0
    excluded_for_features = 0
    feature_exclusions: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    for (pair, timeframe), export in sorted(exports.items()):
        if timeframes and timeframe not in timeframes:
            continue
        if pairs and pair not in pairs:
            continue
        frame = export.candles
        if len(frame) < warmup + horizon + 10:
            skipped_frames.append(
                {
                    "pair": pair,
                    "timeframe": timeframe,
                    "reason": f"only {len(frame)} candles (needs {warmup + horizon + 10})",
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
        horizon_minutes = horizon * timeframe_minutes(timeframe)
        start = max(warmup, len(frame) - max_bars)
        for signal_index in range(start, len(frame) - horizon - 1, max(stride, 1)):
            window = frame.iloc[: signal_index + 1].copy()
            as_of = window["time"].iloc[-1].to_pydatetime()
            enriched = window.copy()
            enriched["session"] = [session_for(ts.to_pydatetime()) for ts in enriched["time"]]
            enriched = add_indicators(enriched)
            context = htf_window(exports, pair, timeframe, pd.Timestamp(as_of))
            context_enriched = None
            if context is not None and len(context) >= 30:
                context_enriched = add_indicators(context.copy())
            structure = analyse(enriched, context_enriched, pair, Timeframe(timeframe))
            regime = classify(enriched)
            candidates = generate(enriched, structure, DEFAULT_STRATEGY, pair, Timeframe(timeframe))
            for candidate in candidates:
                score, _ = score_candidate(candidate, structure, regime.label, enriched)
                candidate.score = score
                scored += 1
                if score < 40:
                    below_min_score += 1
                    continue
                label = label_candidate(frame, signal_index, candidate, horizon)
                outcome_counts[label.outcome] += 1
                if label.label is None:
                    unresolved += 1
                    continue
                features, feature_quality = build_features_with_quality(
                    enriched, structure, regime.label, candidate, as_of
                )
                fallback_inputs = feature_quality["fallbackInputs"]
                if fallback_inputs:
                    # A substituted input is not a measurement. Dropping the row
                    # is the only honest option: zero-filling would teach the
                    # model from numbers the market never produced.
                    excluded_for_features += 1
                    for name in fallback_inputs:
                        feature_exclusions[f"fallback:{name}"] += 1
                    continue
                row: dict[str, object] = {
                    "pair": pair,
                    "timeframe": timeframe,
                    "signalTime": as_of.isoformat(),
                    "horizonMinutes": horizon_minutes,
                    "setupType": candidate.setup_type.value,
                    "direction": candidate.direction.value,
                    "entryType": candidate.entry_type,
                    "score": score,
                    "rewardRisk": candidate.reward_risk,
                    "label": label.label,
                    "outcome": label.outcome,
                    "barsToResolve": label.bars_to_resolve,
                    "mfeR": label.mfe_r,
                    "maeR": label.mae_r,
                }
                row.update(features)
                rows.append(row)

    if not rows:
        registry.record_failed_dataset(
            {
                "modelFamily": "technique",
                "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
                "reason": "No labelled samples were produced",
                "exportsDir": str(exports_dir),
                "requestedTimeframes": list(timeframes),
                "requestedPairs": list(pairs) if pairs else None,
                "usableExports": len(exports),
                "skippedExports": skipped_exports,
                "skippedSeries": skipped_frames,
                "candidatesScored": scored,
                "candidatesBelowMinScore": below_min_score,
                "candidatesUnresolved": unresolved,
                "excludedForUnmeasuredFeatures": excluded_for_features,
            }
        )
        raise SystemExit("No labelled samples were produced; check the export size and warmup settings.")

    dataset = pd.DataFrame(rows)
    dataset = dataset.sort_values("signalTime").reset_index(drop=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    version = f"ds-{stamp}"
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
        "total": below_min_score + unresolved,
        "byReason": {
            "skipped_series": len(skipped_frames),
            "skipped_exports": len(skipped_exports),
            "below_min_score": below_min_score,
            "ambiguous_label": ambiguous,
            "unresolved_label": unresolved - ambiguous,
            "fallback_feature": excluded_for_features,
            "fallbackByInput": dict(feature_exclusions.most_common()),
        },
        "series": skipped_frames,
        "skippedExports": skipped_exports,
    }
    settings = get_settings()
    quality = assess_dataset_quality(
        dataset,
        feature_names=FEATURE_NAMES,
        dataset_feature_schema=FEATURE_SCHEMA_VERSION,
        served_feature_schema=FEATURE_SCHEMA_VERSION,
        label_counts=label_counts,
        exclusions=exclusions,
        min_samples=settings.train_min_samples,
        min_decisive=settings.train_min_decisive,
        duplicate_keys=("pair", "timeframe", "signalTime", "setupType", "direction", "entryType"),
    )

    meta = {
        "version": version,
        "path": str(path.relative_to(settings.artifact_dir))
        if path.is_relative_to(settings.artifact_dir)
        else str(path),
        "modelFamily": "technique",
        "sampleCount": int(len(dataset)),
        "decisiveCount": quality["decisiveCount"],
        "labelCounts": label_counts,
        "pairCount": int(dataset["pair"].nunique()),
        "pairs": sorted(dataset["pair"].unique().tolist()),
        "timeframes": sorted(dataset["timeframe"].unique().tolist()),
        "windowStart": str(dataset["signalTime"].iloc[0]),
        "windowEnd": str(dataset["signalTime"].iloc[-1]),
        "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
        "featureNames": FEATURE_NAMES,
        "labelDefinition": LABEL_DEFINITION,
        "horizonBars": horizon,
        "horizonMinutes": sorted(dataset["horizonMinutes"].unique().tolist()),
        "strategyVersion": STRATEGY_VERSION,
        "checksum": dataset_checksum(path),
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "sampling": {
            "strideBars": stride,
            "maxBarsPerSeries": max_bars,
            "warmupBars": warmup,
            "horizonBars": horizon,
            "labelOverlapBars": max(0, horizon - max(stride, 1)),
            "minSetupScore": 40,
            "candidatesScored": scored,
            "candidatesBelowMinScore": below_min_score,
            "candidatesUnresolved": unresolved,
            "skippedFrames": skipped_frames,
        },
        "outcomeCounts": dict(outcome_counts),
        "exclusions": exclusions,
        "partitions": describe_partitions(dataset, horizon),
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
            "featureSchemaVersion": FEATURE_SCHEMA_VERSION,
            "labelDefinition": LABEL_DEFINITION,
            "labelCounts": label_counts,
            "strategyVersion": STRATEGY_VERSION,
            "modelFamily": "technique",
            "checksum": meta["checksum"],
            "createdAt": meta["createdAt"],
            "qualityChecks": quality,
            "exclusions": exclusions,
            "partitions": meta["partitions"],
            "validatedAt": quality["validatedAt"],
        }
    )
    print(f"dataset {version}: {len(dataset)} samples, label counts {meta['labelCounts']}")
    print(f"dataset quality: {quality['status']} ({', '.join(quality['blockers']) or 'no blockers'})")
    print(f"composition by timeframe: { {tf: entry['samples'] for tf, entry in meta['composition']['byTimeframe'].items()} }")
    print(f"composition by pair: { {pair: entry['samples'] for pair, entry in meta['composition']['byPair'].items()} }")
    audit = meta["featureAudit"]
    if audit["nanCounts"] or audit["infiniteCounts"] or audit["constantFeatures"]:
        print(f"feature audit: nan={audit['nanCounts']} inf={audit['infiniteCounts']} constant={audit['constantFeatures']}")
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

    by_timeframe = {str(tf): summary(group) for tf, group in dataset.groupby("timeframe")}
    by_pair = {str(pair): summary(group) for pair, group in dataset.groupby("pair")}
    by_pair_timeframe = {
        f"{pair}|{timeframe}": summary(group)
        for (pair, timeframe), group in dataset.groupby(["pair", "timeframe"])
    }
    return {
        "byTimeframe": by_timeframe,
        "byPair": by_pair,
        "byPairTimeframe": by_pair_timeframe,
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build a labelled dataset from exported candles")
    parser.add_argument("--exports", type=Path, default=settings.artifact_dir / "exports")
    parser.add_argument("--output", type=Path, default=settings.artifact_dir / "datasets")
    parser.add_argument("--timeframes", nargs="*", default=["1h", "4h"], choices=["5m", "15m", "1h", "4h", "1d"])
    parser.add_argument("--pairs", nargs="*", default=None)
    parser.add_argument("--horizon", type=int, default=settings.train_horizon_bars)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-bars", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=220)
    args = parser.parse_args()
    build(
        exports_dir=args.exports,
        output_dir=args.output,
        timeframes=args.timeframes,
        pairs=args.pairs,
        horizon=args.horizon,
        stride=args.stride,
        max_bars=args.max_bars,
        warmup=args.warmup,
    )


if __name__ == "__main__":
    main()
