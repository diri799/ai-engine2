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

import numpy as np
import pandas as pd

from app.config import get_settings
from app.data.schemas import DataQuality, Timeframe
from app.engines.market_structure_engine import analyse_market_structure
from app.engines.regime_engine import analyse_regime
from app.engines.statistical_engine import analyse_statistical
from app.features.indicators import add_indicators, session_for
from app.features.market_structure import analyse
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA, MIN_BARS
from app.independent.generator import MODEL_VERSION, decide_independent
from app.independent.labels import label_independent_trade
from app.models import registry
from training.common import (
    HTF_FOR,
    dataset_checksum,
    load_exports,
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
        raise SystemExit(
            f"warmup must be at least {MIN_BARS} bars so independent features are ready."
        )
    exports = load_exports(exports_dir)
    if not exports:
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
    missing_features = 0
    veto_counts: Counter[str] = Counter()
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
            for name in FEATURE_NAMES:
                value = decision.features.get(name)
                if value is None:
                    missing_features += 1
                    row[name] = 0.0
                else:
                    row[name] = float(value)
            rows.append(row)

    if not rows:
        raise SystemExit(
            "No labelled independent samples were produced; the series may be too short, "
            "too choppy, or the warmup may be too large."
        )

    dataset = pd.DataFrame(rows).sort_values("signalTime").reset_index(drop=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    version = f"dsi-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{version}.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        dataset.to_csv(handle, index=False)

    meta = {
        "version": version,
        "path": str(path.relative_to(get_settings().artifact_dir))
        if path.is_relative_to(get_settings().artifact_dir)
        else str(path),
        "modelFamily": "independent",
        "predictionSource": "INDEPENDENT_AI",
        "modelVersionBasis": MODEL_VERSION,
        "sampleCount": int(len(dataset)),
        "labelCounts": {str(key): int(value) for key, value in dataset["label"].value_counts().items()},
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
            "missingFeatureValues": missing_features,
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
        "composition": _composition(dataset),
        "sourceSeries": source_series,
        "featureAudit": _feature_audit(dataset),
    }
    meta_path = output_dir / f"{version}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    registry.upsert_dataset(
        {
            "version": version,
            "path": meta["path"],
            "sampleCount": meta["sampleCount"],
            "pairCount": meta["pairCount"],
            "windowStart": meta["windowStart"],
            "windowEnd": meta["windowEnd"],
            "featureSchemaVersion": FEATURE_SCHEMA,
            "labelDefinition": LABEL_DEFINITION,
            "checksum": meta["checksum"],
            "createdAt": meta["createdAt"],
            "modelFamily": "independent",
            "predictionSource": "INDEPENDENT_AI",
        }
    )
    print(
        f"independent dataset {version}: {len(dataset)} samples, "
        f"label counts {meta['labelCounts']}"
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


def _feature_audit(dataset: pd.DataFrame) -> dict[str, object]:
    nan_counts = {
        name: int(dataset[name].isna().sum()) for name in FEATURE_NAMES if dataset[name].isna().any()
    }
    inf_counts = {
        name: int(np.isinf(dataset[name].to_numpy(dtype=float)).sum())
        for name in FEATURE_NAMES
        if np.isinf(dataset[name].to_numpy(dtype=float)).any()
    }
    constant = [name for name in FEATURE_NAMES if dataset[name].nunique(dropna=False) <= 1]
    return {
        "nanCounts": nan_counts,
        "infiniteCounts": inf_counts,
        "constantFeatures": constant,
        "allFinite": not inf_counts,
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
