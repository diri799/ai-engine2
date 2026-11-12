"""Shared helpers for dataset building, training and evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.data.schemas import Timeframe
from app.data.validation import TIMEFRAME_MINUTES

#: Planned chronological partition fractions. The trainer recomputes the same
#: rule (``time_aware_split``) and re-applies the horizon-aware embargo, so a
#: dataset's recorded plan and its training split cannot drift apart.
#: Version of the evaluation record schema written with every candidate. It is
#: stored beside each evaluation so a metric set can be tied to the definition
#: that produced it.
EVALUATION_VERSION = "model-eval-v1"

TRAIN_FRACTION = 0.65
VALIDATION_FRACTION = 0.15

HTF_FOR: dict[str, str | None] = {
    "5m": "15m",
    "15m": "1h",
    "1h": "4h",
    "4h": "1d",
    "1d": None,
}


@dataclass
class ExportData:
    pair: str
    timeframe: str
    candles: pd.DataFrame
    provider: str | None = None
    provider_mode: str | None = None
    exported_at: str | None = None
    completeness: str | None = None
    target_bars: int | None = None
    warnings: list[str] | None = None
    source_file: str | None = None
    source_checksum: str | None = None


def candles_to_frame(candles: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "time": pd.Timestamp(candle["time"]),
            "open": float(candle["open"]),
            "high": float(candle["high"]),
            "low": float(candle["low"]),
            "close": float(candle["close"]),
            "volume": float(candle["volume"]) if candle.get("volume") is not None else float("nan"),
            "complete": bool(candle.get("complete", True)),
        }
        for candle in candles
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.loc[frame["complete"]].copy()
    frame = frame.sort_values("time").drop_duplicates(subset="time", keep="last")
    return frame.reset_index(drop=True)


def load_export(path: Path) -> ExportData:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return ExportData(
        pair=payload["pair"],
        timeframe=payload["timeframe"],
        candles=candles_to_frame(payload.get("candles", [])),
        provider=payload.get("provider"),
        provider_mode=payload.get("providerMode"),
        exported_at=payload.get("exportedAt"),
        completeness=payload.get("completeness"),
        target_bars=payload.get("targetBars"),
        warnings=payload.get("warnings") if isinstance(payload.get("warnings"), list) else None,
        source_file=path.name,
        source_checksum=_file_checksum(path),
    )


def load_exports_with_skips(
    directory: Path,
) -> tuple[dict[tuple[str, str], ExportData], list[dict[str, object]]]:
    """Load exports and record every file that could not be used.

    A skipped export is evidence, not a silent omission: the dataset metadata
    carries the file and the reason so coverage limits are auditable.
    """
    exports: dict[tuple[str, str], ExportData] = {}
    skipped: list[dict[str, object]] = []
    for path in sorted(directory.glob("candles-*.json")):
        try:
            export = load_export(path)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
            skipped.append(
                {"file": path.name, "reason": f"unreadable export ({type(error).__name__})"}
            )
            continue
        if len(export.candles) < 120:
            skipped.append(
                {
                    "file": path.name,
                    "pair": export.pair,
                    "timeframe": export.timeframe,
                    "reason": (
                        f"only {len(export.candles)} completed candles; at least 120 are required"
                    ),
                }
            )
            continue
        previous = exports.get((export.pair, export.timeframe))
        if previous is not None:
            skipped.append(
                {
                    "file": path.name,
                    "pair": export.pair,
                    "timeframe": export.timeframe,
                    "reason": f"duplicate series; {previous.source_file} was used instead",
                }
            )
            continue
        exports[(export.pair, export.timeframe)] = export
    return exports, skipped


def load_exports(directory: Path) -> dict[tuple[str, str], ExportData]:
    return load_exports_with_skips(directory)[0]


def htf_window(
    exports: dict[tuple[str, str], ExportData],
    pair: str,
    timeframe: str,
    as_of: pd.Timestamp,
) -> pd.DataFrame | None:
    htf = HTF_FOR.get(timeframe)
    if htf is None:
        return None
    export = exports.get((pair, htf))
    if export is None:
        return None
    window = export.candles
    # Only HTF bars that closed at or before the analysis timestamp.
    minutes = TIMEFRAME_MINUTES[Timeframe(htf)]
    closes = window["time"] + pd.Timedelta(minutes=minutes)
    return window.loc[closes <= as_of].reset_index(drop=True)


def timeframe_minutes(timeframe: str) -> int:
    return TIMEFRAME_MINUTES[Timeframe(timeframe)]


def timeframe_horizon_minutes(frame: pd.DataFrame, horizon_bars: int) -> pd.Series:
    if "horizonMinutes" in frame.columns:
        return frame["horizonMinutes"].astype(float).reset_index(drop=True)
    if "timeframe" in frame.columns:
        return frame["timeframe"].map(timeframe_minutes).astype(float) * horizon_bars
    return pd.Series([float(horizon_bars * 60)] * len(frame))


@dataclass
class SplitMasks:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_cut: int
    validation_cut: int
    signal_times: np.ndarray
    label_ends: np.ndarray

    def metadata(self, frame: pd.DataFrame) -> dict[str, object]:
        times = frame["signalTime"].astype(str).tolist()

        def window(index: np.ndarray) -> dict[str, object]:
            if index.size == 0:
                return {"samples": 0, "start": None, "end": None}
            return {
                "samples": int(index.size),
                "start": times[int(index[0])],
                "end": times[int(index[-1])],
            }

        embargoed = int(
            np.count_nonzero(
                (np.arange(len(frame)) < self.train_cut)
                & (self.label_ends > self.signal_times[self.train_cut])
            )
        )
        return {
            "train": window(self.train),
            "validation": window(self.validation),
            "test": window(self.test),
            "boundaries": {
                "trainEnd": times[self.train_cut],
                "validationEnd": times[self.validation_cut],
            },
            "embargo": {
                "scheme": "timestamp",
                "droppedTrainSamples": embargoed,
                "note": "Training samples whose label resolves at or after the next boundary are excluded.",
            },
        }


def time_aware_split(
    frame: pd.DataFrame,
    horizon_bars: int,
    train_fraction: float = TRAIN_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> SplitMasks:
    n = len(frame)
    if n < 30:
        raise SystemExit(f"Dataset has {n} samples; at least 30 are needed to split chronologically.")
    train_cut = max(1, int(n * train_fraction))
    validation_cut = min(train_cut + max(1, int(n * validation_fraction)), n - 1)
    if train_cut >= n - 1:
        raise SystemExit("Dataset too small for a chronological train/validation/test split.")

    times = pd.to_datetime(frame["signalTime"], utc=True)
    minutes = timeframe_horizon_minutes(frame, horizon_bars)
    label_ends = times + pd.to_timedelta(minutes, unit="m")
    boundary_1 = times.iloc[train_cut]
    boundary_2 = times.iloc[validation_cut]

    train_mask = (times < boundary_1) & (label_ends <= boundary_1)
    validation_mask = (times >= boundary_1) & (times < boundary_2) & (label_ends <= boundary_2)
    test_mask = times >= boundary_2
    splits = SplitMasks(
        train=np.flatnonzero(train_mask.to_numpy()),
        validation=np.flatnonzero(validation_mask.to_numpy()),
        test=np.flatnonzero(test_mask.to_numpy()),
        train_cut=train_cut,
        validation_cut=validation_cut,
        signal_times=times.astype("int64").to_numpy(),
        label_ends=label_ends.astype("int64").to_numpy(),
    )
    if splits.validation.size == 0:
        raise SystemExit("Validation split is empty after the horizon-aware embargo.")
    if splits.test.size == 0:
        raise SystemExit("Test split is empty; collect more recent data or reduce the horizon.")
    return splits


def describe_partitions(frame: pd.DataFrame, horizon_bars: int) -> dict[str, object]:
    """The chronological partition the trainer will apply to this dataset.

    Recorded with the dataset itself so coverage and leakage handling are
    inspectable without opening a training report. When the dataset is too
    small to split, the reason is recorded instead of an invented split.
    """
    method = {
        "scheme": "chronological",
        "trainFraction": TRAIN_FRACTION,
        "validationFraction": VALIDATION_FRACTION,
        "embargo": "timestamp: training labels that resolve at or after the next boundary are dropped",
    }
    try:
        splits = time_aware_split(frame, horizon_bars)
    except SystemExit as error:
        return {"status": "unavailable", "reason": str(error), "method": method}
    return {
        "status": "planned",
        **splits.metadata(frame),
        "method": method,
        "note": "The trainer recomputes this split from the same rule and re-applies the embargo.",
    }


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_checksum(path: Path) -> str:
    return _file_checksum(path)
