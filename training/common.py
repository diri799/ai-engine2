"""Shared helpers for dataset building, training and evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.data.schemas import Timeframe
from app.data.validation import TIMEFRAME_MINUTES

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
    )


def load_exports(directory: Path) -> dict[tuple[str, str], ExportData]:
    exports: dict[tuple[str, str], ExportData] = {}
    for path in sorted(directory.glob("candles-*.json")):
        try:
            export = load_export(path)
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            continue
        if len(export.candles) < 120:
            continue
        exports[(export.pair, export.timeframe)] = export
    return exports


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


def dataset_checksum(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
