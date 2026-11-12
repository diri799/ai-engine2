"""Dataset generation contract: provenance, exclusions and planned partitions."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from app.config import get_settings
from app.features.feature_builder import FEATURE_NAMES
from tests.helpers import candles_from_closes
from training.common import (
    describe_partitions,
    load_export,
    load_exports_with_skips,
    time_aware_split,
)
from training.build_dataset import build as build_technique


@pytest.fixture
def artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    get_settings.cache_clear()
    yield target
    get_settings.cache_clear()


def _export(pair: str, timeframe: str, closes: list[float]) -> dict[str, object]:
    return {
        "pair": pair,
        "timeframe": timeframe,
        "provider": "fixture",
        "providerMode": "historical",
        "exportedAt": "2026-10-28T00:00:00+00:00",
        "completeness": "complete",
        "targetBars": len(closes),
        "warnings": [],
        "candles": candles_from_closes(closes),
    }


def _write(directory: Path, name: str, payload: object) -> Path:
    path = directory / name
    path.write_text(
        payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8"
    )
    return path


def test_export_loader_records_every_skipped_file(tmp_path: Path) -> None:
    directory = tmp_path / "exports"
    directory.mkdir()
    _write(directory, "candles-EURUSD-1h.json", _export("EUR/USD", "1h", [1.1] * 130))
    _write(directory, "candles-GBPUSD-1h.json", "{not json")
    _write(directory, "candles-USDJPY-1h.json", _export("USD/JPY", "1h", [150.0] * 20))
    _write(directory, "candles-AUDUSD-1h.json", _export("AUD/USD", "1h", [0.65] * 140))
    # Same pair/timeframe as the first file: only one may feed the dataset.
    _write(directory, "candles-AUDUSD-1h-copy.json", _export("AUD/USD", "1h", [0.66] * 140))

    exports, skipped = load_exports_with_skips(directory)

    assert set(exports) == {("EUR/USD", "1h"), ("AUD/USD", "1h")}
    reasons = {entry["file"]: str(entry["reason"]) for entry in skipped}
    assert "unreadable export" in reasons["candles-GBPUSD-1h.json"]
    assert "only 20 completed candles" in reasons["candles-USDJPY-1h.json"]
    duplicate = next(entry for entry in skipped if entry.get("pair") == "AUD/USD")
    assert "duplicate series" in str(duplicate["reason"])
    assert len(skipped) == 3


def test_describe_partitions_matches_the_trainer_split() -> None:
    times = pd.date_range("2026-01-01", periods=120, freq="h")
    frame = pd.DataFrame(
        {
            "signalTime": times.astype(str),
            "horizonMinutes": 60.0,
            "label": [index % 2 for index in range(len(times))],
        }
    )

    splits = time_aware_split(frame, horizon_bars=12)
    described = describe_partitions(frame, horizon_bars=12)

    assert described["status"] == "planned"
    assert described["train"] == splits.metadata(frame)["train"]
    assert described["validation"] == splits.metadata(frame)["validation"]
    assert described["test"] == splits.metadata(frame)["test"]
    assert described["boundaries"] == splits.metadata(frame)["boundaries"]
    assert described["method"]["embargo"].startswith("timestamp")


def test_describe_partitions_reports_why_a_tiny_dataset_cannot_split() -> None:
    frame = pd.DataFrame(
        {"signalTime": pd.date_range("2026-01-01", periods=10, freq="h").astype(str)}
    )

    described = describe_partitions(frame, horizon_bars=12)

    assert described["status"] == "unavailable"
    assert "at least 30" in str(described["reason"])
    assert "train" not in described


def _oscillating(count: int) -> list[float]:
    return [
        1.1000 + 0.004 * math.sin(2 * math.pi * index / 16) + 0.00002 * index
        for index in range(count)
    ]


def test_incomplete_candles_are_dropped_not_padded(tmp_path: Path) -> None:
    candles = candles_from_closes(_oscillating(200))
    for index in range(0, len(candles), 10):
        candles[index]["complete"] = False
    path = _write(
        tmp_path,
        "candles-EURUSD-1h.json",
        {
            "pair": "EUR/USD",
            "timeframe": "1h",
            "provider": "fixture",
            "providerMode": "historical",
            "candles": candles,
        },
    )

    export = load_export(path)

    completed = [candle for candle in candles if candle["complete"]]
    assert len(export.candles) == len(completed) == 180
    assert [pd.Timestamp(value) for value in export.candles["time"]] == [
        pd.Timestamp(candle["time"]) for candle in completed
    ]
    # No interpolated or repeat-filled rows: every close is a real bar's close.
    assert export.candles["close"].tolist() == [float(candle["close"]) for candle in completed]


def _build_into(tmp_path: Path, name: str, closes: list[float]):
    exports = tmp_path / name / "exports"
    exports.mkdir(parents=True)
    _write(exports, "candles-EURUSD-1h.json", _export("EUR/USD", "1h", closes))
    output = tmp_path / name / "datasets"
    path = build_technique(
        exports_dir=exports,
        output_dir=output,
        timeframes=["1h"],
        pairs=None,
        horizon=12,
        stride=2,
        max_bars=300,
        warmup=220,
    )
    return pd.read_csv(path).set_index("signalTime").sort_index()


def test_future_candles_cannot_change_past_features(
    tmp_path: Path, artifact_dir: Path
) -> None:
    closes = _oscillating(700)
    divergence_index = 600
    perturbed = closes[:divergence_index] + [
        value + 0.02 for value in closes[divergence_index:]
    ]

    base = _build_into(tmp_path, "causal-base", closes)
    shifted = _build_into(tmp_path, "causal-shifted", perturbed)
    assert not base.empty and not shifted.empty

    divergence = pd.Timestamp(candles_from_closes(closes)[divergence_index]["time"])
    horizon = pd.to_timedelta(int(base["horizonMinutes"].iloc[0]), unit="m")
    key = ["signalTime", "setupType", "direction", "entryType"]
    base_rows = base.reset_index()
    shifted_rows = shifted.reset_index()

    # A row whose whole possible observation window ends before the divergence
    # bar must exist in both builds: a limit entry can fill up to `horizon`
    # bars late and barriers are then checked for another `horizon` bars.
    def unperturbed(rows: pd.DataFrame) -> pd.Series:
        return pd.to_datetime(rows["signalTime"], utc=True) + 2 * horizon < divergence

    base_safe = unperturbed(base_rows)
    shifted_safe = unperturbed(shifted_rows)
    assert int(base_safe.sum()) > 0
    assert {
        tuple(row) for row in base_rows.loc[base_safe, key].itertuples(index=False, name=None)
    } == {
        tuple(row)
        for row in shifted_rows.loc[shifted_safe, key].itertuples(index=False, name=None)
    }

    merged = base_rows.merge(shifted_rows, on=key, suffixes=("_base", "_shifted"))
    signal_times = pd.to_datetime(merged["signalTime"], utc=True)

    # Same candles up to and including the signal bar must give identical
    # features. A difference here means a feature peeks at future bars.
    causal = signal_times < divergence
    assert int(causal.sum()) > 0
    base_features = merged.loc[causal, [name + "_base" for name in FEATURE_NAMES]].reset_index(drop=True)
    shifted_features = merged.loc[causal, [name + "_shifted" for name in FEATURE_NAMES]].reset_index(drop=True)
    shifted_features.columns = base_features.columns
    pd.testing.assert_frame_equal(base_features, shifted_features)
    pd.testing.assert_series_equal(
        merged.loc[causal, "score_base"].reset_index(drop=True),
        merged.loc[causal, "score_shifted"].reset_index(drop=True),
        check_names=False,
    )

    safe = signal_times + 2 * horizon < divergence
    assert int(safe.sum()) > 0
    pd.testing.assert_series_equal(
        merged.loc[safe, "label_base"].reset_index(drop=True),
        merged.loc[safe, "label_shifted"].reset_index(drop=True),
        check_names=False,
    )

    # The perturbation must be visible, otherwise the assertions above prove
    # nothing.
    later = merged.loc[~causal]
    assert len(later) > 0
    later_base = later[[name + "_base" for name in FEATURE_NAMES]].reset_index(drop=True)
    later_shifted = later[[name + "_shifted" for name in FEATURE_NAMES]].reset_index(drop=True)
    later_shifted.columns = later_base.columns
    assert not later_base.equals(later_shifted)


def test_technique_dataset_records_all_required_metadata(
    tmp_path: Path, artifact_dir: Path
) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    _write(
        exports,
        "candles-EURUSD-1h.json",
        _export("EUR/USD", "1h", _oscillating(700)),
    )
    # A short file is not usable, but it must appear in the exclusion record.
    _write(
        exports,
        "candles-GBPUSD-1h.json",
        _export("GBP/USD", "1h", _oscillating(30)),
    )

    output = artifact_dir / "datasets"
    path = build_technique(
        exports_dir=exports,
        output_dir=output,
        timeframes=["1h"],
        pairs=None,
        horizon=12,
        stride=4,
        max_bars=300,
        warmup=220,
    )

    meta = json.loads(path.with_suffix("").with_suffix(".meta.json").read_text(encoding="utf-8"))
    dataset = pd.read_csv(path)

    for key in (
        "version",
        "modelFamily",
        "featureSchemaVersion",
        "createdAt",
        "windowStart",
        "windowEnd",
        "pairCount",
        "pairs",
        "timeframes",
        "sampleCount",
        "decisiveCount",
        "labelCounts",
        "exclusions",
        "qualityChecks",
        "sourceSeries",
        "partitions",
    ):
        assert key in meta, key

    assert meta["version"] == path.name.split(".")[0]
    assert meta["modelFamily"] == "technique"
    assert meta["featureSchemaVersion"] == "features-v1"
    assert meta["sampleCount"] == len(dataset)
    assert sum(meta["labelCounts"].values()) == len(dataset)
    assert meta["qualityChecks"]["status"] in {"PASS", "FAIL"}
    assert meta["exclusions"]["byReason"]["skipped_exports"] == 1
    assert meta["exclusions"]["skippedExports"][0]["file"] == "candles-GBPUSD-1h.json"
    assert meta["sourceSeries"][0]["sourceFile"] == "candles-EURUSD-1h.json"
    assert len(meta["sourceSeries"][0]["sourceChecksum"]) == 64
    assert meta["partitions"]["status"] == "planned"
    assert meta["partitions"]["test"]["samples"] > 0

    registry = json.loads((artifact_dir / "registry.json").read_text(encoding="utf-8"))
    registered = next(item for item in registry["datasets"] if item["version"] == meta["version"])
    assert registered["partitions"]["status"] == "planned"
    assert registered["qualityChecks"]["status"] == meta["qualityChecks"]["status"]
    assert registry["datasetFailures"] == []


def test_failed_build_is_recorded_with_its_reason(
    tmp_path: Path, artifact_dir: Path
) -> None:
    empty = tmp_path / "exports"
    empty.mkdir()

    with pytest.raises(SystemExit) as raised:
        build_technique(
            exports_dir=empty,
            output_dir=tmp_path / "datasets",
            timeframes=["1h"],
            pairs=None,
            horizon=12,
            stride=4,
            max_bars=300,
            warmup=220,
        )

    assert "No candle exports" in str(raised.value)
    registry = json.loads((artifact_dir / "registry.json").read_text(encoding="utf-8"))
    assert registry["datasets"] == []
    failure = registry["datasetFailures"][0]
    assert failure["modelFamily"] == "technique"
    assert "No candle exports" in failure["reason"]
    assert failure["exportsDir"] == str(empty)
    assert failure["requestedTimeframes"] == ["1h"]
    assert failure["id"] and failure["recordedAt"]


def test_identical_inputs_produce_byte_identical_datasets(
    tmp_path: Path, artifact_dir: Path
) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    _write(exports, "candles-EURUSD-1h.json", _export("EUR/USD", "1h", _oscillating(700)))

    def build(name: str) -> tuple[Path, dict]:
        path = build_technique(
            exports_dir=exports,
            output_dir=tmp_path / name,
            timeframes=["1h"],
            pairs=None,
            horizon=12,
            stride=4,
            max_bars=300,
            warmup=220,
        )
        meta = json.loads(path.with_suffix("").with_suffix(".meta.json").read_text(encoding="utf-8"))
        return path, meta

    first_path, first = build("run-a")
    second_path, second = build("run-b")

    assert first_path.read_bytes() == second_path.read_bytes()
    assert first["checksum"] == second["checksum"]
    assert first["sampleCount"] == second["sampleCount"]
    assert first["labelCounts"] == second["labelCounts"]
    assert first["partitions"] == second["partitions"]
    assert first["sourceSeries"] == second["sourceSeries"]
    assert first["qualityChecks"]["checks"] == second["qualityChecks"]["checks"]
    assert first["exclusions"] == second["exclusions"]
