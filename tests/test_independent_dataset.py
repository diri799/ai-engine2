"""Tests for the independent dataset path.

The independent dataset must be built from the independent engine alone: every
completed bar is sampled, no SMC candidate or technique engine is consulted,
and the feature columns are exactly the live independent feature vector.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from app.config import get_settings
from app.data.schemas import AnalysisRequest
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.independent.labels import label_independent_trade
from app.strategies.pipeline import run_analysis
from tests.helpers import (
    candles_from_closes,
    make_frame,
    request_from_closes,
    trending_closes,
)
from training.build_independent_dataset import build


@pytest.fixture
def artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts"
    target.mkdir()
    monkeypatch.setenv("ARTIFACT_DIR", str(target))
    get_settings.cache_clear()
    yield target
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Feature contract parity
# ---------------------------------------------------------------------------


def test_live_independent_features_match_the_training_contract():
    response = run_analysis(AnalysisRequest(**request_from_closes(trending_closes())))
    independent = response.independent
    assert independent is not None

    # Order matters: a dataset built with a different order would train on
    # misaligned columns, so the trainer rejects it explicitly.
    assert tuple(independent.features) == FEATURE_NAMES
    assert set(independent.features) == set(FEATURE_NAMES)
    assert independent.featureSchemaVersion == FEATURE_SCHEMA


# ---------------------------------------------------------------------------
# Triple-barrier labels
# ---------------------------------------------------------------------------


def _frame(*rows: tuple[float, float, float, float]) -> pd.DataFrame:
    return make_frame(list(rows))


def test_buy_target_is_labelled_one():
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.130, 1.100, 1.120),
        (1.120, 1.125, 1.118, 1.122),
    )
    result = label_independent_trade(
        frame, 0, direction="BUY", entry=1.100, stop=1.090, target=1.120, horizon_bars=3
    )
    assert (result.label, result.outcome) == (1, "target")
    assert result.bars_to_resolve == 1
    assert result.entry_index == 0


def test_buy_stop_is_labelled_zero():
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.102, 1.085, 1.090),
        (1.090, 1.095, 1.088, 1.092),
    )
    result = label_independent_trade(
        frame, 0, direction="BUY", entry=1.100, stop=1.090, target=1.120, horizon_bars=3
    )
    assert (result.label, result.outcome) == (0, "stop")


def test_sell_target_is_labelled_one():
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.101, 1.075, 1.080),
        (1.080, 1.082, 1.078, 1.079),
    )
    result = label_independent_trade(
        frame, 0, direction="SELL", entry=1.100, stop=1.110, target=1.080, horizon_bars=3
    )
    assert (result.label, result.outcome) == (1, "target")


def test_same_bar_stop_and_target_is_ambiguous_and_excluded():
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.130, 1.080, 1.100),
        (1.100, 1.105, 1.098, 1.102),
    )
    result = label_independent_trade(
        frame, 0, direction="BUY", entry=1.100, stop=1.090, target=1.120, horizon_bars=3
    )
    assert result.label is None
    assert result.outcome == "ambiguous"


def test_neither_barrier_labels_expired_zero():
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.105, 1.095, 1.100),
        (1.100, 1.106, 1.096, 1.101),
    )
    result = label_independent_trade(
        frame, 0, direction="BUY", entry=1.100, stop=1.090, target=1.120, horizon_bars=2
    )
    assert (result.label, result.outcome) == (0, "expired")


def test_a_signal_on_the_last_bar_has_no_entry():
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.105, 1.095, 1.100),
    )
    result = label_independent_trade(
        frame, 1, direction="BUY", entry=1.100, stop=1.090, target=1.120, horizon_bars=3
    )
    assert result.label is None
    assert result.outcome == "no_entry"


def test_non_positive_risk_is_rejected():
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.130, 1.100, 1.120),
    )
    result = label_independent_trade(
        frame, 0, direction="BUY", entry=1.100, stop=1.100, target=1.120, horizon_bars=3
    )
    assert result.label is None
    assert result.outcome == "no_entry"


@pytest.mark.parametrize("direction", ["NONE", "HOLD", ""])
def test_unknown_direction_is_rejected(direction: str):
    frame = _frame(
        (1.100, 1.101, 1.099, 1.100),
        (1.100, 1.130, 1.100, 1.120),
    )
    result = label_independent_trade(
        frame, 0, direction=direction, entry=1.100, stop=1.090, target=1.120, horizon_bars=3
    )
    assert result.label is None
    assert result.outcome == "no_entry"


# ---------------------------------------------------------------------------
# Dataset construction from deterministic exports
# ---------------------------------------------------------------------------


def _write_export(directory: Path, pair: str, timeframe: str, closes: list[float]) -> None:
    payload = {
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
    (directory / f"candles-{pair.replace('/', '')}-{timeframe}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_build_samples_every_bar_from_independent_engines_only(
    tmp_path: Path, artifact_dir: Path
) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    # A trending series produces actionable independent trades; a choppy one
    # must be declined. Both are sampled bar by bar.
    _write_export(exports, "EUR/USD", "1h", trending_closes(count=200))
    _write_export(
        exports,
        "GBP/USD",
        "1h",
        [1.1000 + 0.0004 * math.sin(2 * math.pi * index / 16) for index in range(200)],
    )

    output = artifact_dir / "datasets"
    path = build(
        exports_dir=exports,
        output_dir=output,
        timeframes=["1h"],
        pairs=None,
        stride=2,
        max_bars=80,
        warmup=60,
    )

    assert path.name.startswith("dsi-")
    assert path.name.endswith(".csv.gz")
    meta_path = path.with_suffix("").with_suffix(".meta.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["modelFamily"] == "independent"
    assert meta["predictionSource"] == "INDEPENDENT_AI"
    assert meta["featureSchemaVersion"] == FEATURE_SCHEMA
    assert meta["featureNames"] == list(FEATURE_NAMES)
    assert meta["sampling"]["mode"] == "every-bar-independent"
    assert meta["sampling"]["candidateFiltering"] == "none"
    assert meta["sampling"]["techniquesEngineUsed"] is False
    assert meta["sampling"]["ruleEngineUsed"] is False
    assert meta["sampling"]["declinedNoTrade"] > 0
    assert meta["sampling"]["barsConsidered"] >= meta["sampleCount"]
    assert meta["sampling"]["barsConsidered"] > meta["sampling"]["declinedNoTrade"]

    dataset = pd.read_csv(path)
    assert set(FEATURE_NAMES).issubset(dataset.columns)
    assert set(dataset["label"].unique()).issubset({0, 1})
    assert dataset["signalTime"].tolist() == sorted(dataset["signalTime"].tolist())
    assert meta["labelCounts"] == {
        str(key): int(value) for key, value in dataset["label"].value_counts().items()
    }
    assert meta["decisiveCount"] == len(dataset)
    assert meta["qualityChecks"]["status"] in {"PASS", "FAIL"}
    assert {check["key"] for check in meta["qualityChecks"]["checks"]} >= {
        "feature_schema",
        "duplicate_rows",
        "label_classes",
        "decisive_count",
    }
    assert meta["exclusions"]["byReason"]["declined_no_trade"] > 0
    assert meta["outcomeCounts"]
    assert meta["exclusions"]["skippedExports"] == []

    assert meta["partitions"]["status"] == "planned"
    partitions = meta["partitions"]
    assert (
        partitions["train"]["samples"]
        + partitions["validation"]["samples"]
        + partitions["test"]["samples"]
        <= len(dataset)
    )
    assert partitions["boundaries"]["trainEnd"] < partitions["boundaries"]["validationEnd"]

    for series in meta["sourceSeries"]:
        assert series["sourceFile"].startswith("candles-")
        assert len(series["sourceChecksum"]) == 64

    registry = json.loads((artifact_dir / "registry.json").read_text(encoding="utf-8"))
    assert registry["activeVersion"] is None
    registered = next(item for item in registry["datasets"] if item["version"] == meta["version"])
    assert registered["modelFamily"] == "independent"
    assert registered["decisiveCount"] == meta["decisiveCount"]
    assert registered["qualityChecks"]["status"] == meta["qualityChecks"]["status"]
    assert registered["pairs"] == meta["pairs"]
    assert registered["timeframes"] == meta["timeframes"]
    assert registered["partitions"]["status"] == "planned"


def test_build_requires_enough_warmup(tmp_path: Path, artifact_dir: Path) -> None:
    with pytest.raises(SystemExit, match="warmup"):
        build(
            exports_dir=tmp_path,
            output_dir=artifact_dir / "datasets",
            timeframes=["1h"],
            pairs=None,
            stride=1,
            max_bars=0,
            warmup=10,
        )
