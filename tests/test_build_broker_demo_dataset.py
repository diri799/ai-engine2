import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from app.config import get_settings
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.models import registry
from training.build_broker_demo_dataset import build

BROKER_VERSION = "broker-demo-exec-1.0.0"
BROKER_LABEL = (
    "1 = a verified DEMO broker trade reached its first target and its stored "
    "broker-reported net realized R is positive; 0 = stop first, or a target "
    "whose net broker result is not positive. Only TARGET_REACHED and "
    "STOP_REACHED are labelled. SIMULATED, missing-environment, and other-source "
    "rows are excluded. Features are the original stored prediction vector."
)


def _features():
    return {name: 0.1 for name in FEATURE_NAMES}


def _quality():
    return {name: "computed" for name in FEATURE_NAMES}


def _observation(
    signal_time="2026-11-10T10:00:00+00:00",
    prediction_id="pred-0001",
    status="TARGET_REACHED",
    cost_r=1.5,
    pair="EUR/USD",
):
    return {
        "predictionId": prediction_id,
        "pair": pair,
        "timeframe": "1h",
        "signalTime": signal_time,
        "direction": "BUY",
        "action": "BUY",
        "regime": "trending_up",
        "horizonBars": 12,
        "horizonMinutes": 720,
        "entryPrice": "1.1000",
        "stopLoss": "1.0900",
        "target1": "1.1200",
        "rewardRisk": "2.0",
        "confidence": 0.6,
        "bias": 0.4,
        "agreement": 0.7,
        "features": _features(),
        "featureQuality": _quality(),
        "featureSchemaVersion": FEATURE_SCHEMA,
        "status": status,
        "evidenceSource": "BROKER_DEMO_TRADE",
        "executionEnvironment": "DEMO",
        "costAdjustedRealizedR": cost_r,
        "grossRealizedR": None,
        "resolvedAt": "2026-11-10T22:00:00+00:00",
        "barsToResolve": 8,
        "mfeR": 2.1,
        "maeR": -0.3,
    }


def _many(n):
    observations = []
    for i in range(n):
        hour = 10 + i
        day = 10 + i // 12
        observations.append(
            _observation(
                signal_time=f"2026-11-{day:02d}T{hour % 24:02d}:00:00+00:00",
                prediction_id=f"pred-{i:05d}",
                status="TARGET_REACHED" if i % 2 == 0 else "STOP_REACHED",
                cost_r=1.5 if i % 2 == 0 else -1.0,
            )
        )
    return observations


def _write_batch(tmp_path: Path, observations, *, name="00"):
    exports = tmp_path / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    (exports / f"observations-{name}.json").write_text(
        json.dumps(
            {
                "observations": observations,
                "executionAssumptionsVersion": BROKER_VERSION,
                "exportedAt": "2026-11-15T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    return exports


def _read_dataset(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return pd.read_csv(handle)


def _read_meta(path: Path) -> dict:
    return json.loads(path.with_suffix("").with_suffix(".meta.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "artifacts"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_builds_80_demo_broker_rows_with_canonical_default_provenance(tmp_path):
    exports = _write_batch(tmp_path, _many(80))

    path = build(exports, tmp_path / "datasets")

    frame = _read_dataset(path)
    meta = _read_meta(path)
    registered = registry.load()["datasets"]
    assert len(frame) == 80
    assert frame["label"].tolist() == [1, 0] * 40
    assert frame["signalTime"].is_monotonic_increasing
    assert "grossRealizedR" not in frame.columns
    assert path.name.startswith("dsi-") and path.name.endswith(".csv.gz")
    assert meta["modelFamily"] == "independent"
    assert meta["predictionSource"] == "INDEPENDENT_AI"
    assert meta["sampling"]["mode"] == "stored-demo-broker-observations"
    assert meta["sampling"]["recomputedFeatures"] is False
    assert meta["sampling"]["replayedCandles"] is False
    assert len(registered) == 1
    assert registered[0]["version"] == path.name[: -len(".csv.gz")]
    for record in (meta, registered[0]):
        assert record["evidenceSource"] == "BROKER_DEMO_TRADE"
        assert record["executionEnvironment"] == "DEMO"
        assert record["evidencePolicyVersion"] == "evidence-policy-1.1.0"
        assert record["executionAssumptionsVersion"] == BROKER_VERSION
        assert record["labelDefinition"] == BROKER_LABEL


def test_labels_use_decisive_status_and_stored_net_r_not_gross_r(tmp_path):
    rows = [
        _observation(
            signal_time="2026-11-10T10:00:00+00:00",
            prediction_id="pred-target-win",
            status="TARGET_REACHED",
            cost_r=1.5,
        ),
        _observation(
            signal_time="2026-11-10T11:00:00+00:00",
            prediction_id="pred-target-flat",
            status="TARGET_REACHED",
            cost_r=0.0,
        ),
        _observation(
            signal_time="2026-11-10T12:00:00+00:00",
            prediction_id="pred-target-loss",
            status="TARGET_REACHED",
            cost_r=-0.25,
        ),
        _observation(
            signal_time="2026-11-10T13:00:00+00:00",
            prediction_id="pred-stop-positive",
            status="STOP_REACHED",
            cost_r=0.25,
        ),
        _observation(
            signal_time="2026-11-10T14:00:00+00:00",
            prediction_id="pred-stop-loss",
            status="STOP_REACHED",
            cost_r=-1.0,
        ),
    ]
    assert all(row["grossRealizedR"] is None for row in rows)
    exports = _write_batch(tmp_path, rows)

    path = build(exports, tmp_path / "datasets")

    frame = _read_dataset(path)
    assert frame[["outcome", "label"]].values.tolist() == [
        ["TARGET_REACHED", 1],
        ["TARGET_REACHED", 0],
        ["TARGET_REACHED", 0],
        ["STOP_REACHED", 0],
        ["STOP_REACHED", 0],
    ]
    assert "grossRealizedR" not in frame.columns


def test_excludes_simulated_missing_environment_and_wrong_source_rows(tmp_path):
    rows = _many(70)
    simulated = _observation(
        signal_time="2026-11-16T10:00:00+00:00", prediction_id="pred-simulated"
    )
    simulated["executionEnvironment"] = "SIMULATED"
    missing_environment = _observation(
        signal_time="2026-11-16T11:00:00+00:00", prediction_id="pred-missing-environment"
    )
    missing_environment.pop("executionEnvironment")
    wrong_source = _observation(
        signal_time="2026-11-16T12:00:00+00:00", prediction_id="pred-wrong-source"
    )
    wrong_source["evidenceSource"] = "LIVE_PAPER_TRADE"
    wrong_source["executionEnvironment"] = None
    rows.extend([simulated, missing_environment, wrong_source])
    exports = _write_batch(tmp_path, rows)

    path = build(exports, tmp_path / "datasets")

    frame = _read_dataset(path)
    meta = _read_meta(path)
    assert len(frame) == 70
    excluded_times = {
        simulated["signalTime"],
        missing_environment["signalTime"],
        wrong_source["signalTime"],
    }
    assert excluded_times.isdisjoint(frame["signalTime"])
    assert meta["sampling"]["supplied"] == 73
    assert meta["sampling"]["labelled"] == 70
    assert meta["exclusions"]["byReason"] == {
        "ineligible_environment": 2,
        "source_mismatch": 1,
    }


def test_excludes_non_decisive_outcomes(tmp_path):
    rows = _many(70)
    for index, status in enumerate(("AMBIGUOUS", "EXPIRED", "INVALIDATED")):
        rows.append(
            _observation(
                signal_time=f"2026-11-16T{10 + index:02d}:00:00+00:00",
                prediction_id=f"pred-{status.lower()}",
                status=status,
                cost_r=0.5,
            )
        )
    exports = _write_batch(tmp_path, rows)

    path = build(exports, tmp_path / "datasets")

    frame = _read_dataset(path)
    meta = _read_meta(path)
    assert len(frame) == 70
    assert set(frame["outcome"]) == {"TARGET_REACHED", "STOP_REACHED"}
    assert meta["sampling"]["supplied"] == 73
    assert meta["exclusions"]["byReason"] == {
        "non_decisive:AMBIGUOUS": 1,
        "non_decisive:EXPIRED": 1,
        "non_decisive:INVALIDATED": 1,
    }


def test_suppresses_duplicate_signal_key(tmp_path):
    rows = _many(70)
    duplicate = dict(rows[0])
    duplicate.update(
        predictionId="pred-00000-superseded",
        status="STOP_REACHED",
        costAdjustedRealizedR=-1.0,
    )
    rows.append(duplicate)
    exports = _write_batch(tmp_path, rows)

    path = build(exports, tmp_path / "datasets")

    frame = _read_dataset(path)
    meta = _read_meta(path)
    assert len(frame) == 70
    selected = frame.loc[frame["signalTime"] == rows[0]["signalTime"]]
    assert selected["outcome"].tolist() == ["TARGET_REACHED"]
    assert selected["label"].tolist() == [1]
    assert meta["sampling"]["supplied"] == 71
    assert meta["sampling"]["labelled"] == 70
    assert meta["sampling"]["duplicatesSuppressed"] == 1
    assert meta["exclusions"]["duplicatesSuppressed"] == 1
    assert meta["exclusions"]["byReason"] == {"duplicate_key": 1}


def test_rejects_row_with_fallback_required_feature(tmp_path):
    rows = _many(70)
    fallback = _observation(
        signal_time="2026-11-16T12:00:00+00:00", prediction_id="pred-fallback"
    )
    fallback["featureQuality"]["ret_1"] = "fallback"
    rows.append(fallback)
    exports = _write_batch(tmp_path, rows)

    path = build(exports, tmp_path / "datasets")

    frame = _read_dataset(path)
    meta = _read_meta(path)
    assert len(frame) == 70
    assert fallback["signalTime"] not in set(frame["signalTime"])
    assert meta["exclusions"]["featureExclusions"] == {"fallback:ret_1": 1}
    assert meta["exclusions"]["byReason"] == {"unmeasured_features": 1}


def test_registers_durable_failure_when_no_eligible_rows_remain(tmp_path):
    rows = _many(80)
    for row in rows:
        row["executionEnvironment"] = "SIMULATED"
    exports = _write_batch(tmp_path, rows)
    output_dir = tmp_path / "datasets"

    with pytest.raises(SystemExit, match="broker-demo"):
        build(exports, output_dir)

    stored = registry.load()
    assert stored["datasets"] == []
    assert len(stored["datasetFailures"]) == 1
    failure = stored["datasetFailures"][0]
    assert failure["evidenceSource"] == "BROKER_DEMO_TRADE"
    assert failure["executionEnvironment"] == "DEMO"
    assert failure["evidencePolicyVersion"] == "evidence-policy-1.1.0"
    assert failure["executionAssumptionsVersion"] == BROKER_VERSION
    assert failure["labelDefinition"] == BROKER_LABEL
    assert failure["supplied"] == 80
    assert failure["exclusions"] == {"ineligible_environment": 80}
    assert not list(output_dir.glob("dsi-*"))


@pytest.mark.parametrize(
    "version",
    [None, "paper-exec-1.0.0", "broker-demo-exec-0.9.0"],
    ids=["missing", "paper-version", "old-broker-version"],
)
def test_rejects_missing_or_mismatched_version_in_later_export_batch(tmp_path, version):
    exports = _write_batch(tmp_path, _many(40), name="00")
    payload = {
        "observations": _many(40),
        "exportedAt": "2026-11-15T00:00:00+00:00",
    }
    if version is not None:
        payload["executionAssumptionsVersion"] = version
    (exports / "observations-01.json").write_text(json.dumps(payload), encoding="utf-8")
    output_dir = tmp_path / "datasets"

    with pytest.raises(
        ValueError,
        match=r"observations-01\.json: broker execution assumptions version",
    ):
        build(exports, output_dir)

    assert registry.load()["datasets"] == []
    assert registry.load()["datasetFailures"] == []
    assert not list(output_dir.glob("dsi-*"))


@pytest.mark.parametrize(
    "version",
    [None, "paper-exec-1.0.0", "broker-demo-exec-0.9.0", "broker-demo-exec-1.0.0 "],
    ids=["null", "paper-version", "old-broker-version", "noncanonical-whitespace"],
)
def test_rejects_explicit_invalid_wrapper_version_before_io(tmp_path, monkeypatch, version):
    exports = _write_batch(tmp_path, _many(2))
    output_dir = tmp_path / "datasets"
    original_read_text = Path.read_text
    reads = []

    def record_read(path, *args, **kwargs):
        reads.append(path)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", record_read)

    with pytest.raises(
        ValueError, match="Broker demo datasets require broker-demo-exec-1.0.0"
    ):
        build(exports, output_dir, execution_assumptions_version=version)

    assert reads == []
    assert not output_dir.exists()
    assert registry.load()["datasets"] == []
    assert registry.load()["datasetFailures"] == []
