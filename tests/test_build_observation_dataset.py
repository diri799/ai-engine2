import gzip
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from app.config import get_settings
from app.independent.evidence_policy import EVIDENCE_POLICY_VERSION
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from app.models import registry
from training import build_observation_dataset

BROKER_VERSION = "broker-demo-exec-1.0.0"
LIVE_PAPER_VERSION = "paper-exec-1.0.0"
LIVE_PAPER_LABEL = (
    "1 = the stored live-paper trade reached its first target before its stop "
    "and its execution-adjusted realized R (after spread, slippage, commission "
    "and swap) is positive; 0 = stop first, or a target whose costs removed the "
    "profit. Decisive set is gross-R based (TARGET_REACHED/STOP_REACHED); "
    "ambiguous, expired, entry-not-reached and invalidated trades carry no label "
    "and are excluded. Features are the stored live vector, never recomputed."
)
BROKER_LABEL = "1 = a profitable DEMO broker target; 0 = a DEMO broker stop"


def _features():
    return {name: 0.1 for name in FEATURE_NAMES}


def _quality():
    return {name: "computed" for name in FEATURE_NAMES}


def _observation(signal_time="2026-11-10T10:00:00+00:00", prediction_id="pred-0001",
                 status="TARGET_REACHED", cost_r=1.5, pair="EUR/USD"):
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
        "grossRealizedR": 2.0,
        "costAdjustedRealizedR": cost_r,
        "resolvedAt": "2026-11-10T22:00:00+00:00",
        "barsToResolve": 8,
        "mfeR": 2.1,
        "maeR": -0.3,
        "evidenceSource": "LIVE_PAPER_TRADE",
        "executionEnvironment": None,
    }


def _many(n, **kwargs):
    obs = []
    for i in range(n):
        hour = 10 + i
        day = 10 + (i // 12)
        obs.append(_observation(
            signal_time=f"2026-11-{day:02d}T{hour % 24:02d}:00:00+00:00",
            prediction_id=f"pred-{i:05d}",
            status="TARGET_REACHED" if i % 2 == 0 else "STOP_REACHED",
            cost_r=1.5 if i % 2 == 0 else -1.0,
            **kwargs,
        ))
    return obs


def _write_batch(tmp_path: Path, observations, version=LIVE_PAPER_VERSION, *, name="00"):
    exports = tmp_path / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    (exports / f"observations-{name}.json").write_text(
        json.dumps({"observations": observations, "executionAssumptionsVersion": version,
                    "exportedAt": "2026-11-15T00:00:00+00:00"}),
        encoding="utf-8",
    )
    return exports


def _broker_rows(n=80):
    rows = _many(n)
    for row in rows:
        row["evidenceSource"] = "BROKER_DEMO_TRADE"
        row["executionEnvironment"] = "DEMO"
    return rows


def _build(exports: Path, output_dir: Path, *, broker: bool, **overrides):
    arguments = {
        "evidence_source": "BROKER_DEMO_TRADE" if broker else "LIVE_PAPER_TRADE",
        "execution_environment": "DEMO" if broker else None,
        "execution_assumptions_version": BROKER_VERSION if broker else LIVE_PAPER_VERSION,
        "label_definition": BROKER_LABEL if broker else LIVE_PAPER_LABEL,
        "sampling_mode": "stored-broker-demo-observations" if broker else "stored-live-paper-observations",
        "display_name": "broker-demo" if broker else "live-paper",
    }
    arguments.update(overrides)
    return build_observation_dataset.build(exports, output_dir, **arguments)


def _read_dataset(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt") as handle:
        return pd.read_csv(handle)


def _read_meta(path: Path) -> dict:
    return json.loads(path.with_suffix("").with_suffix(".meta.json").read_text())


@pytest.fixture(autouse=True)
def _isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "artifacts"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_builds_live_paper_dataset_with_null_execution_environment(tmp_path):
    exports = _write_batch(tmp_path, _many(80))

    path = _build(exports, tmp_path / "datasets", broker=False)

    frame = _read_dataset(path)
    meta = _read_meta(path)
    registered = registry.load()["datasets"]
    assert len(frame) == 80
    assert frame["label"].tolist() == [1, 0] * 40
    assert frame["signalTime"].is_monotonic_increasing
    assert path.name.startswith("dsi-") and path.name.endswith(".csv.gz")
    assert meta["evidenceSource"] == "LIVE_PAPER_TRADE"
    assert meta["executionEnvironment"] is None
    assert meta["evidencePolicyVersion"] == EVIDENCE_POLICY_VERSION
    assert meta["executionAssumptionsVersion"] == LIVE_PAPER_VERSION
    assert meta["labelDefinition"] == LIVE_PAPER_LABEL
    assert meta["sampling"]["mode"] == "stored-live-paper-observations"
    assert len(registered) == 1
    assert registered[0]["version"] == path.name[:-len(".csv.gz")]
    assert registered[0]["evidenceSource"] == "LIVE_PAPER_TRADE"
    assert registered[0]["executionEnvironment"] is None
    assert registered[0]["evidencePolicyVersion"] == EVIDENCE_POLICY_VERSION
    assert registered[0]["executionAssumptionsVersion"] == LIVE_PAPER_VERSION
    assert registered[0]["labelDefinition"] == LIVE_PAPER_LABEL


def test_builds_broker_demo_dataset_with_canonical_provenance(tmp_path):
    exports = _write_batch(tmp_path, _broker_rows(), version=BROKER_VERSION)

    path = _build(exports, tmp_path / "datasets", broker=True)

    frame = _read_dataset(path)
    meta = _read_meta(path)
    registered = registry.load()["datasets"]
    assert len(frame) == 80
    assert frame["label"].tolist() == [1, 0] * 40
    assert frame["signalTime"].is_monotonic_increasing
    assert meta["evidenceSource"] == "BROKER_DEMO_TRADE"
    assert meta["executionEnvironment"] == "DEMO"
    assert meta["evidencePolicyVersion"] == EVIDENCE_POLICY_VERSION
    assert meta["executionAssumptionsVersion"] == BROKER_VERSION
    assert meta["labelDefinition"] == BROKER_LABEL
    assert meta["sampling"]["mode"] == "stored-broker-demo-observations"
    assert len(registered) == 1
    assert registered[0]["evidenceSource"] == "BROKER_DEMO_TRADE"
    assert registered[0]["executionEnvironment"] == "DEMO"
    assert registered[0]["evidencePolicyVersion"] == EVIDENCE_POLICY_VERSION
    assert registered[0]["executionAssumptionsVersion"] == BROKER_VERSION
    assert registered[0]["labelDefinition"] == BROKER_LABEL


@pytest.mark.parametrize("broker", [False, True], ids=["live-paper", "broker-demo"])
def test_repeated_builds_produce_byte_identical_gzip(tmp_path, monkeypatch, broker):
    rows = _broker_rows() if broker else _many(80)
    exports = _write_batch(
        tmp_path, rows, version=BROKER_VERSION if broker else LIVE_PAPER_VERSION
    )

    class FixedDateTime:
        @staticmethod
        def now(tz):
            return datetime(2026, 11, 15, tzinfo=tz)

    monkeypatch.setattr(build_observation_dataset, "datetime", FixedDateTime)
    monkeypatch.setattr(gzip, "time", SimpleNamespace(time=lambda: 1_700_000_000))
    first = _build(exports, tmp_path / "first", broker=broker)
    first_bytes = first.read_bytes()

    monkeypatch.setattr(gzip, "time", SimpleNamespace(time=lambda: 1_700_000_100))
    second = _build(exports, tmp_path / "second", broker=broker)

    assert second.read_bytes() == first_bytes
    assert _read_meta(second)["checksum"] == _read_meta(first)["checksum"]


def test_frozen_clock_cross_source_builds_keep_distinct_datasets(tmp_path, monkeypatch):
    class FixedDateTime:
        @staticmethod
        def now(tz):
            return datetime(2026, 11, 15, tzinfo=tz)

    monkeypatch.setattr(build_observation_dataset, "datetime", FixedDateTime)
    paper_exports = _write_batch(tmp_path / "paper", _many(80), version=LIVE_PAPER_VERSION)
    broker_exports = _write_batch(
        tmp_path / "broker", _broker_rows(), version=BROKER_VERSION
    )
    output_dir = tmp_path / "datasets"

    paper_path = _build(paper_exports, output_dir, broker=False)
    paper_bytes = paper_path.read_bytes()
    paper_meta = _read_meta(paper_path)
    broker_path = _build(broker_exports, output_dir, broker=True)

    assert broker_path != paper_path
    assert paper_path.read_bytes() == paper_bytes
    assert _read_meta(paper_path) == paper_meta
    paper_version = paper_path.name[:-len(".csv.gz")]
    broker_version = broker_path.name[:-len(".csv.gz")]
    registered = {entry["version"]: entry for entry in registry.load()["datasets"]}
    assert set(registered) == {paper_version, broker_version}
    assert registered[paper_version]["evidenceSource"] == "LIVE_PAPER_TRADE"
    assert registered[paper_version]["executionEnvironment"] is None
    assert registered[broker_version]["evidenceSource"] == "BROKER_DEMO_TRADE"
    assert registered[broker_version]["executionEnvironment"] == "DEMO"


def test_dataset_path_collision_fails_without_overwriting(tmp_path, monkeypatch):
    class FixedDateTime:
        @staticmethod
        def now(tz):
            return datetime(2026, 11, 15, tzinfo=tz)

    monkeypatch.setattr(build_observation_dataset, "datetime", FixedDateTime)
    monkeypatch.setattr(
        build_observation_dataset,
        "uuid",
        SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="fixed")),
        raising=False,
    )
    paper_exports = _write_batch(tmp_path / "paper", _many(80), version=LIVE_PAPER_VERSION)
    broker_exports = _write_batch(
        tmp_path / "broker", _broker_rows(), version=BROKER_VERSION
    )
    output_dir = tmp_path / "datasets"
    paper_path = _build(paper_exports, output_dir, broker=False)
    paper_bytes = paper_path.read_bytes()
    paper_meta = _read_meta(paper_path)

    with pytest.raises(FileExistsError):
        _build(broker_exports, output_dir, broker=True)

    assert paper_path.read_bytes() == paper_bytes
    assert _read_meta(paper_path) == paper_meta
    registered = registry.load()["datasets"]
    assert len(registered) == 1
    assert registered[0]["version"] == paper_meta["version"]
    assert registered[0]["evidenceSource"] == "LIVE_PAPER_TRADE"


@pytest.mark.parametrize("broker", [False, True], ids=["live-paper", "broker-demo"])
def test_duplicate_selection_is_stable_across_batch_and_row_order(tmp_path, broker):
    rows = _broker_rows() if broker else _many(80)
    version = BROKER_VERSION if broker else LIVE_PAPER_VERSION
    duplicate = dict(rows[0])
    duplicate.update(
        predictionId="pred-00000-superseded",
        status="STOP_REACHED",
        costAdjustedRealizedR=-1.0,
    )
    baseline_exports = _write_batch(
        tmp_path / "baseline", [*rows, duplicate], version=version
    )
    reordered_exports = _write_batch(
        tmp_path / "reordered", [duplicate, *reversed(rows[40:])], version=version, name="00"
    )
    _write_batch(
        tmp_path / "reordered", list(reversed(rows[:40])), version=version, name="01"
    )

    baseline = _build(baseline_exports, tmp_path / "baseline-datasets", broker=broker)
    reordered = _build(reordered_exports, tmp_path / "reordered-datasets", broker=broker)

    assert reordered.read_bytes() == baseline.read_bytes()
    selected = _read_dataset(reordered)
    selected_duplicate_key = selected.loc[selected["signalTime"] == rows[0]["signalTime"]]
    assert selected_duplicate_key["label"].tolist() == [1]
    assert selected_duplicate_key["outcome"].tolist() == ["TARGET_REACHED"]
    for path in (baseline, reordered):
        meta = _read_meta(path)
        assert meta["sampling"]["supplied"] == 81
        assert meta["sampling"]["labelled"] == 80
        assert meta["exclusions"]["duplicatesSuppressed"] == 1
        assert meta["exclusions"]["byReason"]["duplicate_key"] == 1


@pytest.mark.parametrize(
    ("row_change", "reason"),
    [
        ({"executionEnvironment": "SIMULATED"}, "ineligible_environment"),
        ({"executionEnvironment": None}, "ineligible_environment"),
        ({"executionEnvironment": "REAL"}, "ineligible_environment"),
        ({"evidenceSource": "LIVE_PAPER_TRADE"}, "source_mismatch"),
    ],
    ids=["simulated", "missing-environment", "real", "wrong-source"],
)
def test_ineligible_broker_rows_fail_closed_and_register_failure(
    tmp_path, row_change, reason
):
    rows = _broker_rows()
    for row in rows:
        row.update(row_change)
    exports = _write_batch(tmp_path, rows, version=BROKER_VERSION)

    with pytest.raises(SystemExit, match="broker-demo"):
        _build(exports, tmp_path / "datasets", broker=True)

    failures = registry.load()["datasetFailures"]
    assert registry.load()["datasets"] == []
    assert len(failures) == 1
    assert failures[0]["evidenceSource"] == "BROKER_DEMO_TRADE"
    assert failures[0]["executionEnvironment"] == "DEMO"
    assert failures[0]["evidencePolicyVersion"] == EVIDENCE_POLICY_VERSION
    assert failures[0]["executionAssumptionsVersion"] == BROKER_VERSION
    assert failures[0]["labelDefinition"] == BROKER_LABEL
    assert failures[0]["exclusions"] == {reason: 80}
    assert failures[0]["supplied"] == 80
    assert not list((tmp_path / "datasets").glob("dsi-*"))


def test_mixed_source_batch_excludes_wrong_source_before_duplicate_suppression(tmp_path):
    rows = _broker_rows()
    rows[0]["evidenceSource"] = "LIVE_PAPER_TRADE"
    duplicate = dict(rows[0])
    duplicate["predictionId"] = "pred-duplicate"
    rows.append(duplicate)
    exports = _write_batch(tmp_path, rows, version=BROKER_VERSION)

    path = _build(exports, tmp_path / "datasets", broker=True)

    frame = _read_dataset(path)
    meta = _read_meta(path)
    assert len(frame) == 79
    assert rows[0]["signalTime"] not in set(frame["signalTime"])
    assert meta["sampling"]["supplied"] == 81
    assert meta["sampling"]["labelled"] == 79
    assert meta["exclusions"]["byReason"] == {"source_mismatch": 2}
    assert meta["exclusions"]["duplicatesSuppressed"] == 0


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"evidence_source": "UNKNOWN", "execution_environment": None}, "not eligible"),
        ({"execution_environment": "DEMO"}, "not eligible"),
        ({"evidence_source": "BROKER_DEMO_TRADE", "execution_environment": "DEMO",
          "execution_assumptions_version": "broker-demo-exec-0.9.0"}, "execution assumptions"),
        ({"evidence_source": "BROKER_DEMO_TRADE", "execution_environment": "DEMO",
          "execution_assumptions_version": LIVE_PAPER_VERSION}, "execution assumptions"),
    ],
    ids=["unknown-source", "live-paper-environment", "old-broker-version", "paper-version"],
)
def test_rejects_invalid_wrapper_arguments_before_reading_exports(
    tmp_path, monkeypatch, overrides, match
):
    def refuse_read(*args, **kwargs):
        raise AssertionError("export files must not be read for invalid arguments")

    monkeypatch.setattr(Path, "read_text", refuse_read)
    with pytest.raises(ValueError, match=match):
        _build(
            tmp_path / "missing-exports",
            tmp_path / "datasets",
            broker=overrides.get("evidence_source", "LIVE_PAPER_TRADE") == "BROKER_DEMO_TRADE",
            **overrides,
        )
    assert registry.load()["datasets"] == []
    assert registry.load()["datasetFailures"] == []


@pytest.mark.parametrize(
    "version",
    [None, LIVE_PAPER_VERSION, "broker-demo-exec-0.9.0"],
    ids=["missing", "paper-version", "old-broker-version"],
)
def test_broker_build_rejects_missing_or_mismatched_batch_version(tmp_path, version):
    exports = _write_batch(tmp_path, _broker_rows(), version=BROKER_VERSION, name="00")
    payload = {
        "observations": _broker_rows(),
        "exportedAt": "2026-11-15T00:00:00+00:00",
    }
    if version is not None:
        payload["executionAssumptionsVersion"] = version
    (exports / "observations-01.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"observations-01\.json: broker execution assumptions version",
    ):
        _build(exports, tmp_path / "datasets", broker=True)
    assert registry.load()["datasets"] == []
    assert registry.load()["datasetFailures"] == []
    assert not list((tmp_path / "datasets").glob("dsi-*"))


def test_live_paper_keeps_batch_version_override(tmp_path):
    exports = _write_batch(tmp_path, _many(80), version="paper-exec-2.0.0")

    path = _build(exports, tmp_path / "datasets", broker=False)

    assert _read_meta(path)["executionAssumptionsVersion"] == "paper-exec-2.0.0"
    assert registry.load()["datasets"][0]["executionAssumptionsVersion"] == "paper-exec-2.0.0"


def test_broker_and_live_paper_outcome_semantics_remain_source_specific(tmp_path):
    broker_rows = _many(2)
    broker_rows[0].update(
        evidenceSource="BROKER_DEMO_TRADE", executionEnvironment="DEMO",
        status="STOP_REACHED", costAdjustedRealizedR=0.25,
    )
    broker_rows[1].update(
        evidenceSource="BROKER_DEMO_TRADE", executionEnvironment="DEMO",
        status="TARGET_REACHED", costAdjustedRealizedR=-0.25,
    )
    broker_exports = _write_batch(
        tmp_path / "broker", broker_rows, version=BROKER_VERSION, name="broker"
    )
    paper_rows = _many(2)
    paper_rows[0].update(status="STOP_REACHED", costAdjustedRealizedR=0.25)
    paper_rows[1].update(status="TARGET_REACHED", costAdjustedRealizedR=-0.25)
    paper_exports = _write_batch(
        tmp_path / "paper", paper_rows, version=LIVE_PAPER_VERSION, name="paper"
    )

    broker_path = _build(broker_exports, tmp_path / "broker-datasets", broker=True)
    paper_path = _build(paper_exports, tmp_path / "paper-datasets", broker=False)

    assert _read_dataset(broker_path)["label"].tolist() == [0, 0]
    assert _read_dataset(paper_path)["label"].tolist() == [1, 0]
