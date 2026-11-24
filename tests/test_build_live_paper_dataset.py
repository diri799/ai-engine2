import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from app.independent.evidence_policy import EVIDENCE_POLICY_VERSION
from app.independent.features import FEATURE_NAMES, FEATURE_SCHEMA
from training.build_live_paper_dataset import build


def _features():
    # A complete, computed feature vector (all required features measured).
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
    }


def _write_batch(tmp_path: Path, observations, version="paper-exec-1.0.0"):
    exports = tmp_path / "exports"
    exports.mkdir()
    (exports / "observations-00.json").write_text(
        json.dumps({"observations": observations, "executionAssumptionsVersion": version,
                    "exportedAt": "2026-11-15T00:00:00+00:00"}),
        encoding="utf-8",
    )
    return exports


def _many(n, **kwargs):
    # Distinct signal times so dedup keeps them all; alternate win/loss for 2 classes.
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


@pytest.fixture(autouse=True)
def _isolated_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "artifacts"))
    from app.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_builds_live_paper_dataset_from_stored_observations(tmp_path):
    exports = _write_batch(tmp_path, _many(80))
    out = tmp_path / "datasets"
    path = build(exports, out)
    assert path.name.startswith("dsi-")
    assert path.name.endswith(".csv.gz")
    with gzip.open(path, "rt") as handle:
        frame = pd.read_csv(handle)
    assert len(frame) == 80
    assert set(frame["label"].unique()) == {0, 1}
    meta = json.loads(path.with_suffix("").with_suffix(".meta.json").read_text())
    assert meta["evidenceSource"] == "LIVE_PAPER_TRADE"
    assert meta["executionEnvironment"] is None
    assert meta["evidencePolicyVersion"] == EVIDENCE_POLICY_VERSION
    assert meta["modelFamily"] == "independent"
    assert meta["executionAssumptionsVersion"] == "paper-exec-1.0.0"
    assert meta["featureSchemaVersion"] == FEATURE_SCHEMA


def test_non_decisive_observations_are_excluded(tmp_path):
    obs = _many(70)
    obs.append(_observation(signal_time="2026-11-14T10:00:00+00:00",
                            prediction_id="pred-ambiguous", status="AMBIGUOUS", cost_r=0.0))
    obs.append(_observation(signal_time="2026-11-14T11:00:00+00:00",
                            prediction_id="pred-expired", status="EXPIRED", cost_r=0.2))
    exports = _write_batch(tmp_path, obs)
    path = build(exports, tmp_path / "datasets")
    with gzip.open(path, "rt") as handle:
        frame = pd.read_csv(handle)
    assert len(frame) == 70  # ambiguous + expired excluded, never labelled


def test_duplicate_signal_key_is_suppressed(tmp_path):
    obs = _many(70)
    # Same (pair, timeframe, signalTime) as obs[0], a superseded version.
    dup = _observation(signal_time=obs[0]["signalTime"], prediction_id="pred-00000-dup")
    obs.append(dup)
    exports = _write_batch(tmp_path, obs)
    path = build(exports, tmp_path / "datasets")
    with gzip.open(path, "rt") as handle:
        frame = pd.read_csv(handle)
    assert len(frame) == 70


def test_unmeasured_required_feature_excludes_row(tmp_path):
    obs = _many(70)
    bad = _observation(signal_time="2026-11-14T12:00:00+00:00", prediction_id="pred-bad")
    bad["featureQuality"]["ret_1"] = "fallback"
    obs.append(bad)
    exports = _write_batch(tmp_path, obs)
    path = build(exports, tmp_path / "datasets")
    with gzip.open(path, "rt") as handle:
        frame = pd.read_csv(handle)
    assert len(frame) == 70  # fallback required feature is not a measurement


def test_empty_observations_records_failure_and_raises(tmp_path):
    exports = _write_batch(tmp_path, [])
    with pytest.raises(SystemExit):
        build(exports, tmp_path / "datasets")
    from app.models import registry
    failures = registry.load()["datasetFailures"]
    assert any(f.get("evidenceSource") == "LIVE_PAPER_TRADE" for f in failures)