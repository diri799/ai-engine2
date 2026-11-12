"""Dataset quality gates must explain every failure and fail closed."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from app.evaluation.dataset_quality import assess_dataset_quality, require_validated_dataset


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pair": ["EUR/USD"] * 4,
            "timeframe": ["1h"] * 4,
            "signalTime": [
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T01:00:00+00:00",
                "2026-01-01T02:00:00+00:00",
                "2026-01-01T03:00:00+00:00",
            ],
            "featureA": [0.1, 0.2, 0.3, 0.4],
            "featureB": [0.9, 0.8, 0.7, 0.6],
            "label": [1, 0, 1, 0],
        }
    )


def _assess(frame: pd.DataFrame | None = None, **overrides):
    dataset = _frame() if frame is None else frame
    options = {
        "feature_names": ["featureA", "featureB"],
        "dataset_feature_schema": "features-v1",
        "served_feature_schema": "features-v1",
        "label_counts": dataset["label"].value_counts().to_dict(),
        "exclusions": {"total": 0, "byReason": {"filtered": 0}},
        "min_samples": 4,
        "min_decisive": 4,
        "duplicate_keys": ("pair", "timeframe", "signalTime"),
    }
    options.update(overrides)
    return assess_dataset_quality(dataset, **options)


def test_a_clean_dataset_passes_every_check():
    report = _assess()

    assert report["status"] == "PASS"
    assert report["blockers"] == []
    assert report["decisiveCount"] == 4
    assert report["featureSchemaVersion"] == "features-v1"
    assert report["validatedAt"]


def test_a_nan_feature_blocks_the_dataset():
    frame = _frame()
    frame.loc[1, "featureA"] = float("nan")

    report = _assess(frame)

    assert report["status"] == "FAIL"
    assert "feature_finite" in report["blockers"]
    assert report["featureAudit"]["nanCounts"] == {"featureA": 1}


def test_a_core_feature_that_is_entirely_zero_blocks_the_dataset():
    frame = _frame()
    frame["featureA"] = 0.0

    report = _assess(frame, core_features=["featureA", "featureB"])

    assert report["status"] == "FAIL"
    assert "core_features_measured" in report["blockers"]
    assert report["featureAudit"]["allZeroCoreFeatures"] == ["featureA"]


def test_core_features_are_only_checked_when_declared():
    frame = _frame()
    frame["featureA"] = 0.0

    report = _assess(frame)

    assert "core_features_measured" not in report["blockers"]


def test_duplicate_observations_block_the_dataset():
    frame = pd.concat([_frame(), _frame().iloc[[2]]], ignore_index=True)

    report = _assess(frame)

    assert report["status"] == "FAIL"
    assert "duplicate_rows" in report["blockers"]
    assert "duplicate_keys" in report["blockers"]
    assert report["duplicateRows"] == 1
    assert report["duplicateExamples"]


def test_a_stale_feature_schema_blocks_the_dataset():
    report = _assess(dataset_feature_schema="features-v0", served_feature_schema="features-v1")

    assert report["status"] == "FAIL"
    assert "feature_schema" in report["blockers"]


def test_a_single_label_class_blocks_the_dataset():
    frame = _frame()
    frame["label"] = 1

    report = _assess(frame, label_counts={"1": 4})

    assert report["status"] == "FAIL"
    assert "label_classes" in report["blockers"]


def test_missing_exclusion_ledger_blocks_the_dataset():
    report = _assess(exclusions={})

    assert report["status"] == "FAIL"
    assert "exclusions_recorded" in report["blockers"]


def test_training_refuses_missing_or_failing_quality(tmp_path: Path):
    path = tmp_path / "ds-fixture.csv.gz"
    path.write_bytes(b"not a real dataset")

    with pytest.raises(SystemExit, match="feature schema"):
        require_validated_dataset(
            {"featureSchemaVersion": "features-v0"},
            expected_feature_schema="features-v1",
            path=path,
        )

    with pytest.raises(SystemExit, match="no quality-check"):
        require_validated_dataset({"featureSchemaVersion": "features-v1"}, expected_feature_schema="features-v1")

    report = _assess(dataset_feature_schema="features-v0", served_feature_schema="features-v1")
    with pytest.raises(SystemExit, match="quality checks"):
        require_validated_dataset(
            {"featureSchemaVersion": "features-v1", "qualityChecks": report},
            expected_feature_schema="features-v1",
        )


def test_training_refuses_a_dataset_whose_bytes_changed(tmp_path: Path):
    path = tmp_path / "ds-fixture.csv.gz"
    path.write_bytes(b"original")
    quality = _assess()
    meta = {
        "featureSchemaVersion": "features-v1",
        "qualityChecks": quality,
        "checksum": "not-the-real-checksum",
    }

    with pytest.raises(SystemExit, match="checksum"):
        require_validated_dataset(meta, expected_feature_schema="features-v1", path=path)


def test_the_quality_record_is_json_serialisable():
    report = _assess()

    assert json.loads(json.dumps(report))["status"] == "PASS"
