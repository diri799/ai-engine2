"""Leakage guards: timestamp splits, walk-forward embargo, artifact horizon."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.evaluation.walk_forward import make_folds
from app.features.feature_builder import FEATURE_NAMES
from app.models.inference import ActiveModel
from training.train import time_aware_split


def _frame(rows: list[tuple[str, str, str, int]], horizon_minutes: int) -> pd.DataFrame:
    """rows of (signalTime, pair, timeframe, label); features are zero-filled."""
    frame = pd.DataFrame(
        {
            "signalTime": [row[0] for row in rows],
            "pair": [row[1] for row in rows],
            "timeframe": [row[2] for row in rows],
            "label": [row[3] for row in rows],
            "horizonMinutes": horizon_minutes,
        }
    )
    for name in FEATURE_NAMES:
        frame[name] = 0.0
    return frame.reset_index(drop=True)


def test_time_split_embargoes_labels_that_cross_the_boundary():
    # 100 daily samples from 2026-01-01; a 12-day horizon.
    rows = [
        ((pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)).isoformat(), "EUR/USD", "1d", i % 2)
        for i in range(100)
    ]
    frame = _frame(rows, horizon_minutes=12 * 24 * 60)
    splits = time_aware_split(frame, horizon_bars=12)

    times = pd.to_datetime(frame["signalTime"], utc=True)
    boundary = times.iloc[splits.train_cut]
    assert (times.iloc[splits.train] < boundary).all()
    # Every retained training label resolves before the validation block begins.
    ends = times.iloc[splits.train] + pd.Timedelta(days=12)
    assert (ends <= boundary).all()
    # Only the 11 samples whose 12-day label would extend past the boundary are
    # dropped; the sample that resolves exactly at the boundary is retained.
    assert splits.train.size == splits.train_cut - 11
    assert splits.validation[0] >= splits.train_cut


def test_time_split_keeps_short_horizon_samples_that_daily_horizon_drops():
    times = pd.date_range("2026-01-01", periods=160, freq="h")
    rows = [(ts.isoformat(), "GBP/USD", "1h", i % 2) for i, ts in enumerate(times)]
    frame = _frame(rows, horizon_minutes=60)
    splits = time_aware_split(frame, horizon_bars=12)
    aware = pd.to_datetime(frame["signalTime"], utc=True)
    boundary = aware.iloc[splits.train_cut]
    ends = aware.iloc[splits.train] + pd.Timedelta(hours=1)
    assert (ends <= boundary).all()
    # A one-hour label resolves exactly as the next bar opens, so no hourly
    # sample is lost: the embargo only removes samples that still overlap.
    assert splits.train.size == splits.train_cut


def test_walk_forward_time_embargo_removes_overlapping_labels():
    n = 400
    times = pd.date_range("2026-01-01", periods=n, freq="h")
    signal_times = times.astype("int64").to_numpy()
    # 48-hour labels: every training sample in the last two days before a fold
    # boundary overlaps the test window and must be excluded.
    label_ends = (times + pd.Timedelta(hours=48)).astype("int64").to_numpy()
    folds = make_folds(n, n_folds=3, min_train=100, signal_times=signal_times, label_ends=label_ends)
    assert folds
    for fold in folds:
        boundary = signal_times[fold.test_start]
        assert (label_ends[fold.train_start : fold.train_end] <= boundary).all()
        assert fold.train_end <= fold.test_start


def test_walk_forward_sample_embargo_is_unchanged_without_timestamps():
    folds = make_folds(1000, n_folds=4, embargo=12)
    assert folds[-1].test_end == 1000
    for fold in folds:
        assert fold.train_end == fold.test_start - 12


def _artifact(**overrides):
    base = {
        "model": object(),
        "feature_names": list(FEATURE_NAMES),
        "feature_schema_version": "features-v1",
        "calibrator": object(),
        "horizon_bars": 12,
        "timeframe_minutes": 60,
        "timeframes": ["1h"],
        "metrics": {"calibration": {"expectedCalibrationError": 0.02}},
    }
    base.update(overrides)
    return base


def test_inference_rejects_mixed_timeframe_artifacts():
    active = ActiveModel("model-mixed", _artifact(timeframes=["1h", "4h"], timeframe_minutes=0))
    ok, reason = active.is_compatible()
    assert ok is False
    assert "exactly one training timeframe" in (reason or "")


def test_inference_rejects_artifacts_without_horizon_metadata():
    active = ActiveModel("model-old", _artifact(timeframes=[], timeframe_minutes=0))
    ok, reason = active.is_compatible()
    assert ok is False
    assert reason is not None


def test_feature_schema_mismatch_is_reported_before_horizon_checks():
    from app.config import FEATURE_SCHEMA_VERSION

    active = ActiveModel("model-old-schema", _artifact(feature_schema_version="features-0"))
    ok, reason = active.is_compatible()
    assert ok is False
    assert FEATURE_SCHEMA_VERSION in (reason or "")


def test_inference_refuses_artifact_without_calibrator():
    active = ActiveModel("model-uncalibrated", _artifact(calibrator=None))
    ok, reason = active.is_compatible()
    assert ok is False
    assert "calibrator" in (reason or "")
    # An active but uncalibrated model must still withhold the probability.
    assert active.predict({}) is None


def test_inference_refuses_artifact_without_calibration_metrics():
    active = ActiveModel("model-no-metrics", _artifact(metrics={}))
    ok, reason = active.is_compatible()
    assert ok is False
    assert "calibration metrics" in (reason or "")
    assert active.predict({}) is None
