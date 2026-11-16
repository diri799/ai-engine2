from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.features.feature_builder import FEATURE_NAMES
from app.independent.features import FEATURE_NAMES as IND_NAMES
from app.independent.features import FEATURE_SCHEMA as IND_SCHEMA
from app.models import registry
from app.models.calibration import fit_calibrator
from app.models.inference import ModelService


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setenv("SERVICE_TOKEN", "test-service-token")
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _calibrator():
    return fit_calibrator(np.array([0, 0, 1, 1]), np.array([0.2, 0.4, 0.6, 0.8]))


def _artifact(family: str) -> dict:
    names = list(IND_NAMES) if family == "independent" else list(FEATURE_NAMES)
    schema = IND_SCHEMA if family == "independent" else FEATURE_SCHEMA_VERSION
    X = np.random.default_rng(7).normal(size=(40, len(names)))
    y = (X[:, 0] > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    return {
        "model": model,
        "calibrator": _calibrator(),
        "feature_names": names,
        "feature_schema_version": schema,
        "horizon_bars": 12,
        "timeframe_minutes": 60,
        "timeframes": ["1h"],
        "metrics": {"calibration": {"expectedCalibrationError": 0.02}, "decisionThreshold": 0.55},
        "model_family": family,
        "trained_at": "2026-11-15T00:00:00+00:00",
    }


def _register(artifacts: Path, version: str, family: str) -> None:
    path = artifacts / "models" / f"{version}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_artifact(family), path)
    schema = IND_SCHEMA if family == "independent" else FEATURE_SCHEMA_VERSION
    registry.upsert_model({
        "version": version,
        "modelFamily": family,
        "featureSchemaVersion": schema,
        "artifactPath": f"models/{version}.joblib",
        "metrics": {},
        "promotionGates": {name: True for name in registry.REQUIRED_GATES} | {"all": True},
    })


def test_independent_artifact_is_compatible(artifacts: Path) -> None:
    _register(artifacts, "i-1", "independent")
    data = registry.load()
    data["activeIndependent"] = "i-1"
    registry.save(data)
    service = ModelService()
    service.load()
    assert service.active_independent is not None
    assert service.active_independent.model_family == "independent"
    assert service.active_independent.decision_threshold == 0.55
    assert service.active is None
    status = service.status()
    assert status["independentVersion"] == "i-1"
    assert status["version"] is None


def test_both_slots_load_independently(artifacts: Path) -> None:
    _register(artifacts, "t-1", "technique")
    _register(artifacts, "i-1", "independent")
    registry.set_active("t-1")
    data = registry.load()
    data["activeIndependent"] = "i-1"
    registry.save(data)
    service = ModelService()
    service.load()
    assert service.active is not None and service.active.version == "t-1"
    assert service.active_independent is not None and service.active_independent.version == "i-1"


def test_family_mismatch_is_rejected(artifacts: Path) -> None:
    _register(artifacts, "i-1", "independent")
    service = ModelService()
    active, error = service._load_version("i-1", expected_family="technique")
    assert active is None
    assert "family" in (error or "")


def test_independent_predict_uses_ordered_features(artifacts: Path) -> None:
    _register(artifacts, "i-1", "independent")
    data = registry.load()
    data["activeIndependent"] = "i-1"
    registry.save(data)
    service = ModelService()
    service.load()
    model = service.active_independent
    features = {name: 0.1 for name in IND_NAMES}
    prediction = model.predict(features)
    assert prediction is not None
    assert 0.0 <= prediction.value <= 1.0
    assert prediction.horizon_minutes == 720
    missing = dict(features)
    del missing["ret_1"]
    assert model.predict(missing) is None  # never zero-fill


def test_decision_threshold_fallbacks(artifacts: Path) -> None:
    _register(artifacts, "i-1", "independent")
    data = registry.load()
    data["activeIndependent"] = "i-1"
    registry.save(data)
    service = ModelService()
    service.load()
    model = service.active_independent
    model.metrics = {"calibration": {"x": 1}, "thresholdSelection": {"threshold": 0.62}}
    assert model.decision_threshold == 0.62
    model.metrics = {"calibration": {"x": 1}}
    assert model.decision_threshold == 0.5