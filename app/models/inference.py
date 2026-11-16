"""Loading and running the active model.

Hard guards:
    * no active model  -> no probability is returned at all;
    * feature-schema mismatch -> the model is refused;
    * missing calibrator or calibration metrics -> no probability is returned;
    * the model can only adjust the *ranking* of otherwise eligible setups;
      mandatory filters have already run and cannot be overridden.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.config import FEATURE_SCHEMA_VERSION, get_settings
from app.features.feature_builder import FEATURE_NAMES, vector
from app.independent.features import FEATURE_NAMES as INDEPENDENT_FEATURE_NAMES
from app.independent.features import FEATURE_SCHEMA as INDEPENDENT_FEATURE_SCHEMA
from app.models import registry
from app.models.calibration import Calibrator

logger = logging.getLogger(__name__)


@dataclass
class ModelPrediction:
    value: float
    model_version: str
    horizon_minutes: int
    calibrated: bool = True


class ActiveModel:
    def __init__(self, version: str, artifact: dict[str, Any]) -> None:
        self.version = version
        self.model = artifact["model"]
        self.feature_names: list[str] = list(artifact.get("feature_names", []))
        self.feature_schema_version: str = artifact.get("feature_schema_version", "")
        self.calibrator: Calibrator | None = artifact.get("calibrator")
        self.horizon_bars: int = int(artifact.get("horizon_bars", 0))
        self.timeframe_minutes: int = int(artifact.get("timeframe_minutes", 0))
        self.timeframes: list[str] = [str(item) for item in (artifact.get("timeframes") or [])]
        self.metrics: dict[str, Any] = artifact.get("metrics", {})
        self.trained_at: str = artifact.get("trained_at", "")
        self.model_family: str = artifact.get("model_family") or "technique"

    @property
    def horizon_minutes(self) -> int:
        return self.horizon_bars * self.timeframe_minutes

    @property
    def decision_threshold(self) -> float:
        value = self.metrics.get("decisionThreshold")
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
        selection = self.metrics.get("thresholdSelection")
        if isinstance(selection, dict):
            value = selection.get("threshold")
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return float(value)
        return 0.5

    def _independent_vector(self, features: dict[str, float]) -> list[float] | None:
        row: list[float] = []
        for name in INDEPENDENT_FEATURE_NAMES:
            value = features.get(name)
            if value is None:
                return None
            number = float(value)
            if not math.isfinite(number):
                return None
            row.append(number)
        return row

    def is_compatible(self) -> tuple[bool, str | None]:
        if self.model_family == "independent":
            expected_schema = INDEPENDENT_FEATURE_SCHEMA
            expected_names = list(INDEPENDENT_FEATURE_NAMES)
        else:
            expected_schema = FEATURE_SCHEMA_VERSION
            expected_names = list(FEATURE_NAMES)
        if self.feature_schema_version != expected_schema:
            return False, (
                f"model feature schema {self.feature_schema_version!r} does not match "
                f"engine schema {expected_schema!r}"
            )
        if self.feature_names != expected_names:
            return False, "model feature list does not match the engine feature vector"
        if len(self.timeframes) != 1:
            return False, (
                "model artifact does not identify exactly one training timeframe; "
                "its prediction horizon would be ambiguous"
            )
        if self.timeframe_minutes <= 0 or self.horizon_bars <= 0:
            return False, "model artifact has no usable prediction horizon"
        if self.calibrator is None:
            return False, "model artifact has no calibrator; probabilities are not calibrated"
        if not self.metrics.get("calibration"):
            return False, "model artifact has no calibration metrics"
        return True, None

    def predict(self, features: dict[str, float]) -> ModelPrediction | None:
        ok, reason = self.is_compatible()
        if not ok:
            logger.warning("refusing model %s: %s", self.version, reason)
            return None
        if self.horizon_minutes <= 0:
            return None
        if self.model_family == "independent":
            row = self._independent_vector(features)
            if row is None:
                return None
            matrix = np.array([row], dtype=float)
        else:
            matrix = np.array([vector(features)], dtype=float)
        raw = self.model.predict_proba(matrix)
        if raw.shape[1] < 2:
            return None
        probability = float(self.calibrator.predict(np.array([raw[0, 1]]))[0])
        if not math.isfinite(probability):
            return None
        return ModelPrediction(
            value=max(0.0, min(1.0, probability)),
            model_version=self.version,
            horizon_minutes=self.horizon_minutes,
        )


class ModelService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active: ActiveModel | None = None
        self._error: str | None = None
        self._active_independent: ActiveModel | None = None
        self._independent_error: str | None = None
        self._loaded = False

    @property
    def active(self) -> ActiveModel | None:
        return self._active

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def active_independent(self) -> ActiveModel | None:
        return self._active_independent

    @property
    def independent_error(self) -> str | None:
        return self._independent_error

    def _load_version(
        self, version: str, expected_family: str | None = None
    ) -> tuple[ActiveModel | None, str | None]:
        settings = get_settings()
        entry = registry.find_model(version)
        if entry is None:
            return None, f"active model {version} is not registered"
        artifact_path = Path(str(entry.get("artifactPath", "")))
        if not artifact_path.is_absolute():
            artifact_path = settings.artifact_dir / artifact_path
        if not artifact_path.is_file():
            return None, f"artifact for model {version} not found at {artifact_path}"
        try:
            artifact = joblib.load(artifact_path)
        except Exception as exc:  # noqa: BLE001 - artifact format is untrusted input
            logger.exception("could not load model %s: %s", version, exc)
            return None, f"could not load model {version}: {exc}"
        active = ActiveModel(version, artifact)
        if expected_family is not None and active.model_family != expected_family:
            return None, (
                f"model {version} belongs to family {active.model_family!r}, "
                f"expected {expected_family!r}"
            )
        ok, reason = active.is_compatible()
        if not ok:
            return None, f"model {version} rejected: {reason}"
        return active, None

    def load(self) -> ActiveModel | None:
        with self._lock:
            self._loaded = True
            version = get_settings().active_model_version or registry.active_version("technique")
            if not version:
                self._active = None
                self._error = None
            else:
                active, error = self._load_version(version, expected_family="technique")
                self._active = active
                self._error = error
                if active is None:
                    logger.warning(error)
                else:
                    logger.info("active model %s loaded (horizon %s bars)", version, active.horizon_bars)
            independent_version = registry.active_version("independent")
            if not independent_version:
                self._active_independent = None
                self._independent_error = None
            else:
                independent, independent_error = self._load_version(
                    independent_version, expected_family="independent"
                )
                self._active_independent = independent
                self._independent_error = independent_error
                if independent is None:
                    logger.warning(independent_error)
                else:
                    logger.info("active independent model %s loaded", independent_version)
            return self._active

    def reload(self) -> ActiveModel | None:
        return self.load()

    def activate(self, version: str | None, *, family: str | None = None) -> str | None:
        with self._lock:
            # Validate and load the artifact before touching the registry: a
            # model that cannot serve predictions must never become ACTIVE,
            # even briefly.
            candidate = None
            resolved_family = family or "technique"
            if version is not None:
                candidate, error = self._load_version(version)
                if candidate is None:
                    raise ValueError(f"Model {version} could not be activated: {error}")
                resolved_family = family or candidate.model_family
            registry.set_active(version, family=resolved_family)
            self._loaded = True
            if version is None:
                if resolved_family == "independent":
                    self._active_independent = None
                    self._independent_error = None
                else:
                    self._active = None
                    self._error = None
                return None
            if resolved_family == "independent":
                self._active_independent = candidate
                self._independent_error = None
            else:
                self._active = candidate
                self._error = None
            return candidate.version

    def status(self) -> dict[str, Any]:
        if not self._loaded:
            self.load()
        return {
            "version": self._active.version if self._active else None,
            "error": self._error,
            "independentVersion": self._active_independent.version if self._active_independent else None,
            "independentError": self._independent_error,
        }


model_service = ModelService()
