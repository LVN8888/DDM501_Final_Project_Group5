"""Model adapters behind the API.

MOCK_MODEL=true   MockModel: a fixed answer; needs no ML packages and no model files.
MOCK_MODEL=false  TrainedModel: the pipeline that ``ml.train`` saved in MODEL_DIR (default ``models``).
                  If it cannot be loaded, the cause is logged and UnconfiguredModel reports
                  ``ready: false`` (predictions answer 503), so a deployment health check fails.
"""

import json
import logging
import os
from math import isfinite
from pathlib import Path
from typing import Any, Protocol

from app.prediction_metrics import MonitoringBaseline, PredictionMetrics
from app.schemas import ModelInfo, PredictionRequest, PredictionResponse

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
BASELINE_FILE = "monitoring_baseline.json"
MOCK_BASELINE = Path("monitoring/mock_baseline.json")


class ModelNotReadyError(Exception):
    """Raised when no model is available for prediction."""


class InvalidFeaturesError(ValueError):
    """The request does not match the model's input contract."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


class ModelAdapter(Protocol):
    def get_info(self) -> ModelInfo: ...

    def predict(self, features: dict[str, Any]) -> PredictionResponse: ...


class UnconfiguredModel:
    def __init__(self, reason: str = "Model is not configured yet.") -> None:
        self.reason = reason

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=False)

    def predict(self, features: dict[str, Any]) -> PredictionResponse:
        raise ModelNotReadyError(self.reason)


class MockModel:
    """Fixed response for API integration while the ML model is unavailable."""

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=True, name="mock-model", version="mock")

    def predict(self, features: dict[str, Any]) -> PredictionResponse:
        return PredictionResponse(probability=0.25, model_version="mock")


class TrainedModel:
    """The scikit-learn pipeline and metadata written by ``ml.train``."""

    def __init__(self, model_dir: Path) -> None:
        # Imported here, so the mock mode runs without the ML packages.
        import joblib

        from ml.data import CATEGORIES

        self.metadata = json.loads((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
        self.version: str = self.metadata["model_version"]
        self.input_columns: list[str] = self.metadata["features"]["input_columns"]
        self.levels = self.metadata["features"].get(
            "categories", {col: CATEGORIES[col] for col in self.input_columns if col in CATEGORIES}
        )
        self.pipeline = joblib.load(model_dir / MODEL_FILE)

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=True, name=self.metadata["model"]["type"], version=self.version)

    def validate(self, features: dict[str, Any]) -> dict[str, Any]:
        """The model's input columns, checked. Extra fields are ignored. Unknown levels are refused:
        the encoders would otherwise treat them as missing and still return a probability."""
        errors = []
        for col in self.input_columns:
            value = features.get(col)
            if value is None:
                errors.append(f"{col}: required")
            elif col in self.levels:
                if col == "job" and type(value) is int:
                    value = str(value)
                if value not in self.levels[col]:
                    errors.append(f"{col}: {value!r} is not one of {self.levels[col]}")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                errors.append(f"{col}: must be a positive number, got {value!r}")
        if errors:
            raise InvalidFeaturesError(errors)
        return {col: features[col] for col in self.input_columns}

    def predict(self, features: dict[str, Any]) -> PredictionResponse:
        import pandas as pd

        row = pd.DataFrame([self.validate(features)], columns=self.input_columns)
        probability = float(self.pipeline.predict_proba(row)[0, 1])
        return PredictionResponse(probability=probability, model_version=self.version)


def mock_enabled() -> bool:
    return os.getenv("MOCK_MODEL", "false").strip().lower() == "true"


def model_dir() -> Path:
    return Path(os.getenv("MODEL_DIR", "models"))


def create_model() -> ModelAdapter:
    if mock_enabled():
        return MockModel()
    directory = model_dir()
    try:
        model = TrainedModel(directory)
    except Exception as exc:  # missing files or packages, a pickle from other library versions
        reason = f"Model could not be loaded from {directory}: {type(exc).__name__}: {exc}"
        logger.error(reason)
        return UnconfiguredModel(reason)
    logger.info("Loaded model %s from %s", model.version, directory)
    return model


def baseline_path() -> Path | None:
    """MONITORING_BASELINE_PATH if set, else the baseline that belongs to the selected model."""
    configured = os.getenv("MONITORING_BASELINE_PATH", "").strip()
    if configured:
        return Path(configured)
    default = MOCK_BASELINE if mock_enabled() else model_dir() / BASELINE_FILE
    return default if default.exists() else None


def load_baseline(path: Path | None) -> MonitoringBaseline | None:
    return MonitoringBaseline.model_validate_json(path.read_bytes()) if path else None


class PredictionService:
    def __init__(self, model: ModelAdapter, baseline: MonitoringBaseline | None = None) -> None:
        self._model = model
        self.metrics = PredictionMetrics(model.get_info, baseline)

    def get_model_info(self) -> ModelInfo:
        return self._model.get_info()

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if not self._model.get_info().ready:
            raise ModelNotReadyError("Model is not configured yet.")  # the cause is in the startup log
        # TODO: Add risk level, batch scoring and SHAP explanations.
        prediction = self._model.predict(request.features)
        self.metrics.record(request.features, prediction)
        return prediction
