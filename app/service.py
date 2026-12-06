import os
from pathlib import Path
from typing import Any, Protocol

from app.prediction_metrics import MonitoringBaseline, PredictionMetrics
from app.schemas import ModelInfo, PredictionRequest, PredictionResponse


class ModelNotReadyError(Exception):
    """Raised when no model is available for prediction."""


class ModelAdapter(Protocol):
    def get_info(self) -> ModelInfo: ...

    def predict(self, features: dict[str, Any]) -> PredictionResponse: ...


class UnconfiguredModel:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=False)

    def predict(self, features: dict[str, Any]) -> PredictionResponse:
        # TODO: Load the approved model bundle and shared feature pipeline.
        raise ModelNotReadyError("Model is not configured yet.")


class MockModel:
    """Fixed response for API integration while the ML model is unavailable."""

    def get_info(self) -> ModelInfo:
        return ModelInfo(ready=True, name="mock-model", version="mock")

    def predict(self, features: dict[str, Any]) -> PredictionResponse:
        return PredictionResponse(probability=0.25, model_version="mock")


def create_model() -> ModelAdapter:
    if os.getenv("MOCK_MODEL", "false").lower() == "true":
        return MockModel()
    return UnconfiguredModel(Path(os.getenv("MODEL_PATH", "models/model.joblib")))


class PredictionService:
    def __init__(self, model: ModelAdapter, baseline: MonitoringBaseline | None = None) -> None:
        self._model = model
        self.metrics = PredictionMetrics(model.get_info, baseline)

    def get_model_info(self) -> ModelInfo:
        return self._model.get_info()

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if not self._model.get_info().ready:
            raise ModelNotReadyError("Model is not configured yet.")
        # TODO: Add threshold, risk level, batch scoring and SHAP explanations.
        prediction = self._model.predict(request.features)
        self.metrics.record(request.features, prediction)
        return prediction
