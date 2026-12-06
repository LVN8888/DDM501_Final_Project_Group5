import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.metrics import RequestMetricsMiddleware, model_ready, registry
from app.prediction_metrics import MonitoringBaseline
from app.schemas import ModelInfo, PredictionRequest, PredictionResponse
from app.service import ModelNotReadyError, PredictionService, create_model

app = FastAPI(title="Credit Risk Assessment API", version="0.1.0")
app.add_middleware(RequestMetricsMiddleware)


@lru_cache
def get_prediction_service() -> PredictionService:
    baseline_path = os.getenv("MONITORING_BASELINE_PATH")
    baseline = None
    if baseline_path:
        baseline = MonitoringBaseline.model_validate_json(Path(baseline_path).read_bytes())
    return PredictionService(create_model(), baseline)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics(
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> Response:
    model_ready.set(int(service.get_model_info().ready))
    content = generate_latest(registry) + service.metrics.exposition()
    return Response(content, media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
def model_info(
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> ModelInfo:
    return service.get_model_info()


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    responses={503: {"description": "Model is not configured or ready"}},
)
def predict(
    request: PredictionRequest,
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> PredictionResponse:
    try:
        return service.predict(request)
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
