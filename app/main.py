from functools import lru_cache
from typing import Annotated

from fastapi import Body, Depends, FastAPI, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.metrics import RequestMetricsMiddleware, model_ready, registry
from app.rules import INCOMPLETE_APPLICATION, load_rule_set
from app.schemas import PREDICTION_REQUEST_EXAMPLES, ModelInfo, PredictionRequest, PredictionResponse
from app.service import (
    InvalidFeaturesError,
    ModelNotReadyError,
    PredictionService,
    baseline_path,
    create_model,
    load_baseline,
)

RULE_SET = load_rule_set()  # a bad rule file stops the app here, not at the first request

app = FastAPI(title="Credit Risk Assessment API", version="0.1.0")
app.add_middleware(RequestMetricsMiddleware)


@lru_cache
def get_prediction_service() -> PredictionService:
    return PredictionService(create_model(), load_baseline(baseline_path()), RULE_SET)


@app.get("/health", tags=["System"], summary="Check API health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics(
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> Response:
    model_ready.set(int(service.get_model_info().ready))
    content = generate_latest(registry) + service.metrics.exposition()
    return Response(content, media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", response_model=ModelInfo, tags=["Model"], summary="Check the model version and readiness")
def model_info(
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> ModelInfo:
    return service.get_model_info()


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Estimate probability of default and return the credit policy decision",
    responses={
        422: {"description": "Invalid request body, or an incomplete application (code INCOMPLETE_APPLICATION)"},
        503: {"description": "Model is not configured or ready"},
    },
)
def predict(
    request: Annotated[PredictionRequest, Body(openapi_examples=PREDICTION_REQUEST_EXAMPLES)],
    service: Annotated[PredictionService, Depends(get_prediction_service)],
) -> PredictionResponse:
    try:
        return service.predict(request)
    except InvalidFeaturesError as exc:
        detail = {"code": INCOMPLETE_APPLICATION, "errors": exc.errors, "rule_set_version": service.rule_set.version}
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=detail) from exc
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
