import logging
from functools import lru_cache
from typing import Annotated

from fastapi import Body, Depends, FastAPI, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.metrics import RequestMetricsMiddleware, model_ready, registry
from app.rules import INCOMPLETE_APPLICATION, load_rule_set
from app.schemas import (
    PREDICTION_REQUEST_EXAMPLES,
    BondoraFourFeatureResponse,
    BondoraPredictionRequest,
    BondoraPredictionResponse,
    ModelInfo,
    PredictionRequest,
    PredictionResponse,
)
from app.service import (
    InvalidFeaturesError,
    ModelNotReadyError,
    PredictionService,
    baseline_for,
    create_bondora_four_feature_service,
    create_bondora_service,
    create_model,
    create_survival_model,
)

RULE_SET = load_rule_set()  # a bad rule file stops the app here, not at the first request

app = FastAPI(title="Credit Risk Assessment API", version="0.1.0")
app.add_middleware(RequestMetricsMiddleware)
logger = logging.getLogger(__name__)


@lru_cache
def get_prediction_service() -> PredictionService:
    model = create_model()
    return PredictionService(model, baseline_for(model), RULE_SET)


@lru_cache
def get_bondora_service():
    try:
        return create_bondora_service()
    except Exception as exc:
        logger.exception("Bondora model could not be loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Bondora model is not configured yet.",
        ) from exc


@lru_cache
def get_bondora_four_feature_service():
    try:
        return create_bondora_four_feature_service()
    except Exception as exc:
        logger.exception("Bondora four-feature model could not be loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Bondora four-feature model is not configured yet.",
        ) from exc


@lru_cache
def get_survival_service() -> PredictionService:
    try:
        return PredictionService(create_survival_model(), rule_set=RULE_SET)
    except Exception as exc:
        logger.exception("Survival model could not be loaded")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Survival model is not configured yet.",
        ) from exc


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
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.get("/survival/model/info", response_model=ModelInfo, tags=["Survival"])
def survival_model_info() -> ModelInfo:
    return get_survival_service().get_model_info()


@app.post(
    "/survival/predict",
    response_model=PredictionResponse,
    tags=["Survival"],
    summary="Score a loan with the survival XGBoost blended with a Logistic; same inputs and rules as /predict",
    responses={
        422: {"description": "Invalid request body, or an incomplete application (code INCOMPLETE_APPLICATION)"},
        503: {"description": "The survival model file is unavailable"},
    },
)
def predict_survival(request: PredictionRequest) -> PredictionResponse:
    return predict(request, get_survival_service())


@app.get("/bondora/model/info", response_model=ModelInfo, tags=["Bondora PD12"])
def bondora_model_info() -> ModelInfo:
    return get_bondora_service().get_info()


@app.get("/bondora/model-without-rating/info", response_model=ModelInfo, tags=["Bondora PD12"])
def bondora_four_feature_model_info() -> ModelInfo:
    return get_bondora_four_feature_service().get_info()


@app.post(
    "/bondora/predict",
    response_model=BondoraPredictionResponse,
    tags=["Bondora PD12"],
    summary="Estimate Bondora 12-month default probability",
    responses={
        422: {"description": "Missing or invalid Bondora model inputs"},
        503: {"description": "Bondora model or calibration files are unavailable"},
    },
)
def predict_bondora(request: BondoraPredictionRequest) -> BondoraPredictionResponse:
    service = get_bondora_service()
    try:
        return service.predict(request)
    except InvalidFeaturesError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=exc.errors) from exc


@app.post(
    "/bondora/predict-without-rating",
    response_model=BondoraFourFeatureResponse,
    tags=["Bondora PD12"],
    summary="Estimate Bondora PD12 without a rating using XGBoost",
)
def predict_bondora_without_rating(request: BondoraPredictionRequest) -> BondoraFourFeatureResponse:
    service = get_bondora_four_feature_service()
    try:
        return service.predict(request)
    except InvalidFeaturesError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=exc.errors) from exc
