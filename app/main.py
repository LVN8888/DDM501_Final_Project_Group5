from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status

from app.schemas import ModelInfo, PredictionRequest, PredictionResponse
from app.service import ModelNotReadyError, PredictionService, create_model

app = FastAPI(title="Credit Risk Assessment API", version="0.1.0")


@lru_cache
def get_prediction_service() -> PredictionService:
    return PredictionService(create_model())


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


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
