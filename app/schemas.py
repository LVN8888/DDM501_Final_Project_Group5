from typing import Any

from pydantic import BaseModel, Field

TRAINED_MODEL_FEATURES_EXAMPLE = {
    "checking_status": "< 0 DM",
    "duration": 12,
    "credit_history": "existing paid back so far",
    "purpose": "radio/television",
    "credit_amount": 2500,
    "savings_status": "< 100 DM",
    "employment": "1<=X<4",
    "installment_commitment": 2,
    "other_parties": "none",
    "property_magnitude": "car or other",
    "age": 35,
    "other_payment_plans": "none",
    "housing": "own",
}

PREDICTION_REQUEST_EXAMPLES = {
    "trained": {
        "summary": "Trained model",
        "value": {"features": TRAINED_MODEL_FEATURES_EXAMPLE},
    },
    "mock": {
        "summary": "Mock model (MOCK_MODEL=true)",
        "value": {"features": {"duration": 12}},
    },
}


class PredictionRequest(BaseModel):
    # The trained model checks its input columns and their levels (ml.data.CATEGORIES, the
    # corrected German Credit labels, not the OpenML ones) and ignores other fields.
    # TODO: Accept personal_status and foreign_worker separately for fairness audit.
    features: dict[str, Any] = Field(
        min_length=1,
        description="Applicant features. The trained model requires the 13 fields in the trained model example.",
        examples=[TRAINED_MODEL_FEATURES_EXAMPLE],
    )


class PredictionResponse(BaseModel):
    probability: float = Field(ge=0, le=1, description="Estimated probability of default.")
    model_version: str = Field(description="Version of the model that produced the prediction.")


class ModelInfo(BaseModel):
    ready: bool
    name: str | None = None
    version: str | None = None
