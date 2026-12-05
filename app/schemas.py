from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    # TODO: Validate the German Credit fields against the training data contract.
    # TODO: Accept personal_status and foreign_worker separately for fairness audit.
    features: dict[str, Any] = Field(
        min_length=1,
        examples=[{
            "checking_status": "<0",
            "duration": 12,
            "credit_history": "existing paid",
            "purpose": "radio/tv",
            "credit_amount": 2500,
            "savings_status": "<100",
            "employment": "1<=X<4",
            "installment_commitment": 2,
            "other_parties": "none",
            "residence_since": 2,
            "property_magnitude": "car",
            "age": 35,
            "other_payment_plans": "none",
            "housing": "own",
            "existing_credits": 1,
            "job": "skilled",
            "num_dependents": 1,
            "own_telephone": "yes",
        }],
    )


class PredictionResponse(BaseModel):
    probability: float = Field(ge=0, le=1)
    model_version: str


class ModelInfo(BaseModel):
    ready: bool
    name: str | None = None
    version: str | None = None
