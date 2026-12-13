from typing import Any, Literal

from pydantic import BaseModel, Field

TRAINED_MODEL_FEATURES_EXAMPLE = {
    "credit_amount": 2500,
    "duration": 12,
    "job": "2",
    "housing": "own",
    "saving_accounts": "little",
    "checking_account": "unknown",
    "purpose": "radio/TV",
    # Policy fields, read by the rules (app/rules) and ignored by the model.
    "checking_status": "0-200 DM",
    "savings_status": "unknown / none",
    "employment": "1<=X<4",
    "installment_commitment": 2,
    "age": 35,
}

OPENML_FEATURES_EXAMPLE = {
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
    "openml": {
        "summary": "Legacy OpenML model",
        "value": {"features": OPENML_FEATURES_EXAMPLE},
    },
    "mock": {
        "summary": "Mock model (MOCK_MODEL=true)",
        "value": {"features": {"duration": 12}},
    },
}


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        min_length=1,
        description=(
            "Applicant features. The trained model requires its seven input fields (credit_amount, duration, job, "
            "housing, saving_accounts, checking_account, purpose). The policy fields checking_status, "
            "savings_status, employment, installment_commitment and age are read by the credit rules and "
            "ignored by the model; a rule whose fields are missing is listed in rules_not_evaluated."
        ),
        examples=[TRAINED_MODEL_FEATURES_EXAMPLE],
    )


class PredictionResponse(BaseModel):
    probability: float = Field(ge=0, le=1, description="Estimated probability of default.")
    model_version: str = Field(description="Version of the model that produced the prediction.")
    decision: Literal["approve", "reject", "refer"] = Field(
        description=(
            "Policy decision: reject on NEGATIVE_BALANCE_LONG_TERM, approve when the probability is below the "
            "model's threshold, refer to a credit officer when reason codes are present or the applicant is "
            "under 25, otherwise reject."
        )
    )
    reason_codes: list[str] = Field(
        description=(
            "Codes of the rules that fired, in rule order. YOUNG_APPLICANT_REVIEW is a review trigger, "
            "not an adverse reason."
        )
    )
    rules_not_evaluated: list[str] = Field(
        description="Codes of the rules, and of the under-25 review, whose fields were missing or not usable."
    )
    rule_set_version: str = Field(description="Version of the rule set that made the decision.")


class ModelInfo(BaseModel):
    ready: bool
    name: str | None = None
    version: str | None = None
