from typing import Any, Literal

from pydantic import BaseModel, Field

TRAINED_MODEL_FEATURES_EXAMPLE = {
    "loan_issued_at": "2025-06-01",
    "issued_amount": 2500,
    "initial_loan_duration": 36,
    "initial_interest_rate": 0.18,
    "combined_income": 2500.0,
    "country": "Finland",
    "customer_risk_rating": "B",
}

PREDICTION_REQUEST_EXAMPLES = {
    "trained": {
        "summary": "Investor loan",
        "value": {"features": TRAINED_MODEL_FEATURES_EXAMPLE},
    },
    "income_unknown": {
        "summary": "Investor loan, income unknown (referred)",
        "value": {"features": {**TRAINED_MODEL_FEATURES_EXAMPLE, "combined_income": None}},
    },
    "mock": {
        "summary": "Mock model (MOCK_MODEL=true)",
        "value": {"features": {"initial_loan_duration": 36}},
    },
}


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        min_length=1,
        description=(
            "Loan application. The investor model requires loan_issued_at (ISO date, 1990-2100), "
            "issued_amount (EUR, > 0 and <= 1,000,000), "
            "initial_loan_duration (whole months, 1-180), initial_interest_rate (fraction, 0-1), country and "
            "customer_risk_rating (levels seen in training); combined_income (EUR, >= 1) may be null. Rule set RB-2.0 "
            "reads the same fields."
        ),
        examples=[TRAINED_MODEL_FEATURES_EXAMPLE],
    )


class RuleLimits(BaseModel):
    max_auto_amount: float = Field(description="Largest amount (EUR) decided without a credit officer.")
    max_auto_term_months: int = Field(description="Longest term (months) decided without a credit officer.")
    high_risk_ratings: list[str] = Field(description="Ratings that always go to a credit officer.")


class ExplanationFactor(BaseModel):
    field: str = Field(description="Application field, as in the request.")
    value: Any = Field(description="The application's value (null for unknown income).")
    reference_value: Any = Field(description="The typical applicant's value.")
    contribution: float = Field(
        description="Probability points this field adds, compared with the typical applicant (exact SHAP value)."
    )


class Explanation(BaseModel):
    reference_probability: float = Field(
        ge=0, le=1, description="Probability of default the model gives the typical applicant."
    )
    top_factors: list[ExplanationFactor] = Field(
        description="Up to three fields that raised the probability the most, largest first."
    )
    other_contribution: float = Field(
        description=(
            "Sum of the remaining fields' contributions. reference_probability + top_factors + "
            "other_contribution = probability."
        )
    )


class PredictionResponse(BaseModel):
    probability: float = Field(ge=0, le=1, description="Estimated probability of default.")
    model_version: str = Field(description="Version of the model that produced the prediction.")
    decision: Literal["approve", "reject", "refer"] = Field(
        description=(
            "Policy decision (rule set RB-2.0): refer to a credit officer when any reason code fired; otherwise "
            "approve when the probability is below the model's screening threshold, and reject at or above it."
        )
    )
    reason_codes: list[str] = Field(
        description=(
            "Codes of the rules that fired, in rule order: HIGH_LOAN_AMOUNT, LONG_TERM_LOAN, HIGH_RISK_RATING, "
            "INCOME_UNKNOWN. Each sends the application to a credit officer."
        )
    )
    rules_not_evaluated: list[str] = Field(
        description="Codes of the rules whose fields were missing or not usable (only possible in mock mode)."
    )
    rule_set_version: str = Field(description="Version of the rule set that made the decision.")
    threshold: float = Field(
        description="The model's screening threshold. It decides only when no reason code fired.", ge=0, le=1
    )
    rule_limits: RuleLimits = Field(description="The rule set's limits, as applied to this application.")
    explanation: Explanation | None = Field(
        default=None,
        description=(
            "Only for decision = reject from the trained model: the fields that pushed the probability above "
            "the threshold, compared with a typical applicant (medians of training data, not a real loan). "
            "Null otherwise, or if it could not be computed."
        ),
    )


class ModelInfo(BaseModel):
    ready: bool
    name: str | None = None
    version: str | None = None
