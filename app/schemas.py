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
            "customer_risk_rating (levels seen in training); combined_income (EUR, >= 0) may be null, and below 1 "
            "counts as not declared. The model does not use the interest rate. Rule set RB-2.1 reads the same fields."
        ),
        examples=[TRAINED_MODEL_FEATURES_EXAMPLE],
    )


class PredictionResponse(BaseModel):
    probability: float = Field(ge=0, le=1, description="Estimated probability of default.")
    model_version: str = Field(description="Version of the model that produced the prediction.")
    decision: Literal["approve", "reject", "refer"] = Field(
        description=(
            "Policy decision (rule set RB-2.1): refer to a credit officer when any reason code fired; otherwise "
            "approve when the probability is below the model's cost threshold, and reject at or above it."
        )
    )
    reason_codes: list[str] = Field(
        description=(
            "Codes of the rules that fired, in rule order: HIGH_LOAN_AMOUNT, LONG_TERM_LOAN, HIGH_RISK_RATING, "
            "INCOME_UNKNOWN (income null, absent or below 1 EUR), THIN_COUNTRY (country with fewer training loans "
            "than the rule set's min_country_loans). Each sends the application to a credit officer."
        )
    )
    rules_not_evaluated: list[str] = Field(
        description=(
            "Codes of the rules whose fields were missing or not usable (only possible in mock mode), and "
            "THIN_COUNTRY when the model carries no training counts per country (mock mode, bundles before RB-2.1)."
        )
    )
    rule_set_version: str = Field(description="Version of the rule set that made the decision.")


class ModelInfo(BaseModel):
    ready: bool
    name: str | None = None
    version: str | None = None
