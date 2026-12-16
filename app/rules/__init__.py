"""Credit policy rule set (RB-2.0) for investor loans: reason codes and the decision table.

The rules read their fields from the request. A rule whose field is missing or of the wrong type is
listed in ``not_evaluated`` instead of firing; with a trained model the request has already passed
the model's input checks (app.service), so this happens only in mock mode.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

RULE_SET_FILE = Path(__file__).with_name("rule_set.json")

INCOMPLETE_APPLICATION = "INCOMPLETE_APPLICATION"
HIGH_LOAN_AMOUNT = "HIGH_LOAN_AMOUNT"
LONG_TERM_LOAN = "LONG_TERM_LOAN"
HIGH_RISK_RATING = "HIGH_RISK_RATING"
INCOME_UNKNOWN = "INCOME_UNKNOWN"


class RuleSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: str
    max_auto_amount: float = Field(gt=0)
    max_auto_term_months: int = Field(gt=0)
    high_risk_ratings: list[str] = Field(min_length=1)


def load_rule_set(path: Path | None = None) -> RuleSet:
    if path is None:
        path = Path(os.environ.get("RULE_SET_PATH") or RULE_SET_FILE)
    return RuleSet.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def _is_number(value: Any) -> bool:
    """A usable number: not a bool, not NaN or infinite. Ints never overflow here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or isfinite(value)


@dataclass(frozen=True)
class RuleOutcome:
    hits: list[str] = field(default_factory=list)
    not_evaluated: list[str] = field(default_factory=list)


def evaluate_rules(features: dict[str, Any], rule_set: RuleSet) -> RuleOutcome:
    """The four reason codes in order; each fires, stays quiet, or is not evaluated."""

    def number(col: str) -> float | None:
        value = features.get(col)
        return value if _is_number(value) else None

    rating = features.get("customer_risk_rating")
    rating = rating.strip().upper() if isinstance(rating, str) and rating.strip() else None
    amount, duration = number("issued_amount"), number("initial_loan_duration")
    income = features.get("combined_income")

    rules = [
        (HIGH_LOAN_AMOUNT, (amount,), lambda: amount > rule_set.max_auto_amount),
        (LONG_TERM_LOAN, (duration,), lambda: duration > rule_set.max_auto_term_months),
        (HIGH_RISK_RATING, (rating,), lambda: rating in {r.upper() for r in rule_set.high_risk_ratings}),
    ]
    outcome = RuleOutcome()
    for code, inputs, fires in rules:
        if any(value is None for value in inputs):
            outcome.not_evaluated.append(code)
        elif fires():
            outcome.hits.append(code)
    if income is None:  # absent or null: the model imputes it, a person should check it
        outcome.hits.append(INCOME_UNKNOWN)
    elif not _is_number(income):
        outcome.not_evaluated.append(INCOME_UNKNOWN)
    return outcome


@dataclass(frozen=True)
class PolicyDecision:
    decision: str
    reason_codes: tuple[str, ...]


def decide(probability: float, threshold: float, codes: list[str]) -> PolicyDecision:
    """The RB-2.0 decision table: any reason code refers; otherwise the model score decides."""
    reasons = tuple(codes)
    if reasons:
        return PolicyDecision("refer", reasons)
    if probability < threshold:
        return PolicyDecision("approve", reasons)
    return PolicyDecision("reject", reasons)
