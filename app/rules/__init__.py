"""Credit policy rule set (RB-1.1): R0 application checks and R1-R6 reason codes.

The rules read their own policy fields from the request, independent of the
fields the served model needs. A rule whose fields are missing or of the wrong
type is reported in ``not_evaluated`` instead of firing.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

RULE_SET_FILE = Path(__file__).with_name("rule_set.json")

INCOMPLETE_APPLICATION = "INCOMPLETE_APPLICATION"
NEGATIVE_BALANCE_LONG_TERM = "NEGATIVE_BALANCE_LONG_TERM"
HIGH_LOAN_AMOUNT = "HIGH_LOAN_AMOUNT"
LONG_TERM_LOAN = "LONG_TERM_LOAN"
HIGH_INSTALMENT_NO_BUFFER = "HIGH_INSTALMENT_NO_BUFFER"
UNSTABLE_INCOME = "UNSTABLE_INCOME"
NO_LIQUIDITY = "NO_LIQUIDITY"
YOUNG_APPLICANT_REVIEW = "YOUNG_APPLICANT_REVIEW"

INSTALLMENT_CODES = range(1, 5)
POLICY_LEVEL_FIELDS = {"checking_status", "savings_status", "employment"}


class RuleSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: str
    min_age: int
    long_term_months: int
    max_auto_term_months: int
    max_auto_amount: float
    high_instalment_max_code: int
    negative_balance_levels: list[str]
    low_savings_levels: list[str]
    unstable_employment_levels: list[str]
    young_applicant_age: int
    field_levels: dict[str, list[str]]

    @model_validator(mode="after")
    def _levels_are_consistent(self) -> RuleSet:
        """A typo in a level name would silently disable a rule, so the file is refused instead."""
        if set(self.field_levels) != POLICY_LEVEL_FIELDS:
            raise ValueError(f"field_levels must have exactly the keys {sorted(POLICY_LEVEL_FIELDS)}")
        for name, col in (
            ("negative_balance_levels", "checking_status"),
            ("low_savings_levels", "savings_status"),
            ("unstable_employment_levels", "employment"),
        ):
            unknown = [level for level in getattr(self, name) if level not in self.field_levels[col]]
            if unknown:
                raise ValueError(f"{name}: {unknown} are not levels of {col}")
        return self


def load_rule_set(path: Path | None = None) -> RuleSet:
    if path is None:
        path = Path(os.environ.get("RULE_SET_PATH") or RULE_SET_FILE)
    return RuleSet.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def _is_numeric_type(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """A usable number: not a bool, not NaN or infinite. Ints never overflow here."""
    return _is_numeric_type(value) and (isinstance(value, int) or isfinite(value))


def _is_installment_code(value: Any) -> bool:
    if isinstance(value, float):
        return value.is_integer() and int(value) in INSTALLMENT_CODES  # NaN and inf are not integers
    return value in INSTALLMENT_CODES


def check_application(features: dict[str, Any], rule_set: RuleSet) -> list[str]:
    """R0: errors that make the application unusable, as ``"<field>: <message>"``."""
    errors = []
    age = features.get("age")
    if _is_numeric_type(age) and not _is_number(age):
        errors.append("age: must be a finite number")
    elif _is_number(age) and age < rule_set.min_age:
        errors.append(f"age: must be at least {rule_set.min_age}")
    code = features.get("installment_commitment")
    if _is_numeric_type(code) and not _is_installment_code(code):
        errors.append("installment_commitment: must be a whole number from 1 to 4")
    for col, levels in rule_set.field_levels.items():
        value = features.get(col)
        if col in features and value not in levels:
            errors.append(f"{col}: {value!r} is not one of {levels}")
    return errors


@dataclass(frozen=True)
class RuleOutcome:
    hits: list[str] = field(default_factory=list)
    not_evaluated: list[str] = field(default_factory=list)


def evaluate_rules(features: dict[str, Any], rule_set: RuleSet) -> RuleOutcome:
    """R1-R6 in order; each rule fires, stays quiet, or is not evaluated."""
    levels = rule_set.field_levels

    def level(col: str) -> str | None:
        value = features.get(col)
        return value if isinstance(value, str) and value in levels[col] else None

    def number(col: str) -> float | None:
        value = features.get(col)
        return value if _is_number(value) else None

    checking, savings, employment = level("checking_status"), level("savings_status"), level("employment")
    duration, amount, instalment = number("duration"), number("credit_amount"), number("installment_commitment")

    rules = [
        (NEGATIVE_BALANCE_LONG_TERM, (checking, duration),
         lambda: checking in rule_set.negative_balance_levels and duration > rule_set.long_term_months),
        (HIGH_LOAN_AMOUNT, (amount,), lambda: amount > rule_set.max_auto_amount),
        (LONG_TERM_LOAN, (duration,), lambda: duration > rule_set.max_auto_term_months),
        (HIGH_INSTALMENT_NO_BUFFER, (instalment, savings),
         lambda: instalment <= rule_set.high_instalment_max_code and savings in rule_set.low_savings_levels),
        (UNSTABLE_INCOME, (employment,), lambda: employment in rule_set.unstable_employment_levels),
        (NO_LIQUIDITY, (checking, savings),
         lambda: checking in rule_set.negative_balance_levels and savings in rule_set.low_savings_levels),
    ]
    outcome = RuleOutcome()
    for code, inputs, fires in rules:
        if any(value is None for value in inputs):
            outcome.not_evaluated.append(code)
        elif fires():
            outcome.hits.append(code)
    if number("age") is None:
        outcome.not_evaluated.append(YOUNG_APPLICANT_REVIEW)
    return outcome


@dataclass(frozen=True)
class PolicyDecision:
    decision: str
    reason_codes: tuple[str, ...]


def decide(probability: float, threshold: float, codes: list[str], age: Any, rule_set: RuleSet) -> PolicyDecision:
    """The RB-1.1 decision table: R1 rejects, a low score approves, codes or youth refer."""
    reasons = tuple(codes)
    if NEGATIVE_BALANCE_LONG_TERM in codes:
        return PolicyDecision("reject", reasons)
    if probability < threshold:
        return PolicyDecision("approve", reasons)
    young = _is_number(age) and age < rule_set.young_applicant_age
    if young:
        reasons += (YOUNG_APPLICANT_REVIEW,)
    if reasons:
        return PolicyDecision("refer", reasons)
    return PolicyDecision("reject", reasons)
