"""Batch credit decisions using raw application fields and calibrated model scores."""

import pandas as pd

from app.rules import decide, evaluate_rules
from ml.config import LOSS_PER_DEFAULT_EUR, PROFIT_PER_GOOD_EUR

FIELDS = ["issued_amount", "initial_loan_duration", "customer_risk_rating", "combined_income", "country"]


def apply_policy(raw, probabilities, threshold, rules, country_loans=None):
    """country_loans: training loans per country (ml.data_cleaning.country_counts), for THIN_COUNTRY."""
    # Convert pandas missing values to the nulls used in API requests.
    fields = raw.reindex(columns=FIELDS)
    records = fields.astype(object).where(fields.notna(), None).to_dict("records")
    rows = []
    for loan, probability in zip(records, probabilities, strict=True):
        checks = evaluate_rules(loan, rules, country_loans)
        result = decide(probability, threshold, checks.hits)
        rows.append({
            "decision": result.decision,
            "reason_codes": "|".join(result.reason_codes),
            "rules_not_evaluated": "|".join(checks.not_evaluated),
            "rule_set_version": rules.version,
        })
    return pd.DataFrame(rows, index=raw.index)


def eur_result(tn, fn):
    """EUR earned by the approved loans: a good one approved earns, a default approved loses."""
    return int(PROFIT_PER_GOOD_EUR * tn - LOSS_PER_DEFAULT_EUR * fn)


def summarize_policy(assessment):
    return assessment.groupby("decision", as_index=False).agg(
        loans=("actual_risk", "size"),
        model_flagged=("predicted_risk", "sum"),
        defaults=("actual_risk", "sum"),
        default_rate=("actual_risk", "mean"),
    )
