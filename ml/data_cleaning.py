"""Step 5 · Clean inputs consistently."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer

from app.rules import MIN_INCOME
from ml.split import prepare_loans as prepare_loans


class FoldKNNImputer(TransformerMixin, BaseEstimator):
    """Limit the donor pool without discarding any rows from model training."""

    def __init__(self, max_donors=None, random_state=42):
        self.max_donors = max_donors
        self.random_state = random_state

    def fit(self, X, y=None):
        donors = np.asarray(X)
        if self.max_donors is not None and len(donors) > self.max_donors:
            rng = np.random.default_rng(self.random_state)
            donors = donors[rng.choice(len(donors), self.max_donors, replace=False)]
        self.imputer_ = KNNImputer(n_neighbors=5, weights="distance", keep_empty_features=True)
        self.imputer_.fit(donors)
        return self

    def transform(self, X):
        return self.imputer_.transform(X)


RATINGS = ["AA", "A", "B", "C", "D", "E", "F", "G", "HR"]


def clean(x, min_income=MIN_INCOME):
    """Typed inputs with impossible values as missing. ``min_income=0`` reproduces bundles before RB-2.1."""
    x = x.copy()
    for c in ["issued_amount", "initial_loan_duration", "combined_income", "initial_interest_rate"]:
        x[c] = pd.to_numeric(x[c], errors="raise").astype(float).replace([np.inf, -np.inf], np.nan)
    for c in ["issued_amount", "initial_loan_duration"]:
        x[c] = x[c].where(x[c] > 0)
    # Below 1 EUR means "not declared" (82 training loans with 0 default at 11%, not 8%): count it as missing.
    x["combined_income"] = x.combined_income.where(x.combined_income >= min_income)
    for c in ["customer_risk_rating", "country"]:
        v = x[c].astype("string").str.strip().str.upper()
        valid = v.isin(RATINGS) if c == "customer_risk_rating" else ~v.isin(["", "NULL", "UNKNOWN"])
        x[c] = v.astype(object).where(v.notna() & valid, np.nan)
    return x


def audit_inputs(X_train):
    cleaned = clean(X_train)
    audit = pd.DataFrame(
        {
            "distinct": cleaned.nunique(),
            "missing_fraction": cleaned.isna().mean(),
            "newly_missing": cleaned.isna().sum() - X_train.isna().sum(),
        }
    )
    print(audit)
    if (audit.distinct < 2).any() or (audit.missing_fraction > 0.5).any():
        raise ValueError("Review constant or mostly missing inputs before fitting.")
    return cleaned


def country_counts(X):
    """Training loans per country, keyed as app.rules.country_key reads a request: for THIN_COUNTRY."""
    return {str(k): int(v) for k, v in clean(X).country.value_counts().items()}
