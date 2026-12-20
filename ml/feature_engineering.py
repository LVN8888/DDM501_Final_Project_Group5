"""Step 6 · Build and encode predictors."""

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from ml.config import CATEGORICAL, KNN_DONORS, SEED, TERM_BANDS, TERM_EDGES
from ml.data_cleaning import RATINGS, FoldKNNImputer, clean

# A saved pipeline calls its feature function by name: ml.feature_engineering.<name>. Never change what a released
# function returns; add a new one. ``engineer`` serves bundles trained before RB-2.1 (the champion until the next
# promotion), ``engineer_v2`` every pipeline built since.


def engineer(x):
    """Derived inputs of bundles before RB-2.1: amortized payment from the rate, issue month, income 0 kept."""
    x = clean(x, min_income=0)
    amount = x.issued_amount.to_numpy(dtype=float)
    term = x.initial_loan_duration.to_numpy(dtype=float)
    income = x.combined_income.to_numpy(dtype=float)
    monthly = x.initial_interest_rate.to_numpy(dtype=float) / 12.0
    factor = 1.0 - (1.0 + monthly) ** (-term)
    amortized = np.divide(
        amount * monthly,
        factor,
        out=np.full(len(x), np.nan),
        where=np.isfinite(factor) & (factor != 0),
    )
    payment = np.where(monthly != 0, amortized, amount / term)
    valid_income = income > 0
    return x.assign(
        log_amount=np.log1p(amount),
        log_income=np.log1p(income),
        income_missing=np.isnan(income).astype(float),
        amount_to_income=np.divide(amount, income, out=np.full(len(x), np.nan), where=valid_income),
        payment_to_income=np.divide(payment, income, out=np.full(len(x), np.nan), where=valid_income),
        issue_month=pd.to_datetime(x.loan_issued_at).dt.month,
    )


def engineer_v2(x):
    """Derived inputs. The rate is a price set by country and period, not a risk signal: the model does not
    read it, and the monthly payment is amount / term (docs/data-issues.md, issues 5, 8, 9)."""
    x = clean(x)
    amount = x.issued_amount.to_numpy(dtype=float)
    term = x.initial_loan_duration.to_numpy(dtype=float)
    income = x.combined_income.to_numpy(dtype=float)
    payment = amount / term
    valid_income = income > 0
    band = pd.cut(x.initial_loan_duration, TERM_EDGES, labels=TERM_BANDS)
    return x.assign(
        log_amount=np.log1p(amount),
        log_income=np.log1p(income),
        income_missing=np.isnan(income).astype(float),
        amount_to_income=np.divide(amount, income, out=np.full(len(x), np.nan), where=valid_income),
        payment_to_income=np.divide(payment, income, out=np.full(len(x), np.nan), where=valid_income),
        term_band=band.astype(object).where(band.notna(), np.nan),
    )


num = [
    "log_amount",
    "log_income",
    "initial_loan_duration",
    "income_missing",
    "amount_to_income",
    "payment_to_income",
]
CATEGORIES = [*CATEGORICAL, "term_band"]


def check_features(X_train, y_train):
    engineered = engineer_v2(X_train)
    cv = list(TimeSeriesSplit(n_splits=5).split(X_train))
    early, later = cv[-1]
    signals = {}
    for col in num + CATEGORIES:
        v = engineered[col]
        if col in CATEGORIES:
            groups = v.fillna("Unknown").to_frame()
            encoder = TargetEncoder(smooth=0.0, target_type="binary").fit(groups.iloc[early], y_train[early])
            score = encoder.transform(groups.iloc[later]).ravel()
        else:
            score = v.iloc[later].fillna(v.iloc[early].median())
        auc = roc_auc_score(y_train[later], score)
        signals[col] = max(auc, 1 - auc)
    print(pd.Series(signals, name="Single-feature ROC-AUC").sort_values(ascending=False))
    corr = engineered[num].corr().abs().to_numpy()
    rows_idx, cols_idx = np.where(np.tril(corr, k=-1) > 0.95)
    pairs = [(num[i], num[j]) for i, j in zip(rows_idx, cols_idx, strict=True)]
    print("Review correlations above 0.95", pairs)
    if max(signals.values()) > 0.95:
        raise ValueError("Verify issue-time availability of the strongest predictor.")
    return cv


continuous = [col for col in num if col != "income_missing"]
# The transformer emits continuous inputs first, followed by four discrete columns:
# income_missing, rating, term band and country. SMOTENC treats all four as categories.
discrete_idx = list(range(len(continuous), len(continuous) + 4))
term_idx, country_idx = discrete_idx[-2:]


def candidate(model, cache=None):
    numeric = make_pipeline(StandardScaler(), FoldKNNImputer(max_donors=KNN_DONORS, random_state=SEED))
    rating = make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(categories=[RATINGS]))
    term = make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(categories=[TERM_BANDS]))
    country = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    )
    prep = ColumnTransformer(
        [
            ("numbers", numeric, continuous),
            ("discrete", "passthrough", ["income_missing"]),
            ("rating", rating, ["customer_risk_rating"]),
            ("term", term, ["term_band"]),
            ("country", country, ["country"]),
        ]
    )
    encode = ColumnTransformer(
        [
            ("term", OneHotEncoder(categories=[list(range(len(TERM_BANDS)))], sparse_output=False), [term_idx]),
            ("country", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [country_idx]),
        ],
        remainder="passthrough",
    )
    return SamplingPipeline(
        [
            ("derive", FunctionTransformer(engineer_v2)),
            ("prepare", prep),
            ("balance", "passthrough"),
            ("encode", encode),
            ("model", model),
        ],
        memory=cache,
    )
