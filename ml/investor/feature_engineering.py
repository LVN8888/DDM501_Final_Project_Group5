"""Step 6 · Build and encode predictors."""

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import CATEGORICAL, KNN_DONORS, SEED
from .data_cleaning import RATINGS, FoldKNNImputer, clean


def engineer(x):
    x = clean(x)
    amount, term, income = x.issued_amount, x.initial_loan_duration, x.combined_income
    monthly = x.initial_interest_rate / 12
    payment = amount * monthly / (1 - (1 + monthly) ** (-term)).replace(0, np.nan)
    payment = payment.where(monthly != 0, amount / term)
    denom = income.where(income > 0)
    return x.assign(
        log_amount=np.log1p(amount),
        log_income=np.log1p(income),
        income_missing=income.isna().astype(float),
        amount_to_income=amount / denom,
        payment_to_income=payment / denom,
        issue_month=pd.to_datetime(x.loan_issued_at).dt.month,
    )


num = [
    "log_amount",
    "log_income",
    "initial_interest_rate",
    "initial_loan_duration",
    "income_missing",
    "amount_to_income",
    "payment_to_income",
    "issue_month",
]


def catboost_features(x):
    features = engineer(x)[[*num, *CATEGORICAL]].copy()
    for column in CATEGORICAL:
        features[column] = features[column].fillna("Unknown").astype(str)
    return features


def check_features(X_train, y_train):
    engineered = engineer(X_train)
    cv = list(TimeSeriesSplit(n_splits=5).split(X_train))
    early, later = cv[-1]
    signals = {}
    for col in num + CATEGORICAL:
        v = engineered[col]
        if col in CATEGORICAL:
            groups = v.fillna("Unknown")
            rates = pd.Series(y_train[early]).groupby(groups.iloc[early]).mean()
            score = groups.iloc[later].map(rates).fillna(y_train[early].mean())
        else:
            score = v.iloc[later].fillna(v.iloc[early].median())
        auc = roc_auc_score(y_train[later], score)
        signals[col] = max(auc, 1 - auc)
    print(pd.Series(signals, name="Single-feature ROC-AUC").sort_values(ascending=False))
    corr = engineered[num].corr().abs()
    pairs = [(a, b) for i, a in enumerate(num) for b in num[:i] if corr.loc[a, b] > 0.95]
    print("Review correlations above 0.95", pairs)
    if max(signals.values()) > 0.95:
        raise ValueError("Verify issue-time availability of the strongest predictor.")
    return cv


continuous = [col for col in num if col not in ("income_missing", "issue_month")]
# The transformer emits continuous inputs first, followed by four discrete columns.
discrete_idx = list(range(len(continuous), len(continuous) + 4))
country_idx = discrete_idx[-1]


def candidate(model, cache=None):
    numeric = make_pipeline(StandardScaler(), FoldKNNImputer(max_donors=KNN_DONORS, random_state=SEED))
    rating = make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(categories=[RATINGS]))
    country = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    )
    prep = ColumnTransformer(
        [
            ("numbers", numeric, continuous),
            ("discrete", "passthrough", ["income_missing", "issue_month"]),
            ("rating", rating, ["customer_risk_rating"]),
            ("country", country, ["country"]),
        ]
    )
    encode = ColumnTransformer(
        [("country", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [country_idx])],
        remainder="passthrough",
    )
    return SamplingPipeline(
        [
            ("derive", FunctionTransformer(engineer)),
            ("prepare", prep),
            ("balance", "passthrough"),
            ("encode", encode),
            ("model", model),
        ],
        memory=cache,
    )
