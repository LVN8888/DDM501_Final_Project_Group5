"""Engineer affordability and missing-account features inside the fitted model."""

import numpy as np
import pandas as pd

NUMERIC_FEATURES = (
    "credit_amount",
    "duration",
    "monthly_credit_amount",
    "log_credit_amount",
)
INDICATORS = ("saving_unknown", "checking_unknown")
CATEGORICAL_FEATURES = ("job", "housing", "saving_accounts", "checking_account", "purpose")
INPUT_COLUMNS = ("credit_amount", "duration", *CATEGORICAL_FEATURES)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame.loc[:, list(INPUT_COLUMNS)].copy()
    for column in ("credit_amount", "duration"):
        features[column] = pd.to_numeric(features[column], errors="raise")
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].astype("str").str.strip().replace("", np.nan)
    amount = features["credit_amount"]
    features["monthly_credit_amount"] = amount / features["duration"].replace(0, np.nan)
    features["log_credit_amount"] = np.log1p(amount.where(amount >= 0))
    for column, indicator in (("saving_accounts", "saving_unknown"), ("checking_account", "checking_unknown")):
        features[indicator] = features[column].fillna("unknown").eq("unknown").astype(int)
    return features
