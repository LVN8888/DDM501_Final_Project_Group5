"""Model pipeline: raw applicant rows in, probability of default out.

Feature engineering runs inside the pipeline, so ``model.joblib`` takes the same columns
the API receives (``config.INPUT_COLUMNS``); extra columns are ignored.

    features    monthly_payment, log_credit_amount; rare purpose levels merged
    preprocess  numeric: median fill + scale
                ordinal: code-book order -> 0, 1, 2, ...; unseen level -> median; scale
                nominal: one-hot, unseen level -> all zeros
    model       random forest (no class weights: the 5:1 cost is applied once, by the threshold)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from ml.config import CATEGORICAL, ENGINEERED, GROUP_LEVELS, NUMERIC, ORDINAL

NUMERIC_FEATURES = NUMERIC + ENGINEERED
ORDINAL_FEATURES = [c for c in CATEGORICAL if c in ORDINAL]
NOMINAL_FEATURES = [c for c in CATEGORICAL if c not in ORDINAL]
MODEL_COLUMNS = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """monthly_payment = credit_amount / duration; log_credit_amount = log(1 + credit_amount)."""
    out = df.copy()
    amount = pd.to_numeric(out["credit_amount"], errors="coerce")
    duration = pd.to_numeric(out["duration"], errors="coerce").replace(0, np.nan)
    out["monthly_payment"] = amount / duration
    out["log_credit_amount"] = np.log1p(amount.clip(lower=0))
    return out


def group_levels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, mapping in GROUP_LEVELS.items():
        out[col] = out[col].replace(mapping)
    return out


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw rows -> the model columns, in a fixed order. Pure function."""
    return group_levels(add_engineered_features(df))[MODEL_COLUMNS]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    ordinal = Pipeline(
        [
            (
                "encode",
                OrdinalEncoder(
                    categories=[ORDINAL[c] for c in ORDINAL_FEATURES],
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                ),
            ),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    nominal = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("ord", ordinal, ORDINAL_FEATURES), ("cat", nominal, NOMINAL_FEATURES)],
        remainder="drop",
    )


def build_pipeline(rf_params: dict, seed: int, n_jobs: int | None = None) -> Pipeline:
    return Pipeline(
        [
            ("features", FunctionTransformer(prepare_features)),
            ("preprocess", build_preprocessor()),
            ("model", RandomForestClassifier(**rf_params, random_state=seed, n_jobs=n_jobs)),
        ]
    )


def feature_importance(pipeline: Pipeline, top: int = 15) -> list[dict]:
    """Impurity importance of the fitted forest, per encoded column, largest first."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    scores = pipeline.named_steps["model"].feature_importances_
    order = np.argsort(scores)[::-1][:top]
    return [{"feature": str(names[i]), "importance": round(float(scores[i]), 4)} for i in order]
