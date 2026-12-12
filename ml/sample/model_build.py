"""Build the notebook's model candidates and compare them on training folds."""

import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from ml.sample.feature_engineering import add_features
from ml.sample.preprocessing import SMOTE_CATEGORIES, build_encoder, build_preprocessor
from ml.sample.split import SEED, SMOTE_NEIGHBORS, validation_folds

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


def build_models() -> dict[str, Pipeline]:
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
        ),
    }
    return {
        name: Pipeline(
            [
                ("features", FunctionTransformer(add_features)),
                ("preprocessor", build_preprocessor()),
                (
                    "smotenc",
                    SMOTENC(categorical_features=SMOTE_CATEGORIES, k_neighbors=SMOTE_NEIGHBORS, random_state=SEED),
                ),
                ("encoder", build_encoder()),
                ("model", estimator),
            ]
        )
        for name, estimator in estimators.items()
    }


def compare_models(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series, jobs: int) -> pd.DataFrame:
    results = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, scoring=SCORING, cv=validation_folds(), n_jobs=jobs, error_score="raise")
        results.append(
            {
                "model": name,
                **{metric: scores[f"test_{metric}"].mean() for metric in SCORING},
                "roc_auc_std": scores["test_roc_auc"].std(),
            }
        )
    return pd.DataFrame(results).sort_values("roc_auc", ascending=False, kind="stable")
