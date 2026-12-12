"""Run the notebook's XGBoost grid search on training folds."""

import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from ml.sample.split import validation_folds


def tune_xgboost(model: Pipeline, X: pd.DataFrame, y: pd.Series, jobs: int) -> GridSearchCV:
    search = GridSearchCV(
        model,
        {
            "model__n_estimators": [100, 150, 200],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.01, 0.05, 0.1],
        },
        scoring="roc_auc",
        cv=validation_folds(),
        n_jobs=jobs,
        error_score="raise",
    )
    return search.fit(X, y)
