"""Measure permutation importance of the raw model inputs on the holdout."""

import pandas as pd
from sklearn.inspection import permutation_importance

from ml.sample.split import SEED


def explain_model(model, X: pd.DataFrame, y: pd.Series, jobs: int) -> pd.DataFrame:
    importance = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=20, random_state=SEED, n_jobs=jobs)
    return pd.DataFrame(
        {
            "feature": X.columns,
            "importance": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance", ascending=False)
