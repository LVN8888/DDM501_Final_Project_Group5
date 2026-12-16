"""Step 9 · Compare class weighting and SMOTENC."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import clone

from .baseline import evaluate_cv
from .config import LABELS, SEED, SMOTE_RATIO
from .feature_engineering import discrete_idx
from .model_build import CATBOOST


def compare_balancing(pipelines, unweighted, X_train, y_train, cv):
    """Preserve the notebook's preference order for near-ties in step 10."""
    sampler = SMOTENC(
        categorical_features=discrete_idx, sampling_strategy=SMOTE_RATIO, k_neighbors=5, random_state=SEED
    )
    results = []
    for row in unweighted:
        family = row["Model"]
        results.append(row)
        if family == CATBOOST:
            continue
        if family in ("Logistic", "Boosting"):
            name = family + " balanced"
            pipelines[name] = clone(pipelines[family]).set_params(model__class_weight="balanced")
            results.append(evaluate_cv(name, pipelines[name], X_train, y_train, cv))
        name = family + " SMOTENC"
        pipelines[name] = clone(pipelines[family]).set_params(balance=clone(sampler))
        if family == "Logistic":
            first, _ = cv[0]
            preview = clone(pipelines[name][:3])
            _, after = preview.fit_resample(X_train.iloc[first], y_train[first])
            print(
                pd.DataFrame({"Before": np.bincount(y_train[first]), "After SMOTENC": np.bincount(after)}, index=LABELS)
            )
        results.append(evaluate_cv(name, pipelines[name], X_train, y_train, cv))
    return results
