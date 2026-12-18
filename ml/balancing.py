"""Step 9 · Compare class weighting, SMOTENC and One-Class SVM."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import clone
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.baseline import evaluate_cv
from ml.config import LABELS, SEED, SMOTE_RATIO
from ml.feature_engineering import candidate, discrete_idx


def compare_balancing(pipelines, unweighted, X_train, y_train, cv):
    """Preserve the notebook's preference order for near-ties in step 10."""
    sampler = SMOTENC(
        categorical_features=discrete_idx, sampling_strategy=SMOTE_RATIO, k_neighbors=5, random_state=SEED
    )
    results = []
    for row in unweighted:
        family = row["Model"]
        results.append(row)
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


def benchmark_one_class(X_train, y_train, cv):
    """Fit preprocessing and the detector only on earlier non-defaults."""
    one_class = candidate(
        make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", n_components=128, random_state=SEED),
            SGDOneClassSVM(nu=0.05, shuffle=True, random_state=SEED),
        )
    )

    fold_rows = []
    for fold, (past, validation) in enumerate(cv, start=1):
        normal = past[y_train[past] == 0]
        detector = clone(one_class).fit(X_train.iloc[normal])
        # The SVM returns negative margins for outliers. Reverse the sign for default ranking.
        anomaly = -detector.decision_function(X_train.iloc[validation])
        flagged = anomaly > 0
        actual = y_train[validation]
        fold_rows.append(
            {
                "Fold": fold,
                "Training non-defaults": len(normal),
                "Default rate": actual.mean(),
                "Flag rate": flagged.mean(),
                "Precision": precision_score(actual, flagged, zero_division=0),
                "Recall": recall_score(actual, flagged, zero_division=0),
                "AP": average_precision_score(actual, anomaly),
                "ROC-AUC": roc_auc_score(actual, anomaly),
            }
        )

    one_class_folds = pd.DataFrame(fold_rows)
    print(one_class_folds)
    one_class_result = {
        "Model": "One-Class SVM",
        "AP": one_class_folds["AP"].mean(),
        "Fold SD": one_class_folds["AP"].std(ddof=0),
        "ROC-AUC": one_class_folds["ROC-AUC"].mean(),
    }
    return one_class_result, one_class_folds
