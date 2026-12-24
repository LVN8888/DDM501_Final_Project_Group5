"""Step 8 · Compare candidate models."""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from ml.baseline import evaluate_cv
from ml.config import SEED
from ml.feature_engineering import candidate


def compare_models(X_train, y_train, cv, cache):
    pipelines = {}
    pipelines["Logistic"] = candidate(LogisticRegression(max_iter=1000, C=0.5, random_state=SEED), cache)
    pipelines["Boosting"] = candidate(
        HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=20,
            l2_regularization=0.1,
            learning_rate=0.1,
            max_iter=100,
            early_stopping=False,
            random_state=SEED,
        ),
        cache,
    )
    pipelines["Random Forest"] = candidate(
        RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=50, random_state=SEED, n_jobs=2), cache
    )
    xgb = XGBClassifier(
        n_jobs=2,
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=20,
        eval_metric="logloss",
        random_state=SEED,
    )
    pipelines["XGBoost"] = candidate(xgb, cache)
    pipelines["Soft Voting"] = candidate(
        VotingClassifier(
            estimators=[
                ("logistic", LogisticRegression(max_iter=1000, C=0.5, random_state=SEED)),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=200, max_depth=6, min_samples_leaf=50, random_state=SEED, n_jobs=2
                    ),
                ),
                ("xgb", xgb),
            ],
            voting="soft",
        ),
        cache,
    )

    results = [evaluate_cv(name, model, X_train, y_train, cv) for name, model in pipelines.items()]
    return pipelines, results
