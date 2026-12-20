"""Step 8 · Compare candidate models."""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from ml.baseline import evaluate_cv
from ml.config import SEED
from ml.feature_engineering import candidate


def compare_models(X_train, y_train, cv, cache):
    pipelines = {}
    pipelines["Logistic"] = candidate(LogisticRegression(max_iter=1000, random_state=SEED), cache)
    pipelines["Boosting"] = candidate(HistGradientBoostingClassifier(early_stopping=False, random_state=SEED), cache)
    pipelines["Random Forest"] = candidate(
        RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED, n_jobs=2), cache
    )
    xgb = XGBClassifier(
        n_jobs=2,
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
    )
    pipelines["XGBoost"] = candidate(xgb, cache)
    pipelines["Soft Voting"] = candidate(
        VotingClassifier(
            estimators=[
                ("logistic", LogisticRegression(max_iter=1000, random_state=SEED)),
                ("rf", RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED, n_jobs=2)),
                ("xgb", xgb),
            ],
            voting="soft",
        ),
        cache,
    )

    results = [evaluate_cv(name, model, X_train, y_train, cv) for name, model in pipelines.items()]
    return pipelines, results
