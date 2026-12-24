"""Step 8 · Compare candidate models."""

from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from .baseline import evaluate_cv
from .config import CATEGORICAL, SEED
from .feature_engineering import candidate, catboost_features

CATBOOST = "CatBoost 300 trees"


def catboost_candidate():
    return make_pipeline(
        FunctionTransformer(catboost_features),
        CatBoostClassifier(
            iterations=300,
            depth=4,
            l2_leaf_reg=3,
            one_hot_max_size=12,
            max_ctr_complexity=1,
            border_count=48,
            boosting_type="Plain",
            class_weights=(1, 1),
            learning_rate=0.05,
            loss_function="Logloss",
            bootstrap_type="Bernoulli",
            subsample=0.85,
            random_seed=SEED,
            cat_features=tuple(CATEGORICAL),
            thread_count=6,
            allow_writing_files=False,
            verbose=False,
        ),
    )


def compare_models(X_train, y_train, cv, cache):
    pipelines = {}
    pipelines["Logistic"] = candidate(LogisticRegression(max_iter=1000, random_state=SEED), cache)
    pipelines["Boosting"] = candidate(HistGradientBoostingClassifier(early_stopping=False, random_state=SEED), cache)
    pipelines["Random Forest"] = candidate(
        RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED, n_jobs=2), cache
    )
    pipelines["XGBoost"] = candidate(
        XGBClassifier(
            n_jobs=2,
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=SEED,
        ),
        cache,
    )

    pipelines[CATBOOST] = catboost_candidate()
    results = [evaluate_cv(name, model, X_train, y_train, cv) for name, model in pipelines.items()]
    return pipelines, results
