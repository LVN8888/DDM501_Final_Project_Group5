"""Does a CatBoost survival model improve the blend of the team's Logistic and XGBoost survival?

CatBoost learns from the same censored labels as XGBoost but treats country and rating as categories. Its
settings were fixed before this comparison. The weights are chosen on Feb-Jun 2025 and checked on Jul-Oct 2025.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from experiments import survival_model
from experiments.survival_xgboost import (
    FINAL,
    SELECTION,
    censored_training_set,
    evaluate,
    load,
    months_between,
    summarize,
)
from ml.config import DATE, LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.feature_engineering import engineer
from ml.survival import PRIOR, encode, log_odds

OUTPUT = ROOT / "reports" / "survival_catboost"
MODELS = ["logistic", "survival", "catboost"]
CATEGORIES = ["country", "rating"]
CURRENT = (0.5, 0.5, 0.0)
EQUAL = (1 / 3, 1 / 3, 1 / 3)
PARAMS = dict(iterations=500, depth=5, learning_rate=0.05, l2_leaf_reg=10, thread_count=2)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def mix(scores, weights):
    """Weighted mean of the PDs on the log-odds scale."""
    return sigmoid(log_odds(scores[MODELS].to_numpy(dtype=float)) @ np.array(weights))


def weight_grid(steps=4):
    """All weights in steps of 1/steps that add up to 1, and equal weights."""
    grid = [w for w in product(range(steps + 1), repeat=len(MODELS)) if sum(w) == steps]
    return [EQUAL, *(tuple(v / steps for v in w) for w in grid)]


def mean_ap(scores, weights):
    return np.mean([average_precision_score(g["risk"], mix(g, weights)) for _, g in scores.groupby("month")])


def score_month(month, df, x, features):
    scores = survival_model.score_month(month, df, x)
    age = months_between(df[DATE].to_numpy(), np.datetime64(month + "-01"))
    rows, labels, margin = censored_training_set(age, df["risk"].to_numpy(), df["default_age"].to_numpy())
    train = Pool(features.iloc[rows], labels, CATEGORIES, baseline=margin)
    future = features.loc[scores.index]
    future = Pool(future, cat_features=CATEGORIES, baseline=np.full(len(future), PRIOR))
    models = [
        CatBoostClassifier(random_seed=seed, verbose=0, allow_writing_files=False, **PARAMS).fit(train)
        for seed in (SEED, SEED + 1)
    ]
    margins = [m.predict(future, prediction_type="RawFormulaVal") for m in models]
    return scores.assign(catboost=np.mean([sigmoid(m) for m in margins], axis=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df, _ = load(args.workbook)
    df = df.dropna(subset=["risk"], ignore_index=True).astype({"risk": int})
    engineered = engineer(df[LOAN_INPUTS])
    x = encode(engineered)
    features = x[[c for c in x if not c.startswith("country_")]].assign(
        country=engineered["country"].fillna("NA").astype(str),
        rating=engineered["customer_risk_rating"].fillna("NA").astype(str),
    )
    months = SELECTION + FINAL
    scores = pd.concat(Parallel(n_jobs=3)(delayed(score_month)(m, df, x, features) for m in months))
    scores.to_parquet(args.output / "scores.parquet")

    early, late = (scores[scores["month"].isin(part)] for part in (SELECTION, FINAL))
    table = pd.DataFrame(
        [(*w, mean_ap(early, w), mean_ap(late, w)) for w in weight_grid()],
        columns=[*MODELS, "AP Feb-Jun", "AP Jul-Oct"],
    ).sort_values("AP Feb-Jun", ascending=False)
    table.to_csv(args.output / "weights.csv", index=False)
    print(table.round(4).to_string(index=False))
    best = tuple(table.iloc[0][MODELS])
    for title, part in [("Selection, Feb-Jun 2025", early), ("Check, Jul-Oct 2025", late)]:
        rows = []
        for month, g in part.groupby("month"):
            probs = {
                "Ghép hiện tại": mix(g, CURRENT),
                "Ghép ba model, đều nhau": mix(g, EQUAL),
                "Tỷ lệ tốt nhất ở 02-06": mix(g, best),
                "CatBoost survival": g["catboost"].to_numpy(),
            }
            rows += evaluate(month, g["risk"].to_numpy(), probs, "Ghép hiện tại")
        summarize(rows, title, "Ghép hiện tại").to_csv(args.output / f"{title.split(',')[0].lower()}_summary.csv")


if __name__ == "__main__":
    main()
