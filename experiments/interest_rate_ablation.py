"""Does the investor model need the interest rate? Compare three feature sets on the ml/ split.

A  current features
B  drop the rate column, keep the rate inside payment_to_income
C  no rate at all: payment_to_income uses amount / term

Everything else follows ml/: loans from START, chronological 80/20 split, five TimeSeriesSplit folds,
sigmoid calibration on folds 1-4, cost threshold on fold 5. Writes aggregate tables only.
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.config import KNN_DONORS, LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.data import load_loans
from ml.data_cleaning import RATINGS, FoldKNNImputer
from ml.feature_engineering import engineer
from ml.split import prepare_loans, split_loans
from ml.tuning import log_odds, select_thresholds

OUTPUT = ROOT / "reports" / "experiments" / "interest_rate"
BOOTSTRAPS = 1000
MIN_COUNTRY_LOANS = 1000


def engineer_without_rate(x):
    """A zero rate makes ml.feature_engineering use amount / term as the monthly payment."""
    return engineer(x.assign(initial_interest_rate=0.0))


CONTINUOUS = [
    "log_amount",
    "log_income",
    "initial_interest_rate",
    "initial_loan_duration",
    "amount_to_income",
    "payment_to_income",
]
WITHOUT_RATE = [c for c in CONTINUOUS if c != "initial_interest_rate"]
VARIANTS = {
    "A current": (engineer, CONTINUOUS),
    "B no rate column": (engineer, WITHOUT_RATE),
    "C no rate at all": (engineer_without_rate, WITHOUT_RATE),
}
MODELS = {
    "Logistic": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "XGBoost": lambda: XGBClassifier(
        n_jobs=4,
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=SEED,
    ),
}


def build(model, derive, continuous):
    """ml.feature_engineering.candidate with a configurable feature list."""
    numeric = make_pipeline(StandardScaler(), FoldKNNImputer(max_donors=KNN_DONORS, random_state=SEED))
    rating = make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(categories=[RATINGS]))
    country = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    )
    prepare = ColumnTransformer(
        [
            ("numbers", numeric, continuous),
            ("discrete", "passthrough", ["income_missing", "issue_month"]),
            ("rating", rating, ["customer_risk_rating"]),
            ("country", country, ["country"]),
        ]
    )
    encode = ColumnTransformer(
        [("country", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [len(continuous) + 3])],
        remainder="passthrough",
    )
    return SamplingPipeline(
        [("derive", FunctionTransformer(derive)), ("prepare", prepare), ("encode", encode), ("model", model)]
    )


def cost(y, prob, threshold):
    return 5 * np.sum((y == 1) & (prob < threshold)) + np.sum((y == 0) & (prob >= threshold))


def fit_variant(pipe, X, y, cv, X_holdout, plots):
    oof = np.full(len(y), np.nan)
    fold_ap = []
    for past, future in cv:
        fitted = clone(pipe).fit(X.iloc[past], y[past])
        oof[future] = log_odds(X.iloc[future], fitted).ravel()
        fold_ap.append(average_precision_score(y[future], oof[future]))
    calibration = np.concatenate([future for _, future in cv[:-1]])
    validation = cv[-1][1]
    sigmoid = LogisticRegression().fit(oof[calibration, None], y[calibration])
    thresholds, _ = select_thresholds(y[validation], sigmoid.predict_proba(oof[validation, None])[:, 1], plots)
    full = clone(pipe).fit(X, y)
    return np.array(fold_ap), thresholds["cost_threshold"], sigmoid.predict_proba(log_odds(X_holdout, full))[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help=".xlsx, .parquet or a pickled DataFrame")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = pd.read_pickle(args.workbook) if args.workbook.suffix == ".pkl" else load_loans(args.workbook)
    train, holdout = split_loans(prepare_loans(raw))
    del raw
    X, y = train[LOAN_INPUTS], train["risk"].to_numpy()
    X_holdout, y_holdout = holdout[LOAN_INPUTS], holdout["risk"].to_numpy()
    cv = list(TimeSeriesSplit(n_splits=5).split(X))
    args.output.mkdir(parents=True, exist_ok=True)

    rows, probabilities, thresholds = [], {}, {}
    with tempfile.TemporaryDirectory() as plots:
        for model_name, make in MODELS.items():
            for variant, (derive, continuous) in VARIANTS.items():
                fold_ap, threshold, prob = fit_variant(
                    build(make(), derive, continuous), X, y, cv, X_holdout, Path(plots)
                )
                key = (model_name, variant)
                probabilities[key], thresholds[key] = prob, threshold
                tn, fp, fn, tp = confusion_matrix(y_holdout, prob >= threshold, labels=[0, 1]).ravel()
                rows.append(
                    dict(
                        model=model_name,
                        variant=variant,
                        cv_ap=fold_ap.mean(),
                        cv_ap_sd=fold_ap.std(),
                        holdout_ap=average_precision_score(y_holdout, prob),
                        holdout_auc=roc_auc_score(y_holdout, prob),
                        cost_threshold=threshold,
                        recall=tp / (tp + fn),
                        precision=tp / (tp + fp) if tp + fp else np.nan,
                        missed=int(fn),
                        false_alarms=int(fp),
                        cost=int(5 * fn + fp),
                    )
                )
    results = pd.DataFrame(rows)

    # Paired bootstrap of the holdout: each variant against A of the same model, same resampled loans.
    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(y_holdout), len(y_holdout)) for _ in range(BOOTSTRAPS)]
    differences = []
    for model_name in MODELS:
        base = (model_name, "A current")
        for variant in list(VARIANTS)[1:]:
            key = (model_name, variant)
            d_ap, d_cost = [], []
            for i in samples:
                yi = y_holdout[i]
                d_ap.append(
                    average_precision_score(yi, probabilities[key][i])
                    - average_precision_score(yi, probabilities[base][i])
                )
                d_cost.append(
                    cost(yi, probabilities[key][i], thresholds[key])
                    - cost(yi, probabilities[base][i], thresholds[base])
                )
            differences.append(
                dict(
                    model=model_name,
                    variant=variant,
                    ap_difference=np.mean(d_ap),
                    ap_low=np.percentile(d_ap, 2.5),
                    ap_high=np.percentile(d_ap, 97.5),
                    cost_difference=np.mean(d_cost),
                    cost_low=np.percentile(d_cost, 2.5),
                    cost_high=np.percentile(d_cost, 97.5),
                )
            )
    differences = pd.DataFrame(differences)

    country = holdout["country"].astype(str).to_numpy()
    by_country = []
    for name, loans in pd.Series(country).value_counts().items():
        mask = country == name
        if loans < MIN_COUNTRY_LOANS or len(np.unique(y_holdout[mask])) < 2:
            continue
        row = dict(country=name, loans=int(loans), default_rate=y_holdout[mask].mean())
        for (model_name, variant), prob in probabilities.items():
            row[f"{model_name} | {variant}"] = average_precision_score(y_holdout[mask], prob[mask])
        by_country.append(row)
    by_country = pd.DataFrame(by_country)

    for name, table in [("results", results), ("bootstrap", differences), ("by_country", by_country)]:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())
    print("Train", len(y), "holdout", len(y_holdout), "holdout default rate", round(y_holdout.mean(), 4))


if __name__ == "__main__":
    main()
