"""Which feature changes help the investor model? Each variant against C, the model without the rate.

C  no interest rate (experiments/interest_rate_ablation.md)
D  C + term bands: <=12, 13-36, 37-59, exactly 60, 61-84, >84 months
E  C + rating slope per country (rating x country for the five large countries)
F  C + recency weights, half-life 12 months from the newest training loan
G  C without issue_month
H  C + log income relative to the country median, medians learnt on the training part only
I  D to H together
J  D + E, the changes kept by the rule below (defined after the first run)
K  J without issue_month

Split, folds, calibration and cost threshold as in ml/. Writes aggregate tables only.
"""

import argparse
import tempfile
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from experiments.interest_rate_ablation import MODELS, WITHOUT_RATE, cost, engineer_without_rate
from ml.config import DATE, KNN_DONORS, LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.data import load_loans
from ml.data_cleaning import RATINGS, FoldKNNImputer
from ml.split import prepare_loans, split_loans
from ml.tuning import log_odds, select_thresholds

OUTPUT = ROOT / "reports" / "experiments" / "feature_variants"
BOOTSTRAPS = 1000
MIN_COUNTRY_LOANS = 1000
HALF_LIFE_DAYS = 365
TERM_EDGES = [0, 12, 36, 59, 60, 84, np.inf]
TERM_BANDS = ["<=12", "13-36", "37-59", "60", "61-84", ">84"]
# clean() upper-cases countries; Spain and Lithuania are too small for their own slope.
SLOPE_COUNTRIES = ["FINLAND", "ESTONIA", "NETHERLANDS", "LATVIA", "DENMARK"]
RATING_ORDER = {rating: i for i, rating in enumerate(RATINGS)}


def derive(x, bands=False, slopes=False):
    e = engineer_without_rate(x)
    e["rating_missing"] = e.customer_risk_rating.isna().astype(float)
    if bands:
        band = pd.cut(e.initial_loan_duration, TERM_EDGES, labels=TERM_BANDS)
        e["term_band"] = band.astype(object).where(band.notna(), "missing")
    if slopes:
        rating = e.customer_risk_rating.map(RATING_ORDER).astype(float)
        for country in SLOPE_COUNTRIES:
            e[f"rating_x_{country.lower()}"] = rating * (e.country == country)
    return e


class RelativeIncome(TransformerMixin, BaseEstimator):
    """log income minus the median log income of the loan's country in the training part."""

    def fit(self, X, y=None):
        self.medians_ = X.groupby("country").log_income.median()
        self.overall_ = X.log_income.median()
        return self

    def transform(self, X):
        median = X.country.map(self.medians_).astype(float).fillna(self.overall_)
        return X.assign(relative_income=X.log_income - median)


VARIANTS = {
    "C no rate": {},
    "D term bands": dict(bands=True),
    "E rating slope per country": dict(slopes=True),
    "F recency weights": dict(weights=True),
    "G no issue month": dict(no_month=True),
    "H relative income": dict(relative=True),
    "I all of D-H": dict(bands=True, slopes=True, weights=True, no_month=True, relative=True),
    "J D + E": dict(bands=True, slopes=True),
    "K D + E, no issue month": dict(bands=True, slopes=True, no_month=True),
}


def build(
    model,
    bands=False,
    slopes=False,
    no_month=False,
    relative=False,
    weights=False,
    rating_onehot=False,
    rating_flag=False,
    extra=(),
):
    continuous = [*WITHOUT_RATE, *extra]  # extra: numeric columns added before derive()
    if slopes:
        continuous += [f"rating_x_{country.lower()}" for country in SLOPE_COUNTRIES]
    if relative:
        continuous.append("relative_income")
    discrete = ["income_missing"] if no_month else ["income_missing", "issue_month"]
    if rating_flag:  # a missing rating is imputed, the flag tells the model it was missing
        discrete.append("rating_missing")
    numeric = make_pipeline(StandardScaler(), FoldKNNImputer(max_donors=KNN_DONORS, random_state=SEED))
    # One-hot gives each rating its own effect; ordinal assumes equal steps from AA to HR.
    rating_encoder = (
        OneHotEncoder(categories=[RATINGS], handle_unknown="ignore", sparse_output=False)
        if rating_onehot
        else OrdinalEncoder(categories=[RATINGS])
    )
    rating = make_pipeline(SimpleImputer(strategy="most_frequent"), rating_encoder)
    country = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    columns = [
        ("numbers", numeric, continuous),
        ("discrete", "passthrough", discrete),
        ("rating", rating, ["customer_risk_rating"]),
        ("country", country, ["country"]),
    ]
    if bands:
        columns.append(("term", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["term_band"]))
    steps = [("derive", FunctionTransformer(partial(derive, bands=bands, slopes=slopes)))]
    if relative:
        steps.append(("relative", RelativeIncome()))
    steps += [("prepare", ColumnTransformer(columns)), ("model", model)]
    return SamplingPipeline(steps)


def recency_weights(dates):
    age = (dates.max() - dates).dt.days.to_numpy()
    weights = 0.5 ** (age / HALF_LIFE_DAYS)
    return weights / weights.mean()


def fit(pipe, X, y, use_weights):
    params = {"model__sample_weight": recency_weights(X[DATE])} if use_weights else {}
    return clone(pipe).fit(X, y, **params)


def fit_variant(pipe, use_weights, X, y, cv, X_holdout, plots):
    oof = np.full(len(y), np.nan)
    fold_ap = []
    for past, future in cv:
        fitted = fit(pipe, X.iloc[past], y[past], use_weights)
        oof[future] = log_odds(X.iloc[future], fitted).ravel()
        fold_ap.append(average_precision_score(y[future], oof[future]))
    calibration = np.concatenate([future for _, future in cv[:-1]])
    validation = cv[-1][1]
    sigmoid = LogisticRegression().fit(oof[calibration, None], y[calibration])
    thresholds, _ = select_thresholds(y[validation], sigmoid.predict_proba(oof[validation, None])[:, 1], plots)
    full = fit(pipe, X, y, use_weights)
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

    rows, probabilities, thresholds, fold_aps = [], {}, {}, {}
    with tempfile.TemporaryDirectory() as plots:
        for model_name, make in MODELS.items():
            for variant, options in VARIANTS.items():
                pipe = build(make(), **options)
                fold_ap, threshold, prob = fit_variant(
                    pipe, options.get("weights", False), X, y, cv, X_holdout, Path(plots)
                )
                key = (model_name, variant)
                probabilities[key], thresholds[key], fold_aps[key] = prob, threshold, fold_ap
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
                print(rows[-1], flush=True)
    results = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(y_holdout), len(y_holdout)) for _ in range(BOOTSTRAPS)]
    differences = []
    for model_name in MODELS:
        base = (model_name, "C no rate")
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
            cv_gain = fold_aps[key] - fold_aps[base]
            differences.append(
                dict(
                    model=model_name,
                    variant=variant,
                    cv_ap_difference=cv_gain.mean(),
                    cv_folds_better=int((cv_gain > 0).sum()),
                    ap_difference=np.mean(d_ap),
                    ap_low=np.percentile(d_ap, 2.5),
                    ap_high=np.percentile(d_ap, 97.5),
                    cost_difference=np.mean(d_cost),
                    cost_low=np.percentile(d_cost, 2.5),
                    cost_high=np.percentile(d_cost, 97.5),
                )
            )
    differences = pd.DataFrame(differences)
    differences["kept"] = (differences.cv_ap_difference > 0) & (differences.ap_low > 0)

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

    pd.set_option("display.width", 250)
    for name, table in [("results", results), ("bootstrap", differences), ("by_country", by_country)]:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
