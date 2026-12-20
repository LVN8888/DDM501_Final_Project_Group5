"""Does one-hot encoding the rating beat the ordinal 0-8 code? Both on top of C+D, the proposed feature set.

ordinal  C+D as in experiments/feature_variants.md: rating AA..HR as 0..8, one coefficient for every step
one-hot  C+D with one column per rating: each rating gets its own effect

Split, folds, calibration and cost threshold as in ml/. Besides the whole holdout, AP is also measured on the
loans that reach the model: RB-2.0 refers F, G and HR, loans above 10,000 EUR or 120 months, and missing incomes.
Writes aggregate tables only.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from experiments.feature_variants import build, fit_variant
from experiments.interest_rate_ablation import MODELS, WITHOUT_RATE, cost
from ml.config import LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.data import load_loans
from ml.data_cleaning import RATINGS
from ml.split import prepare_loans, split_loans

OUTPUT = ROOT / "reports" / "experiments" / "rating_onehot"
BOOTSTRAPS = 1000
VARIANTS = {"ordinal": dict(bands=True), "one-hot": dict(bands=True, rating_onehot=True)}


def model_decided(holdout):
    """Loans that no RB-2.0 reason code refers."""
    rating = holdout.customer_risk_rating.astype("string").str.strip().str.upper()
    return (
        (holdout.issued_amount <= 10_000)
        & (holdout.initial_loan_duration <= 120)
        & ~rating.isin(["F", "G", "HR"]).fillna(False).astype(bool)
        & holdout.combined_income.notna()
    ).to_numpy()


def rating_effects(X, y):
    """Logistic coefficients of the rating in both encodings, fitted on all training loans."""
    rows = {}
    for name, options in VARIANTS.items():
        pipe = build(MODELS["Logistic"](), **options).fit(X, y)
        coef = pipe.named_steps["model"].coef_[0]
        start = len(WITHOUT_RATE) + 2  # continuous inputs, then income_missing and issue_month
        if options.get("rating_onehot"):
            rows[name] = coef[start : start + len(RATINGS)] - coef[start]  # relative to AA
        else:
            rows[name] = coef[start] * np.arange(len(RATINGS))
    table = pd.DataFrame(rows, index=RATINGS)
    table["training loans"] = X.customer_risk_rating.str.upper().value_counts().reindex(RATINGS).fillna(0).astype(int)
    table["training default rate"] = pd.Series(y).groupby(X.customer_risk_rating.str.upper().to_numpy()).mean()
    return table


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
    reach = model_decided(holdout)
    cv = list(TimeSeriesSplit(n_splits=5).split(X))
    args.output.mkdir(parents=True, exist_ok=True)

    rows, prob, cut, folds = [], {}, {}, {}
    with tempfile.TemporaryDirectory() as plots:
        for model_name, make in MODELS.items():
            for variant, options in VARIANTS.items():
                key = (model_name, variant)
                folds[key], cut[key], prob[key] = fit_variant(
                    build(make(), **options), False, X, y, cv, X_holdout, Path(plots)
                )
                rows.append(
                    dict(
                        model=model_name,
                        variant=variant,
                        cv_ap=folds[key].mean(),
                        holdout_ap=average_precision_score(y_holdout, prob[key]),
                        holdout_auc=roc_auc_score(y_holdout, prob[key]),
                        model_decided_ap=average_precision_score(y_holdout[reach], prob[key][reach]),
                        model_decided_auc=roc_auc_score(y_holdout[reach], prob[key][reach]),
                        cost_threshold=cut[key],
                        cost=int(cost(y_holdout, prob[key], cut[key])),
                    )
                )
                print(rows[-1], flush=True)
    results = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(y_holdout), len(y_holdout)) for _ in range(BOOTSTRAPS)]
    reach_idx = np.flatnonzero(reach)
    reach_samples = [rng.choice(reach_idx, len(reach_idx)) for _ in range(BOOTSTRAPS)]
    differences = []
    for model_name in MODELS:
        new, base = (model_name, "one-hot"), (model_name, "ordinal")
        d_ap = [
            average_precision_score(y_holdout[i], prob[new][i]) - average_precision_score(y_holdout[i], prob[base][i])
            for i in samples
        ]
        d_reach = [
            average_precision_score(y_holdout[i], prob[new][i]) - average_precision_score(y_holdout[i], prob[base][i])
            for i in reach_samples
        ]
        d_cost = [
            cost(y_holdout[i], prob[new][i], cut[new]) - cost(y_holdout[i], prob[base][i], cut[base]) for i in samples
        ]
        gain = folds[new] - folds[base]
        differences.append(
            dict(
                model=model_name,
                cv_ap_difference=gain.mean(),
                cv_folds_better=int((gain > 0).sum()),
                ap_difference=np.mean(d_ap),
                ap_low=np.percentile(d_ap, 2.5),
                ap_high=np.percentile(d_ap, 97.5),
                model_decided_ap_difference=np.mean(d_reach),
                model_decided_low=np.percentile(d_reach, 2.5),
                model_decided_high=np.percentile(d_reach, 97.5),
                cost_difference=np.mean(d_cost),
                cost_low=np.percentile(d_cost, 2.5),
                cost_high=np.percentile(d_cost, 97.5),
            )
        )
    differences = pd.DataFrame(differences)
    effects = rating_effects(X, y)

    pd.set_option("display.width", 250)
    for name, table in [("results", results), ("bootstrap", differences), ("rating_effects", effects)]:
        table.to_csv(args.output / f"{name}.csv", index=name == "rating_effects")
        print(table.round(4).to_string())
    print("Holdout", len(y_holdout), "loans reaching the model", int(reach.sum()))


if __name__ == "__main__":
    main()
