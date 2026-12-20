"""Does the training window need 2023, and should incomplete loans be dropped instead of imputed?

Four ways to build the training set, all with the proposed model (C+D, income below 1 EUR missing, no
issue_month):

  base            loans from START (1 October 2023), missing inputs imputed as in ml/
  from 2024       loans from 1 January 2024: no loan of 2023 at all
  drop missing    loans from START without an income of at least 1 EUR or without a rating are left out
  2024, drop      both

Two tests:
  holdout       the ml/ holdout (24 June to 23 October 2025), the same loans for every variant; training on
                the variant's loans issued before it
  walk-forward  2025 Q2 to Q4, each trained on the variant's loans issued at least 12 months before the quarter

Test loans are never dropped: every variant scores all of them. Writes aggregate tables only.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import FunctionTransformer

from experiments import interest_rate_ablation as rate_ablation
from experiments.cost_ratio import mask_income
from experiments.feature_variants import build
from ml.config import DATE, LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.data import load_loans
from ml.split import prepare_loans, split_loans

OUTPUT = ROOT / "reports" / "experiments" / "training_window"
QUARTERS = pd.date_range("2025-04-01", "2025-10-01", freq="QS")
GAP = pd.DateOffset(months=12)
FROM_2024 = pd.Timestamp("2024-01-01")
VARIANTS = {
    "base": dict(start=None, drop=False),
    "from 2024": dict(start=FROM_2024, drop=False),
    "drop missing": dict(start=None, drop=True),
    "2024, drop": dict(start=FROM_2024, drop=True),
}
BOOTSTRAPS = 1000


def model():
    pipe = build(rate_ablation.MODELS["Logistic"](), bands=True, no_month=True)
    return SamplingPipeline([("income", FunctionTransformer(mask_income)), *pipe.steps])


def training_rows(loans, start, drop):
    keep = np.ones(len(loans), dtype=bool)
    if start is not None:
        keep &= (loans[DATE] >= start).to_numpy()
    if drop:
        income = pd.to_numeric(loans.combined_income, errors="coerce")
        keep &= (income >= 1).fillna(False).to_numpy() & loans.customer_risk_rating.notna().to_numpy()
    return loans.loc[keep]


def score(train, test):
    fitted = clone(model()).fit(train[LOAN_INPUTS], train["risk"].to_numpy())
    return fitted.predict_proba(test[LOAN_INPUTS])[:, 1]


def ap_interval(y, a, b, rng):
    diffs = []
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        diffs.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    return np.mean(diffs), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help=".xlsx, .parquet or a pickled DataFrame")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = pd.read_pickle(args.workbook) if args.workbook.suffix == ".pkl" else load_loans(args.workbook)
    eligible = prepare_loans(raw)
    del raw
    _, holdout = split_loans(eligible)
    holdout_start = holdout[DATE].min()
    dates = eligible[DATE]
    args.output.mkdir(parents=True, exist_ok=True)

    tests = {"holdout": (holdout.reset_index(drop=True), dates < holdout_start)}
    for start in QUARTERS:
        part = eligible.loc[(dates >= start) & (dates < start + pd.DateOffset(months=3))].reset_index(drop=True)
        tests[f"{start.year} Q{start.quarter} (gap)"] = (part, dates < start - GAP)

    rows, probs = [], {}
    for test_name, (test, before) in tests.items():
        y = test["risk"].to_numpy()
        for variant, options in VARIANTS.items():
            train = training_rows(eligible.loc[before], **options)
            prob = score(train, test)
            probs[(test_name, variant)] = prob
            rows.append(
                dict(
                    test=test_name,
                    variant=variant,
                    train_from=train[DATE].min().date(),
                    train_to=train[DATE].max().date(),
                    train_loans=len(train),
                    test_loans=len(test),
                    test_default_rate=y.mean(),
                    mean_prediction=prob.mean(),
                    ap=average_precision_score(y, prob),
                    auc=roc_auc_score(y, prob),
                )
            )
            print(rows[-1], flush=True)
    results = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    walk = [name for name in tests if name != "holdout"]
    y_walk = np.concatenate([tests[name][0]["risk"].to_numpy() for name in walk])
    pooled, differences = [], []
    for variant in VARIANTS:
        prob = np.concatenate([probs[(name, variant)] for name in walk])
        pooled.append(
            dict(
                variant=variant,
                loans=len(y_walk),
                ap=average_precision_score(y_walk, prob),
                auc=roc_auc_score(y_walk, prob),
            )
        )
    for variant in list(VARIANTS)[1:]:
        y_hold = tests["holdout"][0]["risk"].to_numpy()
        differences.append(
            ["holdout", variant, *ap_interval(y_hold, probs[("holdout", "base")], probs[("holdout", variant)], rng)]
        )
        base = np.concatenate([probs[(name, "base")] for name in walk])
        new = np.concatenate([probs[(name, variant)] for name in walk])
        differences.append(["walk-forward Q2-Q4 pooled", variant, *ap_interval(y_walk, base, new, rng)])
    differences = pd.DataFrame(differences, columns=["test", "variant vs base", "ap_difference", "ap_low", "ap_high"])
    pooled = pd.DataFrame(pooled)

    pd.set_option("display.width", 250)
    for name, table in [("results", results), ("pooled", pooled), ("bootstrap", differences)]:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
