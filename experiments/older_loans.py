"""Would loans issued before October 2023 help if they were trained on?

Loans before START have no rating (100% missing until September 2023) and, before 2022, no income. Four
training sets, all with the proposed model (C+D, income below 1 EUR missing, no issue_month):

  base                 loans from START (1 October 2023), as ml/
  all years            every labeled loan from 2009; a missing rating becomes AA and a missing income is
                       imputed, as the pipeline does today
  all years, flag      the same with a 0/1 column telling the model the rating was missing
  from 2021, flag      labeled loans from 1 January 2021, with the flag: the period whose default rate
                       (10-13%) is closest to today's

Tested like experiments/training_window.py: the ml/ holdout (same loans for every variant) and a walk-forward
over 2025 Q2 to Q4 with a 12-month gap. Test loans all have a rating and an income. Aggregate tables only.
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
from ml.config import DATE, LOAN_INPUTS, LOAN_TARGET, ROOT, SEED, START, WORKBOOK
from ml.data import load_loans, select_fields
from ml.split import prepare_loans, split_loans

OUTPUT = ROOT / "reports" / "experiments" / "older_loans"
QUARTERS = pd.date_range("2025-04-01", "2025-10-01", freq="QS")
GAP = pd.DateOffset(months=12)
VARIANTS = {
    "base": dict(start=START, flag=False),
    "all years": dict(start=pd.Timestamp("2009-01-01"), flag=False),
    "all years, flag": dict(start=pd.Timestamp("2009-01-01"), flag=True),
    "from 2021, flag": dict(start=pd.Timestamp("2021-01-01"), flag=True),
}
BOOTSTRAPS = 1000


def model(flag):
    pipe = build(rate_ablation.MODELS["Logistic"](), bands=True, no_month=True, rating_flag=flag)
    return SamplingPipeline([("income", FunctionTransformer(mask_income)), *pipe.steps])


def labeled_loans(raw):
    """Every labeled loan in issue order, prepared like ml.split.prepare_loans but without the START cut."""
    df = select_fields(raw)
    if not pd.api.types.is_datetime64_any_dtype(df[DATE]):
        df[DATE] = pd.to_datetime(df[DATE], unit="D", origin="1899-12-30")
    labeled = df.dropna(subset=[LOAN_TARGET]).rename(columns={LOAN_TARGET: "risk"})
    labeled["risk"] = labeled["risk"].astype("int8")
    return labeled.sort_values([DATE, "excel_row"], ignore_index=True)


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
    loans = labeled_loans(raw)
    _, holdout = split_loans(prepare_loans(raw))
    del raw
    dates = loans[DATE]
    args.output.mkdir(parents=True, exist_ok=True)

    holdout_start = holdout[DATE].min()
    tests = {"holdout": (holdout.reset_index(drop=True), holdout_start)}
    for start in QUARTERS:
        part = loans.loc[(dates >= start) & (dates < start + pd.DateOffset(months=3))].reset_index(drop=True)
        tests[f"{start.year} Q{start.quarter} (gap)"] = (part, start - GAP)

    rows, probs = [], {}
    for test_name, (test, cutoff) in tests.items():
        y = test["risk"].to_numpy()
        for variant, options in VARIANTS.items():
            train = loans.loc[(dates >= options["start"]) & (dates < cutoff)]
            fitted = clone(model(options["flag"])).fit(train[LOAN_INPUTS], train["risk"].to_numpy())
            prob = fitted.predict_proba(test[LOAN_INPUTS])[:, 1]
            probs[(test_name, variant)] = prob
            rows.append(
                dict(
                    test=test_name,
                    variant=variant,
                    train_from=train[DATE].min().date(),
                    train_to=train[DATE].max().date(),
                    train_loans=len(train),
                    train_default_rate=train["risk"].mean(),
                    rating_missing=train.customer_risk_rating.isna().mean(),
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
    y_hold = tests["holdout"][0]["risk"].to_numpy()
    pooled, differences = [], []
    for variant in VARIANTS:
        prob = np.concatenate([probs[(name, variant)] for name in walk])
        pooled.append(
            dict(
                variant=variant,
                loans=len(y_walk),
                mean_prediction=prob.mean(),
                default_rate=y_walk.mean(),
                ap=average_precision_score(y_walk, prob),
                auc=roc_auc_score(y_walk, prob),
            )
        )
    for variant in list(VARIANTS)[1:]:
        differences.append(
            ["holdout", variant, *ap_interval(y_hold, probs[("holdout", "base")], probs[("holdout", variant)], rng)]
        )
        base = np.concatenate([probs[(name, "base")] for name in walk])
        new = np.concatenate([probs[(name, variant)] for name in walk])
        differences.append(["walk-forward Q2-Q4 pooled", variant, *ap_interval(y_walk, base, new, rng)])
    differences = pd.DataFrame(differences, columns=["test", "variant vs base", "ap_difference", "ap_low", "ap_high"])

    pd.set_option("display.width", 260)
    for name, table in [("results", results), ("pooled", pd.DataFrame(pooled)), ("bootstrap", differences)]:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
