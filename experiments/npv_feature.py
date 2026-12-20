"""Is projected_npv_return known at payout, and does the platform's projected return help the model?

The dictionary does not say when projected_npv_return is computed (docs/data-issues.md, issue 1). Part 1
checks the workbook for signs that it is updated after payout:

  coverage      a value set at payout exists only from the day the platform began computing it and is
                present for loans issued days before the snapshot; a value recomputed at the snapshot
                would exist for every loan
  age           cell = issue month x country x rating x term x rate. If the value moved with payments, its
                spread within a cell would grow with loan age
  behaviour     among loans issued Nov 2025 to Jun 2026 (no label yet), a value updated after payout would
                drop for loans now in arrears (>30 days past due or defaulted) and move for loans repaid early
  label         within-cell AUC of the value for the 12-month default, by issue quarter: near 1 if the value
                saw the outcome

Part 2 adds the value to the proposed model (C+D, income below 1 EUR missing, no issue_month):

  base                  as experiments/older_loans.py, base
  + npv                 projected_npv_return as a numeric input
  + implied loss        initial_interest_rate - projected_npv_return: the loss the platform expects
  + rate (control)      the rate back as a numeric input, to tell whether a gain is only the rate returning

Tested on the ml/ holdout and a walk-forward over 2025 Q2 to Q4 with a 12-month gap, paired bootstrap of the
AP difference against base. Aggregate tables only.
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
from ml.config import DATE, LOAN_INPUTS, LOAN_TARGET, ROOT, SEED, WORKBOOK
from ml.data import load_loans
from ml.split import prepare_loans, split_loans

OUTPUT = ROOT / "reports" / "experiments" / "npv_feature"
NPV = "projected_npv_return"
QUARTERS = pd.date_range("2025-04-01", "2025-10-01", freq="QS")
GAP = pd.DateOffset(months=12)
VARIANTS = {"base": (), "+ npv": ("npv",), "+ implied loss": ("implied_loss",), "+ rate (control)": ("rate_kept",)}
MIN_CELL = 20
BOOTSTRAPS = 1000


def add_columns(x):
    """Computed before derive(), which sets the rate to zero for the model without the rate."""
    rate = pd.to_numeric(x.initial_interest_rate, errors="coerce")
    npv = pd.to_numeric(x[NPV], errors="coerce")
    return x.assign(npv=npv, implied_loss=rate - npv, rate_kept=rate)


def model(extra):
    pipe = build(rate_ablation.MODELS["Logistic"](), bands=True, no_month=True, extra=extra)
    return SamplingPipeline(
        [("income", FunctionTransformer(mask_income)), ("npv", FunctionTransformer(add_columns)), *pipe.steps]
    )


def leakage_checks(raw):
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    df[DATE] = pd.to_datetime(df[DATE])
    df["npv"] = pd.to_numeric(df[NPV], errors="coerce")
    coverage = df.groupby(df[DATE].dt.year.rename("year")).agg(
        loans=("npv", "size"), npv_present=("npv", lambda s: s.notna().mean()), npv_mean=("npv", "mean")
    )
    last_days = df.loc[df[DATE] >= df[DATE].max().normalize() - pd.Timedelta(days=6)]
    coverage.loc["last 7 issue days"] = [len(last_days), last_days.npv.notna().mean(), last_days.npv.mean()]

    low = df.loc[df.npv <= -0.5]
    implausible = low.groupby([low[DATE].dt.to_period("M").astype(str).rename("month"), "country"]).size()
    df = df.loc[df[DATE] >= "2023-10-01"].copy()
    month = df[DATE].dt.to_period("M").astype(str)
    df["cell"] = month.str.cat(
        [
            df.country.astype(str),
            df.customer_risk_rating.astype(str),
            df.initial_loan_duration.astype(str),
            df.initial_interest_rate.round(4).astype(str),
        ],
        sep="|",
    )
    df["deviation"] = df.npv - df.groupby("cell").npv.transform("mean")
    df = df.loc[df.groupby("cell").npv.transform("size") >= MIN_CELL]
    df["quarter"] = df[DATE].dt.to_period("Q").astype(str)

    def by_quarter(t):
        row = dict(loans=len(t), npv_sd=t.npv.std(), within_cell_sd=t.deviation.std())
        y = t[LOAN_TARGET].dropna()
        if y.nunique() == 2 and len(y) > 0.9 * len(t):
            row.update(
                default_rate=y.mean(),
                auc_npv=roc_auc_score(y, -t.npv[y.index]),
                auc_within_cell=roc_auc_score(y, -t.deviation[y.index]),
            )
        return pd.Series(row)

    age = df.groupby("quarter").apply(by_quarter, include_groups=False).unstack()

    recent = df.loc[(df[DATE] >= "2025-11-01") & (df[DATE] < "2026-07-01")]
    behaviour = []
    for name, flag in [
        (
            "in arrears now (>30 days or defaulted)",
            (recent.days_past_due_principal.fillna(0) > 30)
            | recent.loan_status_risk.isin(["Defaulted", "Written Off"]),
        ),
        ("repaid early", recent.loan_status_risk.eq("Paid Up")),
    ]:
        behaviour.append(
            dict(
                group=name,
                loans=len(recent),
                share=flag.mean(),
                deviation_in_group=recent.deviation[flag].mean(),
                deviation_others=recent.deviation[~flag].mean(),
                auc_within_cell=roc_auc_score(flag, -recent.deviation),
            )
        )
    return coverage, age, pd.DataFrame(behaviour), implausible.rename("loans").reset_index()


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
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    raw = pd.read_pickle(args.workbook) if args.workbook.suffix == ".pkl" else load_loans(args.workbook)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260)

    checks = dict(zip(["coverage", "age", "behaviour", "implausible"], leakage_checks(raw), strict=True))
    for name, table in checks.items():
        table.to_csv(args.output / f"check_{name}.csv")
        print(table.round(4).to_string())
    if args.checks_only:
        return

    npv = raw.set_index("excel_row")[NPV]
    loans = prepare_loans(raw)
    loans[NPV] = loans.excel_row.map(npv)
    _, holdout = split_loans(loans)
    unlabeled = add_columns(raw.loc[raw[LOAN_TARGET].isna()])
    del raw
    inputs = [*LOAN_INPUTS, NPV]
    dates = loans[DATE]

    tests = {"holdout": (holdout, holdout[DATE].min())}
    for start in QUARTERS:
        part = loans.loc[(dates >= start) & (dates < start + pd.DateOffset(months=3))].reset_index(drop=True)
        tests[f"{start.year} Q{start.quarter} (gap)"] = (part, start - GAP)

    rows, probs = [], {}
    for test_name, (test, cutoff) in tests.items():
        y = test["risk"].to_numpy()
        train = loans.loc[dates < cutoff]
        for variant, extra in VARIANTS.items():
            fitted = clone(model(extra)).fit(train[inputs], train["risk"].to_numpy())
            prob = fitted.predict_proba(test[inputs])[:, 1]
            probs[(test_name, variant)] = prob
            rows.append(
                dict(
                    test=test_name,
                    variant=variant,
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

    # Share of loans without an outcome (what the API sees next) outside the training range of each column.
    train = add_columns(loans.loc[dates < holdout[DATE].min()])
    outside = [
        dict(
            column=c,
            train_min=train[c].min(),
            train_max=train[c].max(),
            unlabeled_outside=((unlabeled[c] < train[c].min()) | (unlabeled[c] > train[c].max())).mean(),
        )
        for c in ["npv", "implied_loss", "rate_kept"]
    ]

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

    tables = [
        ("results", results),
        ("pooled", pd.DataFrame(pooled)),
        ("bootstrap", differences),
        ("outside_range", pd.DataFrame(outside)),
    ]
    for name, table in tables:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
