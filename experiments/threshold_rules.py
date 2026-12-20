"""Which rule should pick the approval threshold? Compared under a walk-forward with a 12-month gap.

For each test quarter starting on day T (2025 Q2 to Q4), with only what is known on day T:

1. Train the proposed model (C+D, income below 1 EUR missing) on loans issued from START to T - 12 months,
   with the ml/ procedure: five time-ordered folds, sigmoid calibration on folds 1-4.
2. Pick the threshold on fold 5 under each rule:
     5:1          lowest 5 * missed defaults + false rejections (the ml/ rule, from German Credit)
     3:1          the same with 3, about the ratio measured from cash flows (experiments/cost_ratio.py)
     EUR          highest estimated EUR result of the approved loans
     EUR, funded  the same after a funding cost of 3% a year
3. Decide the quarter's loans with RB-2.0 plus THIN_COUNTRY (counts from the training loans), the model and
   each threshold, and value the result in EUR.

EUR values per loan come from the realised cash multiples of the 2016-2020 cohorts by rate band
(experiments/cost_ratio.py): a good loan earns amount * (multiple - 1), a default loses amount * (1 - multiple).
The funding cost charges 3% a year on the EUR outstanding: amount * term / 24 for a good loan (an amortising
loan held to term, so an upper bound since many repay early) and amount * 0.5 for a default (half a year).

Both feature sets, with and without issue_month, are run. Writes aggregate tables only.
"""

import argparse
from pathlib import Path

import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import FunctionTransformer

from experiments import interest_rate_ablation as rate_ablation
from experiments.cost_ratio import best_threshold, calibrated, cash_multiples, loan_values, mask_income, referred
from experiments.feature_variants import build
from ml.config import DATE, LOAN_INPUTS, ROOT, WORKBOOK
from ml.data import load_loans
from ml.split import prepare_loans

OUTPUT = ROOT / "reports" / "experiments" / "threshold_rules"
QUARTERS = pd.date_range("2025-04-01", "2025-10-01", freq="QS")
GAP = pd.DateOffset(months=12)
FUNDING = 0.03
RULES = ["5:1", "3:1", "EUR", "EUR, funded"]


def feature_sets():
    logistic = rate_ablation.MODELS["Logistic"]

    def proposed(**options):
        pipe = build(logistic(), bands=True, **options)
        return SamplingPipeline([("income", FunctionTransformer(mask_income)), *pipe.steps])

    return {"C+D, income < 1 missing": proposed(), "C+D, income < 1 missing, no month": proposed(no_month=True)}


def values(frame, multiples):
    """EUR gain of a good loan and EUR loss of a default, without and with the funding cost."""
    profit, loss = (v.to_numpy() for v in loan_values(frame, multiples))
    amount, term = frame.issued_amount.to_numpy(), frame.initial_loan_duration.to_numpy()
    funded = profit - FUNDING * amount * term / 24, loss + FUNDING * amount * 0.5
    return {"plain": (profit, loss), "funded": funded}


def thresholds(y, prob, worth):
    return {
        "5:1": best_threshold(y, prob, ratio=5),
        "3:1": best_threshold(y, prob, ratio=3),
        "EUR": best_threshold(y, prob, profit=worth["plain"][0], loss=worth["plain"][1]),
        "EUR, funded": best_threshold(y, prob, profit=worth["funded"][0], loss=worth["funded"][1]),
    }


def outcome(y, approve, reject, worth):
    good, bad = approve & (y == 0), approve & (y == 1)
    return dict(
        approve_share=approve.mean(),
        reject_share=reject.mean(),
        approved_default_rate=y[approve].mean(),
        missed_defaults=int(bad.sum()),
        false_rejections=int((reject & (y == 0)).sum()),
        eur=worth["plain"][0][good].sum() - worth["plain"][1][bad].sum(),
        eur_funded=worth["funded"][0][good].sum() - worth["funded"][1][bad].sum(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help=".xlsx, .parquet or a pickled DataFrame")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = pd.read_pickle(args.workbook) if args.workbook.suffix == ".pkl" else load_loans(args.workbook)
    multiples = cash_multiples(raw)
    eligible = prepare_loans(raw)
    del raw
    dates = eligible[DATE]
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for start in QUARTERS:
        quarter = f"{start.year} Q{start.quarter}"
        test = eligible.loc[(dates >= start) & (dates < start + pd.DateOffset(months=3))].reset_index(drop=True)
        train = eligible.loc[dates < start - GAP].reset_index(drop=True)
        X, y = train[LOAN_INPUTS], train["risk"].to_numpy()
        y_test = test["risk"].to_numpy()
        cv = list(TimeSeriesSplit(n_splits=5).split(X))
        worth_train, worth_test = values(train, multiples), values(test, multiples)
        counts = train.country.str.strip().str.upper().value_counts()
        refer = referred(test, counts, proposed=True)
        for features, pipe in feature_sets().items():
            validation, prob_val, prob_test = calibrated(pipe, X, y, cv, test[LOAN_INPUTS])
            worth_val = {k: (p[validation], q[validation]) for k, (p, q) in worth_train.items()}
            for rule, cut in thresholds(y[validation], prob_val, worth_val).items():
                approve = ~refer & (prob_test < cut)
                reject = ~refer & ~approve
                rows.append(
                    dict(
                        quarter=quarter,
                        features=features,
                        rule=rule,
                        train_loans=len(train),
                        test_loans=len(test),
                        threshold=cut,
                        refer_share=refer.mean(),
                        **outcome(y_test, approve, reject, worth_test),
                    )
                )
                print(rows[-1], flush=True)
    quarters = pd.DataFrame(rows)

    pooled = (
        quarters.groupby(["features", "rule"], sort=False)
        .agg(
            test_loans=("test_loans", "sum"),
            mean_threshold=("threshold", "mean"),
            missed_defaults=("missed_defaults", "sum"),
            false_rejections=("false_rejections", "sum"),
            eur=("eur", "sum"),
            eur_funded=("eur_funded", "sum"),
        )
        .reset_index()
    )
    weights = quarters.test_loans
    for column in ("approve_share", "reject_share", "refer_share"):
        pooled[column] = (
            (quarters[column] * weights).groupby([quarters.features, quarters.rule], sort=False).sum()
            / weights.groupby([quarters.features, quarters.rule], sort=False).sum()
        ).to_numpy()
    for column in ("eur", "eur_funded"):
        best = pooled.groupby("features")[column].transform("max")
        pooled[f"{column}_below_best"] = best - pooled[column]

    pd.set_option("display.width", 250)
    for name, table in [("quarters", quarters), ("pooled", pooled)]:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
