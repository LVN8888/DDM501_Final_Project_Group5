"""What does a missed default cost compared with a wrongly rejected good loan? Estimate it from cash flows.

The cost function of ml/ (5 * missed default + 1 * false rejection) comes from the German Credit cost matrix.
This script measures the ratio on the investor loans instead:

1. Realised cash multiple (repaid / issued) of the 2016-2020 cohorts, nearly all closed, by interest-rate band
   and outcome.
2. Applied to the rate mix of the training window: loss per defaulted loan and profit per good loan, in EUR.
3. On the ml/ split, for the current model (A) and the proposed one (C+D, income < 1 missing): the cost threshold
   chosen on fold 5 under several ratios, and a threshold that maximises the estimated EUR result directly; then
   the holdout decided with the rules (RB-2.0, plus THIN_COUNTRY on the proposed path).

Writes aggregate tables only, to reports/experiments/cost_ratio/.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import FunctionTransformer

from experiments import interest_rate_ablation as rate_ablation
from experiments.feature_variants import build
from ml.config import LOAN_INPUTS, LOAN_TARGET, ROOT, START, WORKBOOK
from ml.data import load_loans
from ml.split import prepare_loans, split_loans
from ml.tuning import log_odds

OUTPUT = ROOT / "reports" / "experiments" / "cost_ratio"
RATE_BANDS = [0, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.40, 0.60, np.inf]
CLOSED_COHORTS = (2016, 2020)
RATIOS = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
GRID = np.arange(1, 100) / 100
MAX_AUTO_AMOUNT, MAX_AUTO_TERM, HIGH_RISK = 10_000, 120, {"F", "G", "HR"}
MIN_INCOME, MIN_COUNTRY_LOANS = 1, 200
COUNTRIES = ["FINLAND", "ESTONIA", "NETHERLANDS", "LATVIA", "DENMARK"]


def band(rate):
    return pd.cut(rate, RATE_BANDS)


def cash_multiples(raw):
    """Repaid / issued of the closed cohorts, by rate band and 12-month outcome."""
    loans = raw.loc[raw[LOAN_TARGET].notna() & raw.repaid_amount_total.notna()]
    years = pd.to_datetime(loans.loan_issued_at).dt.year
    loans = loans.loc[years.between(*CLOSED_COHORTS)]
    table = loans.groupby([band(loans.initial_interest_rate), loans[LOAN_TARGET].astype(int)], observed=True).agg(
        loans=("issued_amount", "size"),
        still_active=("loan_status", lambda s: (s == "Active").mean()),
        repaid=("repaid_amount_total", "sum"),
        issued=("issued_amount", "sum"),
    )
    table["multiple"] = table.repaid / table.issued
    return table.rename_axis(["rate_band", "default"])


def loan_values(frame, multiples):
    """Estimated EUR gain of approving each loan: profit if it stays good, minus the loss if it defaults."""
    keys = band(frame.initial_interest_rate)
    good = keys.map(multiples.xs(0, level="default").multiple).astype(float) - 1
    bad = 1 - keys.map(multiples.xs(1, level="default").multiple).astype(float)
    return frame.issued_amount * good, frame.issued_amount * bad


def ratio_table(train, multiples):
    rows = []
    country = train.country.str.upper()
    for name, mask in [("all", country.notna()), *[(c, country == c) for c in COUNTRIES]]:
        part = train.loc[mask]
        profit, loss = loan_values(part, multiples)
        good, bad = part.risk == 0, part.risk == 1
        rows.append(
            dict(
                group=name,
                good_loans=int(good.sum()),
                defaults=int(bad.sum()),
                mean_rate=part.initial_interest_rate.mean(),
                profit_per_good_loan=profit[good].mean(),
                loss_per_default=loss[bad].mean(),
                ratio=loss[bad].mean() / profit[good].mean(),
            )
        )
    return pd.DataFrame(rows)


def mask_income(x):
    income = pd.to_numeric(x["combined_income"], errors="coerce")
    return x.assign(combined_income=income.where(income >= MIN_INCOME))


def models():
    logistic = rate_ablation.MODELS["Logistic"]
    proposed = build(logistic(), bands=True)
    return {
        "current (A)": (rate_ablation.build(logistic(), rate_ablation.engineer, rate_ablation.CONTINUOUS), False),
        "proposed (C+D)": (SamplingPipeline([("income", FunctionTransformer(mask_income)), *proposed.steps]), True),
    }


def calibrated(pipe, X, y, cv, X_holdout):
    """As ml/: out-of-fold log odds, sigmoid on folds 1-4; returns fold-5 and holdout probabilities."""
    oof = np.full(len(y), np.nan)
    for past, future in cv:
        oof[future] = log_odds(X.iloc[future], clone(pipe).fit(X.iloc[past], y[past])).ravel()
    calibration = np.concatenate([future for _, future in cv[:-1]])
    sigmoid = LogisticRegression().fit(oof[calibration, None], y[calibration])
    validation = cv[-1][1]
    full = clone(pipe).fit(X, y)
    return (
        validation,
        sigmoid.predict_proba(oof[validation, None])[:, 1],
        sigmoid.predict_proba(log_odds(X_holdout, full))[:, 1],
    )


def referred(frame, train_counts, proposed):
    amount = pd.to_numeric(frame.issued_amount, errors="coerce")
    term = pd.to_numeric(frame.initial_loan_duration, errors="coerce")
    income = pd.to_numeric(frame.combined_income, errors="coerce")
    rating = frame.customer_risk_rating.astype("string").str.strip().str.upper()
    codes = (amount > MAX_AUTO_AMOUNT) | (term > MAX_AUTO_TERM) | rating.isin(HIGH_RISK).fillna(False).astype(bool)
    codes |= income.isna()
    if proposed:
        country = frame.country.astype("string").str.strip().str.upper()
        codes |= income.lt(MIN_INCOME).fillna(False) | (
            country.map(train_counts).astype(float).fillna(0) < MIN_COUNTRY_LOANS
        )
    return codes.to_numpy()


def best_threshold(y, prob, ratio=None, profit=None, loss=None):
    """Lowest ratio * missed + false rejections, or highest EUR result of the approved loans, on a 0.01 grid."""
    scores = []
    for t in GRID:
        approve = prob < t
        if ratio is not None:
            scores.append(-(ratio * np.sum(approve & (y == 1)) + np.sum(~approve & (y == 0))))
        else:
            scores.append(np.sum(profit[approve & (y == 0)]) - np.sum(loss[approve & (y == 1)]))
    return float(GRID[int(np.argmax(scores))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help=".xlsx, .parquet or a pickled DataFrame")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = pd.read_pickle(args.workbook) if args.workbook.suffix == ".pkl" else load_loans(args.workbook)
    raw.columns = raw.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    multiples = cash_multiples(raw)
    train, holdout = split_loans(prepare_loans(raw))  # amount and rate are model fields, kept for valuation
    del raw
    args.output.mkdir(parents=True, exist_ok=True)
    ratios = ratio_table(train, multiples)

    X, y = train[LOAN_INPUTS], train["risk"].to_numpy()
    y_holdout = holdout["risk"].to_numpy()
    cv = list(TimeSeriesSplit(n_splits=5).split(X))
    train_counts = train.country.str.strip().str.upper().value_counts()
    profit_train, loss_train = (v.to_numpy() for v in loan_values(train, multiples))
    profit_hold, loss_hold = (v.to_numpy() for v in loan_values(holdout, multiples))

    rows = []
    for name, (pipe, proposed) in models().items():
        validation, prob_val, prob_hold = calibrated(pipe, X, y, cv, holdout[LOAN_INPUTS])
        refer = referred(holdout, train_counts, proposed)
        choices = [(f"ratio {r:g}:1", best_threshold(y[validation], prob_val, ratio=r)) for r in RATIOS]
        choices.append(
            (
                "EUR result",
                best_threshold(y[validation], prob_val, profit=profit_train[validation], loss=loss_train[validation]),
            )
        )
        for rule, threshold in choices:
            approve = ~refer & (prob_hold < threshold)
            reject = ~refer & ~approve
            rows.append(
                dict(
                    model=name,
                    threshold_rule=rule,
                    threshold=threshold,
                    approve_share=approve.mean(),
                    reject_share=reject.mean(),
                    refer_share=refer.mean(),
                    approved_default_rate=y_holdout[approve].mean(),
                    missed_defaults=int((approve & (y_holdout == 1)).sum()),
                    false_rejections=int((reject & (y_holdout == 0)).sum()),
                    eur_result=profit_hold[approve & (y_holdout == 0)].sum()
                    - loss_hold[approve & (y_holdout == 1)].sum(),
                )
            )
            print(rows[-1], flush=True)
    decisions = pd.DataFrame(rows)

    pd.set_option("display.width", 220)
    for table_name, table in [
        ("cash_multiples", multiples.reset_index()),
        ("ratios", ratios),
        ("decisions", decisions),
    ]:
        table.to_csv(args.output / f"{table_name}.csv", index=False)
        print(table.round(4).to_string())
    print("Window from", START.date(), "train", len(y), "holdout", len(y_holdout))


if __name__ == "__main__":
    main()
