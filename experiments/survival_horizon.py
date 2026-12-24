"""Is a 12-month target enough? Compare it with models that learn 18- and 24-month defaults directly.

Every model is scored on the longer outcome, walk-forward: a month is scored only with what was known on its
first day. The months are the last six whose loans are old enough. Nothing is chosen here, so there is no
separate check period. A default after month 12 without a date counts as no default at 18 or 24 months.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.survival_xgboost import (
    HORIZON,
    WINDOW,
    censored_training_set,
    evaluate,
    fit_predict,
    load,
    months_between,
    summarize,
)
from ml.config import DATE, LOAN_INPUTS, ROOT, WORKBOOK
from ml.feature_engineering import engineer
from ml.survival import PRIOR, encode

OUTPUT = ROOT / "reports" / "survival_horizon"
BASELINE = "Survival 12 tháng"


def default_within(horizon, risk, default_age):
    """Defaults within the horizon. Every 12-month default counts, also those without a date."""
    return ((risk == 1) | (default_age <= horizon)).astype(int)


def score_month(month, horizon, df, x):
    start = np.datetime64(month + "-01")
    age = months_between(df[DATE].to_numpy(), start)
    risk, default_age = df["risk"].to_numpy(), df["default_age"].to_numpy()
    target = default_within(horizon, risk, default_age)
    future = np.flatnonzero(df[DATE].dt.strftime("%Y-%m") == month)
    matured = np.flatnonzero((age >= horizon) & (age <= horizon + WINDOW - HORIZON))
    probs = {
        BASELINE: fit_predict(x, *censored_training_set(age, risk, default_age), future),
        f"Không survival {horizon} tháng": fit_predict(
            x, matured, target[matured], np.full(len(matured), PRIOR), future
        ),
        f"Survival {horizon} tháng": fit_predict(x, *censored_training_set(age, target, default_age, horizon), future),
    }
    rows = evaluate(month, target[future], probs, BASELINE)
    late = (target == 1)[future] & (risk == 0)[future]
    for row, p in zip(rows, probs.values(), strict=True):
        top = np.argsort(-p, kind="stable")[: int(0.3 * len(p))]
        row["late defaults in top 30%"] = late[top].sum() / late.sum()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df, snapshot = load(args.workbook)
    df = df.dropna(subset=["risk"], ignore_index=True)
    x = encode(engineer(df[LOAN_INPUTS]))
    for horizon in (18, 24):
        # The last month whose newest loan has reached the horizon on the snapshot date.
        last = (snapshot - pd.DateOffset(months=horizon)).to_period("M") - 1
        months = pd.period_range(end=last, periods=6, freq="M").astype(str)
        results = Parallel(n_jobs=3)(delayed(score_month)(m, horizon, df, x) for m in months)
        title = f"Defaults within {horizon} months, loans of {months[0]} to {months[-1]}"
        table = summarize([row for rows in results for row in rows], title, BASELINE)
        table.to_csv(args.output / f"summary_{horizon}.csv")


if __name__ == "__main__":
    main()
