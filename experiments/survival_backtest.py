"""Can loans without a 12-month outcome yet improve the investor model? A monthly backtest.

For each test month M, every approach trains only on what was known on the first day of M, and scores the
loans issued during M against their real 12-month outcome:

1  labeled only, 12-month gap: loans whose 12 months had passed by M (what a live model has)
2  labeled only, no gap: all loans issued before M with their final outcome (the current holdout)
3  survival: all loans issued before M, followed month by month up to M; default and repayment are two
   competing exits, a loan still running at M is censored
4  shortcut: approach 1 plus the younger loans whose outcome was already known at M (defaulted -> 1,
   repaid -> 0), dropping the ones still running

Feature sets (--features):
  earlier   C + D of experiments/feature_variants.md: no interest rate, term bands, issue_month
  current   C + D with an income below 1 EUR counted as missing and without issue_month (docs/data-issues.md)
Every approach uses a plain logistic regression without calibration. Writes aggregate tables only.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import FunctionTransformer

from experiments.cost_ratio import mask_income
from experiments.feature_variants import build
from ml.config import DATE, LOAN_INPUTS, LOAN_TARGET, ROOT, SEED, START, WORKBOOK
from ml.data import load_loans

OUTPUT = ROOT / "reports" / "experiments" / "survival"
TEST_MONTHS = pd.date_range("2025-04-01", "2025-09-01", freq="MS")
MONTH = 30.44
HORIZON = 12
DEFAULT_LAG_DAYS = 90  # default is declared about 90 days after the first missed payment
CONTINUE_SAMPLE = 0.25  # share of "still running" loan-months kept; each kept one weighs 1 / CONTINUE_SAMPLE
BOOTSTRAPS = 1000
SNAPSHOT = pd.Timestamp("2026-10-22")
APPROACHES = ["1 labeled, 12-month gap", "2 labeled, no gap", "3 survival", "4 shortcut"]


def to_date(values):
    """Dates that the export stores either as dates or as Excel serial numbers."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    serial = pd.to_numeric(values, errors="coerce")
    parsed = pd.to_datetime(values.where(serial.isna()), errors="coerce")
    return parsed.fillna(pd.to_datetime(serial, unit="D", origin="1899-12-30"))


def load(source):
    raw = pd.read_pickle(source) if Path(source).suffix == ".pkl" else load_loans(source)
    raw.columns = raw.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    df = raw.copy()
    df[DATE] = to_date(df[DATE])
    df = df.loc[(df[DATE] >= START) & (df[DATE] < TEST_MONTHS[-1] + pd.offsets.MonthBegin())].reset_index(drop=True)
    if df[LOAN_TARGET].isna().any():
        raise ValueError("Every loan of the backtest period should have its 12-month outcome")
    y = df[LOAN_TARGET].astype(int).to_numpy()

    # Days from issue to default, for loans that defaulted within 12 months.
    debt = to_date(df["debt_occured_date_local"])
    months_in_default = pd.to_numeric(df["months_in_default"], errors="coerce")
    declared = SNAPSHOT - pd.to_timedelta(months_in_default * MONTH, unit="D")
    default_day = (debt + pd.Timedelta(days=DEFAULT_LAG_DAYS) - df[DATE]).dt.days
    default_day = default_day.fillna((declared - df[DATE]).dt.days.where(df["is_default"] == 1))
    default_day = default_day.where(y == 1)
    default_day = default_day.fillna(default_day.median()).where(y == 1).clip(1, 365)

    # Days from issue to full repayment, for loans without a default within 12 months.
    repaid = to_date(df["early_repaid_at"])
    last_action = to_date(df["loan_last_recorded_action_date_local"])
    repaid = repaid.fillna(last_action.where(df["loan_status"] == "Repaid"))
    repaid_day = (repaid - df[DATE]).dt.days.clip(lower=0).where(y == 0)
    repaid_day = repaid_day.where(repaid_day <= 365)

    event_day = default_day.fillna(repaid_day).to_numpy()
    event = np.where(y == 1, 1, np.where(np.isfinite(event_day), 2, 0))
    timing = dict(
        defaults_with_first_missed_payment=int((debt.notna() & (y == 1)).sum()),
        defaults=int(y.sum()),
        repaid_within_12_months=int((event == 2).sum()),
    )
    return df, y, event, event_day, timing


def follow_up(df, event, event_day, cutoff):
    """Loan-months observed by the cutoff: rows per loan and the exit in the last row (0 = still running)."""
    age = (cutoff - df[DATE]).dt.days.to_numpy()
    seen = (event > 0) & (event_day < age)
    rows = np.where(seen, np.ceil(np.maximum(event_day, 1) / MONTH), np.floor(age / MONTH))
    rows = np.clip(np.nan_to_num(rows), 0, HORIZON).astype(int)
    exit_ = np.where(seen, event, 0)
    return age, seen, rows, exit_


def age_columns(months):
    return np.eye(HORIZON)[months - 1]


def survival_fit(prepare, X_loans, rows, exit_, rng):
    keep = rows > 0
    features = prepare.fit_transform(X_loans.loc[keep])
    rows, exit_ = rows[keep], exit_[keep]
    loan = np.repeat(np.arange(len(rows)), rows)
    month = np.concatenate([np.arange(1, n + 1) for n in rows])
    last = month == np.repeat(rows, rows)
    outcome = np.where(last, np.repeat(exit_, rows), 0)
    sampled = (outcome > 0) | (rng.random(len(outcome)) < CONTINUE_SAMPLE)
    weight = np.where(outcome > 0, 1.0, 1 / CONTINUE_SAMPLE)[sampled]
    design = np.hstack([features[loan[sampled]], age_columns(month[sampled])])
    model = LogisticRegression(max_iter=2000, random_state=SEED)
    model.fit(design, outcome[sampled], sample_weight=weight)
    return model, int(len(outcome)), int(rows.size)


def survival_predict(prepare, model, X_test):
    features = prepare.transform(X_test)
    running = np.ones(len(features))
    default = np.zeros(len(features))
    for month in range(1, HORIZON + 1):
        design = np.hstack([features, np.tile(age_columns(np.array([month])), (len(features), 1))])
        hazard = model.predict_proba(design)  # classes 0 running, 1 default, 2 repaid
        default += running * hazard[:, 1]
        running *= hazard[:, 0]
    return default


def pipeline(model, features):
    if features == "earlier":
        return build(model, bands=True)
    pipe = build(model, bands=True, no_month=True)
    return SamplingPipeline([("income", FunctionTransformer(mask_income)), *pipe.steps])


def classifier(X, y, X_test, features):
    pipe = pipeline(LogisticRegression(max_iter=1000, random_state=SEED), features)
    return pipe.fit(X, y).predict_proba(X_test)[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help=".xlsx, .parquet or a pickled DataFrame")
    parser.add_argument("--output", type=Path, default=None, help="default reports/experiments/survival[_current]")
    parser.add_argument("--features", choices=["earlier", "current"], default="earlier")
    args = parser.parse_args()
    args.output = args.output or (OUTPUT if args.features == "earlier" else OUTPUT.with_name("survival_current"))
    df, y, event, event_day, timing = load(args.workbook)
    X_all = df[LOAN_INPUTS]
    rng = np.random.default_rng(SEED)
    args.output.mkdir(parents=True, exist_ok=True)

    scored, sizes = [], []
    for cutoff in TEST_MONTHS:
        past = (df[DATE] < cutoff).to_numpy()
        test = ((df[DATE] >= cutoff) & (df[DATE] < cutoff + pd.offsets.MonthBegin())).to_numpy()
        age, seen, rows, exit_ = follow_up(df.loc[past], event[past], event_day[past], cutoff)
        X_past, y_past, X_test = X_all.loc[past], y[past], X_all.loc[test]
        matured = age >= 365
        known = matured | seen
        shortcut_y = np.where(matured, y_past, exit_ == 1)

        prob = {
            APPROACHES[0]: classifier(X_past.loc[matured], y_past[matured], X_test, args.features),
            APPROACHES[1]: classifier(X_past, y_past, X_test, args.features),
            APPROACHES[3]: classifier(X_past.loc[known], shortcut_y[known].astype(int), X_test, args.features),
        }
        prepare = pipeline(LogisticRegression(), args.features)[:-1]
        model, loan_months, followed = survival_fit(prepare, X_past, rows, exit_, rng)
        prob[APPROACHES[2]] = survival_predict(prepare, model, X_test)

        for name, p in prob.items():
            scored.append(pd.DataFrame({"month": cutoff, "approach": name, "row": np.flatnonzero(test), "p": p}))
        young = ~matured
        sizes.append(
            dict(
                test_month=cutoff.strftime("%Y-%m"),
                test_loans=int(test.sum()),
                test_default_rate=y[test].mean(),
                loans_matured=int(matured.sum()),
                defaults_matured=int(y_past[matured].sum()),
                loans_issued_last_12_months=int(young.sum()),
                defaults_seen_among_them=int((young & seen & (exit_ == 1)).sum()),
                repaid_seen_among_them=int((young & seen & (exit_ == 2)).sum()),
                still_running=int((young & ~seen).sum()),
                shortcut_default_rate_of_added=float(shortcut_y[young & seen].mean()),
                survival_loans=followed,
                survival_loan_months=loan_months,
            )
        )
        print(sizes[-1], flush=True)

    scored = pd.concat(scored, ignore_index=True)
    scored["y"] = y[scored.row]
    wide = scored.pivot_table(index="row", columns="approach", values="p")
    y_test = y[wide.index]

    def metrics(group):
        return pd.Series(
            dict(
                loans=len(group),
                default_rate=group.y.mean(),
                mean_prediction=group.p.mean(),
                ap=average_precision_score(group.y, group.p),
                auc=roc_auc_score(group.y, group.p),
                brier=brier_score_loss(group.y, group.p),
            )
        )

    pooled = scored.groupby("approach").apply(metrics, include_groups=False).reset_index()
    monthly = scored.groupby(["month", "approach"]).apply(metrics, include_groups=False).reset_index()
    monthly_ap = monthly.pivot_table(index="month", columns="approach", values="ap").reset_index()

    samples = [rng.integers(0, len(y_test), len(y_test)) for _ in range(BOOTSTRAPS)]
    pairs = [(2, 0), (2, 1), (1, 0), (3, 0)]
    differences = []
    for a, b in pairs:
        pa, pb = wide[APPROACHES[a]].to_numpy(), wide[APPROACHES[b]].to_numpy()
        d = [average_precision_score(y_test[i], pa[i]) - average_precision_score(y_test[i], pb[i]) for i in samples]
        differences.append(
            dict(
                comparison=f"{APPROACHES[a]} vs {APPROACHES[b]}",
                ap_difference=np.mean(d),
                ap_low=np.percentile(d, 2.5),
                ap_high=np.percentile(d, 97.5),
            )
        )
    differences = pd.DataFrame(differences)

    pd.set_option("display.width", 250)
    tables = [
        ("sizes", pd.DataFrame(sizes)),
        ("pooled", pooled),
        ("monthly_ap", monthly_ap),
        ("bootstrap", differences),
        ("timing", pd.DataFrame([timing])),
    ]
    for name, table in tables:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
