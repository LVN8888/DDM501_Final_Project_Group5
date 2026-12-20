"""Learn from loans younger than 12 months: XGBoost with censored labels, against the main pipeline.

Each validation month is scored by models trained only on what was known on its first day. A loan that
defaulted before that day counts as a default at any age. A younger loan without a default is not "good"
yet: its base margin says which share of 12-month defaults would have shown up by its age.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from ml.config import DATE, LOAN_INPUTS, LOAN_TARGET, SEED, WORKBOOK
from ml.data import load_loans
from ml.data_cleaning import RATINGS
from ml.feature_engineering import candidate, engineer, num

HORIZON = 12
WINDOW = HORIZON + 24  # oldest loan age used for training, in months
MIN_REVEALED = 0.05  # below this share of visible defaults a loan is too young to say anything
SELECTION = ["2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]
FINAL = ["2025-07", "2025-08", "2025-09", "2025-10"]
MAIN = "Pipeline main"
PRIOR = np.log(0.08 / 0.92)
# The XGBoost settings of ml.model_build, so the variants differ only in features and labels.
PARAMS = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)


def months_between(start, end):
    return (end - start) / np.timedelta64(1, "D") / (365.25 / 12)


def load(workbook):
    """All loans in issue order, with the age in months at which each default became visible, and the snapshot date."""
    df = load_loans(workbook)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    df[DATE] = pd.to_datetime(df[DATE])
    # A label needs 12 months, so the workbook was taken a year after the newest labeled loan.
    snapshot = df.loc[df[LOAN_TARGET].notna(), DATE].max().normalize() + pd.DateOffset(years=1, days=1)
    # months_in_default is whole months, so this is the latest possible default age: never too early.
    df["default_age"] = months_between(df[DATE], snapshot) - df["months_in_default"]
    df = df.sort_values(DATE, kind="stable", ignore_index=True)
    return df[[*LOAN_INPUTS, "default_age"]].assign(risk=df[LOAN_TARGET]), snapshot


def encode(x):
    base = x[num].assign(rating=x["customer_risk_rating"].map({r: i for i, r in enumerate(RATINGS)}))
    return base.join(pd.get_dummies(x["country"], prefix="country", dtype=float))


def build_features(df):
    """Main's features, and price features that only look at earlier loans of the same country."""
    x = engineer(df[LOAN_INPUTS])
    base = encode(x)
    country, rate, amount = x["country"], x["initial_interest_rate"], x["issued_amount"]

    def above_recent(values):
        recent = values.groupby(country).transform(lambda v: v.shift().rolling(5000, min_periods=200).mean())
        return values - recent

    def popularity(values):
        seen = x.groupby([country, values], dropna=False).cumcount()
        return seen / (x.groupby(country, dropna=False).cumcount() + 1)

    price = pd.DataFrame(
        {
            "rate_vs_recent": above_recent(rate),
            "log_amount_vs_recent": above_recent(x["log_amount"]),
            "amount_cents": (amount * 100).round() % 100,
            "amount_popularity": popularity(amount.round(2)),
            "rate_popularity": popularity(rate.round(4)),
            "issue_hour": x[DATE].dt.hour,
            "issue_weekday": x[DATE].dt.dayofweek,
        }
    )
    return base, base.join(price)


def censored_training_set(age, risk, default_age):
    """Rows, labels and base margins for loans of the given age (months) on the training date."""
    default_age = np.where(risk == 1, default_age, np.nan)
    matured = (age >= HORIZON) & (age <= WINDOW)
    known = np.sort(np.clip(default_age[matured & ~np.isnan(default_age)], 0, HORIZON))
    revealed = np.searchsorted(known, np.minimum(age, HORIZON), side="right") / len(known)
    rows = np.flatnonzero((age > 0) & (age <= WINDOW) & (revealed >= MIN_REVEALED))
    # A default with an unknown date only counts once the 12 months are over.
    labels = np.where(age >= HORIZON, risk, default_age <= age)[rows].astype(int)
    return rows, labels, PRIOR + np.log(revealed[rows])


def fit(x, rows, labels, margin, params=PARAMS):
    models = [XGBClassifier(n_jobs=2, eval_metric="logloss", random_state=seed, **params) for seed in (SEED, SEED + 1)]
    return [model.fit(x.iloc[rows], labels, base_margin=margin) for model in models]


def predict(models, x):
    """Mean of the seeds. Scoring uses the margin of a 12-month-old loan, which gives PD12."""
    return np.mean([m.predict_proba(x, base_margin=np.full(len(x), PRIOR))[:, 1] for m in models], axis=0)


def fit_predict(x, rows, labels, margin, future):
    return predict(fit(x, rows, labels, margin), x.iloc[future])


def score_month(month, df, base, priced):
    start = np.datetime64(month + "-01")
    age = months_between(df[DATE].to_numpy(), start)
    risk, default_age = df["risk"].to_numpy(), df["default_age"].to_numpy()
    future = np.flatnonzero(df[DATE].dt.strftime("%Y-%m") == month)
    matured = np.flatnonzero((age >= HORIZON) & (age <= WINDOW))
    flat = np.full(len(matured), PRIOR)
    censored = censored_training_set(age, risk, default_age)

    pipeline = candidate(XGBClassifier(n_jobs=2, eval_metric="logloss", random_state=SEED, **PARAMS))
    pipeline.fit(df[LOAN_INPUTS].iloc[matured], risk[matured])
    probs = {
        MAIN: pipeline.predict_proba(df[LOAN_INPUTS].iloc[future])[:, 1],
        # Same encoding and seeds as the variants below, so their gains come from price or labels alone.
        "Đối chứng": fit_predict(base, matured, risk[matured], flat, future),
        "+ giá": fit_predict(priced, matured, risk[matured], flat, future),
        "+ survival": fit_predict(base, *censored, future),
        "+ giá + survival": fit_predict(priced, *censored, future),
    }
    return evaluate(month, risk[future], probs)


def evaluate(month, actual, probs, reference=MAIN):
    """One row of metrics per model, with bootstrapped AP gains over the reference model."""
    rng = np.random.default_rng(SEED)
    samples = [rng.integers(0, len(actual), len(actual)) for _ in range(300)]
    boot = {name: np.array([average_precision_score(actual[s], p[s]) for s in samples]) for name, p in probs.items()}
    rows = []
    for name, p in probs.items():
        caught = actual[np.argsort(-p, kind="stable")].cumsum()
        rows.append(
            {
                "month": month,
                "model": name,
                "AP": average_precision_score(actual, p),
                "ROC-AUC": roc_auc_score(actual, p),
                "recall@10%": caught[len(p) // 10 - 1] / caught[-1],
                "review for 60% recall": (np.argmax(caught >= 0.6 * caught[-1]) + 1) / len(p),
                "Brier": brier_score_loss(actual, p),
                "mean PD": p.mean(),
                "observed": actual.mean(),
                "boot": boot[name] - boot[reference],
            }
        )
    return rows


def summarize(rows, title, reference=MAIN):
    d = pd.DataFrame(rows)
    main = d[d["model"] == reference].set_index("month")["AP"]
    d["months better"] = d["AP"] > d["month"].map(main)
    table = d.drop(columns=["month", "boot", "months better"]).groupby("model", sort=False).mean()
    table["months better"] = d.groupby("model")["months better"].sum()
    gain = d.groupby("model")["boot"].apply(lambda b: np.mean(np.stack(list(b)), axis=0))
    ranges = {name: np.quantile(g, [0.025, 0.975]) for name, g in gain.items()}
    table["AP gain 95% CI"] = [f"{ranges[m][0]:+.3f} to {ranges[m][1]:+.3f}" for m in table.index]
    print(f"\n{title}\n{table.round(4).to_string()}")
    print(d.pivot(index="model", columns="month", values="AP").loc[table.index].round(4).to_string())
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    df, _ = load(parser.parse_args().workbook)
    df = df.dropna(subset=["risk"], ignore_index=True).astype({"risk": int})
    base, priced = build_features(df)
    for title, months in [("Selection, Feb-Jun 2025", SELECTION), ("Check, Jul-Oct 2025", FINAL)]:
        results = Parallel(n_jobs=3)(delayed(score_month)(month, df, base, priced) for month in months)
        summarize([row for rows in results for row in rows], title)


if __name__ == "__main__":
    main()
