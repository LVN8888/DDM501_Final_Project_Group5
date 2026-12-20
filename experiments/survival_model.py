"""Blend the survival model with the team's Logistic and save it to reports/survival_model.

The survival model also learns from loans without a 12-month label. The Logistic is the model the main pipeline
selects, trained like there: loans since October 2023 with a 12-month label. The months of 2025 are scored by
models that only saw what was known on their first day. Those scores choose the blend weight and the
thresholds. The saved models are then trained on all loans known today.
Score new loans with predict_pd(joblib.load(path), loans).
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from experiments.survival_xgboost import (
    FINAL,
    HORIZON,
    SELECTION,
    WINDOW,
    censored_training_set,
    encode,
    evaluate,
    fit,
    load,
    months_between,
    predict,
    summarize,
)
from ml.config import DATE, LOAN_INPUTS, LOAN_TARGET, ROOT, SEED, START, WORKBOOK
from ml.export import serving_levels
from ml.feature_engineering import candidate, engineer
from ml.tuning import select_thresholds

OUTPUT = ROOT / "reports" / "survival_model"
TEAM, SURVIVAL, BLEND = "Logistic (model của nhóm)", "XGBoost survival", "Ghép"


def log_odds(prob):
    return np.log(prob / (1 - prob))


def blend(survival, logistic, weight):
    """Weighted mean of the two PDs on the log-odds scale."""
    return 1 / (1 + np.exp(-(weight * log_odds(survival) + (1 - weight) * log_odds(logistic))))


def predict_pd(bundle, loans):
    """Probability of default within 12 months. Unknown countries get no country effect."""
    x = encode(engineer(loans[LOAN_INPUTS])).reindex(columns=bundle["columns"], fill_value=0.0)
    logistic = bundle["logistic"].predict_proba(loans[LOAN_INPUTS])[:, 1]
    return blend(predict(bundle["models"], x), logistic, bundle["weight"])


def train_at(date, df, x):
    """Models trained on what was known on the date, and the training labels."""
    age = months_between(df[DATE].to_numpy(), np.datetime64(date))
    # Without a 12-month label, a recorded default is the only outcome known so far.
    risk = df["risk"].fillna(df["default_age"].notna()).to_numpy().astype(int)
    age = np.where(df["risk"].isna() & (age >= HORIZON), -1, age)  # matured but unlabeled: leave out
    rows, labels, margin = censored_training_set(age, risk, df["default_age"].to_numpy())
    return fit(x, rows, labels, margin), rows, labels


def train_logistic(date, df):
    """The main pipeline's Logistic on the loans whose 12 months were over on the date."""
    age = months_between(df[DATE], np.datetime64(date))
    known = df[(df[DATE] >= START) & age.between(HORIZON, WINDOW) & df["risk"].notna()]
    model = candidate(LogisticRegression(max_iter=1000, random_state=SEED))
    return model.fit(known[LOAN_INPUTS], known["risk"].astype(int))


def score_month(month, df, x):
    future = np.flatnonzero((df[DATE].dt.strftime("%Y-%m") == month) & df["risk"].notna())
    models, _, _ = train_at(month + "-01", df, x)
    logistic = train_logistic(month + "-01", df).predict_proba(df[LOAN_INPUTS].iloc[future])[:, 1]
    actual = df["risk"].iloc[future].astype(int)
    return pd.DataFrame(
        {"month": month, "risk": actual, "survival": predict(models, x.iloc[future]), "logistic": logistic}
    )


def monthly_ap(scores, weight):
    months = [g for _, g in scores.groupby("month")]
    blends = [blend(g["survival"].to_numpy(), g["logistic"].to_numpy(), weight) for g in months]
    return np.mean([average_precision_score(g["risk"], prob) for g, prob in zip(months, blends, strict=True)])


def compare(scores, title):
    rows = []
    for month, g in scores.groupby("month"):
        probs = {TEAM: g["logistic"], SURVIVAL: g["survival"], BLEND: g["blend"]}
        rows += evaluate(month, g["risk"].to_numpy(), {n: p.to_numpy() for n, p in probs.items()}, TEAM)
    return summarize(rows, title, TEAM)


def check(scores, thresholds):
    """PD level and decisions on months the thresholds have not seen."""
    actual = scores["risk"].to_numpy()
    report = {"loans": len(actual), "defaults": int(actual.sum()), "observed_rate": actual.mean()}
    report |= {"mean_pd": scores["blend"].mean(), "brier": brier_score_loss(actual, scores["blend"])}
    by_month = [(g["risk"], g["blend"]) for _, g in scores.groupby("month")]
    report["mean_monthly_ap"] = np.mean([average_precision_score(*g) for g in by_month])
    report["mean_monthly_auc"] = np.mean([roc_auc_score(*g) for g in by_month])
    report["cost_approve_all"] = int(5 * actual.sum())
    for name in ("threshold", "cost_threshold"):
        flagged = scores["blend"].to_numpy() >= thresholds[name]
        caught = int(actual[flagged].sum())
        report[name] = {
            "cutoff": thresholds[name],
            "flagged": flagged.mean(),
            "recall": caught / actual.sum(),
            "precision": caught / max(flagged.sum(), 1),
            "cost": int(5 * (actual.sum() - caught) + flagged.sum() - caught),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    args.output.mkdir(parents=True, exist_ok=True)
    df, snapshot = load(args.workbook)
    x = encode(engineer(df[LOAN_INPUTS]))
    scores = pd.concat(Parallel(n_jobs=3)(delayed(score_month)(m, df, x) for m in SELECTION + FINAL))
    first = scores[scores["month"].isin(SELECTION)]
    weights = {w: monthly_ap(first, w) for w in (0, 0.25, 0.5, 0.75, 1)}
    weight = max(weights, key=weights.get)
    print("Mean AP on Feb-Jun 2025 by weight of the survival model:", {w: round(ap, 4) for w, ap in weights.items()})
    scores["blend"] = blend(scores["survival"].to_numpy(), scores["logistic"].to_numpy(), weight)

    # First an honest check: thresholds from Feb-Jun, tested on Jul-Oct. The bundle's thresholds use all nine months.
    early, late = scores[scores["month"].isin(SELECTION)], scores[scores["month"].isin(FINAL)]
    compare(early, "Selection, Feb-Jun 2025").to_csv(args.output / "selection_summary.csv")
    compare(late, "Check, Jul-Oct 2025").to_csv(args.output / "check_summary.csv")
    thresholds, _ = select_thresholds(early["risk"].to_numpy(), early["blend"].to_numpy(), args.output)
    report = {"check_jul_oct_2025": check(late, thresholds)}

    thresholds, _ = select_thresholds(scores["risk"].to_numpy(), scores["blend"].to_numpy(), args.output)
    models, rows, labels = train_at(snapshot, df, x)
    unlabeled = df["risk"].iloc[rows].isna().to_numpy()
    report["saved_model"] = {
        "snapshot": str(snapshot.date()),
        "training_loans": len(rows),
        "training_defaults": int(labels.sum()),
        "loans_without_12_month_label": int(unlabeled.sum()),
        "defaults_without_12_month_label": int(labels[unlabeled].sum()),
        **thresholds,
    }
    report["weight_of_survival"] = weight
    bundle = dict(
        models=models,
        logistic=train_logistic(snapshot, df),
        weight=weight,
        columns=list(x.columns),
        **thresholds,
        features=LOAN_INPUTS,
        target=LOAN_TARGET,
        name="XGBoost survival + Logistic",
        levels=serving_levels(df.iloc[rows]),
        report=report,
        packages={p: version(p) for p in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "joblib")},
    )
    path = args.output / "survival_credit_risk.joblib"
    joblib.dump(bundle, path)
    newest = df.tail(1000)
    np.testing.assert_allclose(predict_pd(joblib.load(path), newest), predict_pd(bundle, newest))
    text = json.dumps(report, indent=2, default=float)
    (args.output / "report.json").write_text(text, encoding="utf-8")
    print(f"{text}\nSaved {path}")


if __name__ == "__main__":
    main()
