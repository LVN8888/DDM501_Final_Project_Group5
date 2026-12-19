"""Train the survival model on everything known today, calibrate its PD and save it to reports/survival_model.

The months of 2025 are scored by models that only saw what was known on their first day. Those scores
fit the calibrator and the thresholds. The saved model is then trained on all loans, including the ones
that have no 12-month label yet. Score new loans with predict_pd(joblib.load(path), loans).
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
    censored_training_set,
    encode,
    fit,
    load,
    months_between,
    predict,
)
from ml.config import DATE, LOAN_INPUTS, LOAN_TARGET, ROOT, WORKBOOK
from ml.export import serving_levels
from ml.feature_engineering import engineer
from ml.tuning import select_thresholds

OUTPUT = ROOT / "reports" / "survival_model"


def log_odds(prob):
    return np.log(prob / (1 - prob))[:, None]


def predict_pd(bundle, loans):
    """Calibrated probability of default within 12 months. Unknown countries get no country effect."""
    x = encode(engineer(loans[LOAN_INPUTS])).reindex(columns=bundle["columns"], fill_value=0.0)
    return bundle["calibrator"].predict_proba(log_odds(predict(bundle["models"], x)))[:, 1]


def train_at(date, df, x):
    """Models trained on what was known on the date, and the training labels."""
    age = months_between(df[DATE].to_numpy(), np.datetime64(date))
    # Without a 12-month label, a recorded default is the only outcome known so far.
    risk = df["risk"].fillna(df["default_age"].notna()).to_numpy().astype(int)
    age = np.where(df["risk"].isna() & (age >= HORIZON), -1, age)  # matured but unlabeled: leave out
    rows, labels, margin = censored_training_set(age, risk, df["default_age"].to_numpy())
    return fit(x, rows, labels, margin), rows, labels


def score_month(month, df, x):
    future = np.flatnonzero((df[DATE].dt.strftime("%Y-%m") == month) & df["risk"].notna())
    models, _, _ = train_at(month + "-01", df, x)
    actual = df["risk"].iloc[future].astype(int)
    return pd.DataFrame({"month": month, "risk": actual, "raw": predict(models, x.iloc[future])})


def calibrate(scores):
    return LogisticRegression().fit(log_odds(scores["raw"].to_numpy()), scores["risk"])


def check(scores, thresholds):
    """Calibration and decisions on months the calibrator and thresholds have not seen."""
    actual = scores["risk"].to_numpy()
    report = {"loans": len(actual), "defaults": int(actual.sum()), "observed_rate": actual.mean()}
    for name in ("raw", "calibrated"):
        report[name] = {"mean_pd": scores[name].mean(), "brier": brier_score_loss(actual, scores[name])}
    by_month = [(g["risk"], g["raw"]) for _, g in scores.groupby("month")]
    report["mean_monthly_ap"] = np.mean([average_precision_score(*g) for g in by_month])
    report["mean_monthly_auc"] = np.mean([roc_auc_score(*g) for g in by_month])
    report["cost_approve_all"] = int(5 * actual.sum())
    for name in ("threshold", "cost_threshold"):
        flagged = scores["calibrated"].to_numpy() >= thresholds[name]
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
    print(scores.groupby("month").apply(lambda g: average_precision_score(g["risk"], g["raw"])).round(4).to_string())

    # First an honest check: calibrate on Feb-Jun, test on Jul-Oct. Then refit on all nine months for the bundle.
    early, late = scores[scores["month"].isin(SELECTION)], scores[scores["month"].isin(FINAL)]
    calibrator = calibrate(early)
    prob = calibrator.predict_proba(log_odds(early["raw"].to_numpy()))[:, 1]
    thresholds, _ = select_thresholds(early["risk"].to_numpy(), prob, args.output)
    late = late.assign(calibrated=calibrator.predict_proba(log_odds(late["raw"].to_numpy()))[:, 1])
    report = {"check_jul_oct_2025": check(late, thresholds)}

    calibrator = calibrate(scores)
    prob = calibrator.predict_proba(log_odds(scores["raw"].to_numpy()))[:, 1]
    thresholds, _ = select_thresholds(scores["risk"].to_numpy(), prob, args.output)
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
    bundle = dict(
        models=models,
        columns=list(x.columns),
        calibrator=calibrator,
        **thresholds,
        features=LOAN_INPUTS,
        target=LOAN_TARGET,
        name="XGBoost survival",
        levels=serving_levels(df.iloc[rows]),
        report=report,
        packages={p: version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "joblib")},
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
