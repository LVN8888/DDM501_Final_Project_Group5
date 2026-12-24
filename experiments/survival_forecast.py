"""Forecast next month's default rate and shift the blended PDs to it (needs: pip install statsmodels==0.15.0).

The model ranks loans. The forecast says how many of next month's loans should default. A loan's outcome is
known after 12 months, so on the first day of a month the newest complete cohort is 13 months old.
The forecasting method is chosen on Feb 2024 - Jun 2025 and checked on Jul-Oct 2025.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from sklearn.metrics import average_precision_score, brier_score_loss

from experiments.survival_model import score_month
from experiments.survival_xgboost import FINAL, HORIZON, SELECTION, encode, load
from ml.config import DATE, LOAN_INPUTS, ROOT, WORKBOOK
from ml.feature_engineering import engineer
from ml.survival import blend, log_odds

OUTPUT = ROOT / "reports" / "survival_forecast"
LAG = HORIZON + 1  # months from the newest complete cohort to the month being scored
HISTORY = 24  # complete cohorts given to the time series models
MIN_DEFAULTS = 100  # a country with fewer known defaults gets no forecast of its own
NONE, KNOWN = "Không chỉnh", "Biết trước (giới hạn trên)"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def cohorts(df):
    """Loans and defaults of each monthly cohort."""
    return df.groupby(df[DATE].dt.to_period("M"))["risk"].agg(["size", "sum"])


def known_cohorts(table, month):
    """The cohorts whose 12 months were all over on the first day of the month."""
    return table[table.index <= pd.Period(month, "M") - LAG].tail(HISTORY)


def forecasts(known):
    """Default rate of the cohort that starts LAG months after the newest known one, by method."""
    from statsmodels.tsa.arima.model import ARIMA  # only the time series models need statsmodels

    rate = (known["sum"] / known["size"]).clip(0.001, 0.999)
    series = log_odds(rate).to_numpy()
    out = {"Tháng gần nhất": rate.iloc[-1]}
    for months in (3, 6, 12):
        out[f"Trung bình {months} tháng"] = recent_rate(known, months)
    out["San bằng mũ (0.3)"] = sigmoid(pd.Series(series).ewm(alpha=0.3).mean().iloc[-1])
    for name, order, trend in [("ARIMA(1,0,0)", (1, 0, 0), "c"), ("ARIMA(0,1,1)", (0, 1, 1), "n")]:
        out[name] = sigmoid(ARIMA(series, order=order, trend=trend).fit().forecast(LAG)[-1])
    return out


def recent_rate(known, months=3):
    last = known.tail(months)
    return last["sum"].sum() / last["size"].sum()


def shift_to(prob, target):
    """Move all PDs by the same log-odds so that their mean is the target. The ranking stays the same."""
    prob = np.asarray(prob, dtype=float)
    return sigmoid(log_odds(prob) + brentq(lambda s: sigmoid(log_odds(prob) + s).mean() - target, -10, 10))


def shift_by_country(prob, country, targets):
    """Shift each country to its own rate. Countries without a target keep their PDs."""
    out = np.array(prob, dtype=float)
    for name, target in targets.items():
        rows = np.asarray(country == name)
        if rows.any():
            out[rows] = shift_to(out[rows], target)
    return out


def summary(scores, columns, months):
    """Monthly means. The PD error is in percentage points."""
    part = [g for m, g in scores.groupby("month") if m in months]
    rows = {
        c: {
            "AP": np.mean([average_precision_score(g["risk"], g[c]) for g in part]),
            "Brier": np.mean([brier_score_loss(g["risk"], g[c]) for g in part]),
            "mean PD": np.mean([g[c].mean() for g in part]),
            "PD error": 100 * np.mean([abs(g[c].mean() - g["risk"].mean()) for g in part]),
        }
        for c in columns
    }
    return pd.DataFrame(rows).T


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df, _ = load(args.workbook)
    x = encode(engineer(df[LOAN_INPUTS]))
    labeled = df.dropna(subset=["risk"])
    table = cohorts(labeled)
    actual = table["sum"] / table["size"]

    origins = pd.period_range("2024-02", FINAL[-1], freq="M").astype(str)
    predicted = pd.DataFrame({m: forecasts(known_cohorts(table, m)) for m in origins}).T
    error = 100 * predicted.sub(actual.rename(str), axis=0).abs()
    errors = pd.DataFrame({"02/2024-06/2025": error[: SELECTION[-1]].mean(), "07-10/2025": error[FINAL[0] :].mean()})
    print("Mean absolute error of the forecast, percentage points\n", errors.sort_values("02/2024-06/2025").round(2))
    best = errors["02/2024-06/2025"].idxmin()

    scores = pd.concat(Parallel(n_jobs=3)(delayed(score_month)(m, df, x) for m in SELECTION + FINAL))
    scores["country"] = df["country"]
    scores[NONE] = blend(scores["survival"], scores["logistic"], 0.5)
    parts = []
    for month, g in scores.groupby("month"):
        own = {c: known_cohorts(cohorts(rows), month) for c, rows in labeled.groupby("country")}
        own = {c: recent_rate(k) for c, k in own.items() if k["sum"].sum() >= MIN_DEFAULTS}
        truth = g.groupby("country")["risk"].mean()
        truth = truth[truth.between(0, 1, inclusive="neither")].to_dict()
        new = {
            f"Dự báo chung: {best}": shift_to(g[NONE], predicted.loc[month, best]),
            "Dự báo từng nước": shift_by_country(g[NONE], g["country"], own),
            f"{KNOWN}, chung": shift_to(g[NONE], g["risk"].mean()),
            f"{KNOWN}, từng nước": shift_by_country(g[NONE], g["country"], truth),
        }
        parts.append(g.assign(**new))
    scores = pd.concat(parts)
    errors.to_csv(args.output / "forecast_error.csv")
    for title, months in [("selection", SELECTION), ("check", FINAL)]:
        result = summary(scores, [NONE, *new], months)
        result.to_csv(args.output / f"{title}_summary.csv")
        rate = np.mean([actual[m] for m in months])
        print(f"\n{title}: {months[0]} to {months[-1]}, observed rate {rate:.4f}\n{result.round(4).to_string()}")


if __name__ == "__main__":
    main()
