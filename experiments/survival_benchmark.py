"""Tune the censored-label XGBoost and compare it with Cox models (needs: pip install statsmodels==0.15.0).

Every choice is made on Feb-Jun 2025. Jul-Oct 2025 is scored once, with the chosen settings.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

from experiments.survival_xgboost import (
    FINAL,
    HORIZON,
    PARAMS,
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
from ml.config import DATE, LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.data_cleaning import RATINGS
from ml.feature_engineering import engineer

OUTPUT = ROOT / "reports" / "survival_benchmark"
CURRENT = "XGBoost survival (hiện tại)"
DEFAULT = PARAMS | {"rated": False, "window": WINDOW}
SPACE = {
    "n_estimators": [100, 150, 250, 400, 600],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.02, 0.03, 0.05, 0.1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.4, 0.6, 0.8, 1.0],
    "min_child_weight": [1, 10, 50, 200],
    "reg_lambda": [1, 10, 100],
    "rated": [False, True],  # loans without a rating are all older than October 2023
    "window": [18, 24, WINDOW],
}


def at_month(month, df):
    """Loan ages on the first day of the month, and the loans issued in it."""
    age = months_between(df[DATE].to_numpy(), np.datetime64(month + "-01"))
    return age, np.flatnonzero(df[DATE].dt.strftime("%Y-%m") == month)


def keep(rows, age, x, config):
    return (age[rows] <= config["window"]) & (not config["rated"] or x["rating"].notna().to_numpy()[rows])


def xgb_pd(month, df, x, config):
    age, future = at_month(month, df)
    rows, labels, margin = censored_training_set(age, df["risk"].to_numpy(), df["default_age"].to_numpy())
    used = keep(rows, age, x, config)
    params = {k: v for k, v in config.items() if k not in ("rated", "window")}
    return predict(fit(x, rows[used], labels[used], margin[used], params), x.iloc[future])


def survival_times(age, risk, default_age):
    """Rows, months observed and whether the loan defaulted then. Only complete months count."""
    seen = np.floor(np.clip(age, 0, HORIZON)).astype(int)
    dated = (risk == 1) & ~np.isnan(default_age)
    month = np.where(dated, np.clip(np.ceil(np.nan_to_num(default_age)), 1, HORIZON), 0).astype(int)
    # Cox needs a time for every default. Draw the missing ones from the dated defaults.
    undated = (risk == 1) & ~dated & (age >= HORIZON)
    known = month[dated & (age >= HORIZON) & (age <= WINDOW)]
    month[undated] = np.random.default_rng(SEED).choice(known, undated.sum())
    event = (month > 0) & (month <= seen)
    rows = np.flatnonzero((age <= WINDOW) & (seen >= 1))
    return rows, np.where(event, month, seen)[rows], event[rows]


def breslow_pd(train_score, months, event, score):
    """PD12 from relative risks, with the Breslow estimate of the baseline hazard."""
    center = train_score.mean()
    relative = np.exp(train_score - center)
    hazard = sum((event & (months == k)).sum() / relative[months >= k].sum() for k in range(1, HORIZON + 1))
    return 1 - np.exp(-hazard * np.exp(score - center))


def cox_inputs(x, rows):
    """Inputs of a linear model: one column per rating and country, compared with the most common one in training."""
    ratios = ["amount_to_income", "payment_to_income"]
    countries = x.filter(like="country_")
    ratings = pd.DataFrame({f"rating_{r}": (x["rating"] == i).astype(float) for i, r in enumerate(RATINGS)})
    ratings["rating_missing"] = x["rating"].isna().astype(float)
    numbers = x.drop(columns=["rating", *countries]).assign(**{c: np.log1p(x[c]) for c in ratios})
    for group in (ratings, countries):
        numbers = numbers.join(group.drop(columns=group.iloc[rows].sum().idxmax()))
    return numbers


def cox_pd(month, df, x, config, boosted=None):
    """Cox proportional hazards: linear by default, boosted trees when XGBoost settings are given."""
    age, future = at_month(month, df)
    rows, months, event = survival_times(age, df["risk"].to_numpy(), df["default_age"].to_numpy())
    used = keep(rows, age, x, config)
    rows, months, event = rows[used], months[used], event[used]
    if boosted:
        params = {k: v for k, v in boosted.items() if k not in ("rated", "window")}
        signed = np.where(event, months, -months)  # XGBoost marks censored loans with a negative time
        pds = []
        for seed in (SEED, SEED + 1):
            model = XGBRegressor(objective="survival:cox", n_jobs=2, random_state=seed, **params)
            model.fit(x.iloc[rows], signed)
            scores = [model.predict(x.iloc[r], output_margin=True) for r in (rows, future)]
            pds.append(breslow_pd(scores[0], months, event, scores[1]))
        return np.mean(pds, axis=0)
    from statsmodels.duration.hazard_regression import PHReg  # only this model needs statsmodels

    z = cox_inputs(x, rows)
    mean, std = z.iloc[rows].mean(), z.iloc[rows].std()
    # A rating or country with a handful of loans may have no default, and its weight then runs off to minus infinity.
    z = ((z - mean) / std).loc[:, std > 0.02].clip(-5, 5).fillna(0.0)
    model = PHReg(months, z.iloc[rows].to_numpy(), status=event.astype(int), ties="breslow")
    # PHReg.fit takes full Newton steps and overshoots on rare countries; a trust region does not.
    size = len(rows)
    result = minimize(
        lambda b: -model.loglike(b) / size,
        np.zeros(z.shape[1]),
        jac=lambda b: -model.score(b) / size,
        hess=lambda b: -model.hessian(b) / size,
        method="trust-exact",
        options={"gtol": 1e-7},
    )
    weights = result.x
    if not np.abs(result.jac).max() < 1e-6:
        raise ValueError(f"The Cox model did not converge for {month}.")
    scores = [z.iloc[r].to_numpy() @ weights for r in (rows, future)]
    return breslow_pd(scores[0], months, event, scores[1])


def concordance(score, risk, default_age):
    """Harrell's C: how often the loan that defaults first has the higher score. Undated defaults are left out."""
    use = (risk == 0) | ~np.isnan(default_age)
    month = np.where(risk == 1, np.clip(np.ceil(np.nan_to_num(default_age)), 1, HORIZON), HORIZON + 1)[use]
    score, right, pairs = score[use], 0.0, 0
    for k in np.unique(month[month <= HORIZON]):
        later = month >= k
        case = month[later] == k
        count = case.sum() * (~case).sum()
        if count:
            right += roc_auc_score(case, score[later]) * count
            pairs += count
    return right / pairs


def mean_ap(predictor, df, *args):
    """Monthly APs on the selection months."""
    risk, months = df["risk"].to_numpy(), df[DATE].dt.strftime("%Y-%m")
    return [average_precision_score(risk[months == m], predictor(m, df, *args)) for m in SELECTION]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel trainings, two threads each")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    args.output.mkdir(parents=True, exist_ok=True)
    df, _ = load(args.workbook)
    df = df.dropna(subset=["risk"], ignore_index=True).astype({"risk": int})
    x = encode(engineer(df[LOAN_INPUTS]))

    configs = [DEFAULT, *ParameterSampler(SPACE, args.trials, random_state=SEED)]
    with Parallel(n_jobs=args.jobs) as pool:
        found = pool(delayed(mean_ap)(xgb_pd, df, x, c) for c in configs)
        tuning = pd.DataFrame(found, columns=SELECTION)
        tuning = tuning.assign(mean=tuning.mean(axis=1)).join(pd.DataFrame(configs))
        tuning.index.name = "trial"  # trial 0 is the current setting
        tuning.sort_values("mean", ascending=False).round(5).to_csv(args.output / "tuning.csv")
        print(tuning.sort_values("mean", ascending=False).head(10).round(4).to_string())
        print(f"Current setting: {tuning['mean'][0]:.4f}, rank {tuning['mean'].rank(ascending=False)[0]:.0f}")
        tuned = configs[tuning["mean"].idxmax()]

        cox = [(c, None) for c in (DEFAULT, DEFAULT | {"rated": True})]
        boosted = [(c, c) for c in (DEFAULT, tuned)]
        found = pool(delayed(mean_ap)(cox_pd, df, x, *c) for c in cox + boosted)
        scores = [np.mean(f) for f in found]
        print("Cox, all loans / rated only:", np.round(scores[:2], 4))
        print("XGBoost Cox, current / tuned settings:", np.round(scores[2:], 4))
        cox, boosted = cox[np.argmax(scores[:2])], boosted[np.argmax(scores[2:])]

        models = {
            CURRENT: (xgb_pd, DEFAULT),
            "XGBoost survival (đã dò)": (xgb_pd, tuned),
            "Cox tuyến tính": (cox_pd, *cox),
            "XGBoost Cox": (cox_pd, *boosted),
        }
        settings = {name: model[1:] for name, model in models.items()}
        (args.output / "chosen.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
        for title, months in [("Selection, Feb-Jun 2025", SELECTION), ("Check, Jul-Oct 2025", FINAL)]:
            jobs = [(m, name) for m in months for name in models]
            probs = dict(zip(jobs, pool(delayed(models[n][0])(m, df, x, *models[n][1:]) for m, n in jobs), strict=True))
            rows = []
            for m in months:
                _, future = at_month(m, df)
                risk, default_age = df["risk"].to_numpy()[future], df["default_age"].to_numpy()[future]
                for row in evaluate(m, risk, {n: probs[m, n] for n in models}, CURRENT):
                    rows.append(row | {"C-index": concordance(probs[m, row["model"]], risk, default_age)})
            table = summarize(rows, title, CURRENT)
            table.to_csv(args.output / f"{title.split(',')[0].lower()}_summary.csv")
            pd.DataFrame(rows).drop(columns="boot").to_csv(
                args.output / f"{title.split(',')[0].lower()}_monthly.csv", index=False
            )


if __name__ == "__main__":
    main()
