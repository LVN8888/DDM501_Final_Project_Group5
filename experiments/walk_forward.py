"""Walk-forward evaluation with a 12-month gap: each quarter is scored by a model trained only on loans whose
12-month outcome was known when the quarter began.

For a test quarter starting on day T:

  12-month gap  train on loans issued from START up to T - 12 months, the outcomes known on day T
  no gap        train on loans issued from START up to T, as the ml/ holdout does

Four feature sets, so each agreed change can be told apart:

  A current                       the champion's features
  A, income < 1 missing           + incomes below 1 EUR treated as missing
  C+D, income < 1 missing         + no rate, term bands: the proposed model
  C+D, income < 1 missing, no month   + without issue_month

Rating and income exist from START (1 October 2023), so with the gap the first test quarter is 2025 Q1, trained on
three months only; the last one is October 2025, the newest labeled month. No calibration step: the logistic
probabilities are compared with the observed default rate as they are. Pooled figures use 2025 Q2 to Q4, the
quarters whose gap model has at least six months of training loans. Writes aggregate tables only.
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
from ml.config import DATE, LOAN_INPUTS, ROOT, SEED, START, WORKBOOK
from ml.data import load_loans
from ml.split import prepare_loans

OUTPUT = ROOT / "reports" / "experiments" / "walk_forward"
QUARTERS = pd.date_range("2025-01-01", "2025-10-01", freq="QS")
POOLED = ["2025 Q2", "2025 Q3", "2025 Q4"]
GAP = pd.DateOffset(months=12)
SCHEMES = {"12-month gap": GAP, "no gap": pd.DateOffset(months=0)}
BASE = "A current"
BOOTSTRAPS = 1000


def variants():
    def masked(pipe):
        return SamplingPipeline([("income", FunctionTransformer(mask_income)), *pipe.steps])

    logistic = rate_ablation.MODELS["Logistic"]

    def current():
        return rate_ablation.build(logistic(), rate_ablation.engineer, rate_ablation.CONTINUOUS)

    return {
        BASE: current(),
        "A, income < 1 missing": masked(current()),
        "C+D, income < 1 missing": masked(build(logistic(), bands=True)),
        "C+D, income < 1 missing, no month": masked(build(logistic(), bands=True, no_month=True)),
    }


def ap_interval(y, a, b, rng):
    """Mean and 95% interval of AP(b) - AP(a) over paired resamples of the same loans."""
    diffs = []
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        diffs.append(average_precision_score(y[i], b[i]) - average_precision_score(y[i], a[i]))
    return np.mean(diffs), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help=".xlsx, .parquet or a pickled DataFrame")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    raw = pd.read_pickle(args.workbook) if args.workbook.suffix == ".pkl" else load_loans(args.workbook)
    eligible = prepare_loans(raw)
    del raw
    dates = eligible[DATE]
    args.output.mkdir(parents=True, exist_ok=True)
    names = list(variants())

    rows, scored = [], []
    for start in QUARTERS:
        quarter = f"{start.year} Q{start.quarter}"
        test = eligible.loc[(dates >= start) & (dates < start + pd.DateOffset(months=3))]
        y = test["risk"].to_numpy()
        for scheme, gap in SCHEMES.items():
            train = eligible.loc[dates < start - gap]
            for name, pipe in variants().items():
                prob = clone(pipe).fit(train[LOAN_INPUTS], train["risk"].to_numpy()).predict_proba(test[LOAN_INPUTS])
                prob = prob[:, 1]
                rows.append(
                    dict(
                        quarter=quarter,
                        scheme=scheme,
                        model=name,
                        train_from=START.date(),
                        train_to=train[DATE].max().date(),
                        train_loans=len(train),
                        test_loans=len(test),
                        test_default_rate=y.mean(),
                        mean_prediction=prob.mean(),
                        ap=average_precision_score(y, prob),
                        auc=roc_auc_score(y, prob),
                    )
                )
                print(rows[-1], flush=True)
                scored.append(pd.DataFrame(dict(row=test.index, quarter=quarter, scheme=scheme, model=name, prob=prob)))
    quarters = pd.DataFrame(rows)
    scored = pd.concat(scored).pivot_table(index=["row", "quarter"], columns=["scheme", "model"], values="prob")
    scored = scored.reset_index(level="quarter")
    risk = eligible.loc[scored.index, "risk"].to_numpy()

    rng = np.random.default_rng(SEED)
    differences = []
    groups = [(q, scored.quarter.to_numpy() == q) for q in scored.quarter.unique()]
    groups.append(("pooled Q2-Q4", scored.quarter.isin(POOLED).to_numpy()))
    for label, mask in groups:
        y = risk[mask]
        for name in names[1:]:
            for scheme in SCHEMES:
                base, new = scored[(scheme, BASE)].to_numpy()[mask], scored[(scheme, name)].to_numpy()[mask]
                differences.append([label, f"{name} vs {BASE}", scheme, *ap_interval(y, base, new, rng)])
        for name in names:
            gap, no_gap = scored[("12-month gap", name)].to_numpy()[mask], scored[("no gap", name)].to_numpy()[mask]
            differences.append([label, f"no gap vs gap, {name}", "both", *ap_interval(y, gap, no_gap, rng)])
    differences = pd.DataFrame(
        differences, columns=["test", "comparison", "scheme", "ap_difference", "ap_low", "ap_high"]
    )

    in_pool = scored.quarter.isin(POOLED).to_numpy()
    pooled = pd.DataFrame(
        [
            dict(
                scheme=scheme,
                model=name,
                loans=int(in_pool.sum()),
                default_rate=risk[in_pool].mean(),
                mean_prediction=scored[(scheme, name)].to_numpy()[in_pool].mean(),
                ap=average_precision_score(risk[in_pool], scored[(scheme, name)].to_numpy()[in_pool]),
                auc=roc_auc_score(risk[in_pool], scored[(scheme, name)].to_numpy()[in_pool]),
                mean_quarterly_ap=quarters.loc[
                    quarters.quarter.isin(POOLED) & (quarters.scheme == scheme) & (quarters.model == name), "ap"
                ].mean(),
            )
            for scheme in SCHEMES
            for name in names
        ]
    )

    pd.set_option("display.width", 250)
    for name, table in [("quarters", quarters), ("pooled", pooled), ("bootstrap", differences)]:
        table.to_csv(args.output / f"{name}.csv", index=False)
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
