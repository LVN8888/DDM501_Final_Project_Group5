"""Fairness and explainability of the main pipeline's model (docs/responsible-ai.md).

1. Trains the model ml.run selects (same steps, same tuning) and the same configuration without `country`
   (every loan gets one constant country, so neither `country` nor `country_rating` carries information).
2. Scores both on the chronological test set at their Maximum F2 threshold and measures, per country and per
   rating: approval rate, disparate impact, recall, false positive rate, calibration and AUC, plus the decision
   mix after rule set RB-2.0.
3. Explains the model with exact SHAP values over the six business fields (the issue date is not used by the
   model), against a background of training loans.

Writes aggregates only (CSV and PNG) to --output; no loan row leaves memory. Takes about an hour with 25 trials.

    python -m experiments.responsible_ai [--trials 25] [--shap-rows 1000]
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ml.balancing import compare_balancing
from ml.baseline import baseline
from ml.config import LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.data import load_loans
from ml.data_cleaning import RATINGS
from ml.feature_engineering import check_features
from ml.model_build import compare_models
from ml.split import prepare_loans, split_loans
from ml.tuning import calibrate, tune

OUTPUT = ROOT / "docs" / "responsible-ai"
FIELDS = [
    "issued_amount",
    "initial_loan_duration",
    "initial_interest_rate",
    "combined_income",
    "country",
    "customer_risk_rating",
]
MIN_GROUP = 500  # groups below this size are reported but left out of the gap summary
MIN_CELL = 100  # rating x country cells below this size are blanked
# A made-up applicant (the API example), never a real loan.
EXAMPLE = dict(
    issued_amount=2500,
    initial_loan_duration=36,
    initial_interest_rate=0.18,
    combined_income=2500.0,
    country="Finland",
    customer_risk_rating="B",
)


def train_variants(workbook, trials, work):
    """The selected pipeline fitted with and without country; holdout probabilities and thresholds."""
    train, holdout = split_loans(prepare_loans(load_loans(workbook)))
    X_train, y_train = train[LOAN_INPUTS], train["risk"].to_numpy()
    X_test, y_test = holdout[LOAN_INPUTS], holdout["risk"].to_numpy()
    cv = check_features(X_train, y_train)
    majority = baseline(X_train, y_train, cv)
    with TemporaryDirectory(prefix="rai_cv_") as folder:
        pipelines, unweighted = compare_models(X_train, y_train, cv, joblib.Memory(folder, verbose=0))
        results = [majority, *compare_balancing(pipelines, unweighted, X_train, y_train, cv)]
        winner, _ = tune(pipelines, results, X_train, y_train, cv, trials, work)
        chosen = clone(pipelines[winner["Model"]]).set_params(memory=None)
    variants = {}
    for name, country in (("with country", None), ("without country", "ALL")):
        xtr = X_train if country is None else X_train.assign(country=country)
        xte = X_test if country is None else X_test.assign(country=country)
        _, model, thresholds, _ = calibrate(clone(chosen), xtr, y_train, cv, work)
        variants[name] = dict(model=model, threshold=thresholds["threshold"], prob=model.predict_proba(xte)[:, 1])
    return winner["Model"], X_train, X_test, y_test, variants


def group_rates(y, pred, prob):
    pos, neg = y == 1, y == 0
    both = pos.sum() >= 30 and neg.sum() >= 30
    return dict(
        loans=len(y),
        default_rate=y.mean(),
        mean_pd=prob.mean(),
        calibration_gap=prob.mean() - y.mean(),
        approval_rate=1 - pred.mean(),
        recall=pred[pos].mean() if pos.any() else np.nan,
        false_positive_rate=pred[neg].mean() if neg.any() else np.nan,
        precision=y[pred == 1].mean() if pred.any() else np.nan,
        auc=roc_auc_score(y, prob) if both else np.nan,
        ap=average_precision_score(y, prob) if both else np.nan,
    )


def fairness(X_test, y_test, variants):
    country = X_test["country"].astype("string").str.strip().str.title().fillna("Unknown").to_numpy()
    rating = X_test["customer_risk_rating"].astype("string").str.strip().str.upper().fillna("Unknown")
    refer = (
        (X_test["issued_amount"] > 10000)
        | (X_test["initial_loan_duration"] > 120)
        | rating.isin(["F", "G", "HR"])
        | X_test["combined_income"].isna()
    ).to_numpy()
    groups = {"country": country, "rating": rating.to_numpy()}
    overall, by_group, summary = [], [], []
    for name, v in variants.items():
        pred = (v["prob"] >= v["threshold"]).astype(int)
        overall.append(
            dict(
                variant=name,
                threshold=v["threshold"],
                brier=brier_score_loss(y_test, v["prob"]),
                **group_rates(y_test, pred, v["prob"]),
            )
        )
        decision = np.where(refer, "refer", np.where(pred == 1, "reject", "approve"))
        for attribute, g in groups.items():
            rows = []
            for level in sorted(set(g), key=lambda r: RATINGS.index(r) if r in RATINGS else r):
                m = g == level
                mix = pd.Series(decision[m]).value_counts(normalize=True)
                rows.append(
                    dict(
                        variant=name,
                        attribute=attribute,
                        group=level,
                        **group_rates(y_test[m], pred[m], v["prob"][m]),
                        **{f"policy_{k}": mix.get(k, 0.0) for k in ("approve", "refer", "reject")},
                    )
                )
            by_group += rows
            big = pd.DataFrame(rows).query("loans >= @MIN_GROUP")
            summary.append(
                dict(
                    variant=name,
                    attribute=attribute,
                    groups=len(big),
                    approval_min=big.approval_rate.min(),
                    approval_max=big.approval_rate.max(),
                    disparate_impact=big.approval_rate.min() / big.approval_rate.max(),
                    recall_gap=big.recall.max() - big.recall.min(),
                    fpr_gap=big.false_positive_rate.max() - big.false_positive_rate.min(),
                    max_abs_calibration_gap=big.calibration_gap.abs().max(),
                )
            )
    frame = pd.DataFrame({"country": country, "rating": rating.to_numpy(), "default": y_test})
    cells = frame.pivot_table(index="rating", columns="country", values="default", aggfunc=["mean", "size"])
    within = cells["mean"].where(cells["size"] >= MIN_CELL).reindex([r for r in RATINGS if r in cells.index])
    profile = (
        X_test.assign(country=country, default=y_test)
        .groupby("country")
        .agg(
            loans=("default", "size"),
            default_rate=("default", "mean"),
            median_rate=("initial_interest_rate", "median"),
            median_amount=("issued_amount", "median"),
            median_income=("combined_income", "median"),
        )
    )
    return pd.DataFrame(overall), pd.DataFrame(by_group), pd.DataFrame(summary), within, profile


def _text(values):
    """Category values as stripped strings; a missing one as "Unknown", which ml cleaning reads as missing."""
    return values.astype("string").str.strip().fillna("Unknown").astype(str)


class FieldModel:
    """The model as a function of the six business fields coded as numbers, for the SHAP masker."""

    def __init__(self, model, frames):
        self.model = model
        self.levels = {
            c: sorted(set().union(*(_text(f[c]) for f in frames))) for c in ("country", "customer_risk_rating")
        }

    def encode(self, df):
        z = df[FIELDS[:4]].astype(float).to_numpy()
        codes = [
            _text(df[c]).map({k: i for i, k in enumerate(self.levels[c])}).to_numpy(float)
            for c in ("country", "customer_risk_rating")
        ]
        return np.column_stack([z, *codes])

    def __call__(self, z):
        df = pd.DataFrame(z[:, :4], columns=FIELDS[:4])
        df["country"] = [self.levels["country"][int(i)] for i in z[:, 4]]
        df["customer_risk_rating"] = [self.levels["customer_risk_rating"][int(i)] for i in z[:, 5]]
        df.insert(0, "loan_issued_at", pd.Timestamp("2025-01-01"))  # not used by the model
        return self.model.predict_proba(df)[:, 1]


def explain(model, X_train, X_test, rows, output):
    import shap

    rng = np.random.default_rng(SEED)
    example = pd.DataFrame([EXAMPLE])
    f = FieldModel(model, [X_train, X_test, example])
    background = f.encode(X_train.iloc[rng.choice(len(X_train), 100, replace=False)])
    sample = X_test.iloc[rng.choice(len(X_test), min(rows, len(X_test)), replace=False)].reset_index(drop=True)
    explainer = shap.ExactExplainer(f, shap.maskers.Independent(background, max_samples=len(background)))
    values = explainer(f.encode(sample)).values

    importance = pd.DataFrame(
        {"field": FIELDS, "mean_abs_shap": np.abs(values).mean(0), "mean_shap": values.mean(0)}
    ).sort_values("mean_abs_shap", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    ax.barh(importance.field[::-1], 100 * importance.mean_abs_shap[::-1], color="#167b78")
    ax.set_xlabel("Mean |SHAP| (percentage points of probability of default)")
    fig.savefig(output / "shap_importance.png", dpi=160)
    plt.close(fig)

    bands = []
    for j, field in enumerate(FIELDS):
        if j < 4:
            band = pd.qcut(sample[field], 5, duplicates="drop").astype(str).where(sample[field].notna(), "missing")
        else:
            band = _text(sample[field])
        for level, index in band.groupby(band).groups.items():
            if len(index) >= 30:
                bands.append(dict(field=field, band=level, loans=len(index), mean_shap=values[index, j].mean()))

    result = explainer(f.encode(example))
    case = pd.DataFrame({"field": FIELDS, "value": example.iloc[0].tolist(), "shap": result.values[0]})
    case.loc[len(case)] = ["base (background average)", None, float(np.ravel(result.base_values)[0])]
    case.loc[len(case)] = ["probability", None, float(f(f.encode(example))[0])]
    return importance, pd.DataFrame(bands), case


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--shap-rows", type=int, default=1000)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="rai_work_") as work:  # tuning and calibration figures, not kept
        selected, X_train, X_test, y_test, variants = train_variants(args.workbook, args.trials, Path(work))
    overall, by_group, summary, within, profile = fairness(X_test, y_test, variants)
    importance, bands, case = explain(variants["with country"]["model"], X_train, X_test, args.shap_rows, output)
    tables = dict(
        overall=overall,
        fairness_by_group=by_group,
        fairness_summary=summary,
        shap_importance=importance,
        shap_by_band=bands,
        shap_example=case,
    )
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    within.to_csv(output / "default_rate_by_rating_and_country.csv")
    profile.to_csv(output / "country_profile.csv")

    pd.options.display.width = 200
    print(f"Selected model: {selected}")
    for name, table in [*tables.items(), ("within", within), ("profile", profile)]:
        print(f"\n== {name} ==\n{table.round(4).to_string()}")


if __name__ == "__main__":
    main()
