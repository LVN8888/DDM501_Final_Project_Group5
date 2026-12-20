"""Step 12 · Interpret, save and monitor the model."""

from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss

from app.rules import RULE_SET_FILE, RuleSet
from ml.config import CATEGORICAL, LOAN_INPUTS, LOAN_TARGET, NUMERIC, SEED
from ml.data import save_plot
from ml.data_cleaning import clean
from ml.policy import apply_policy


def importance(calibrated_model, X_test, y_test, output):
    features = LOAN_INPUTS
    sample = np.random.default_rng(SEED).choice(len(y_test), min(len(y_test), 10_000), replace=False)
    imp = permutation_importance(
        calibrated_model,
        X_test.iloc[sample],
        y_test[sample],
        scoring="average_precision",
        n_repeats=5,
        random_state=SEED,
    )
    feature_importance = pd.DataFrame(
        {"feature": features, "importance": imp.importances_mean, "sd": imp.importances_std}
    ).sort_values("importance")
    print(feature_importance)
    plt.barh(
        feature_importance["feature"].to_list(),
        feature_importance["importance"].to_numpy(),
        xerr=feature_importance["sd"].to_numpy(),
        color="#167b78",
    )
    plt.xlabel("Mean decrease in average precision")
    plt.tight_layout()
    save_plot(output, "importance")
    return feature_importance


def input_profile(raw):
    x = clean(raw)
    summary = x[NUMERIC].describe().T
    summary["missing_fraction"] = x[NUMERIC].isna().mean()
    mix = pd.concat(
        {c: x[c].fillna("Unknown").value_counts(normalize=True) for c in CATEGORICAL}, names=["field", "category"]
    )
    return summary, mix.rename("fraction")


def monitor_month(raw, actual, calibrated_model, test_ap):
    summary, mix = input_profile(raw)
    print(summary, mix.to_frame())
    if len(np.unique(actual)) < 2:
        raise ValueError("Both outcomes are needed to assess monthly ranking.")
    prob = calibrated_model.predict_proba(raw)[:, 1]
    ap = average_precision_score(actual, prob)
    return dict(
        ap=ap,
        review_retraining=bool(ap < 0.95 * test_ap),
        observed=np.mean(actual),
        predicted=prob.mean(),
        brier=brier_score_loss(actual, prob),
    )


def serving_levels(X_train):
    """The categorical values seen in training, as written in the data; the API accepts only these."""
    return {c: sorted(X_train[c].dropna().astype(str).str.strip().unique().tolist()) for c in CATEGORICAL}


def monitoring_baseline(X_train, probabilities, cost_threshold):
    """What the API compares live requests with: raw numeric inputs and the holdout approval rate."""
    return dict(
        numeric_features={c: dict(mean=float(X_train[c].mean()), stddev=float(X_train[c].std())) for c in NUMERIC},
        approval_rate=float(np.mean(np.asarray(probabilities) < cost_threshold)),
    )


def export_results(output, model, report, X_train, holdout, probabilities, tables, rules, country_loans):
    X_test = holdout[LOAN_INPUTS]
    tables["feature_importance"] = importance(model, X_test, holdout["risk"].to_numpy(), output)
    summary, mix = input_profile(X_train)
    summary.to_csv(output / "training_numeric.csv")
    mix.to_csv(output / "training_categories.csv")
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    packages = ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "scipy", "xgboost", "joblib", "matplotlib"]
    packages.append("pydantic")
    (output / "rule_set.json").write_text(rules.model_dump_json(indent=2), encoding="utf-8")
    (output / "requirements.txt").write_text("\n".join(f"{pkg}=={version(pkg)}" for pkg in packages))
    path = output / "investor_credit_risk.joblib"
    joblib.dump(
        dict(
            model=model,
            rule_set=rules.model_dump(),
            previous_threshold=report["previous_threshold"],
            f1_threshold=report["f1_threshold"],
            f2_threshold=report["f2_threshold"],
            target_recall=report["target_recall"],
            recall_floor=report["recall_floor"],
            threshold=report["threshold"],
            cost_threshold=report["cost_threshold"],
            reference_ap=report["reference_ap"],
            features=LOAN_INPUTS,
            target=LOAN_TARGET,
            name=report["selected_model"],
            levels=serving_levels(X_train),
            country_loans=country_loans,  # THIN_COUNTRY in the API
            monitoring=monitoring_baseline(X_train, probabilities, report["cost_threshold"]),
        ),
        path,
    )
    restored = joblib.load(path)
    sample = X_test.head()
    scores = restored["model"].predict_proba(sample)[:, 1]
    np.testing.assert_allclose(scores, probabilities[:5])
    pd.testing.assert_frame_equal(
        apply_policy(
            sample,
            scores,
            restored["threshold"],
            RuleSet.model_validate(restored["rule_set"]),
            restored["country_loans"],
        ),
        apply_policy(sample, probabilities[:5], report["threshold"], rules, country_loans),
    )
    # Explicit file list keeps previous row-level exports out of subsequent archives.
    with ZipFile(output.parent / (output.name + ".zip"), "w", ZIP_DEFLATED) as archive:
        for name in [*tables, "training_numeric", "training_categories"]:
            archive.write(output / f"{name}.csv", f"{name}.csv")
        archive.write(path, path.name)
        archive.write(output / "requirements.txt", "requirements.txt")
        archive.write(output / "rule_set.json", "rule_set.json")
        archive.write(RULE_SET_FILE.with_name("__init__.py"), "app/rules/__init__.py")
        for module in [
            "policy",
            "__init__",
            "config",
            "data",
            "split",
            "data_cleaning",
            "feature_engineering",
            "baseline",
            "tuning",
        ]:
            archive.write(Path(__file__).with_name(module + ".py"), f"ml/{module}.py")
