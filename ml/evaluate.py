"""Evaluate the model in models/ on the held-out test split.  `make evaluate`; CI runs it after `make pull-model`.

1. Re-create the training split with the seed recorded in metadata.json and check that the test rows
   are exactly the ones held out at training time (sha256 fingerprint).
2. Score the test rows once with the saved threshold: ROC-AUC, recall on bad, business cost,
   and the cost of the trivial policies (approve everyone / reject everyone).
3. Gates (exit code 1 if any fails, so CI blocks the release):
     quality   test ROC-AUC >= 0.70, test recall(bad) >= 0.60, test cost below the trivial policy
     fairness  out-of-fold gaps recorded by ml.train: sex (rows where it is known) and age group.
               The test groups are too small to gate on, so
               test fairness is reported with 95% intervals but not gated.
4. Write reports/evaluation.json and reports/evaluation.md (also shown in the CI job summary).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import RocCurveDisplay

from ml import data_cleaning
from ml.config import FAIRNESS_EXCLUDE_GROUPS, MODELS_DIR, REPORTS_DIR, SENSITIVE, TARGET, Settings
from ml.data import add_sensitive_attributes, encode_target, fingerprint, load_german_credit, split
from ml.explainability import explain_model
from ml.metrics import baseline_costs, classification_metrics, group_fairness
from ml.split import split_data
from ml.threshold import COST_FN, COST_FP
from ml.train import METADATA_FILE, MODEL_FILE

RISK_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]


def evaluate_holdout(y: pd.Series, uncalibrated, calibrated, threshold: float) -> dict:
    report = {
        "uncalibrated": classification_metrics(y, uncalibrated, 0.5, COST_FN, COST_FP),
        "calibrated": classification_metrics(y, calibrated, threshold, COST_FN, COST_FP),
    }
    for metrics in report.values():
        metrics["accuracy"] = (metrics["tn"] + metrics["tp"]) / metrics["rows"]
        metrics["gini"] = 2 * metrics["roc_auc"] - 1
    return report


def risk_assessment(y: pd.Series, probabilities, threshold: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "actual_risk": y,
            "predicted_risk": (probabilities >= threshold).astype(int),
            "risk_probability": probabilities,
            "risk_category": pd.cut(
                probabilities,
                bins=[0, 0.10, 0.25, 0.50, 0.75, 1],
                labels=RISK_LABELS,
                include_lowest=True,
            ),
        }
    )


def plot_evaluation(y: pd.Series, uncalibrated, calibrated, output: Path) -> None:
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    roc, calibration = figure.subplots(1, 2)
    for name, proba in (("Before calibration", uncalibrated), ("Calibrated", calibrated)):
        RocCurveDisplay.from_predictions(y, proba, name=name, ax=roc)
        CalibrationDisplay.from_predictions(y, proba, n_bins=5, name=name, ax=calibration)
    roc.set_title("Holdout ROC")
    calibration.set_title("Holdout calibration")
    figure.savefig(output, dpi=140)


class EvaluationError(RuntimeError):
    """The model cannot be evaluated (missing files, different test rows)."""


def evaluate(
    model, metadata: dict, df: pd.DataFrame, settings: Settings | None = None,
    *, output: Path | None = None, jobs: int = 1, export_predictions: bool = False,
) -> dict:
    settings = settings or Settings()
    trained = metadata["settings"]
    notebook = metadata["data"]["source"] == data_cleaning.KAGGLE_DATASET
    if notebook:
        train_df, test_df = split_data(data_cleaning.prepare_data(df))
        digest = data_cleaning.fingerprint(test_df)
        y_test = test_df[data_cleaning.TARGET]
    else:
        split_settings = Settings(seed=trained["seed"], test_size=trained["test_size"])
        _, test_df = split(add_sensitive_attributes(df), split_settings)
        digest = fingerprint(test_df)
        y_test = encode_target(test_df[TARGET])
    if digest != metadata["data"]["test_fingerprint"]:
        raise EvaluationError("the test rows differ from the ones held out at training time (data or split changed)")

    inputs = metadata["features"]["input_columns"]
    X_test = test_df[inputs]
    proba = model.predict_proba(X_test)[:, 1]
    threshold = metadata["decision"]["threshold"]
    cost_fn, cost_fp = metadata["decision"]["cost_false_negative"], metadata["decision"]["cost_false_positive"]
    details = {}
    if notebook:
        # Refit the uncalibrated comparison on training rows only, as in the notebook.
        fitted = clone(model.estimator).fit(train_df[inputs], train_df[data_cleaning.TARGET])
        before = fitted.predict_proba(X_test)[:, 1]
        holdout = evaluate_holdout(y_test, before, proba, threshold)
        test = holdout["calibrated"]
        details = {
            "selected_model": metadata["model"]["type"],
            "train_rows": len(train_df),
            "holdout_rows": len(test_df),
            "xgboost_best_cv_roc_auc": metadata["xgboost_best_cv_roc_auc"],
            "xgboost_best_parameters": metadata["xgboost_best_parameters"],
            "threshold": threshold,
            "holdout": holdout,
        }
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            importance = explain_model(fitted, X_test, y_test, jobs)
            importance.to_csv(output / "feature_importance.csv", index=False)
            plot_evaluation(y_test, before, proba, output / "evaluation.png")
            assessment = risk_assessment(y_test, proba, threshold)
            counts = assessment["risk_category"].value_counts(sort=False)
            counts.to_csv(output / "risk_distribution.csv", header=["customers"])
            if export_predictions:
                assessment.sort_index().to_csv(output / "credit_risk_assessment.csv", index=False)
    else:
        test = classification_metrics(y_test, proba, threshold, cost_fn, cost_fp)
    trivial = baseline_costs(y_test, cost_fn, cost_fp)
    y_pred = (proba >= threshold).astype(int)
    test_fairness = {
        col: group_fairness(y_test, y_pred, test_df[col], FAIRNESS_EXCLUDE_GROUPS.get(col)) for col in SENSITIVE
    }

    gates = [
        gate("test ROC-AUC", test["roc_auc"], ">=", settings.min_roc_auc),
        gate("test recall on bad", test["recall_bad"], ">=", settings.min_recall_bad),
        gate("test cost per applicant vs best trivial policy", test["business_cost"], "<", trivial["to_beat"]),
    ]
    for col, limits in settings.fairness_gates.items():
        oof = metadata["cv"]["fairness"][col]
        gates.append(
            gate(f"OOF demographic parity difference, {col}", oof["demographic_parity_difference"], "<=",
                 limits["max_demographic_parity_difference"])
        )
        gates.append(
            gate(f"OOF equalized odds difference, {col}", oof["equalized_odds_difference"], "<=",
                 limits["max_equalized_odds_difference"])
        )

    return {
        "model_version": metadata["model_version"],
        **details,
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "passed": all(g["passed"] for g in gates),
        "gates": gates,
        "test": test,
        "trivial_policies": trivial,
        "fairness_test": test_fairness,
        "fairness_oof": metadata["cv"]["fairness"],
        "cv": {k: metadata["cv"][k] for k in ("fold_roc_auc_mean", "fold_roc_auc_std", "oof")},
    }


def gate(name: str, value: float, op: str, limit: float) -> dict:
    passed = {">=": value >= limit, "<=": value <= limit, "<": value < limit}[op]
    return {"name": name, "value": float(value), "rule": f"{op} {limit:g}", "passed": bool(passed)}


def to_markdown(report: dict) -> str:
    test, trivial = report["test"], report["trivial_policies"]
    lines = [
        f"## Model evaluation: `{report['model_version']}` {'PASSED' if report['passed'] else 'FAILED'}",
        "",
        "| Gate | Value | Rule | Result |",
        "|---|---|---|---|",
        *[f"| {g['name']} | {g['value']:.3f} | {g['rule']} | {'pass' if g['passed'] else '**FAIL**'} |"
          for g in report["gates"]],
        "",
        f"Test split: {test['rows']} applicants, threshold {test['threshold']:.2f}. "
        f"ROC-AUC {test['roc_auc']:.3f}, PR-AUC {test['pr_auc']:.3f}, recall(bad) {test['recall_bad']:.2f}, "
        f"precision(bad) {test['precision_bad']:.2f}, approval rate {test['approval_rate']:.2f}.",
        f"Cost per applicant {test['business_cost']:.3f}; approve everyone {trivial['approve_all']:.3f}, "
        f"reject everyone {trivial['reject_all']:.3f}.",
        "",
        "| Attribute | Group | Rows (test) | Approval rate (test, 95% CI) | Compared |",
        "|---|---|---|---|---|",
    ]
    for col, fair in report["fairness_test"].items():
        for group, row in fair["groups"].items():
            low, high = row["approval_rate_ci95"]
            lines.append(
                f"| {col} | {group} | {row['rows']} | {row['approval_rate']:.2f} ({low:.2f}-{high:.2f}) "
                f"| {'yes' if row['compared'] else 'no'} |"
            )
    return "\n".join(lines) + "\n"


def write_report(report: dict, reports_dir: Path = REPORTS_DIR) -> list[Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = reports_dir / "evaluation.json", reports_dir / "evaluation.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = to_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(markdown)
    return [json_path, md_path]


def load_model(models_dir: Path = MODELS_DIR):
    model_path, metadata_path = models_dir / MODEL_FILE, models_dir / METADATA_FILE
    missing = [p.name for p in (model_path, metadata_path) if not p.exists()]
    if missing:
        raise EvaluationError(f"missing {', '.join(missing)} in models/: run `make pull-model` or `make train`")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest_path = models_dir / "manifest.json"
    if manifest_path.exists():
        registered = json.loads(manifest_path.read_text(encoding="utf-8"))["model_version"]
        if registered != metadata["model_version"]:  # e.g. a fresh local run, not pushed yet
            print(
                f"note: evaluating {metadata['model_version']} from models/, not the registered {registered}"
                " (`make pull-model` fetches the registered one)",
                file=sys.stderr,
            )
    return joblib.load(model_path), metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--export-predictions", action="store_true")
    args = parser.parse_args()
    try:
        model, metadata = load_model()
        if metadata["data"]["source"] == data_cleaning.KAGGLE_DATASET:
            data = data_cleaning.load_data(args.csv)
        else:
            data = load_german_credit()
        report = evaluate(
            model, metadata, data, output=REPORTS_DIR, jobs=args.jobs, export_predictions=args.export_predictions
        )
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in write_report(report):
        print(f"wrote {path.relative_to(REPORTS_DIR.parent).as_posix()}")
    print(to_markdown(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
