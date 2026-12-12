"""Run the Credit Risk Assessment Sample workflow from Kaggle or a local CSV."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.base import clone

from ml.sample.calibration import calibrate_model
from ml.sample.data_cleaning import TARGET, clean_data, load_data
from ml.sample.eda import write_eda
from ml.sample.evaluation import evaluate_holdout, plot_evaluation, risk_assessment
from ml.sample.explainability import explain_model
from ml.sample.feature_engineering import INPUT_COLUMNS
from ml.sample.model_build import build_models, compare_models
from ml.sample.split import split_data
from ml.sample.threshold import select_threshold
from ml.sample.tuning import tune_xgboost


def run(csv_path: Path | None, output: Path, jobs: int = 1, export_predictions: bool = False) -> dict:
    raw = load_data(csv_path)
    train, test = split_data(clean_data(raw))
    X_train, y_train = train[list(INPUT_COLUMNS)], train[TARGET]
    X_test, y_test = test[list(INPUT_COLUMNS)], test[TARGET]

    write_eda(raw, train, output / "eda")
    models = build_models()
    comparison = compare_models(models, X_train, y_train, jobs)
    search = tune_xgboost(models["XGBoost"], X_train, y_train, jobs)
    leading = comparison.iloc[0]
    name = leading["model"]
    selected = models[name]
    if search.best_score_ > leading["roc_auc"]:
        name, selected = "Tuned XGBoost", search.best_estimator_

    calibrated, oof_probabilities = calibrate_model(selected, X_train, y_train, jobs)
    threshold, sweep = select_threshold(y_train, oof_probabilities)
    fitted = clone(selected).fit(X_train, y_train)
    before = fitted.predict_proba(X_test)[:, 1]
    after = calibrated.predict_proba(X_test)[:, 1]
    report = {
        "selected_model": name,
        "train_rows": len(train),
        "holdout_rows": len(test),
        "xgboost_best_cv_roc_auc": search.best_score_,
        "xgboost_best_parameters": search.best_params_,
        "threshold": threshold,
        "holdout": evaluate_holdout(y_test, before, after, threshold),
    }

    comparison.to_csv(output / "model_comparison.csv", index=False)
    sweep.to_csv(output / "threshold_sweep.csv", index=False)
    explain_model(fitted, X_test, y_test, jobs).to_csv(output / "feature_importance.csv", index=False)
    plot_evaluation(y_test, before, after, output / "evaluation.png")
    assessment = risk_assessment(y_test, after, threshold)
    assessment["risk_category"].value_counts(sort=False).to_csv(output / "risk_distribution.csv", header=["customers"])
    if export_predictions:
        assessment.sort_index().to_csv(output / "credit_risk_assessment.csv", index=False)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    joblib.dump(
        {"model": calibrated, "threshold": threshold, "features": list(INPUT_COLUMNS)},
        output / "german_credit_risk_model.joblib",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use a local CSV instead of downloading it from Kaggle")
    parser.add_argument("--output", type=Path, default=Path("reports/sample"), help="Output directory")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel workers (-1 uses all CPUs)")
    parser.add_argument("--export-predictions", action="store_true", help="Save per-row holdout predictions")
    args = parser.parse_args()
    if args.jobs == 0:
        parser.error("--jobs must be nonzero")
    report = run(args.csv, args.output, args.jobs, args.export_predictions)
    print(f"Selected {report['selected_model']} at threshold {report['threshold']:.2f}")
    print(f"Wrote sample model and reports to {args.output}")


if __name__ == "__main__":
    main()
