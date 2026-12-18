"""Run all 12 steps of eda/Credit_Risk_Assessment.ipynb with python -m ml.run."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from ml import tracking
from ml.balancing import benchmark_one_class, compare_balancing
from ml.baseline import baseline
from ml.config import LOAN_INPUTS, OUTPUT, ROOT, WORKBOOK
from ml.data import inspect_workbook, load_loans
from ml.data_cleaning import audit_inputs
from ml.eda import explore
from ml.evaluate import evaluate
from ml.export import export_results
from ml.feature_engineering import check_features
from ml.model_build import compare_models
from ml.split import prepare_loans, split_loans
from ml.tuning import calibrate, tune


def run(workbook=WORKBOOK, output=OUTPUT, trials=25, export_predictions=False, tags=None):
    if trials < 1:
        raise ValueError("trials must be positive")
    if tracking.enabled():
        tracking.check_connection()
    output = Path(output).resolve()
    raw = load_loans(workbook)
    inspect_workbook(raw, output)
    train, holdout = split_loans(prepare_loans(raw))
    del raw
    X_train, y_train = train[LOAN_INPUTS], train["risk"].to_numpy()
    explore(X_train, y_train, output)
    cleaned = audit_inputs(X_train)
    cv = check_features(X_train, y_train)
    majority = baseline(X_train, y_train, cv)
    print(majority)
    with TemporaryDirectory(prefix="loan_cv_") as folder:
        pipelines, unweighted = compare_models(X_train, y_train, cv, joblib.Memory(folder, verbose=0))
        results = [majority, *compare_balancing(pipelines, unweighted, X_train, y_train, cv)]
        winner, comparison = tune(pipelines, results, X_train, y_train, cv, trials, output)
        # Anomaly scores are a benchmark only and cannot enter probability calibration.
        benchmark, folds = benchmark_one_class(X_train, y_train, cv)
        comparison = pd.concat([comparison, pd.DataFrame([benchmark])]).sort_values(
            "AP", ascending=False, ignore_index=True
        )
        original, model, thresholds, costs = calibrate(pipelines[winner["Model"]], X_train, y_train, cv, output)
    report, evaluation, assessment, worst, probabilities = evaluate(
        holdout, cleaned, original, model, winner, thresholds, output
    )
    tables = dict(model_comparison=comparison, evaluation=evaluation, validation_costs=costs, one_class_folds=folds)
    if export_predictions:
        tables.update(credit_risk_assessment=assessment, worst_errors=worst)
    export_results(output, model, report, X_train, holdout, probabilities, tables)
    if tracking.enabled():
        report["mlflow_run_id"] = tracking.log_training(
            output, report, comparison, model, train, holdout, trials=trials, workbook=workbook, tags=tags
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument(
        "--export-predictions", action="store_true", help="Include row-level assessments and worst errors"
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    tracking.load_env_file(ROOT / ".env")  # MLFLOW_TRACKING_* for the optional MLflow record
    report = run(**vars(args))
    print(f"Selected {report['selected_model']} at threshold {report['threshold']:.4f}. Results in {args.output}")
    if "mlflow_run_id" in report:
        print(f"MLflow run {report['mlflow_run_id']}, model registered as {tracking.REGISTERED_MODEL}")


if __name__ == "__main__":
    main()
