"""Run all 12 steps of eda/Credit_Risk_Assessment.ipynb with python -m ml.investor.run."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib.pyplot as plt

from .balancing import compare_balancing
from .baseline import baseline
from .config import LOAN_INPUTS, OUTPUT, WORKBOOK
from .data import inspect_workbook, load_loans
from .data_cleaning import audit_inputs
from .eda import explore
from .evaluate import compare_holdout, evaluate
from .export import export_results
from .feature_engineering import check_features
from .model_build import CATBOOST, compare_models
from .split import prepare_loans, split_loans
from .tuning import calibrate, tune


def run(workbook=WORKBOOK, output=OUTPUT, trials=25, export_predictions=False):
    if trials < 1:
        raise ValueError("trials must be positive")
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
        winner, comparison = tune(
            pipelines, results, X_train, y_train, cv, trials, output, primary_model=CATBOOST
        )
        selected = winner["Model"]
        fitted = {
            name: calibrate(pipelines[name], X_train, y_train, cv, use_sigmoid=name != CATBOOST)
            for name in dict.fromkeys(["Logistic", CATBOOST, selected])
        }
    original, model, threshold, cost_threshold, costs = fitted[selected]
    report, evaluation, assessment, worst, probabilities = evaluate(
        holdout,
        cleaned,
        original,
        model,
        winner,
        threshold,
        cost_threshold,
        output,
        use_sigmoid=selected != CATBOOST,
    )
    holdout_comparison = compare_holdout(
        holdout,
        {
            "Logistic": (fitted["Logistic"][1], "sigmoid", fitted["Logistic"][3]),
            CATBOOST: (fitted[CATBOOST][1], "raw", fitted[CATBOOST][3]),
        },
        output,
    )
    print(holdout_comparison.to_string(index=False))
    tables = dict(
        model_comparison=comparison,
        evaluation=evaluation,
        validation_costs=costs,
        catboost_vs_logistic=holdout_comparison,
    )
    if export_predictions:
        tables.update(credit_risk_assessment=assessment, worst_errors=worst)
    export_results(output, model, report, X_train, holdout, probabilities, tables)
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
    if not args.workbook.is_file():
        parser.error(f"Investor workbook not found at {args.workbook}. Pass its path with --workbook.")
    plt.switch_backend("Agg")
    report = run(**vars(args))
    print(
        f"Primary model {report['selected_model']} ({report['selection_policy']}). "
        f"F1 threshold {report['threshold']:.4f}, review threshold at 5:1 cost "
        f"{report['cost_threshold']:.4f}. Results in {args.output}"
    )


if __name__ == "__main__":
    main()
