"""Run all 12 steps of eda/Credit_Risk_Assessment.ipynb with python -m ml.investor.run."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib.pyplot as plt

from .backtest import backtest
from .balancing import compare_balancing
from .baseline import baseline
from .config import LOAN_INPUTS, OUTPUT, REVIEW_MODEL_DIR, REVIEW_OUTPUT, WORKBOOK
from .data import inspect_workbook, load_loans
from .data_cleaning import audit_inputs
from .eda import explore
from .evaluate import compare_holdout, evaluate
from .export import export_results
from .feature_engineering import check_features
from .model_build import CATBOOST, compare_models
from .review import run_review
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
    parser.add_argument("--output", type=Path, help="Directory for training, backtest or review results")
    parser.add_argument("--trials", type=int, default=25)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--backtest", action="store_true", help="Report CatBoost AP and recall using only mature PD12 training labels"
    )
    mode.add_argument("--review-batch", type=Path, help="Rank an Investor CSV or XLSX batch and export its top 10%")
    parser.add_argument(
        "--review-model-dir", type=Path, default=REVIEW_MODEL_DIR, help="Override the review bundle directory"
    )
    parser.add_argument(
        "--export-predictions", action="store_true", help="Include row-level assessments and worst errors"
    )
    args = parser.parse_args()
    if args.review_batch is not None:
        try:
            target, count, selected = run_review(args.review_batch, args.output or REVIEW_OUTPUT, args.review_model_dir)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        print(f"Selected {selected:,} of {count:,} loans for review. Queue written to {target}.")
        return
    output = args.output or OUTPUT
    if not args.workbook.is_file():
        parser.error(f"Investor workbook not found at {args.workbook}. Pass its path with --workbook.")
    if args.backtest:
        train, _ = split_loans(prepare_loans(load_loans(args.workbook)))
        try:
            folds, summary = backtest(train, output)
        except ValueError as exc:
            parser.error(str(exc))
        print(folds[["fold", "status", "train_rows", "validation_rows"]].to_string(index=False))
        print(summary.to_string(index=False))
        return
    plt.switch_backend("Agg")
    report = run(args.workbook, output, args.trials, args.export_predictions)
    print(
        f"Primary model {report['selected_model']} ({report['selection_policy']}). "
        f"F1 threshold {report['threshold']:.4f}, review threshold at 5:1 cost "
        f"{report['cost_threshold']:.4f}. Results in {output}"
    )


if __name__ == "__main__":
    main()
