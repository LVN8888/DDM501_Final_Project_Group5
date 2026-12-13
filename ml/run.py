"""Run the Credit Risk Assessment Sample workflow from Kaggle or a local CSV."""

import argparse
from pathlib import Path

import joblib

from ml.data_cleaning import load_data
from ml.evaluate import evaluate, write_report
from ml.feature_engineering import INPUT_COLUMNS
from ml.train import train


def run(csv_path: Path | None, output: Path, jobs: int = 1, export_predictions: bool = False) -> dict:
    raw = load_data(csv_path)
    result = train(raw, jobs=jobs, output=output)
    calibrated = result["model"]
    report = evaluate(
        calibrated, result["metadata"], raw, output=output, jobs=jobs, export_predictions=export_predictions
    )
    write_report(report, output)
    threshold = report["threshold"]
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
