"""Evaluate the selected model on the holdout and summarize calibrated risk."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import RocCurveDisplay

from ml.metrics import classification_metrics
from ml.sample.threshold import COST_FN, COST_FP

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
