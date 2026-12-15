"""Step 11 · Evaluate the newest 20% of loans."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import LABELS, LOAN_INPUTS
from ml.data import save_plot
from ml.data_cleaning import RATINGS, clean


def load_model(output):
    path = output / "investor_credit_risk.joblib"
    bundle = joblib.load(path)
    model = bundle.pop("model")
    return model, {**bundle, "model": {"file": path.name}}


def evaluate(holdout, cleaned, best_model, calibrated_model, winner, f1_threshold, optimal_threshold, output):
    best_name = winner["Model"]
    features = LOAN_INPUTS
    labels = LABELS
    X_test = holdout[features].copy()
    y_test = holdout["risk"].to_numpy()
    y_prob = best_model.predict_proba(X_test)[:, 1]
    calibrated_prob = calibrated_model.predict_proba(X_test)[:, 1]
    y_pred = (calibrated_prob >= f1_threshold).astype(int)
    final_pred = (calibrated_prob >= optimal_threshold).astype(int)
    print(classification_report(y_test, y_pred, target_names=labels, zero_division=0))

    def metrics(stage, prob, pred):
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        return dict(
            stage=stage,
            rows=len(y_test),
            accuracy=accuracy_score(y_test, pred),
            precision=precision_score(y_test, pred, zero_division=0),
            recall=recall_score(y_test, pred),
            f1=f1_score(y_test, pred),
            ap=average_precision_score(y_test, prob),
            auc=roc_auc_score(y_test, prob),
            brier=brier_score_loss(y_test, prob),
            false_negatives=int(fn),
            false_positives=int(fp),
            cost=int(5 * fn + fp),
        )

    evaluation = pd.DataFrame(
        [
            metrics("Majority", np.zeros(len(y_test)), np.zeros(len(y_test))),
            metrics("Original 0.50", y_prob, y_prob >= 0.5),
            metrics("Calibrated 0.50", calibrated_prob, calibrated_prob >= 0.5),
            metrics("Calibrated F1", calibrated_prob, y_pred),
            metrics("Calibrated cost", calibrated_prob, final_pred),
        ]
    )
    print(evaluation)
    test_ap = average_precision_score(y_test, calibrated_prob)
    gap = test_ap - winner["AP"]
    print(f"Test AP minus CV AP {gap:+.4f}", "Review generalization" if gap < -0.03 else "")
    print(f"Mean predicted {calibrated_prob.mean():.2%}, observed {y_test.mean():.2%}")
    clean_test = clean(X_test)
    rating = clean_test.customer_risk_rating.fillna(cleaned.customer_risk_rating.mode().iloc[0])
    rate = clean_test.initial_interest_rate.fillna(cleaned.initial_interest_rate.median())
    for name, score in [("Rating", rating.map(dict(zip(RATINGS, range(len(RATINGS)), strict=True)))), ("Rate", rate)]:
        print(name, "ROC-AUC", roc_auc_score(y_test, score), "AP", average_precision_score(y_test, score))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=labels, cmap="Blues")
    save_plot(output, "confusion")
    PrecisionRecallDisplay.from_predictions(y_test, calibrated_prob, name=best_name)
    plt.axhline(y_test.mean(), ls="--", color="gray")
    save_plot(output, "precision_recall")
    RocCurveDisplay.from_predictions(y_test, calibrated_prob, name=best_name)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    save_plot(output, "roc")
    fig, ax = plt.subplots()
    for name, probs in [("Original", y_prob), ("Calibrated", calibrated_prob)]:
        CalibrationDisplay.from_predictions(y_test, probs, n_bins=10, strategy="quantile", name=name, ax=ax)
    save_plot(output, "calibration")
    credit_assessment = (
        holdout[["excel_row", *features, "risk"]]
        .rename(columns={"risk": "actual_risk"})
        .assign(risk_probability=calibrated_prob, predicted_risk=y_pred, cost_prediction=final_pred)
        .sort_values(["risk_probability", "excel_row"], ignore_index=True)
    )
    credit_assessment["decile"] = 1 + np.arange(len(credit_assessment)) * 10 // len(credit_assessment)
    credit_assessment["error"] = (credit_assessment["actual_risk"] - credit_assessment["risk_probability"]).abs()

    def summarize_risk(group):
        return credit_assessment.groupby(group, observed=True, as_index=False).agg(
            loans=("actual_risk", "size"), predicted=("risk_probability", "mean"), observed=("actual_risk", "mean")
        )

    print(summarize_risk("decile"))
    mistakes = credit_assessment["actual_risk"] != credit_assessment["predicted_risk"]
    worst = credit_assessment.loc[mistakes].nlargest(20, "error")

    bands = ["Very Low", "Low", "Medium", "High", "Very High"]
    credit_assessment["risk_category"] = pd.cut(
        credit_assessment["risk_probability"], bins=[0, 0.10, 0.25, 0.50, 0.75, 1], labels=bands, include_lowest=True
    )
    print(summarize_risk("risk_category"))
    report = dict(
        selected_model=best_name,
        threshold=f1_threshold,
        cost_threshold=optimal_threshold,
        reference_ap=test_ap,
        predicted=float(calibrated_prob.mean()),
        stages=evaluation.set_index("stage").rename(index={"Calibrated F1": "F1"}).to_dict("index"),
    )
    return report, evaluation, credit_assessment, worst, calibrated_prob
