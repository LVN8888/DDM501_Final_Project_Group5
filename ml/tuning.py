"""Step 10 · Tune and select the model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from ml.baseline import SCORING, evaluate_cv
from ml.config import MARGIN, RECALL_FLOOR, SEED, TARGET_RECALL
from ml.data import save_plot
from ml.feature_engineering import candidate


def log_odds(x, model):
    p = np.clip(model.predict_proba(x)[:, 1], 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


class IsotonicCalibratedModel(ClassifierMixin, BaseEstimator):
    """Pickle-safe wrapper pairing a fitted classifier with an isotonic calibrator.

    It is already fitted when built; subclassing the sklearn bases and defining `fit`, `classes_` and
    `__sklearn_is_fitted__` lets `FrozenEstimator` and `FixedThresholdClassifier` accept it.
    """

    def __init__(self, model, calibrator):
        self.model = model
        self.calibrator = calibrator

    def fit(self, x, y):
        raise NotImplementedError("IsotonicCalibratedModel wraps already-fitted estimators.")

    def __sklearn_is_fitted__(self):
        return True

    @property
    def classes_(self):
        return self.model.classes_

    def predict_proba(self, x):
        raw_p = np.clip(self.model.predict_proba(x)[:, 1], 1e-7, 1 - 1e-7)
        cal_p = np.clip(self.calibrator.predict(raw_p), 0.0, 1.0)
        return np.column_stack([1.0 - cal_p, cal_p])

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


def tune(pipelines, results, X_train, y_train, cv, trials, output):
    space = {
        "model__max_depth": [2, 3],
        "model__min_child_weight": [10, 20, 50, 100],
        "model__n_estimators": [120, 180, 250],
        "model__learning_rate": [0.03, 0.05, 0.08],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__reg_lambda": [1.0, 3.0, 10.0],
    }
    print("Tuning XGBoost (shallow regularized grid)")
    search = RandomizedSearchCV(
        pipelines["XGBoost"],
        space,
        n_iter=trials,
        scoring=SCORING,
        random_state=SEED,
        cv=cv,
        refit=False,
        error_score="raise",
        verbose=1,
    )
    search.fit(X_train, y_train)
    scores = search.cv_results_
    i = int(np.argmax(scores["mean_test_ap"]))
    best_xgb_params = scores["params"][i]
    print("Best XGBoost params:", best_xgb_params)
    pipelines["Tuned XGBoost"] = clone(pipelines["XGBoost"]).set_params(**best_xgb_params)
    tuned_xgb_row = evaluate_cv("Tuned XGBoost", pipelines["Tuned XGBoost"], X_train, y_train, cv)

    tuned_xgb_est = clone(
        XGBClassifier(
            n_jobs=2,
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            min_child_weight=20,
            eval_metric="logloss",
            random_state=SEED,
        )
    ).set_params(**{k.replace("model__", ""): v for k, v in best_xgb_params.items()})
    pipelines["Tuned Soft Voting"] = candidate(
        VotingClassifier(
            estimators=[
                ("logistic", LogisticRegression(max_iter=1000, C=0.5, random_state=SEED)),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=200, max_depth=6, min_samples_leaf=50, random_state=SEED, n_jobs=2
                    ),
                ),
                ("xgb", tuned_xgb_est),
            ],
            voting="soft",
            weights=[1, 1, 2],
        ),
        cache=pipelines["XGBoost"].memory,
    )
    tuned_sv_row = evaluate_cv("Tuned Soft Voting", pipelines["Tuned Soft Voting"], X_train, y_train, cv)

    comparison = results + [tuned_xgb_row, tuned_sv_row]
    results_df = pd.DataFrame(comparison).sort_values("AP", ascending=False, ignore_index=True)
    print(results_df)
    if results_df["AP"].max() < results[0]["AP"] + MARGIN:
        raise ValueError("No model clears the baseline improvement criterion.")
    winner = results_df.iloc[0].to_dict()
    best_name = winner["Model"]
    print("Selected", best_name)
    plt.barh(
        results_df["Model"].to_list(),
        results_df["AP"].to_numpy(),
        xerr=results_df["Fold SD"].to_numpy(),
        color="#167b78",
    )
    plt.xlim(0, results_df["AP"].max() * 1.4)
    plt.xlabel("Mean validation average precision ± one standard deviation")
    plt.tight_layout()
    save_plot(output, "comparison")
    return winner, results_df


def select_thresholds(y_val, validation_prob, output):
    """Choose all operating points on the last validation block."""
    if len(np.unique(y_val)) < 2:
        raise ValueError("Both outcomes are needed to tune the thresholds.")
    pr, rec, cutoffs = precision_recall_curve(y_val, validation_prob)
    f1 = 2 * pr[:-1] * rec[:-1] / np.maximum(pr[:-1] + rec[:-1], 1e-12)
    f1_threshold = float(cutoffs[f1.argmax()])
    if not RECALL_FLOOR < TARGET_RECALL <= 1:
        raise ValueError("Validation recall target must exceed the floor and be at most one.")

    # The last precision-recall point has no corresponding cutoff.
    precision, recall = pr[:-1], rec[:-1]
    selected = np.flatnonzero(recall >= TARGET_RECALL)[-1]
    screen_threshold = float(cutoffs[selected])

    eligible = np.flatnonzero(recall >= 0.55)
    previous = eligible[np.argmax(precision[eligible])]
    previous_threshold = float(cutoffs[previous])

    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    best_f2 = int(np.argmax(f2))
    f2_threshold = float(cutoffs[best_f2])
    indices = [previous, selected, best_f2]
    print(
        pd.DataFrame(
            {
                "Rule": ["Previous screening", "Screening", "Maximum F2"],
                "Cutoff": cutoffs[indices],
                "Validation precision": precision[indices],
                "Validation recall": recall[indices],
                "Validation F2": f2[indices],
            }
        )
    )
    rows = []
    for t in np.arange(0, 101) / 100:
        pred = (validation_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        rows.append(
            dict(
                threshold=t,
                precision=precision_score(y_val, pred, zero_division=np.nan),
                recall=recall_score(y_val, pred, zero_division=0),
                f2=fbeta_score(y_val, pred, beta=2, zero_division=0),
                flagged=int(tp + fp),
                caught=int(tp),
                cost=int(5 * fn + fp),
                missed=int(fn),
                false_alarms=int(fp),
            )
        )
    threshold_df = pd.DataFrame(rows).sort_values(["cost", "threshold"], ignore_index=True)
    optimal_threshold = float(threshold_df["threshold"].iloc[0])
    print(threshold_df.head())

    curve = threshold_df.sort_values("threshold")
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.plot(curve.threshold, curve.precision, label="Precision", color="#167b78")
    ax.plot(curve.threshold, curve.recall, label="Recall", color="#c45532")
    ax.plot(curve.threshold, curve.f2, label="F2", color="#6741a0")
    for name, cutoff, style in [
        ("Previous", previous_threshold, ":"),
        ("Screening", screen_threshold, "--"),
        ("Maximum F2", f2_threshold, "-."),
    ]:
        ax.axvline(cutoff, color="#344054", linestyle=style, label=f"{name} {cutoff:.3f}")
    ax.set(
        xlim=(0, min(1, max(0.30, 1.25 * max(previous_threshold, screen_threshold, f2_threshold)))),
        ylim=(0, 1.02),
        xlabel="Probability cutoff",
        ylabel="Fraction",
        title="Validation precision, recall and F2 by cutoff",
    )
    ax.legend(ncol=2)
    save_plot(output, "thresholds")
    thresholds = dict(
        threshold=f2_threshold,
        threshold_rule="Maximum F2",
        recall60_threshold=screen_threshold,
        previous_threshold=previous_threshold,
        f1_threshold=f1_threshold,
        f2_threshold=f2_threshold,
        cost_threshold=optimal_threshold,
        target_recall=TARGET_RECALL,
        recall_floor=RECALL_FLOOR,
    )
    return thresholds, threshold_df


def calibrate(model, X_train, y_train, cv, output):
    """Fit Platt (unreg) and Isotonic on earlier folds, gate on fold 5 Brier, and pick thresholds."""
    oof_p = np.full(len(y_train), np.nan)
    for past, future in cv:
        fitted = clone(model).fit(X_train.iloc[past], y_train[past])
        oof_p[future] = np.clip(fitted.predict_proba(X_train.iloc[future])[:, 1], 1e-7, 1 - 1e-7)
    oof = np.log(oof_p / (1 - oof_p))
    cal = np.concatenate([future for _, future in cv[:-1]])
    val = cv[-1][1]
    y_val = y_train[val]

    sigmoid = LogisticRegression(C=1e9, max_iter=1000).fit(oof[cal, None], y_train[cal])
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof_p[cal], y_train[cal])
    cal_candidates = {
        "None (Raw)": oof_p[val],
        "Platt (unreg)": sigmoid.predict_proba(oof[val, None])[:, 1],
        "Isotonic": iso.predict(oof_p[val]),
    }
    cal_df = pd.DataFrame(
        [
            {"Method": m, "Val Brier": brier_score_loss(y_val, p), "Val Mean Prob": float(p.mean())}
            for m, p in cal_candidates.items()
        ]
    ).sort_values("Val Brier", ignore_index=True)
    print(cal_df)
    best_cal_method = cal_df.iloc[0]["Method"]
    validation_prob = cal_candidates[best_cal_method]
    print(f"Selected calibration method: {best_cal_method} (observed val rate: {y_val.mean():.4%})")

    thresholds, threshold_df = select_thresholds(y_val, validation_prob, output)
    best_model = clone(model).set_params(memory=None).fit(X_train, y_train)
    if best_cal_method == "Platt (unreg)":
        calibrated_model = make_pipeline(FunctionTransformer(log_odds, kw_args={"model": best_model}), sigmoid)
    elif best_cal_method == "Isotonic":
        calibrated_model = IsotonicCalibratedModel(best_model, iso)
    else:
        calibrated_model = best_model
    return best_model, calibrated_model, thresholds, threshold_df
