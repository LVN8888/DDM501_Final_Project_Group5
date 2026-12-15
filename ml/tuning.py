"""Step 10 · Tune and select the model."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from ml.baseline import SCORING
from ml.config import MARGIN, SEED
from ml.data import save_plot


def log_odds(x, model):
    p = np.clip(model.predict_proba(x)[:, 1], 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def tune(pipelines, results, X_train, y_train, cv, trials, output):
    space = {
        "model__learning_rate": [0.02, 0.05, 0.1, 0.15],
        "model__max_depth": [3, 5, 7, 10],
        "model__min_samples_leaf": [20, 50, 100, 200],
        "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
        "model__max_iter": [75, 125, 200],
    }
    boosting_variant = max((row for row in results if row["Model"].startswith("Boosting")), key=lambda row: row["AP"])[
        "Model"
    ]
    print("Tuning", boosting_variant)
    search = RandomizedSearchCV(
        pipelines[boosting_variant],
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
    print(scores["params"][i])
    tuned = "Tuned " + boosting_variant
    pipelines[tuned] = clone(pipelines[boosting_variant]).set_params(**scores["params"][i])
    comparison = results + [
        {
            "Model": tuned,
            "AP": scores["mean_test_ap"][i],
            "Fold SD": scores["std_test_ap"][i],
            "ROC-AUC": scores["mean_test_roc"][i],
        }
    ]
    results_df = pd.DataFrame(comparison).sort_values("AP", ascending=False, ignore_index=True)
    print(results_df)
    floor = max(results[0]["AP"] + MARGIN, results_df["AP"].max() - MARGIN)
    shortlist = [r for r in comparison[1:] if r["AP"] >= floor]
    if not shortlist:
        raise ValueError("No model clears the baseline improvement criterion.")
    winner = shortlist[0]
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


def calibrate(model, X_train, y_train, cv):
    """Fit the sigmoid on earlier folds and choose thresholds on the final fold."""
    oof = np.full(len(y_train), np.nan)
    for past, future in cv:
        fitted = clone(model).fit(X_train.iloc[past], y_train[past])
        oof[future] = log_odds(X_train.iloc[future], fitted).ravel()
    cal = np.concatenate([future for _, future in cv[:-1]])
    val = cv[-1][1]
    sigmoid = LogisticRegression().fit(oof[cal, None], y_train[cal])
    validation_prob = sigmoid.predict_proba(oof[val, None])[:, 1]
    y_val = y_train[val]
    pr, rec, cutoffs = precision_recall_curve(y_val, validation_prob)
    f1 = 2 * pr[:-1] * rec[:-1] / np.maximum(pr[:-1] + rec[:-1], 1e-12)
    f1_threshold = float(cutoffs[f1.argmax()])
    print("F1 cutoff", f1_threshold)
    rows = []
    for t in np.arange(0, 101) / 100:
        pred = validation_prob >= t
        fn = int(np.sum((y_val == 1) & ~pred))
        fp = int(np.sum((y_val == 0) & pred))
        rows.append(dict(threshold=t, cost=5 * fn + fp, missed=fn, false_alarms=fp))
    threshold_df = pd.DataFrame(rows).sort_values(["cost", "threshold"], ignore_index=True)
    optimal_threshold = float(threshold_df["threshold"].iloc[0])
    print(threshold_df.head())
    best_model = clone(model).set_params(memory=None).fit(X_train, y_train)
    calibrated_model = make_pipeline(FunctionTransformer(log_odds, kw_args={"model": best_model}), sigmoid)
    return best_model, calibrated_model, f1_threshold, optimal_threshold, threshold_df
