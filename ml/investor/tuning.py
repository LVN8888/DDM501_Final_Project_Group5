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

from .baseline import SCORING
from .config import MARGIN, SEED
from .data import save_plot


def probability_log_odds(probabilities):
    p = np.clip(probabilities, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def log_odds(x, model):
    return probability_log_odds(model.predict_proba(x)[:, 1])


def tune(pipelines, results, X_train, y_train, cv, trials, output, *, primary_model=None):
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
    if primary_model is None:
        floor = max(results[0]["AP"] + MARGIN, results_df["AP"].max() - MARGIN)
        shortlist = [r for r in comparison[1:] if r["AP"] >= floor]
        if not shortlist:
            raise ValueError("No model clears the baseline improvement criterion.")
        winner = shortlist[0]
        selection_policy = "validation_shortlist"
    else:
        winner = next((row for row in comparison if row["Model"] == primary_model), None)
        if winner is None:
            raise ValueError(f"Configured primary model {primary_model!r} was not evaluated.")
        selection_policy = "configured_primary_model"
    best_name = winner["Model"]
    winner["selection_policy"] = selection_policy
    results_df["selected"] = results_df["Model"].eq(best_name)
    results_df["selection_policy"] = selection_policy
    print("Selected", best_name, "by configured primary-model setting" if primary_model else "by validation shortlist")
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


def calibrate(model, X_train, y_train, cv, *, use_sigmoid=True):
    """Choose review thresholds on the final fold, with optional sigmoid fitted on earlier folds."""
    oof = np.full(len(y_train), np.nan)
    for past, future in cv:
        fitted = clone(model).fit(X_train.iloc[past], y_train[past])
        oof[future] = fitted.predict_proba(X_train.iloc[future])[:, 1]
    val = cv[-1][1]
    sigmoid = None
    validation_prob = oof[val]
    if use_sigmoid:
        cal = np.concatenate([future for _, future in cv[:-1]])
        sigmoid = LogisticRegression().fit(probability_log_odds(oof[cal]), y_train[cal])
        validation_prob = sigmoid.predict_proba(probability_log_odds(validation_prob))[:, 1]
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
    scoring_model = best_model
    if sigmoid is not None:
        scoring_model = make_pipeline(FunctionTransformer(log_odds, kw_args={"model": best_model}), sigmoid)
    return best_model, scoring_model, f1_threshold, optimal_threshold, threshold_df
