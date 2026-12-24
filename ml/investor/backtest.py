"""Evaluate CatBoost using only PD12 labels available at each validation cutoff."""

import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

from .config import DATE, LOAN_INPUTS
from .model_build import catboost_candidate
from .review import REVIEW_PCT, risk_order

REVIEW_PCTS = (5, REVIEW_PCT, 20)


def backtest(train, output):
    """Score the chronological training partition's validation folds and export capacity metrics."""
    if train[DATE].isna().any() or not train[DATE].is_monotonic_increasing:
        raise ValueError("Backtest requires loans in issue-date order with no missing dates.")

    maturity = train[DATE] + pd.DateOffset(months=12)
    folds = []
    for fold, (past, future) in enumerate(TimeSeriesSplit(n_splits=5).split(train), start=1):
        validation = train.iloc[future]
        start = validation[DATE].iloc[0]
        matured = train.iloc[past[(maturity.iloc[past] <= start).to_numpy()]]
        actual = validation["risk"].to_numpy()
        result = {
            "fold": fold,
            "validation_start": start,
            "validation_end": validation[DATE].iloc[-1],
            "train_rows": len(matured),
            "train_defaults": int(matured["risk"].sum()),
            "validation_rows": len(validation),
            "validation_defaults": int(actual.sum()),
        }
        folds.append(result)
        if matured.empty:
            result["status"] = "no_mature_train_rows"
            continue
        if matured["risk"].nunique() != 2 or validation["risk"].nunique() != 2:
            result["status"] = "missing_train_or_validation_class"
            continue

        model = catboost_candidate().fit(matured[LOAN_INPUTS], matured["risk"].to_numpy())
        scores = model.predict_proba(validation[LOAN_INPUTS])[:, 1]
        order = risk_order(scores, validation["excel_row"].to_numpy())
        result["status"] = "scored"
        result["average_precision"] = average_precision_score(actual, scores)
        for pct in REVIEW_PCTS:
            reviewed = len(validation) * pct // 100
            caught = int(actual[order[:reviewed]].sum())
            result[f"reviewed_at_{pct}_pct"] = reviewed
            result[f"defaults_caught_at_{pct}_pct"] = caught
            result[f"recall_at_{pct}_pct"] = caught / result["validation_defaults"]

    columns = [
        "review_pct",
        "scored_folds",
        "mean_average_precision",
        "reviewed",
        "validation_defaults",
        "defaults_caught",
        "recall",
    ]
    by_fold = pd.DataFrame(folds).convert_dtypes()
    scored = by_fold.loc[by_fold["status"].eq("scored")]
    totals = []
    if not scored.empty:
        defaults = int(scored["validation_defaults"].sum())
        mean_ap = scored["average_precision"].mean()
        for pct in REVIEW_PCTS:
            caught = int(scored[f"defaults_caught_at_{pct}_pct"].sum())
            totals.append(
                {
                    "review_pct": pct,
                    "scored_folds": len(scored),
                    "mean_average_precision": mean_ap,
                    "reviewed": int(scored[f"reviewed_at_{pct}_pct"].sum()),
                    "validation_defaults": defaults,
                    "defaults_caught": caught,
                    "recall": caught / defaults,
                }
            )
    summary = pd.DataFrame(totals, columns=columns)
    output.mkdir(parents=True, exist_ok=True)
    by_fold.to_csv(output / "backtest_folds.csv", index=False)
    summary.to_csv(output / "backtest_summary.csv", index=False)
    if summary.empty:
        raise ValueError(f"No backtest fold has both mature training labels and both validation classes. See {output}.")
    return by_fold, summary
