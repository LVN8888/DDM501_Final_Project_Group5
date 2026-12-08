"""Business cost, cost-optimal threshold, classification metrics and group fairness.

Convention: label 1 = bad (default); the model rejects an applicant when P(bad) >= threshold.
Approval is the favourable outcome for fairness.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 91), 2)


def business_cost(y_true, y_pred, cost_fn: float, cost_fp: float) -> float:
    """Average cost per applicant: cost_fn per approved defaulter, cost_fp per rejected good client."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float((cost_fn * fn + cost_fp * fp) / len(y_true))


def baseline_costs(y_true, cost_fn: float, cost_fp: float) -> dict:
    """Cost of approving everyone, rejecting everyone, and the better of the two (the bar to beat)."""
    bad_rate = float(np.mean(y_true))
    approve_all, reject_all = cost_fn * bad_rate, cost_fp * (1 - bad_rate)
    return {"approve_all": approve_all, "reject_all": reject_all, "to_beat": min(approve_all, reject_all)}


def best_threshold(y_true, proba, cost_fn: float, cost_fp: float) -> float:
    """Threshold on the grid with the lowest business cost (the lowest such threshold on ties)."""
    costs = [business_cost(y_true, (proba >= t).astype(int), cost_fn, cost_fp) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmin(costs))])


def classification_metrics(y_true, proba, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "rows": int(len(y_true)),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
        "precision_bad": float(precision),
        "recall_bad": float(recall),
        "f1_bad": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "approval_rate": float(np.mean(y_pred == 0)),
        "business_cost": business_cost(y_true, y_pred, cost_fn, cost_fp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def oof_predict_proba(estimator, X: pd.DataFrame, y: pd.Series, n_splits: int, n_repeats: int, seed: int):
    """Out-of-fold P(bad), averaged over repeats (StratifiedKFold seeds seed, seed+1, ...).

    Every train row is scored by models that never saw it. Returns (oof, fold ROC-AUCs).
    """
    y = np.asarray(y)
    total = np.zeros(len(y))
    fold_aucs = []
    for repeat in range(n_repeats):
        folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        for fit_idx, val_idx in folds.split(X, y):
            model = clone(estimator).fit(X.iloc[fit_idx], y[fit_idx])
            proba = model.predict_proba(X.iloc[val_idx])[:, 1]
            total[val_idx] += proba
            fold_aucs.append(float(roc_auc_score(y[val_idx], proba)))
    return total / n_repeats, fold_aucs


def wilson_interval(successes: int, n: int, z: float = 1.96) -> list[float]:
    """95% Wilson score interval for a proportion (well-behaved for small groups)."""
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def group_fairness(y_true, y_pred, groups, exclude: list[str] | None = None) -> dict:
    """Per-group approval rate, TPR and FPR on bad, and the gaps between the compared groups.

    demographic_parity_difference = max - min approval rate.
    equalized_odds_difference     = max(gap in TPR, gap in FPR).
    Groups in ``exclude`` are reported but not compared (sex "unknown").
    """
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups).astype(str)
    exclude = set(exclude or [])
    table = {}
    for group in sorted(set(groups)):
        mask = groups == group
        yt, yp = y_true[mask], y_pred[mask]
        approved = int(np.sum(yp == 0))
        bad, good = yt == 1, yt == 0
        table[group] = {
            "rows": int(mask.sum()),
            "compared": group not in exclude,
            "approval_rate": approved / int(mask.sum()),
            "approval_rate_ci95": wilson_interval(approved, int(mask.sum())),
            "tpr_bad": float(np.mean(yp[bad] == 1)) if bad.any() else None,
            "fpr_bad": float(np.mean(yp[good] == 1)) if good.any() else None,
        }
    compared = [row for row in table.values() if row["compared"]]

    def gap(key: str) -> float:
        values = [row[key] for row in compared if row[key] is not None]
        return float(max(values) - min(values)) if len(values) > 1 else 0.0

    return {
        "groups": table,
        "demographic_parity_difference": gap("approval_rate"),
        "equalized_odds_difference": max(gap("tpr_bad"), gap("fpr_bad")),
    }
