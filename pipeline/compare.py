"""Score a model on a holdout the way ml.evaluate does, and decide whether a challenger replaces the champion."""

import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score

from ml.config import COST_RATIO, LOAN_INPUTS
from ml.policy import eur_result
from pipeline.config import AP_TOLERANCE, COST_IMPROVEMENT

# Float slack so that a rule met exactly (AP drop of 0.01) is not lost to rounding.
EPSILON = 1e-9


def score(model, threshold: float, holdout: pd.DataFrame) -> dict:
    """Metrics of the "Calibrated cost" stage of ml.evaluate: cost = COST_RATIO·FN + FP at the cost threshold."""
    y_true = holdout["risk"].to_numpy()
    prob = model.predict_proba(holdout[LOAN_INPUTS])[:, 1]
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, _ = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return dict(
        rows=len(y_true),
        ap=float(average_precision_score(y_true, prob)),
        auc=float(roc_auc_score(y_true, prob)),
        precision=float(precision_score(y_true, pred, zero_division=0)),
        recall=float(recall_score(y_true, pred)),
        false_negatives=int(fn),
        false_positives=int(fp),
        cost=int(COST_RATIO * fn + fp),
        eur=eur_result(tn, fn),
    )


def decide(challenger: dict, champion: dict | None) -> dict:
    """Promote when there is no champion, or when cost drops at least 1% and AP drops at most 0.01."""
    if champion is None:
        return {"decision": "promote", "cost_delta": None, "ap_delta": None}
    cost_delta = challenger["cost"] - champion["cost"]
    ap_delta = challenger["ap"] - champion["ap"]
    cheaper = challenger["cost"] <= champion["cost"] * (1 - COST_IMPROVEMENT) + EPSILON
    accurate = ap_delta >= -AP_TOLERANCE - EPSILON
    decision = "promote" if cheaper and accurate else "keep_champion"
    return {"decision": decision, "cost_delta": cost_delta, "ap_delta": ap_delta}
