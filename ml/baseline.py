"""Step 7 · Establish a baseline."""

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate

SCORING = {"ap": "average_precision", "roc": "roc_auc", "brier": "neg_brier_score"}


def evaluate_cv(name, model, X_train, y_train, cv):
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING, error_score="raise")
    return {
        "Model": name,
        "AP": float(scores["test_ap"].mean()),
        "Fold SD": float(scores["test_ap"].std()),
        "ROC-AUC": float(scores["test_roc"].mean()),
        "Brier": float(-scores["test_brier"].mean()),
    }


def baseline(X_train, y_train, cv):
    return evaluate_cv("Majority baseline", DummyClassifier(strategy="most_frequent"), X_train, y_train, cv)
