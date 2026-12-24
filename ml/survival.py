"""Score loans with the survival model of experiments/survival_model.py. The API image has ml/ but not experiments/."""

import numpy as np
import pandas as pd

from ml.config import LOAN_INPUTS
from ml.data_cleaning import RATINGS
from ml.feature_engineering import engineer

PRIOR = np.log(0.08 / 0.92)  # base margin of a loan whose 12 months are over

# The numeric inputs of the trained survival models. Kept apart from ml.feature_engineering.num: when that list drops
# a column, predict_pd would fill it with 0 for every loan and return wrong probabilities without an error.
NUMERIC = [
    "log_amount",
    "log_income",
    "initial_interest_rate",
    "initial_loan_duration",
    "income_missing",
    "amount_to_income",
    "payment_to_income",
    "issue_month",
]


def encode(x):
    base = x[NUMERIC].assign(rating=x["customer_risk_rating"].map({r: i for i, r in enumerate(RATINGS)}))
    return base.join(pd.get_dummies(x["country"], prefix="country", dtype=float))


def predict(models, x):
    """Mean of the seeds. Scoring uses the margin of a 12-month-old loan, which gives PD12."""
    return np.mean([m.predict_proba(x, base_margin=np.full(len(x), PRIOR))[:, 1] for m in models], axis=0)


def log_odds(prob):
    return np.log(prob / (1 - prob))


def blend(survival, logistic, weight):
    """Weighted mean of the two PDs on the log-odds scale."""
    return 1 / (1 + np.exp(-(weight * log_odds(survival) + (1 - weight) * log_odds(logistic))))


def predict_pd(bundle, loans):
    """Probability of default within 12 months. Unknown countries get no country effect."""
    x = encode(engineer(loans[LOAN_INPUTS])).reindex(columns=bundle["columns"], fill_value=0.0)
    logistic = bundle["logistic"].predict_proba(loans[LOAN_INPUTS])[:, 1]
    return blend(predict(bundle["models"], x), logistic, bundle["weight"])
