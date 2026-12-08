"""Training settings: one place for every number the pipeline and its gates use.

They mirror the EDA (eda/eda_german_credit.ipynb, sections 1.2, 8 and 9). A change here
changes the model, so `ml.registry check` treats this file as training code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RAW_CSV = ROOT / "data" / "raw" / "german_credit.csv"  # downloaded from OpenML, git-ignored
OPENML_ID = 31  # German Credit ("credit-g")

TARGET = "class"
POSITIVE_LABEL = "bad"  # the model predicts the probability of default

# Model inputs (EDA section 9). Raw columns the caller must send:
NUMERIC = ["duration", "installment_commitment", "age"]
CATEGORICAL = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
]
# Built from credit_amount and duration inside the model pipeline:
ENGINEERED = ["monthly_payment", "log_credit_amount"]
INPUT_COLUMNS = NUMERIC + ["credit_amount"] + CATEGORICAL

# Ordered levels, low to high, in code-book order (corrected labels, Groemping 2019).
ORDINAL = {
    "checking_status": ["no account", "< 0 DM", "0-200 DM", ">= 200 DM / salary"],
    "savings_status": ["unknown / none", "< 100 DM", "100-500 DM", "500-1000 DM", ">= 1000 DM"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
    "property_magnitude": ["unknown / none", "car or other", "building society / life insurance", "real estate"],
}
# Purpose levels with 9-22 rows (education never occurs) are merged into one level.
RARE_PURPOSE = "rare purpose"
GROUP_LEVELS = {
    "purpose": {
        level: RARE_PURPOSE
        for level in ["radio/television", "domestic appliances", "education", "vacation", "business"]
    }
}

# Sensitive attributes: audit only, never model inputs.
EXCLUDED = ["personal_status", "foreign_worker"]
SENSITIVE = ["sex", "age_group"]
# Sex is unknown for one personal_status level (it mixes women and men): the sex gate
# compares the rows where sex is known; the unknown group is still reported.
FAIRNESS_EXCLUDE_GROUPS = {"sex": ["unknown"]}

# Request fields the API monitors for drift (mean / standard deviation on the train split).
MONITORED_FEATURES = ["duration", "credit_amount", "age", "installment_commitment"]


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    test_size: float = 0.2  # stratified 80/20 split; the test part is scored once, by ml.evaluate
    cv_splits: int = 5  # stratified K-fold on the train part, repeated with seeds seed, seed+1, ...
    cv_repeats: int = 3
    # Published Statlog cost matrix: approving a defaulter (FN) costs 5, rejecting a good client (FP) 1.
    cost_fn: float = 5.0
    cost_fp: float = 1.0
    rf_params: dict = field(default_factory=lambda: {"n_estimators": 300, "max_depth": 8})
    # Quality gates on the test split.
    min_roc_auc: float = 0.70
    min_recall_bad: float = 0.60
    # Fairness gates on out-of-fold predictions (the test groups are too small: about 30 rows under 25).
    fairness_gates: dict = field(
        default_factory=lambda: {
            "sex": {"max_demographic_parity_difference": 0.10, "max_equalized_odds_difference": 0.20},
            "age_group": {"max_demographic_parity_difference": 0.30, "max_equalized_odds_difference": 0.35},
        }
    )
