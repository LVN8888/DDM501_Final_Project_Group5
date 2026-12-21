"""Step 1 · Define the prediction problem."""

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "loan_dataset_investor.xlsx"
OUTPUT = ROOT / "reports" / "investor_results"
LOAN_TARGET = "has_default_within_12_months"
DATE = "loan_issued_at"
START = datetime(2023, 10, 1)
NUMERIC = ["issued_amount", "initial_loan_duration", "initial_interest_rate", "combined_income"]
CATEGORICAL = ["country", "customer_risk_rating"]
LOAN_INPUTS = [DATE, *NUMERIC, *CATEGORICAL]
LABELS = ["No default", "Default within 12 months"]
SEED = 42
MARGIN = 0.01
KNN_DONORS = 5000
SMOTE_RATIO = 1.0
RECALL_FLOOR = 0.50
TARGET_RECALL = 0.60
# A missed default costs about three false alarms. Cash multiples (repaid / issued) of the closed 2016-2020
# loans by rate band, applied to the training loans, give 408 EUR earned per good loan approved and 1,152 EUR
# lost per default approved: a ratio of 2.8 (3.2 on 2019-2020, 4.4 with a 3% funding cost). The calculation
# is in experiments/cost_ratio.md. The cost threshold minimizes COST_RATIO x FN + FP.
COST_RATIO = 3
# The same cash flows value one decision, rounded, for the EUR result reported next to the cost.
PROFIT_PER_GOOD_EUR = 400  # a good loan approved
LOSS_PER_DEFAULT_EUR = 1150  # a default approved
# A live model's newest outcome is a year old: the gap evaluation trains only on loans issued this long
# before the holdout.
GAP_MONTHS = 12
# Loan terms are a menu (60 months alone is half the loans): the model reads the band, not a slope.
TERM_EDGES = [0, 12, 36, 59, 60, 84, float("inf")]
TERM_BANDS = ["<=12", "13-36", "37-59", "60", "61-84", ">84"]
