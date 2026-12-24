"""Step 1 · Define the prediction problem."""

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKBOOK = ROOT / "data" / "loan_dataset_investor.xlsx"
OUTPUT = ROOT / "reports" / "investor_results"
REVIEW_MODEL_DIR = ROOT / "models" / "investor_review"
REVIEW_OUTPUT = ROOT / "reports" / "investor_review"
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
