"""Fixed settings of the investor retraining pipeline."""

import os

PREFIX = "pipeline/investor/"

# Labeled months held back at bootstrap and released one by one as new batches.
HOLD_FROM = "2025-06"
HOLD_TO = "2025-10"

MIN_BATCH_ROWS = 100

# A challenger wins when its cost is at least 1% lower and its AP at most 0.01 lower.
COST_IMPROVEMENT = 0.01
AP_TOLERANCE = 0.01

# XGBoost search trials, 25 as in python -m ml.run, so a retrain can select Tuned Soft Voting.
RETRAIN_TRIALS = int(os.environ.get("RETRAIN_TRIALS", "25"))
