"""Rank a single Investor batch by PD12 and publish its review queue."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .config import DATE, LOAN_INPUTS, REVIEW_MODEL_DIR, REVIEW_OUTPUT
from .data import issue_dates, load_loans
from .evaluate import load_model

REVIEW_PCT = 10
REVIEW_POLICY = "rolling_24_months_mature_pd12"


def risk_order(scores, row_numbers):
    """Sort descending by PD12, using the original record number for ties."""
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Model returned invalid PD12 scores")
    return np.lexsort((row_numbers, -scores))


def review_queue(batch, model):
    """Build the highest-risk review queue, capped at 10% of the supplied batch."""
    batch = batch.rename(columns=lambda col: str(col).strip().lower().replace(" ", "_"))
    if not batch.columns.is_unique:
        raise ValueError("Duplicate input columns after normalizing names")
    if missing := [col for col in LOAN_INPUTS if col not in batch]:
        raise ValueError(f"Missing model inputs: {', '.join(missing)}")

    features = batch[LOAN_INPUTS].copy()
    features[DATE] = issue_dates(features[DATE])
    # Number the first data record as row 2, after the header.
    row_numbers = np.arange(2, len(batch) + 2)
    scores = model.predict_proba(features)[:, 1] if len(batch) else np.array([], dtype=float)
    n_review = len(batch) * REVIEW_PCT // 100
    selected = risk_order(scores, row_numbers)[:n_review]
    queue = pd.DataFrame({"review_rank": np.arange(1, n_review + 1), "input_row": row_numbers[selected]})
    if "loan_id" in batch:
        queue["loan_id"] = batch["loan_id"].iloc[selected].to_numpy()
    queue["pd12"] = scores[selected]
    return queue


def run_review(batch_path, output=REVIEW_OUTPUT, model_dir=REVIEW_MODEL_DIR):
    """Score one CSV or Loan Dataset workbook and write its queue as a CSV."""
    batch_path, output, model_dir = map(Path, (batch_path, output, model_dir))
    if batch_path.suffix.lower() == ".csv":
        batch = pd.read_csv(batch_path, dtype={"loan_id": "string"})
    elif batch_path.suffix.lower() == ".xlsx":
        batch = load_loans(batch_path)
    else:
        raise ValueError("Expected a CSV file or an XLSX workbook with a Loan Dataset sheet")

    model, metadata = load_model(model_dir)
    if metadata.get("selection_policy") != REVIEW_POLICY or metadata.get("features") != LOAN_INPUTS:
        raise ValueError("Expected an Investor CatBoost 24-month PD12 bundle for batch review")
    queue = review_queue(batch, model)
    target = output / "review_queue.csv"
    if target.resolve() == batch_path.resolve():
        raise ValueError("Choose an output directory that won't overwrite the input batch")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        temporary = Path(folder) / target.name
        queue.to_csv(temporary, index=False)
        temporary.replace(target)
    return target, len(batch), len(queue)
