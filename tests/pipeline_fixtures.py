"""Synthetic canonical loans for the pipeline tests (shape of ml.data.select_fields output)."""

import numpy as np
import pandas as pd

from ml.config import LOAN_TARGET


def canonical_loans(start="2023-10-01", end="2026-01-31", per_day=2, labeled_until="2025-10-31", seed=7):
    """Two loans a day; outcomes depend on the rating; loans issued after labeled_until are unlabeled."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    issued = np.repeat(days, per_day) + pd.to_timedelta(np.tile(np.arange(per_day) * 3, len(days)), unit="h")
    n = len(issued)
    grade = rng.integers(0, 4, n)
    target = (rng.random(n) < 0.04 + 0.12 * grade).astype(float)
    target[issued > pd.Timestamp(labeled_until) + pd.Timedelta(days=1)] = np.nan
    return pd.DataFrame(
        {
            "excel_row": np.arange(2, n + 2),
            "loan_issued_at": issued,
            "issued_amount": rng.integers(500, 5000, n),
            "initial_loan_duration": rng.choice([12, 24, 36], n),
            "initial_interest_rate": rng.uniform(0.05, 0.2, n),
            "combined_income": rng.choice([1000.0, 2000.0, 3000.0, np.nan], n),
            "country": rng.choice(["Finland", "Estonia"], n),
            "customer_risk_rating": np.array(["AA", "B", "C", "D"])[grade],
            LOAN_TARGET: target,
        }
    )


def month(frame, period):
    return frame.loc[frame["loan_issued_at"].dt.strftime("%Y-%m") == period].reset_index(drop=True)
