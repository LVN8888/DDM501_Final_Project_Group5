"""Step 3 · Reserve the newest loans."""

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.config import DATE, LOAN_TARGET, START
from ml.data import select_fields


def prepare_loans(raw):
    df = select_fields(raw)
    if pd.api.types.is_numeric_dtype(df[DATE]):
        df[DATE] = pd.to_datetime(df[DATE], unit="D", origin="1899-12-30")
    else:
        df[DATE] = pd.to_datetime(df[DATE], errors="raise")
    if df[DATE].isna().any():
        raise ValueError("Missing issue dates")
    labeled = df.dropna(subset=[LOAN_TARGET]).rename(columns={LOAN_TARGET: "risk"})
    labeled["risk"] = labeled["risk"].astype("int8")

    ordered = labeled.sort_values([DATE, "excel_row"], ignore_index=True)
    eligible = ordered.loc[ordered[DATE] >= START].reset_index(drop=True)
    # Include older labeled loans in the historical summary, excluding the holdout.
    history = pd.concat([ordered.loc[ordered[DATE] < START], eligible.iloc[: _boundary(eligible)]])
    print(
        history.groupby(history[DATE].dt.year.rename("year")).agg(
            loans=("risk", "size"),
            default_rate=("risk", "mean"),
            income_missing=("combined_income", lambda v: v.isna().mean()),
            rating_missing=("customer_risk_rating", lambda v: v.isna().mean()),
        )
    )

    return eligible


def _boundary(eligible):
    return int(0.8 * len(eligible))


def split_loans(eligible):
    if len(eligible) < 2 or not eligible[DATE].is_monotonic_increasing:
        raise ValueError("Expected at least two loans in issue date order")
    train, holdout = train_test_split(eligible, test_size=0.2, shuffle=False)
    train = train.reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)
    print("Eligible / training / test", len(eligible), len(train), len(holdout))
    for part in (train, holdout):
        print(part[DATE].min(), part[DATE].max())
    return train, holdout
