"""Data contract for a new loan batch: every problem is reported, an empty list means the batch is valid."""

import pandas as pd

from ml.config import DATE, LOAN_INPUTS, LOAN_TARGET, NUMERIC
from pipeline.config import MIN_BATCH_ROWS

REQUIRED = ["excel_row", *LOAN_INPUTS, LOAN_TARGET]


def _numeric_problem(values: pd.Series) -> bool:
    return bool((pd.to_numeric(values, errors="coerce").isna() & values.notna()).any())


def _kind(values: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(values):
        return "date"
    return "number" if pd.api.types.is_numeric_dtype(values) else "text"


def check_batch(batch: pd.DataFrame, latest: pd.DataFrame) -> list[str]:
    problems = []
    if missing := [column for column in REQUIRED if column not in batch.columns]:
        problems.append(f"missing column(s): {', '.join(missing)}")

    # Values that parse but are stored as text would turn the next data version's column into text.
    for column in [c for c in REQUIRED if c in batch.columns and c in latest.columns]:
        if (got := _kind(batch[column])) != (want := _kind(latest[column])):
            problems.append(f"{column} is stored as {got} ({batch[column].dtype}), the data has {want}")

    for column in [c for c in [*NUMERIC, LOAN_TARGET, "excel_row"] if c in batch.columns]:
        if _numeric_problem(batch[column]):
            problems.append(f"{column} is not numeric on some rows")

    if DATE in batch.columns:
        issued = pd.to_datetime(batch[DATE], errors="coerce")
        if issued.isna().any():
            problems.append(f"{DATE} is not a date on some rows")
        months = issued.dropna().dt.strftime("%Y-%m").unique()
        if len(months) != 1:
            problems.append(f"{DATE} must fall in one calendar month, found {len(months)}")
        newest = pd.to_datetime(latest[DATE]).max()
        if issued.notna().any() and issued.min() <= newest:
            problems.append(f"{DATE} {issued.min()} is not newer than the latest version ({newest})")

    if LOAN_TARGET in batch.columns:
        target = pd.to_numeric(batch[LOAN_TARGET], errors="coerce")
        if not target.isin([0, 1]).all():
            problems.append(f"{LOAN_TARGET} must be 0 or 1 on every row")
        if set(target[target.isin([0, 1])].unique()) != {0, 1}:
            problems.append(f"{LOAN_TARGET} must contain both outcomes (0 and 1)")

    if len(batch) < MIN_BATCH_ROWS:
        problems.append(f"batch must have at least {MIN_BATCH_ROWS} rows, has {len(batch)}")

    if "excel_row" in batch.columns:
        rows = batch["excel_row"]
        if rows.duplicated().any():
            problems.append(f"duplicate excel_row values: {rows[rows.duplicated()].head(5).tolist()}")
        seen = rows[rows.isin(latest["excel_row"])]
        if len(seen):
            problems.append(f"excel_row already in the latest version: {seen.head(5).tolist()}")
    return problems
