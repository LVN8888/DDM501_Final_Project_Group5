"""Load and clean the German Credit CSV used by the sample notebook."""

import hashlib
from pathlib import Path

import pandas as pd

NUMERIC_COLUMNS = ("age", "credit_amount", "duration")
CATEGORICAL_COLUMNS = ("sex", "job", "housing", "saving_accounts", "checking_account", "purpose")
ACCOUNT_COLUMNS = ("saving_accounts", "checking_account")
TARGET = "risk"
KAGGLE_DATASET = "kabure/german-credit-data-with-risk"
SAMPLE_CSV = "german_credit_data.csv"


def load_data(csv_path: Path | None = None) -> pd.DataFrame:
    """Read a local CSV or fetch the sample CSV through KaggleHub."""
    if csv_path is None:
        import kagglehub

        csv_path = Path(kagglehub.dataset_download(KAGGLE_DATASET, path=SAMPLE_CSV))
    return pd.read_csv(csv_path).drop(columns="Unnamed: 0", errors="ignore")


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize headers, validate the sample schema, and encode bad credit as 1."""
    frame = raw.copy()
    frame.columns = frame.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    columns = [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, TARGET]
    if frame.columns.duplicated().any():
        raise ValueError("Column names must be unique after normalization.")
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Sample CSV is missing columns: {', '.join(missing)}")
    frame = frame[columns].copy()
    labels = frame[TARGET].astype("str").str.strip().str.lower().map({"good": 0, "bad": 1})
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Risk must contain both good and bad labels, with no other or missing values.")
    frame[TARGET] = labels.astype(int)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].astype("str").str.strip().replace("", float("nan"))
    for column in ACCOUNT_COLUMNS:
        frame[column] = frame[column].fillna("unknown")
    return frame


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep sensitive attributes for the fairness report only."""
    data = clean_data(raw)
    data["age_group"] = pd.cut(data["age"], bins=[0, 24, 200], labels=["<25", ">=25"]).astype(str)
    return data


def fingerprint(data: pd.DataFrame) -> str:
    rows = data.sort_index().to_csv(index=True, lineterminator="\n")
    return hashlib.sha256(rows.encode("utf-8")).hexdigest()
