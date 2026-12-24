"""Step 2 · Load and inspect the workbook."""

import matplotlib.pyplot as plt
import pandas as pd

from .config import LOAN_INPUTS, LOAN_TARGET, WORKBOOK


def load_loans(source=WORKBOOK):
    return pd.read_excel(source, sheet_name="Loan Dataset", engine="calamine")


def issue_dates(values):
    if pd.api.types.is_numeric_dtype(values):
        dates = pd.to_datetime(values, unit="D", origin="1899-12-30")
    else:
        dates = pd.to_datetime(values, format="mixed", errors="raise")
    if dates.isna().any():
        raise ValueError("Missing issue dates")
    return dates


def save_plot(output, name):
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    plt.savefig(folder / f"{name}.png", bbox_inches="tight")
    plt.close()


def inspect_workbook(df, output):
    print(df.head(3))
    print("Rows and columns", df.shape)
    print(df.dtypes.astype(str).rename_axis("field").reset_index(name="type"))
    print(df.describe().T)
    missing = df.isna().sum().rename_axis("field").reset_index(name="missing")
    missing["percent"] = (100 * missing["missing"] / len(df)).round(2)
    missing = missing.sort_values("missing", ascending=False)
    print(missing)
    gaps = missing.loc[missing["missing"] > 0].sort_values("percent")
    plt.figure(figsize=(8, 6))
    plt.barh(gaps["field"].to_list(), gaps["percent"].to_numpy(), color="#147d78")
    plt.xlabel("Missing values (%)")
    plt.tight_layout()
    save_plot(output, "missing")


def select_fields(raw):
    df = raw.reset_index(drop=True)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    required = [*LOAN_INPUTS, LOAN_TARGET]
    if absent := set(required).difference(df.columns):
        raise ValueError(f"Missing fields: {absent}")
    duplicates = df.duplicated()
    print("Exact repeats beyond the first", duplicates.sum())
    df = df.loc[~duplicates, required].copy()
    df.insert(0, "excel_row", df.index + 2)
    df[LOAN_TARGET] = pd.to_numeric(df[LOAN_TARGET], errors="raise")
    print(df[LOAN_TARGET].value_counts(dropna=False))
    if set(df[LOAN_TARGET].dropna().unique()) != {0, 1}:
        raise ValueError("Expected both binary outcomes 0 and 1")
    return df
