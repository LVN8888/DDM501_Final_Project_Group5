"""Step 2 · Load and inspect the workbook."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ml.config import LOAN_INPUTS, LOAN_TARGET, WORKBOOK


def load_loans(source=WORKBOOK):
    """The workbook's Loan Dataset sheet, or a canonical .parquet version from the retraining pipeline."""
    if Path(source).suffix == ".parquet":
        return pd.read_parquet(source)
    return pd.read_excel(source, sheet_name="Loan Dataset", engine="calamine")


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
    if "excel_row" in df.columns:
        # Canonical pipeline data: already de-duplicated, keeps its workbook row numbers.
        df = df[["excel_row", *required]].copy()
    else:
        duplicates = df.duplicated()
        print("Exact repeats beyond the first", duplicates.sum())
        df = df.loc[~duplicates, required].copy()
        df.insert(0, "excel_row", df.index + 2)
    df[LOAN_TARGET] = pd.to_numeric(df[LOAN_TARGET], errors="raise")
    print(df[LOAN_TARGET].value_counts(dropna=False))
    if set(df[LOAN_TARGET].dropna().unique()) != {0, 1}:
        raise ValueError("Expected both binary outcomes 0 and 1")
    return df
