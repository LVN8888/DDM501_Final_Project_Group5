"""German Credit: download, label correction, validation, audit columns and the train/test split."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.config import OPENML_ID, POSITIVE_LABEL, RAW_CSV, TARGET, Settings

# Categorical levels with their CORRECT meaning, in Statlog code order (A11, A12, ...).
# The OpenML credit-g labels are wrong for 8 columns. Source: Groemping (2019), "South German
# Credit Data: Correcting a Widely Used Data Set", Beuth University Berlin, Report 4/2019,
# Table 1 (checked against the data in section 2.4 of the EDA).
CATEGORIES: dict[str, list[str]] = {
    "checking_status": ["no account", "< 0 DM", "0-200 DM", ">= 200 DM / salary"],
    "credit_history": [
        "delay in the past",
        "critical account",
        "no credits / all paid back",
        "existing paid back so far",
        "all paid back at this bank",
    ],
    "purpose": [
        "others",
        "car (new)",
        "car (used)",
        "furniture/equipment",
        "radio/television",
        "domestic appliances",
        "repairs",
        "education",  # allowed by the code book, never seen in the data
        "vacation",
        "retraining",
        "business",
    ],
    "savings_status": ["unknown / none", "< 100 DM", "100-500 DM", "500-1000 DM", ">= 1000 DM"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
    # The second level mixes two groups, so sex cannot be derived from it.
    "personal_status": [
        "male: divorced/separated",
        "female non-single or male single",
        "male: married/widowed",
        "female: single",
    ],
    "other_parties": ["none", "co applicant", "guarantor"],
    "property_magnitude": ["unknown / none", "car or other", "building society / life insurance", "real estate"],
    "other_payment_plans": ["bank", "stores", "none"],
    "housing": ["for free", "rent", "own"],
    "job": ["unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"],
    "own_telephone": ["none", "yes"],
    "foreign_worker": ["no", "yes"],
}

# The (wrong) OpenML labels, same code order. Only the columns whose labels change.
OPENML_CATEGORIES: dict[str, list[str]] = {
    "checking_status": ["<0", "0<=X<200", ">=200", "no checking"],
    "credit_history": [
        "no credits/all paid",
        "all paid",
        "existing paid",
        "delayed previously",
        "critical/other existing credit",
    ],
    "purpose": [
        "new car",
        "used car",
        "furniture/equipment",
        "radio/tv",
        "domestic appliance",
        "repairs",
        "education",
        "vacation",
        "retraining",
        "business",
        "other",
    ],
    "savings_status": ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"],
    "personal_status": ["male div/sep", "female div/dep/mar", "male single", "male mar/wid"],
    "property_magnitude": ["real estate", "life insurance", "car", "no known property"],
    "housing": ["rent", "own", "for free"],
    "foreign_worker": ["yes", "no"],
}
OPENML_TO_CORRECTED: dict[str, dict[str, str]] = {
    col: dict(zip(openml, CATEGORIES[col], strict=True)) for col, openml in OPENML_CATEGORIES.items()
}

NUMERIC_RANGES: dict[str, tuple[int, int]] = {
    "duration": (4, 72),
    "credit_amount": (250, 18424),
    "installment_commitment": (1, 4),
    "residence_since": (1, 4),
    "age": (19, 75),
    "existing_credits": (1, 4),
    "num_dependents": (1, 2),
}

# Sex is known for three personal_status levels only.
SEX_BY_PERSONAL_STATUS = {
    "male: divorced/separated": "male",
    "male: married/widowed": "male",
    "female: single": "female",
}


class DataError(ValueError):
    """The data do not match the contract above."""


def correct_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Translate OpenML credit-g labels to the corrected ones. Pure function.

    Several corrected names are also OpenML names with another meaning (housing: OpenML
    "own" is really "rent"), so the translation must run exactly once. The table is detected
    on checking_status, whose names differ: corrected data is returned unchanged, a mix raises.
    """
    seen = set(df["checking_status"].dropna().unique())
    if seen <= set(CATEGORIES["checking_status"]):
        return df.copy()
    if not seen <= set(OPENML_CATEGORIES["checking_status"]):
        raise DataError(f"checking_status mixes OpenML and corrected labels: {sorted(seen)}")
    out = df.copy()
    for col, mapping in OPENML_TO_CORRECTED.items():
        if col in out:
            unknown = set(out[col].dropna().unique()) - set(mapping)
            if unknown:
                raise DataError(f"{col}: levels not in the OpenML code table: {sorted(unknown)}")
            out[col] = out[col].map(mapping)
    return out


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Raise DataError unless every column, level, range and label matches the contract."""
    expected = list(CATEGORIES) + list(NUMERIC_RANGES) + [TARGET]
    missing = [c for c in expected if c not in df]
    if missing:
        raise DataError(f"missing columns: {missing}")
    problems = []
    if df[expected].isna().any().any():
        problems.append(f"missing values in {df[expected].columns[df[expected].isna().any()].tolist()}")
    for col, levels in CATEGORIES.items():
        unknown = set(df[col].dropna().unique()) - set(levels)
        if unknown:
            problems.append(f"{col}: unknown levels {sorted(unknown)}")
    for col, (low, high) in NUMERIC_RANGES.items():
        if not df[col].between(low, high).all():
            problems.append(f"{col}: values outside [{low}, {high}]")
    labels = set(df[TARGET].dropna().unique())
    if not labels <= {"good", "bad"} or len(labels) < 2:
        problems.append(f"{TARGET}: expected good and bad, got {sorted(labels)}")
    if problems:
        raise DataError("; ".join(problems))
    return df


def load_openml_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """German Credit with the OpenML labels, downloaded once and cached as CSV at ``path``."""
    if not path.exists():
        from sklearn.datasets import fetch_openml

        frame = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto").frame
        for col in frame.select_dtypes(include="category").columns:
            frame[col] = frame[col].astype(str)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    return pd.read_csv(path)


def load_german_credit(path: Path = RAW_CSV) -> pd.DataFrame:
    """The 1,000 rows with corrected labels, validated."""
    return validate(correct_labels(load_openml_raw(path)))


def add_sensitive_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Audit-only columns: sex (male / female / unknown) and age_group (<25 / >=25)."""
    out = df.copy()
    out["sex"] = out["personal_status"].map(SEX_BY_PERSONAL_STATUS).fillna("unknown")
    out["age_group"] = pd.cut(out["age"], bins=[0, 24, 200], labels=["<25", ">=25"]).astype(str)
    return out


def encode_target(y: pd.Series) -> pd.Series:
    return (y.astype(str) == POSITIVE_LABEL).astype(int)


def split(df: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split; the same seed always gives the same rows."""
    return train_test_split(df, test_size=settings.test_size, random_state=settings.seed, stratify=df[TARGET])


def fingerprint(df: pd.DataFrame) -> str:
    """sha256 of the raw rows (index included): evaluation must score exactly the held-out rows."""
    columns = list(CATEGORIES) + list(NUMERIC_RANGES) + [TARGET]
    text = df[columns].sort_index().to_csv(index=True, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
