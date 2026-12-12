"""Write the notebook's data-quality and exploratory summaries for the training rows."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from ml.sample.data_cleaning import NUMERIC_COLUMNS, TARGET

RISK_GROUPS = ("job", "housing", "saving_accounts", "checking_account", "purpose")


def write_eda(raw: pd.DataFrame, train: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = raw.loc[train.index]
    pd.DataFrame(
        {
            "missing_values": raw.isna().sum(),
            "missing_percent": raw.isna().mean().mul(100),
        }
    ).to_csv(output_dir / "missing_values.csv", index_label="column")
    pd.Series(
        {
            "rows": len(raw),
            "columns": len(raw.columns),
            "duplicated_rows": int(train.duplicated().sum()),
        }
    ).to_csv(output_dir / "dataset_summary.csv", header=["value"])
    train[TARGET].value_counts().sort_index().rename(index={0: "good", 1: "bad"}).to_csv(
        output_dir / "class_distribution.csv", index_label="risk", header=["customers"]
    )
    train[list(NUMERIC_COLUMNS)].describe().to_csv(output_dir / "numeric_summary.csv")
    correlation = train[[*NUMERIC_COLUMNS, TARGET]].corr()
    correlation.to_csv(output_dir / "correlation.csv")

    for column in RISK_GROUPS:
        summary = train.groupby(column, dropna=False)[TARGET].agg(
            customers="count", bad_customers="sum", bad_rate="mean"
        )
        summary.sort_values("bad_rate", ascending=False).to_csv(output_dir / f"risk_by_{column}.csv")

    figure = Figure(figsize=(10, 7), layout="constrained")
    axes = figure.subplots(2, 2)
    for axis, column in zip(axes.flat[:3], NUMERIC_COLUMNS, strict=True):
        axis.hist(train[column].dropna(), bins=20)
        axis.set(xlabel=column, ylabel="Customers")
    axis = axes.flat[3]
    heatmap = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(correlation)), correlation.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(correlation)), correlation.columns)
    figure.colorbar(heatmap, ax=axis)
    figure.savefig(output_dir / "numeric_distributions.png", dpi=140)
