"""Step 4 · Explore training loans and check for leakage."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.config import CATEGORICAL, LABELS, NUMERIC
from ml.data import save_plot


def explore(X_train, y_train, output):
    loans = X_train.assign(risk=y_train)
    loans[CATEGORICAL] = loans[CATEGORICAL].fillna("Unknown")
    loans[NUMERIC] = loans[NUMERIC].apply(pd.to_numeric, errors="raise")

    counts = loans["risk"].value_counts().reindex([0, 1], fill_value=0)
    bars = plt.bar(LABELS, counts.to_numpy(), color=["#167b78", "#c45532"])
    plt.bar_label(bars, fmt="{:,.0f}")
    plt.ylabel("Loans")
    plt.margins(y=0.15)
    save_plot(output, "outcomes")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for ax, col in zip(axes.flat, NUMERIC, strict=True):
        ax.hist(loans[col].dropna().to_numpy(), bins=40, color="#167b78")
        ax.set_title(col.replace("_", " ").title())
    save_plot(output, "distributions")

    def compare_groups(col, title):
        values = [loans.loc[loans["risk"] == k, col].dropna().to_numpy() for k in (0, 1)]
        plt.boxplot(values, showfliers=False)
        plt.xticks([1, 2], LABELS)
        plt.ylabel(title)
        save_plot(output, col)

    compare_groups("issued_amount", "Issued amount")
    compare_groups("initial_loan_duration", "Initial term (months)")
    compare_groups("combined_income", "Combined income")
    compare_groups("initial_interest_rate", "Initial rate")

    def risk_summary(col):
        summary = loans.groupby(col, as_index=False).agg(
            loans=("risk", "size"), defaults=("risk", "sum"), default_pct=("risk", "mean")
        )
        summary["default_pct"] = (100 * summary["default_pct"]).round(2)
        return summary.sort_values("default_pct")

    ratings = risk_summary("customer_risk_rating")
    plt.bar(ratings["customer_risk_rating"].to_list(), ratings["default_pct"].to_numpy(), color="#167b78")
    plt.ylabel("12-month default rate (%)")
    plt.xlabel("Rating at issuance")
    save_plot(output, "ratings")
    countries = risk_summary("country")
    plt.barh(countries["country"].to_list(), countries["default_pct"].to_numpy(), color="#167b78")
    plt.xlabel("12-month default rate (%)")
    save_plot(output, "countries")
    for col in CATEGORICAL:
        print(risk_summary(col))
    cols = NUMERIC + ["risk"]
    corr = loans[cols].corr().to_numpy()
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.xticks(range(5), cols, rotation=40, ha="right")
    plt.yticks(range(5), cols)
    for (i, j), value in np.ndenumerate(corr):
        plt.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > 0.6 else "black")
    plt.tight_layout()
    save_plot(output, "correlations")
