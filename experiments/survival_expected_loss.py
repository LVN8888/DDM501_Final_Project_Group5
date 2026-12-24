"""Rank loans by the money they may lose instead of the chance of a default.

The loss of a loan that defaults within 12 months is the principal not repaid by the snapshot date. Rankings
are compared at the same number of reviewed loans, and at the same amount of lending stopped. The ranking is
chosen on Feb-Jun 2025 by the loss caught in the top 30% of loans, and checked on Jul-Oct 2025.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.survival_model import score_month
from experiments.survival_xgboost import FINAL, HORIZON, SELECTION, WINDOW, load, months_between
from ml.config import DATE, LOAN_INPUTS, ROOT, SEED, WORKBOOK
from ml.feature_engineering import engineer
from ml.survival import blend, encode

OUTPUT = ROOT / "reports" / "survival_expected_loss"
PAID = "principal_paid_total"
TERMS = [0, 12, 24, 36, 48, np.inf]
SHARES = (0.1, 0.2, 0.3)
MAIN_SHARE = 0.3  # close to the 32% of loans the blend needs for 60% recall
PD_ONLY = "PD (hiện tại)"


def loss_rate(amount, term, loss, defaulted):
    """Share of the principal lost on past defaults, by term."""
    past = pd.DataFrame({"amount": amount, "loss": loss, "term": pd.cut(term, TERMS)})[defaulted]
    total = past.groupby("term", observed=False)[["amount", "loss"]].sum()
    return (total["loss"] / total["amount"]).fillna(past["loss"].sum() / past["amount"].sum())


def caught(score, value, size, share):
    """Share of the value in the top loans that together make up this share of the size."""
    order = np.argsort(-score, kind="stable")
    used = np.cumsum(size[order])
    return value[order][used <= share * used[-1] * (1 + 1e-9)].sum() / value.sum()


def rankings(g):
    pd12, amount, rate = (g[c].to_numpy() for c in ("pd", "amount", "loss_rate"))
    return {
        PD_ONLY: pd12,
        "Số tiền vay": amount,
        "PD × tỷ lệ mất": pd12 * rate,
        "PD × số tiền": pd12 * amount,
        "PD × số tiền × tỷ lệ mất": pd12 * amount * rate,
    }


def measure(scores):
    """Monthly means for every ranking."""
    rows = []
    for month, g in scores.groupby("month"):
        amount, loss, risk = (g[c].to_numpy() for c in ("amount", "loss", "risk"))
        ones = np.ones(len(g))
        for name, score in rankings(g).items():
            row = {"month": month, "ranking": name}
            for s in SHARES:
                row[f"loss, {s:.0%} of loans"] = caught(score, loss, ones, s)
            row["defaults, 30% of loans"] = caught(score, risk, ones, MAIN_SHARE)
            row["lending, 30% of loans"] = caught(score, amount, ones, MAIN_SHARE)
            for s in SHARES:
                row[f"loss, {s:.0%} of lending"] = caught(score, loss, amount, s)
            rows.append(row)
    return pd.DataFrame(rows)


def gain_interval(scores, name, by_amount, repeats=300):
    """Bootstrapped 95% interval of the extra loss caught over PD, as a mean over months."""
    rng = np.random.default_rng(SEED)
    gains = []
    for _, g in scores.groupby("month"):
        ranks, loss = rankings(g), g["loss"].to_numpy()
        size = g["amount"].to_numpy() if by_amount else np.ones(len(g))
        samples = [rng.integers(0, len(g), len(g)) for _ in range(repeats)]
        gains.append(
            [
                caught(ranks[name][s], loss[s], size[s], MAIN_SHARE)
                - caught(ranks[PD_ONLY][s], loss[s], size[s], MAIN_SHARE)
                for s in samples
            ]
        )
    return np.quantile(np.mean(gains, axis=0), [0.025, 0.975])


def score_with_loss(month, df, x):
    scores = score_month(month, df, x)
    age = months_between(df[DATE].to_numpy(), np.datetime64(month + "-01"))
    past = (age >= HORIZON) & (age <= WINDOW) & (df["risk"] == 1).to_numpy()
    rate = loss_rate(df["issued_amount"], df["initial_loan_duration"], df["loss"], past)
    loans = df.loc[scores.index]
    return scores.assign(
        pd=blend(scores["survival"], scores["logistic"], 0.5),
        amount=loans["issued_amount"],
        loss=loans["loss"],
        loss_rate=pd.cut(loans["initial_loan_duration"], TERMS).map(rate).astype(float),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df, _ = load(args.workbook, extra=[PAID])
    df["loss"] = (df["issued_amount"] - df[PAID]).clip(lower=0).where(df["risk"] == 1, 0.0)
    x = encode(engineer(df[LOAN_INPUTS]))
    scores = pd.concat(Parallel(n_jobs=3)(delayed(score_with_loss)(m, df, x) for m in SELECTION + FINAL))
    scores.to_parquet(args.output / "scores.parquet")

    best = None
    for title, months in [("selection", SELECTION), ("check", FINAL)]:
        part = scores[scores["month"].isin(months)]
        monthly = measure(part)
        table = monthly.drop(columns="month").groupby("ranking", sort=False).mean()
        table.to_csv(args.output / f"{title}_summary.csv")
        best = best or table["loss, 30% of loans"].idxmax()
        expected = (part["pd"] * part["amount"] * part["loss_rate"]).sum()
        print(f"\n{title}: {months[0]} to {months[-1]}, lost {part['loss'].sum():,.0f} of {part['amount'].sum():,.0f}")
        print(f"expected loss {expected:,.0f}\n{table.round(3).T.to_string()}")
        print(monthly.pivot(index="ranking", columns="month", values="loss, 30% of loans").round(3).to_string())
        for by_amount, unit in [(False, "loans"), (True, "lending")]:
            low, high = gain_interval(part, best, by_amount)
            print(f"{best} against PD, loss caught in 30% of {unit}: 95% CI {low:+.3f} to {high:+.3f}")


if __name__ == "__main__":
    main()
