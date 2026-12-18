"""Measure the RB-1.1 credit policy (app/rules) against the model alone on German Credit.

For each seed: stratified 80/20 split, threshold from out-of-fold probabilities on the train part,
fit, score the test part. Cost per applicant is 5 x FN + 1 x FP. A referral counts as a reject
(strict) or as an approval (lenient). Prints the tables; writes nothing.

    python -X utf8 -m experiments.rule_based_evaluation
"""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from ml.features import build_pipeline
from ml.metrics import best_threshold, business_cost, oof_predict_proba

from app.rules import NEGATIVE_BALANCE_LONG_TERM, decide, evaluate_rules, load_rule_set
from ml.config import TARGET, Settings
from ml.data import add_sensitive_attributes, encode_target, load_german_credit, split

SEEDS = (42, 7, 1, 2024)
RULE_ORDER = (
    "NEGATIVE_BALANCE_LONG_TERM", "HIGH_LOAN_AMOUNT", "LONG_TERM_LOAN",
    "HIGH_INSTALMENT_NO_BUFFER", "UNSTABLE_INCOME", "NO_LIQUIDITY",
)
POLICIES = (
    "Rules alone, strict", "Rules alone, lenient", "Model alone", "R1 then model",
    "RB-1.1, strict", "RB-1.1, lenient",
)


def rule_hits(df: pd.DataFrame, rule_set) -> list[list[str]]:
    rows = df.to_dict("records")
    outcomes = [evaluate_rules(row, rule_set) for row in rows]
    for outcome in outcomes:
        assert not outcome.not_evaluated, outcome  # every OpenML row carries all policy fields
    return [outcome.hits for outcome in outcomes]


def policy_outcomes(test: pd.DataFrame, proba: np.ndarray, threshold: float, rule_set) -> dict[str, tuple]:
    """Per policy: (rejected, referred) boolean arrays over the test rows."""
    hits = rule_hits(test, rule_set)
    r1 = np.array([NEGATIVE_BALANCE_LONG_TERM in codes for codes in hits])
    any_code = np.array([bool(codes) for codes in hits])
    model_reject = proba >= threshold
    decisions = np.array([
        decide(p, threshold, codes, age, rule_set).decision
        for p, codes, age in zip(proba, hits, test["age"], strict=True)
    ])
    rules_refer = any_code & ~r1
    rb_refer = decisions == "refer"
    no_refer = np.zeros(len(test), bool)
    return {
        "Rules alone, strict": (any_code, rules_refer),
        "Rules alone, lenient": (r1, rules_refer),
        "Model alone": (model_reject, no_refer),
        "R1 then model": (r1 | model_reject, no_refer),
        "RB-1.1, strict": (decisions != "approve", rb_refer),
        "RB-1.1, lenient": (decisions == "reject", rb_refer),
    }


def measure(y: np.ndarray, young: np.ndarray, rejected: np.ndarray, referred: np.ndarray, settings) -> dict:
    approved = ~rejected
    young_rate, older_rate = approved[young].mean(), approved[~young].mean()
    return {
        "cost": business_cost(y, rejected.astype(int), settings.cost_fn, settings.cost_fp),
        "recall_bad": rejected[y == 1].mean(),
        "approval": approved.mean(),
        "referred": referred.mean(),
        "age_gap": older_rate - young_rate,
        "age_ratio": young_rate / older_rate if older_rate else float("nan"),
    }


def run_seed(data: pd.DataFrame, seed: int, rule_set) -> tuple[dict, float]:
    settings = replace(Settings(), seed=seed)
    train_df, test_df = split(data, settings)
    y_train, y_test = encode_target(train_df[TARGET]), encode_target(test_df[TARGET]).to_numpy()
    pipeline = build_pipeline(settings.rf_params, seed, n_jobs=-1)
    oof, _ = oof_predict_proba(pipeline, train_df, y_train, settings.cv_splits, settings.cv_repeats, seed)
    threshold = best_threshold(y_train, oof, settings.cost_fn, settings.cost_fp)
    proba = pipeline.fit(train_df, y_train).predict_proba(test_df)[:, 1]
    young = (test_df["age"] < rule_set.young_applicant_age).to_numpy()
    outcomes = policy_outcomes(test_df, proba, threshold, rule_set)
    return {name: measure(y_test, young, *outcomes[name], settings) for name in POLICIES}, threshold


def mean_std(values: list[float]) -> str:
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def main() -> None:
    rule_set = load_rule_set()
    data = add_sensitive_attributes(load_german_credit())
    per_seed, thresholds = [], []
    for seed in SEEDS:
        print(f"Seed {seed}", file=sys.stderr, flush=True)
        result, threshold = run_seed(data, seed, rule_set)
        per_seed.append(result)
        thresholds.append(threshold)

    print(f"Rule set {rule_set.version}; seeds {', '.join(map(str, SEEDS))}; thresholds {thresholds}")
    print()
    print("| Policy | Cost/applicant | Recall bad | Approval | Referred | Age gap | Age ratio |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name in POLICIES:
        cells = [mean_std([run[name][key] for run in per_seed]) for key in
                 ("cost", "recall_bad", "approval", "referred", "age_gap", "age_ratio")]
        print(f"| {name} | " + " | ".join(cells) + " |")

    y = encode_target(data[TARGET]).to_numpy()
    hits = rule_hits(data, rule_set)
    print()
    print(f"All {len(data)} rows, bad rate {y.mean():.1%}")
    print()
    print("| Rule | Hit rate | Bad rate among hits | Share of all bad caught |")
    print("|---|---:|---:|---:|")
    for code in RULE_ORDER:
        fired = np.array([code in codes for codes in hits])
        print(f"| {code} | {fired.mean():.1%} | {y[fired].mean():.1%} | {y[fired].sum() / y.sum():.1%} |")


if __name__ == "__main__":
    main()
