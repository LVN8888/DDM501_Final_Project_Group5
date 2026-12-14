"""Thí nghiệm baseline độc lập cho phần A (German Credit, OpenML id 31).

Script này KHÔNG dùng code của bất kỳ repo nào: chỉ scikit-learn, pandas, numpy.
Nó trả lời các câu hỏi thiết kế của phần A:
  * model nào đáng chọn (LR, Random Forest, Gradient Boosting),
  * tỷ lệ chi phí FN:FP ảnh hưởng tới threshold, tỷ lệ duyệt, chi phí ra sao,
  * chênh lệch theo tuổi / "giới tính" lớn đến đâu, bỏ tuổi có giúp không,
  * metric dao động bao nhiêu giữa các lần chia (4 seed).

Chạy:  python phan_tich/baseline_experiment.py [--csv duong_dan.csv]
Kết quả: phan_tich/baseline_results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
SEEDS = [42, 7, 1, 2024]
RATIOS = [1, 3, 5, 10]
SENSITIVE_DROP = ["personal_status", "foreign_worker"]  # chỉ giữ để audit


def load_data(csv: str | None) -> pd.DataFrame:
    if csv:
        return pd.read_csv(csv)
    from sklearn.datasets import fetch_openml

    ds = fetch_openml(data_id=31, as_frame=True, data_home=str(HERE / ".openml_cache"))
    return ds.frame


def prepare(df: pd.DataFrame, use_age: bool = True):
    df = df.copy()
    y = (df["class"].astype(str) == "bad").astype(int).to_numpy()
    for c in ["duration", "credit_amount", "age"]:
        df[c] = df[c].astype(float)
    # thuộc tính phái sinh do nhóm tự định nghĩa
    df["monthly_payment"] = df["credit_amount"] / df["duration"]
    df["credit_to_age"] = df["credit_amount"] / df["age"]
    df["log_credit_amount"] = np.log1p(df["credit_amount"])
    audit = pd.DataFrame(
        {
            "young": (df["age"] < 25).to_numpy(),
            "female": df["personal_status"].astype(str).str.contains("female").to_numpy(),
        }
    )
    X = df.drop(columns=["class"] + SENSITIVE_DROP)
    if not use_age:
        X = X.drop(columns=["age", "credit_to_age"])
    return X, y, audit


def make_model(name: str, X: pd.DataFrame, seed: int) -> Pipeline:
    cat = [c for c in X.columns if X[c].dtype.name in ("category", "object")]
    num = [c for c in X.columns if c not in cat]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ]
    )
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced", random_state=seed, n_jobs=-1
        )
    else:
        clf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=seed
        )
    return Pipeline([("pre", pre), ("clf", clf)])


def cost(y, reject, ratio):
    fn = np.sum((y == 1) & (~reject))
    fp = np.sum((y == 0) & reject)
    return (ratio * fn + fp) / len(y)


def best_threshold(y, p, ratio):
    grid = np.linspace(0.01, 0.99, 99)
    costs = [cost(y, p >= t, ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


def group_metrics(y, reject, g):
    approve = ~reject
    a1, a0 = approve[g].mean(), approve[~g].mean()
    def rate(mask_true, grp):
        m = mask_true & grp
        return reject[m].mean() if m.sum() else np.nan
    tpr = [rate(y == 1, g), rate(y == 1, ~g)]
    fpr = [rate(y == 0, g), rate(y == 0, ~g)]
    return {
        "approval_group": float(a1),
        "approval_rest": float(a0),
        "dpd": float(abs(a1 - a0)),
        "eod": float(max(abs(tpr[0] - tpr[1]), abs(fpr[0] - fpr[1]))),
        "disparate_impact": float(min(a1, a0) / max(a1, a0)) if max(a1, a0) > 0 else np.nan,
        "n_group_test": int(g.sum()),
    }


def run_one(df, model_name, seed, ratio, use_age=True):
    X, y, audit = prepare(df, use_age)
    idx = np.arange(len(y))
    tr_va, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(tr_va, test_size=0.20, stratify=y[tr_va], random_state=seed)
    m = make_model(model_name, X, seed).fit(X.iloc[tr], y[tr])
    t = best_threshold(y[va], m.predict_proba(X.iloc[va])[:, 1], ratio)
    p = m.predict_proba(X.iloc[te])[:, 1]
    yt, reject = y[te], p >= t
    auc = roc_auc_score(yt, p)
    return {
        "model": model_name, "seed": seed, "ratio": ratio, "use_age": use_age,
        "threshold": t,
        "roc_auc": float(auc), "gini": float(2 * auc - 1),
        "pr_auc": float(average_precision_score(yt, p)),
        "brier": float(brier_score_loss(yt, p)),
        "recall_bad": float(reject[yt == 1].mean()),
        "approval_rate": float((~reject).mean()),
        "cost": float(cost(yt, reject, ratio)),
        "cost_approve_all": float(ratio * yt.mean()),
        "cost_reject_all": float(1 - yt.mean()),
        "age": group_metrics(yt, reject, audit["young"].to_numpy()[te]),
        "sex_illustrative": group_metrics(yt, reject, audit["female"].to_numpy()[te]),
    }


def summarize(rows, keys):
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        out[k] = {"mean": round(float(vals.mean()), 3), "std": round(float(vals.std(ddof=1)), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    args = ap.parse_args()
    df = load_data(args.csv)

    y = (df["class"].astype(str) == "bad")
    young = df["age"].astype(float) < 25
    data_profile = {
        "n": int(len(df)), "bad_rate": round(float(y.mean()), 3),
        "bad_rate_age_lt25": round(float(y[young].mean()), 3),
        "bad_rate_age_ge25": round(float(y[~young].mean()), 3),
        "n_age_lt25": int(young.sum()),
        "personal_status_counts": df["personal_status"].astype(str).value_counts().to_dict(),
    }

    rows = []
    for model in ["logreg", "random_forest", "gradient_boosting"]:
        for seed in SEEDS:
            for ratio in RATIOS:
                rows.append(run_one(df, model, seed, ratio))
    for seed in SEEDS:  # bỏ tuổi: có giảm chênh lệch không?
        rows.append(run_one(df, "random_forest", seed, 5, use_age=False))

    def flat(r):
        return {
            **{k: v for k, v in r.items() if not isinstance(v, dict)},
            **{f"age_{k}": v for k, v in r["age"].items()},
            **{f"sex_{k}": v for k, v in r["sex_illustrative"].items()},
        }

    flat_rows = [flat(r) for r in rows]
    keys = ["threshold", "roc_auc", "gini", "pr_auc", "brier", "recall_bad", "approval_rate",
            "cost", "cost_approve_all", "cost_reject_all", "age_dpd", "age_eod",
            "age_disparate_impact", "sex_dpd", "sex_eod", "age_n_group_test"]
    summary = {}
    for model in ["logreg", "random_forest", "gradient_boosting"]:
        for ratio in RATIOS:
            sel = [r for r in flat_rows if r["model"] == model and r["ratio"] == ratio and r["use_age"]]
            summary[f"{model}|{ratio}:1"] = summarize(sel, keys)
    sel = [r for r in flat_rows if not r["use_age"]]
    summary["random_forest_no_age|5:1"] = summarize(sel, keys)

    out = {"data_profile": data_profile, "summary_4_seeds": summary, "runs": flat_rows}
    (HERE / "baseline_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(json.dumps(data_profile, ensure_ascii=False))
    for k, v in summary.items():
        print(k, {m: f"{s['mean']}±{s['std']}" for m, s in v.items()})


if __name__ == "__main__":
    main()
