"""Bộ rule-based dựng từ nguyên tắc công khai của APRA (APS 220, APG 223),
quy đổi sang các cột của German Credit. Đánh giá trên đúng các lần chia
của baseline_experiment.py (4 seed, test 20%, phân tầng) với chi phí 5·FN + 1·FP.

Chạy:  python phan_tich/rule_based_experiment.py
Kết quả: phan_tich/rule_based_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
SEEDS = [42, 7, 1, 2024]
RATIO = 5


def load() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    df = fetch_openml(data_id=31, as_frame=True, data_home=str(HERE / ".openml_cache")).frame
    for c in df.columns:
        df[c] = df[c].astype(str) if df[c].dtype.name == "category" else df[c].astype(float)
    return df


# Mỗi rule: (mã, nguồn, mô tả, hành động, hàm điều kiện)
RULES = [
    ("R1", "APS 220, APG 223 – khả năng trả nợ", "Tài khoản vãng lai âm và thời hạn > 24 tháng", "reject",
     lambda d: (d.checking_status == "<0") & (d.duration > 24)),
    ("R2", "APG 223 – khoản vay rủi ro cao", "Số tiền vay > 10.000 DM", "refer",
     lambda d: d.credit_amount > 10000),
    ("R3", "APG 223 – khoản vay rủi ro cao", "Thời hạn > 36 tháng", "refer",
     lambda d: d.duration > 36),
    ("R4", "APG 223 – khả năng trả nợ, đệm tài chính", "Trả góp mức 4 và tiết kiệm < 100 DM", "refer",
     lambda d: (d.installment_commitment == 4) & (d.savings_status == "<100")),
    ("R5", "APG 223 – xác minh thu nhập", "Thất nghiệp hoặc đi làm < 1 năm", "refer",
     lambda d: d.employment.isin(["unemployed", "<1"])),
    ("R6", "APS 220 – đánh giá khả năng trả nợ", "Tài khoản vãng lai âm và tiết kiệm < 100 DM", "refer",
     lambda d: (d.checking_status == "<0") & (d.savings_status == "<100")),
]


def decide(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    reject = np.zeros(len(d), bool)
    refer = np.zeros(len(d), bool)
    for _, _, _, action, f in RULES:
        m = f(d).to_numpy()
        if action == "reject":
            reject |= m
        else:
            refer |= m
    return reject, refer & ~reject


def evaluate(y, reject, young):
    fn = np.sum((y == 1) & ~reject)
    fp = np.sum((y == 0) & reject)
    appr = ~reject
    a1, a0 = appr[young].mean(), appr[~young].mean()
    return {
        "cost": float((RATIO * fn + fp) / len(y)),
        "recall_bad": float(reject[y == 1].mean()),
        "approval_rate": float(appr.mean()),
        "age_dpd": float(abs(a1 - a0)),
        "age_disparate_impact": float(min(a1, a0) / max(a1, a0)),
    }


def main():
    df = load()
    y_all = (df["class"] == "bad").astype(int).to_numpy()
    per_rule = []
    for code, src, desc, action, f in RULES:
        m = f(df).to_numpy()
        per_rule.append({"rule": code, "source": src, "condition": desc, "action": action,
                         "hit_rate": round(float(m.mean()), 3), "bad_rate_hit": round(float(y_all[m].mean()), 3)})

    rows = []
    for seed in SEEDS:
        idx = np.arange(len(df))
        _, te = train_test_split(idx, test_size=0.20, stratify=y_all, random_state=seed)
        d, y = df.iloc[te], y_all[te]
        young = (d.age < 25).to_numpy()
        reject, refer = decide(d)
        strict = evaluate(y, reject | refer, young)       # hồ sơ "chuyển người xem" bị từ chối
        lenient = evaluate(y, reject, young)              # hồ sơ "chuyển người xem" được duyệt
        rows.append({"seed": seed, "refer_rate": float(refer.mean()),
                     "bad_rate_refer": float(y[refer].mean()) if refer.any() else None,
                     "bad_rate_auto_approve": float(y[~reject & ~refer].mean()),
                     "strict": strict, "lenient": lenient})

    def ms(vals):
        v = np.array(vals, float)
        return {"mean": round(float(v.mean()), 3), "std": round(float(v.std(ddof=1)), 3)}

    summary = {"refer_rate": ms([r["refer_rate"] for r in rows]),
               "bad_rate_refer": ms([r["bad_rate_refer"] for r in rows]),
               "bad_rate_auto_approve": ms([r["bad_rate_auto_approve"] for r in rows])}
    for mode in ["strict", "lenient"]:
        summary[mode] = {k: ms([r[mode][k] for r in rows]) for k in rows[0][mode]}

    out = {"rules": per_rule, "summary_4_seeds": summary, "runs": rows}
    (HERE / "rule_based_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(per_rule, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
