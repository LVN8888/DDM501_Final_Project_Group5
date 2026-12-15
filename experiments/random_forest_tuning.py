"""Compare the current forest with eight alternatives on the German Credit split."""

from __future__ import annotations

import sys
from dataclasses import replace
from itertools import product

from ml.train import train

from ml.config import Settings
from ml.data import load_german_credit
from ml.evaluate import evaluate

BASELINE = (8, 1)
GRID = tuple(product((4, 6, 8), (1, 3, 5)))


def fairness_passes(fairness: dict, settings: Settings) -> bool:
    return all(
        fairness[group]["demographic_parity_difference"] <= limits["max_demographic_parity_difference"]
        and fairness[group]["equalized_odds_difference"] <= limits["max_equalized_odds_difference"]
        for group, limits in settings.fairness_gates.items()
    )


def ranking_key(result: dict, settings: Settings) -> tuple[bool, float, float]:
    cv = result["metadata"]["cv"]
    return (not fairness_passes(cv["fairness"], settings), cv["oof"]["business_cost"], -cv["oof"]["roc_auc"])


def main() -> None:
    settings = Settings()
    data = load_german_credit()
    runs = {}
    for depth, leaf_size in GRID:
        candidate = replace(
            settings,
            rf_params={**settings.rf_params, "max_depth": depth, "min_samples_leaf": leaf_size},
        )
        print(f"Training max_depth={depth}, min_samples_leaf={leaf_size}", file=sys.stderr, flush=True)
        runs[depth, leaf_size] = train(data, candidate, model_version=f"rf-depth-{depth}-leaf-{leaf_size}")

    ranked = sorted(GRID, key=lambda params: ranking_key(runs[params], settings))
    challenger = next(params for params in ranked if params != BASELINE)
    baseline_metadata = runs[BASELINE]["metadata"]
    split = baseline_metadata["data"]
    env = baseline_metadata["environment"]
    versions = ", ".join(f"{name} {version}" for name, version in env["packages"].items())
    print(
        f"# Tối ưu Random Forest trên German Credit\n\n"
        f"Cả 9 cấu hình giữ {settings.rf_params['n_estimators']} cây, cùng pipeline và split phân tầng "
        f"{split['train_rows']}/{split['test_rows']} (seed {settings.seed}). "
        f"Dùng {settings.cv_splits}-fold CV phân tầng, lặp {settings.cv_repeats} lần trên tập train. "
        f"Mỗi cấu hình chọn ngưỡng riêng trên xác suất out-of-fold (OOF) để tối thiểu hóa "
        f"chi phí ({settings.cost_fn:g} × FN + {settings.cost_fp:g} × FP) / số hồ sơ.\n\n"
        "Trong 8 cấu hình mới, ưu tiên cấu hình đạt tiêu chí fairness trên OOF, "
        "sau đó xét chi phí OOF thấp nhất và ROC-AUC OOF cao nhất nếu hòa. "
        "Chỉ baseline và ứng viên đã chọn được đo trên tập test, với ngưỡng đã chốt từ OOF.\n\n"
        "## Kết quả OOF (tập train)\n\n"
        "| Max depth | Min samples leaf | Ngưỡng | ROC-AUC | Recall bad | Chi phí/hồ sơ | "
        "Giới tính DPD / EOD | Nhóm tuổi DPD / EOD | Đạt fairness | Ghi chú |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|"
    )
    for params in ranked:
        depth, leaf_size = params
        cv = runs[params]["metadata"]["cv"]
        oof, fairness = cv["oof"], cv["fairness"]
        sex, age = (fairness[group] for group in ("sex", "age_group"))
        passed = "Có" if fairness_passes(fairness, settings) else "Không"
        label = {BASELINE: "Baseline", challenger: "Ứng viên"}.get(params, "")
        print(
            f"| {depth} | {leaf_size} | {oof['threshold']:.2f} | {oof['roc_auc']:.4f} | "
            f"{oof['recall_bad']:.2%} | {oof['business_cost']:.4f} | "
            f"{sex['demographic_parity_difference']:.4f} / {sex['equalized_odds_difference']:.4f} | "
            f"{age['demographic_parity_difference']:.4f} / {age['equalized_odds_difference']:.4f} | "
            f"{passed} | {label} |"
        )

    print(
        "\nDPD là chênh lệch tỷ lệ duyệt. EOD là chênh lệch lớn nhất giữa TPR và FPR. "
        "Chỉ so sánh giới tính trên hồ sơ có giới tính xác định.\n\n"
        "## Kiểm tra baseline và ứng viên trên tập test\n\n"
        "| Cấu hình (depth, leaf) | ROC-AUC | PR-AUC | Recall bad | FN | FP | Chi phí/hồ sơ | Tiêu chí phát hành |\n"
        "|---|---:|---:|---:|---:|---:|---:|---|"
    )
    failures = []
    for params, label in ((BASELINE, "Baseline"), (challenger, "Ứng viên")):
        run = runs[params]
        report = evaluate(run["model"], run["metadata"], data, settings)
        test = report["test"]
        status = "Đạt" if report["passed"] else "Chưa đạt"
        print(
            f"| {label} {params} | {test['roc_auc']:.4f} | {test['pr_auc']:.4f} | "
            f"{test['recall_bad']:.2%} | {test['fn']} | {test['fp']} | {test['business_cost']:.4f} | {status} |"
        )
        for gate in report["gates"]:
            if not gate["passed"]:
                failures.append(f"- {label} {params}: {gate['name']} = {gate['value']:.4f} (yêu cầu {gate['rule']}).")
    if failures:
        print("\n" + "\n".join(failures))

    print(
        "\n## Tái lập kết quả\n\n"
        "Cài `requirements-ml.txt`, rồi chạy lệnh sau từ thư mục gốc repo.\n\n"
        "```powershell\n"
        "python -X utf8 -m experiments.random_forest_tuning\n"
        "```\n\n"
        f"- Nguồn dữ liệu là {split['source']}.\n"
        f"- Tập test có SHA-256 `{split['test_fingerprint']}`.\n"
        f"- Thí nghiệm chạy trên Python {env['python']}, {versions}."
    )


if __name__ == "__main__":
    main()
