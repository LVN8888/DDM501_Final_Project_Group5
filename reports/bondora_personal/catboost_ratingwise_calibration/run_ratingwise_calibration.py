import argparse
import json
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(1, str(REPOSITORY_ROOT))

from compare_catboost import cat_pool, classifier
from compare_lightgbm import verify_prior
from compare_origination_features import RATING
from compare_xgboost import prepare_data
from ml.bondora_pipeline import BondoraPredictionPipeline, build_calibration_specs
from retune_rating_xgb import INPUTS, TUNE_FOLDS
from train_personal import DATE, PERIODS, TARGET, get_cohort

SEED = 42
BOOTSTRAP = 2000
RATINGS = ["AA", "A", "B", "C", "D", "E", "F", "G"]
EPSILON = 1e-12
METHOD_ORDER = {"Raw CatBoost": 0, "Sigmoid": 1, "Isotonic": 2}


def validation_predictions(data, config):
    parts = []
    for index, (start, end) in enumerate(TUNE_FOLDS, 1):
        fit = get_cohort(data, (PERIODS["final_train"][0], start))
        validation = get_cohort(data, (start, end))
        model = classifier(
            config["depth"], config["l2_leaf_reg"], config["one_hot_max_size"],
            config["positive_weight"], config["iterations"],
        )
        model.fit(cat_pool(fit))
        probabilities = model.predict_proba(cat_pool(validation, with_labels=False), thread_count=4)[:, 1]
        np.testing.assert_allclose(
            roc_auc_score(validation[TARGET].to_numpy(), probabilities),
            config[f"roc_auc_2024_q{index}"], rtol=0, atol=1e-10,
        )
        np.testing.assert_allclose(
            average_precision_score(validation[TARGET].to_numpy(), probabilities),
            config[f"average_precision_2024_q{index}"], rtol=0, atol=1e-10,
        )
        parts.append(validation.select(DATE, TARGET, RATING).with_columns(pl.Series("raw_pd", probabilities)))
        print(f"Recreated CatBoost temporal validation fold {index}: {validation.height:,} rows", flush=True)
    return pl.concat(parts)


def raw_logit(probabilities):
    return logit(np.clip(probabilities, EPSILON, 1 - EPSILON)).reshape(-1, 1)


def fit_adjuster(method, probabilities, labels):
    if method == "Sigmoid":
        model = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000, tol=1e-10)
        model.fit(raw_logit(probabilities), labels)
        if model.coef_[0, 0] <= 0:
            raise ValueError("Sigmoid adjustment must preserve increasing risk direction")
        return model
    if method == "Isotonic":
        return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(probabilities, labels)
    return None


def apply_adjuster(method, model, probabilities):
    if method == "Raw CatBoost":
        return probabilities.copy()
    if method == "Sigmoid":
        return model.predict_proba(raw_logit(probabilities))[:, 1]
    return model.predict(probabilities)


def metric_row(model_name, labels, probabilities):
    return {
        "model": model_name,
        "rows": len(labels),
        "default_rate": float(labels.mean()),
        "mean_predicted_pd": float(probabilities.mean()),
        "pd_minus_observed": float(probabilities.mean() - labels.mean()),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def bin_rows(rating, name, labels, probabilities, minimum_bin=100):
    order = np.argsort(probabilities, kind="stable")
    count = min(10, len(labels) // minimum_bin)
    rows = []
    z = 1.959963984540054
    for bin_number, positions in enumerate(np.array_split(order, count), 1):
        size = len(positions)
        observed = float(labels[positions].mean())
        center = (observed + z**2 / (2 * size)) / (1 + z**2 / size)
        margin = z * np.sqrt(observed * (1 - observed) / size + z**2 / (4 * size**2)) / (1 + z**2 / size)
        rows.append({
            "rating": rating, "prediction_set": name, "bin": bin_number,
            "rows": size, "defaults": int(labels[positions].sum()),
            "mean_predicted_pd": float(probabilities[positions].mean()),
            "observed_default_rate": observed,
            "wilson_95_low": max(0.0, center - margin),
            "wilson_95_high": min(1.0, center + margin),
        })
    return rows


def bootstrap_brier_delta(labels, before, after, rng):
    differences = np.empty(BOOTSTRAP)
    size = len(labels)
    for index in range(BOOTSTRAP):
        rows = rng.integers(0, size, size=size)
        differences[index] = np.mean((after[rows] - labels[rows]) ** 2 - (before[rows] - labels[rows]) ** 2)
    return float(differences.mean()), *map(float, np.quantile(differences, [0.025, 0.975]))


def plot_results(rows, bins, output):
    colors = dict(zip(RATINGS, plt.cm.viridis(np.linspace(0.08, 0.92, len(RATINGS))), strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.2), layout="constrained")
    y_positions = np.arange(len(RATINGS))
    for index, rating in enumerate(RATINGS):
        row = next(item for item in rows if item["rating"] == rating)
        for name, offset, marker, color in (
            ("CatBoost gốc", -0.12, "o", colors[rating]),
            ("Hiệu chỉnh theo rating", 0.12, "D", "#c44e52" if rating == "G" else "#087e75"),
        ):
            gap = row[f"{name}_pd_minus_observed"]
            low = row[f"{name}_gap_ci_low"]
            high = row[f"{name}_gap_ci_high"]
            axes[0].errorbar(
                100 * gap, y_positions[index] + offset,
                xerr=np.array([[100 * (gap - low)], [100 * (high - gap)]]),
                fmt=marker, color=color, markersize=6, capsize=2.5,
                label=name if index == 0 else None,
            )
    axes[0].axvline(0, color="#555555", linestyle="--", linewidth=1)
    axes[0].set_yticks(y_positions, RATINGS)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean predicted PD − observed default rate (percentage points)")
    axes[0].set_ylabel("Rating at origination")
    axes[0].set_title("Calibration gap on the same test\n95% bootstrap interval")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(axis="x", alpha=0.2)

    axes[1].plot([0, 0.5], [0, 0.5], color="#777777", linestyle="--", linewidth=1, label="Ideal")
    for prediction_set, color, style in (
        ("CatBoost gốc", "#52637c", "--"),
        ("Hiệu chỉnh theo rating", "#c44e52", "-"),
    ):
        selected = [row for row in bins if row["rating"] == "G" and row["prediction_set"] == prediction_set]
        axes[1].plot(
            [row["mean_predicted_pd"] for row in selected],
            [row["observed_default_rate"] for row in selected],
            marker="o", markersize=5, linewidth=2, linestyle=style, color=color, label=prediction_set,
        )
    axes[1].set(xlim=(0, 0.5), ylim=(0, 0.5), xlabel="Mean predicted PD (%)", ylabel="Observed default rate (%)")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axes[1].set_title("Rating G reliability\nEqual-count bins")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.suptitle("Bondora PD12 | Raw and rating-wise calibrated CatBoost | Jul–Sep 2025", fontsize=14)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline_cache", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("prior_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    metadata = json.loads((args.model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["features"] == INPUTS and metadata["target"] == TARGET
    data = prepare_data(args.data).with_columns(
        pl.col(RATING).cast(pl.String).str.strip_chars().replace("", None).fill_null("Unknown"),
    )
    dev = validation_predictions(data, metadata["selected_validation_result"])
    calibration_fit = dev.filter(pl.col(DATE) < TUNE_FOLDS[0][1])
    method_validation = dev.filter(
        (pl.col(DATE) >= TUNE_FOLDS[0][1]) & (pl.col(DATE) < date(2024, 6, 1))
    )
    combined_fit = pl.concat([calibration_fit, method_validation])

    decisions = []
    fitted = {}
    for rating in RATINGS:
        fit_group = calibration_fit.filter(pl.col(RATING) == rating)
        validation_group = method_validation.filter(pl.col(RATING) == rating)
        if validation_group.height == 0:
            fitted[rating] = ("Raw CatBoost", None)
            continue
        y_val = validation_group[TARGET].to_numpy().astype(int)
        p_val = validation_group["raw_pd"].to_numpy()
        candidates = [{"model": "Raw CatBoost", "brier": brier_score_loss(y_val, p_val),
                      "log_loss": log_loss(y_val, p_val, labels=[0, 1])}]
        fit_y = fit_group[TARGET].to_numpy().astype(int)
        fit_p = fit_group["raw_pd"].to_numpy()
        for method in ("Sigmoid", "Isotonic"):
            adjuster = fit_adjuster(method, fit_p, fit_y)
            adjusted = apply_adjuster(method, adjuster, p_val)
            candidates.append({
                "model": method,
                "brier": brier_score_loss(y_val, adjusted),
                "log_loss": log_loss(y_val, adjusted, labels=[0, 1]),
            })
        selected = min(candidates, key=lambda row: (row["brier"], row["log_loss"], METHOD_ORDER[row["model"]]))
        final_fit_group = combined_fit.filter(pl.col(RATING) == rating)
        final_model = fit_adjuster(
            selected["model"], final_fit_group["raw_pd"].to_numpy(), final_fit_group[TARGET].to_numpy().astype(int)
        )
        fitted[rating] = (selected["model"], final_model)
        for row in candidates:
            decisions.append({
                "rating": rating,
                "validation_rows": validation_group.height,
                "validation_defaults": int(y_val.sum()),
                "method": row["model"],
                "validation_brier": float(row["brier"]),
                "validation_log_loss": float(row["log_loss"]),
                "selected": row["model"] == selected["model"],
                "refit_rows": final_fit_group.height,
            })
        print(f"{rating}: selected {selected['model']} on Apr–May validation", flush=True)

    test = get_cohort(data, PERIODS["test"])
    base_cols = pl.read_parquet_schema(args.baseline_cache).names()
    test_hash = sha256(test.select(base_cols).write_ipc(None).getvalue()).hexdigest()
    assert test_hash == metadata["test_rows_sha256"]
    source_model = args.model_dir / "bondora_catboost_rating.cbm"
    model = CatBoostClassifier()
    model.load_model(str(source_model))
    calibration_bundle = {
        "features": list(INPUTS),
        "rating_column": RATING,
        "ratings": build_calibration_specs(fitted),
        "fit_period": "out-of-fold predictions from January-May 2024",
        "selection_period": "April-May 2024",
        "selection_metric": "Brier score, then log loss, then simpler method on ties",
    }
    pipeline = BondoraPredictionPipeline(model, calibration_bundle)
    test_features = pd.DataFrame(test.select(INPUTS).to_dict(as_series=False))
    with threadpool_limits(limits=4):
        test_predictions = pipeline.predict_probabilities(test_features)
    raw = test_predictions["raw_pd12"].to_numpy()
    adjusted = test_predictions["calibrated_pd12"].to_numpy()
    labels = test[TARGET].to_numpy().astype(int)
    ratings = test[RATING].to_numpy()
    overall_rows = [
        metric_row("CatBoost gốc", labels, raw),
        metric_row("Hiệu chỉnh theo rating", labels, adjusted),
    ]
    prior = pl.read_csv(args.prior_report / "test_comparison.csv").filter(pl.col("model") == "CatBoost").row(0, named=True)
    verify_prior({"rows": len(labels), "default_rate": float(labels.mean()), "roc_auc": overall_rows[0]["roc_auc"],
                  "average_precision": overall_rows[0]["average_precision"], "brier": overall_rows[0]["brier"]}, prior)

    rng = np.random.default_rng(SEED)
    group_results, bins = [], []
    for rating in RATINGS:
        mask = ratings == rating
        y = labels[mask]
        p_before, p_after = raw[mask], adjusted[mask]
        before = metric_row("CatBoost gốc", y, p_before)
        after = metric_row("Hiệu chỉnh theo rating", y, p_after)
        delta, low, high = bootstrap_brier_delta(y, p_before, p_after, rng)
        chosen = fitted[rating][0]
        group_results.append({
            "rating": rating, "selected_method": chosen, "rows": len(y), "defaults": int(y.sum()),
            "observed_default_rate": float(y.mean()),
            "CatBoost gốc_mean_predicted_pd": before["mean_predicted_pd"],
            "CatBoost gốc_pd_minus_observed": before["pd_minus_observed"],
            "Hiệu chỉnh theo rating_mean_predicted_pd": after["mean_predicted_pd"],
            "Hiệu chỉnh theo rating_pd_minus_observed": after["pd_minus_observed"],
            "brier_raw": before["brier"], "brier_adjusted": after["brier"],
            "brier_delta_adjusted_minus_raw": delta,
            "brier_delta_bootstrap_95_low": low, "brier_delta_bootstrap_95_high": high,
            "log_loss_raw": before["log_loss"], "log_loss_adjusted": after["log_loss"],
            "average_precision_raw": before["average_precision"], "average_precision_adjusted": after["average_precision"],
            "roc_auc_raw": before["roc_auc"], "roc_auc_adjusted": after["roc_auc"],
        })
        bins.extend(bin_rows(rating, "CatBoost gốc", y, p_before))
        bins.extend(bin_rows(rating, "Hiệu chỉnh theo rating", y, p_after))

    # Paired bootstrap intervals for each rating's mean calibration gap.
    for row in group_results:
        mask = ratings == row["rating"]
        y = labels[mask]
        for name, probabilities in (("CatBoost gốc", raw[mask]), ("Hiệu chỉnh theo rating", adjusted[mask])):
            gaps = np.empty(BOOTSTRAP)
            for index in range(BOOTSTRAP):
                sample = rng.integers(0, len(y), size=len(y))
                gaps[index] = probabilities[sample].mean() - y[sample].mean()
            row[f"{name}_gap_ci_low"], row[f"{name}_gap_ci_high"] = map(float, np.quantile(gaps, [0.025, 0.975]))

    overall_delta, overall_low, overall_high = bootstrap_brier_delta(labels, raw, adjusted, rng)
    overall_rows[1].update({
        "brier_delta_adjusted_minus_raw": overall_delta,
        "brier_delta_bootstrap_95_low": overall_low,
        "brier_delta_bootstrap_95_high": overall_high,
    })
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(decisions).write_csv(output / "validation_method_selection.csv")
    pl.DataFrame(overall_rows).write_csv(output / "test_overall_comparison.csv")
    pl.DataFrame(group_results).write_csv(output / "test_by_rating.csv")
    pl.DataFrame(bins).write_csv(output / "test_reliability_bins.csv")
    plot_results(group_results, bins, output / "ratingwise_calibration_comparison.png")
    joblib.dump(fitted, output / "ratingwise_calibrators.joblib", compress=3)
    calibrator_path = output / "ratingwise_calibrators.json"
    calibrator_path.write_text(
        json.dumps(calibration_bundle, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "analysis": "rating_specific_probability_calibration",
        "state": "evaluation_only",
        "features": INPUTS,
        "target": TARGET,
        "test_rows_sha256": test_hash,
        "model_sha256": sha256(source_model.read_bytes()).hexdigest(),
        "calibrator_artifact": calibrator_path.name,
        "calibrator_sha256": sha256(calibrator_path.read_bytes()).hexdigest(),
        "validation_method_selection": "April-May 2024; calibration fits trained on out-of-fold January-March 2024 predictions",
        "refit_after_selection": "January-May 2024 out-of-fold predictions",
        "candidates_per_rating": ["Raw CatBoost", "Sigmoid", "Isotonic"],
        "prediction_pipeline": "ml.bondora_pipeline.BondoraPredictionPipeline",
        "selection_metric": "Brier score, then log loss, then simpler method on ties",
        "test_period": ["2025-07-01", "2025-10-01"],
        "bootstrap_replicates": BOOTSTRAP,
        "bootstrap_seed": SEED,
        "overall_before": overall_rows[0],
        "overall_after": overall_rows[1],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"validation": decisions, "overall": overall_rows, "groups": group_results}, indent=2))


if __name__ == "__main__":
    main()
