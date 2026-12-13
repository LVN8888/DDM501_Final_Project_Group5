"""Train the notebook workflow and save the calibrated model for serving."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml import data_cleaning, feature_engineering
from ml.calibration import calibrate_model
from ml.config import (
    EXCLUDED,
    FAIRNESS_EXCLUDE_GROUPS,
    INPUT_COLUMNS,
    MODELS_DIR,
    MONITORED_FEATURES,
    OPENML_ID,
    POSITIVE_LABEL,
    REPORTS_DIR,
    ROOT,
    SENSITIVE,
    TARGET,
    Settings,
)
from ml.data import add_sensitive_attributes, encode_target, fingerprint, split
from ml.eda import write_eda
from ml.features import MODEL_COLUMNS, build_pipeline, feature_importance
from ml.metrics import best_threshold, classification_metrics, group_fairness, oof_predict_proba
from ml.model_build import build_models, compare_models
from ml.split import FOLDS, SEED, TEST_SIZE, split_data
from ml.threshold import COST_FN, COST_FP, select_threshold
from ml.tuning import tune_xgboost

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
BASELINE_FILE = "monitoring_baseline.json"


def train(
    df: pd.DataFrame, settings: Settings | None = None, model_version: str = "dev",
    *, jobs: int = 1, output: Path | None = None,
) -> dict:
    """Train on raw Kaggle rows. Retain the OpenML experiment for its distinct schema."""
    if "class" in df and "risk" not in df.columns.str.strip().str.lower():
        return _train_openml(df, settings, model_version)

    settings = Settings(seed=SEED, test_size=TEST_SIZE, cv_splits=FOLDS, cv_repeats=1, cost_fn=COST_FN, cost_fp=COST_FP)
    data = data_cleaning.prepare_data(df)
    train_df, test_df = split_data(data)
    inputs = list(feature_engineering.INPUT_COLUMNS)
    X, y = train_df[inputs], train_df[data_cleaning.TARGET]
    if output is not None:
        write_eda(df, train_df, output / "eda")

    models = build_models()
    comparison = compare_models(models, X, y, jobs)
    search = tune_xgboost(models["XGBoost"], X, y, jobs)
    leader = comparison.iloc[0]
    name = leader["model"]
    selected = models[name]
    mean, std = leader["roc_auc"], leader["roc_auc_std"]
    if search.best_score_ > mean:
        name, selected = "Tuned XGBoost", search.best_estimator_
        mean, std = search.best_score_, search.cv_results_["std_test_score"][search.best_index_]

    model, oof = calibrate_model(selected, X, y, jobs)
    threshold, sweep = select_threshold(y, oof)
    if output is not None:
        comparison.to_csv(output / "model_comparison.csv", index=False)
        sweep.to_csv(output / "threshold_sweep.csv", index=False)

    result = _result(model, model_version, settings, train_df, y, oof, threshold, ["credit_amount", "duration"])
    result["metadata"].update({
        "model": {"type": name, "calibration": "sigmoid", "file": MODEL_FILE},
        "features": {
            "input_columns": inputs,
            "excluded_from_model": ["age", "sex"],
            "categories": {
                col: sorted(X[col].fillna("unknown").unique().tolist())
                for col in feature_engineering.CATEGORICAL_FEATURES
            },
        },
        "data": {
            "source": data_cleaning.KAGGLE_DATASET,
            "rows": len(data),
            "bad_rate": float(data[data_cleaning.TARGET].mean()),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "test_fingerprint": data_cleaning.fingerprint(test_df),
        },
        "xgboost_best_cv_roc_auc": search.best_score_,
        "xgboost_best_parameters": search.best_params_,
    })
    result["metadata"]["cv"].update(fold_roc_auc_mean=float(mean), fold_roc_auc_std=float(std))
    return result


def _train_openml(df: pd.DataFrame, settings: Settings | None = None, model_version: str = "dev") -> dict:
    """Fit on the train split of ``df`` (corrected, validated rows). Returns model, metadata, baseline."""
    settings = settings or Settings()
    df = add_sensitive_attributes(df)
    train_df, test_df = split(df, settings)
    y_train = encode_target(train_df[TARGET])

    # Model choice on the train part only: OOF probabilities -> threshold, CV metrics, fairness.
    pipeline = build_pipeline(settings.rf_params, settings.seed, n_jobs=-1)
    oof, fold_aucs = oof_predict_proba(
        pipeline, train_df, y_train, settings.cv_splits, settings.cv_repeats, settings.seed
    )
    threshold = best_threshold(y_train, oof, settings.cost_fn, settings.cost_fp)
    model = pipeline.fit(train_df, y_train)
    model.named_steps["model"].set_params(n_jobs=1)  # the API scores one applicant at a time

    result = _result(model, model_version, settings, train_df, y_train, oof, threshold, MONITORED_FEATURES)
    result["metadata"]["cv"].update(
        fold_roc_auc_mean=float(np.mean(fold_aucs)),
        fold_roc_auc_std=float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
    )
    result["metadata"].update({
        "model": {"type": "random_forest", "params": settings.rf_params, "file": MODEL_FILE},
        "features": {
            "input_columns": INPUT_COLUMNS,
            "model_columns": MODEL_COLUMNS,
            "excluded_from_model": EXCLUDED,
            "importance": feature_importance(model),
        },
        "data": {
            "source": f"OpenML {OPENML_ID} (German Credit), labels corrected (Groemping 2019)",
            "rows": int(len(df)),
            "bad_rate": float(encode_target(df[TARGET]).mean()),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "test_fingerprint": fingerprint(test_df),
        },
    })
    return result


def _result(model, model_version, settings, train_df, y_train, oof, threshold, monitored):
    oof_metrics = classification_metrics(y_train, oof, threshold, settings.cost_fn, settings.cost_fp)
    oof_pred = (oof >= threshold).astype(int)
    oof_fairness = {
        col: group_fairness(y_train, oof_pred, train_df[col], FAIRNESS_EXCLUDE_GROUPS.get(col)) for col in SENSITIVE
    }

    metadata = {
        "model_version": model_version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "decision": {
            "threshold": threshold,
            "rule": f"reject when P({POSITIVE_LABEL}) >= threshold",
            "cost_false_negative": settings.cost_fn,
            "cost_false_positive": settings.cost_fp,
            "theoretical_threshold": settings.cost_fp / (settings.cost_fn + settings.cost_fp),
        },
        "cv": {
            "n_splits": settings.cv_splits,
            "n_repeats": settings.cv_repeats,
            "oof": oof_metrics,
            "fairness": oof_fairness,
        },
        "settings": asdict(settings),
        "environment": {
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name) for name in ("scikit-learn", "pandas", "numpy", "joblib")
            },
        },
    }
    baseline = {
        "model_version": model_version,
        "decision_threshold": threshold,
        "approval_rate": oof_metrics["approval_rate"],
        "numeric_features": {
            col: {"mean": float(train_df[col].mean()), "stddev": float(train_df[col].std(ddof=1))}
            for col in monitored
        },
    }
    return {"model": model, "metadata": metadata, "baseline": baseline}


def save(result: dict, models_dir: Path = MODELS_DIR) -> list[Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = [models_dir / MODEL_FILE, models_dir / METADATA_FILE, models_dir / BASELINE_FILE]
    joblib.dump(result["model"], paths[0])
    paths[1].write_text(json.dumps(result["metadata"], indent=2) + "\n", encoding="utf-8")
    paths[2].write_text(json.dumps(result["baseline"], indent=2) + "\n", encoding="utf-8")
    return paths


def training_commit(root: Path = ROOT) -> str:
    """The commit `make train` recorded (models/.train_commit), else HEAD."""
    marker = root / "models" / ".train_commit"
    if marker.exists():
        return marker.read_text(encoding="utf-8").strip()
    print("warning: no models/.train_commit; use `make train` so the model can be pushed", file=sys.stderr)
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    version = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{training_commit()[:7]}"
    result = train(data_cleaning.load_data(args.csv), model_version=version, jobs=args.jobs, output=REPORTS_DIR)
    for path in save(result):
        print(f"saved {path.relative_to(ROOT).as_posix()}")
    meta = result["metadata"]
    oof = meta["cv"]["oof"]
    print(f"model {version}")
    print(
        f"CV ROC-AUC {meta['cv']['fold_roc_auc_mean']:.3f} +/- {meta['cv']['fold_roc_auc_std']:.3f}"
        f" | threshold {meta['decision']['threshold']:.2f}"
        f" | OOF recall(bad) {oof['recall_bad']:.2f}, approval {oof['approval_rate']:.2f},"
        f" cost {oof['business_cost']:.3f}"
    )
    for col, fair in meta["cv"]["fairness"].items():
        print(
            f"OOF fairness {col}: DPD {fair['demographic_parity_difference']:.3f},"
            f" EOD {fair['equalized_odds_difference']:.3f}"
        )
    print("next: make push-model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
