"""Train the credit-risk model and save it into models/.  Run it with `make train`.

Method (EDA sections 1.2, 8, 9):
1. Load German Credit (OpenML 31) and translate its labels to the corrected ones.
2. Stratified 80/20 split, seed 42. The 20% test part is NOT used here: ml.evaluate scores it once.
3. On the 80% train part, stratified 5-fold CV repeated 3 times gives out-of-fold (OOF)
   probabilities: each row is scored by models that never saw it.
4. Decision threshold = the one with the lowest business cost (5 x FN + 1 x FP) on the OOF
   probabilities. Fairness (sex on rows where it is known, age group) is measured on OOF too.
5. Refit the pipeline on the whole train part and save:
     models/model.joblib               sklearn Pipeline, raw applicant rows -> P(bad)
     models/metadata.json              version, threshold, CV results, data split fingerprint
     models/monitoring_baseline.json   what the API needs for drift / approval-rate alerts
Then `make push-model` uploads these files to R2 and writes models/manifest.json.
"""

from __future__ import annotations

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

from ml.config import (
    EXCLUDED,
    FAIRNESS_EXCLUDE_GROUPS,
    INPUT_COLUMNS,
    MODELS_DIR,
    MONITORED_FEATURES,
    OPENML_ID,
    POSITIVE_LABEL,
    ROOT,
    SENSITIVE,
    TARGET,
    Settings,
)
from ml.data import add_sensitive_attributes, encode_target, fingerprint, load_german_credit, split
from ml.features import MODEL_COLUMNS, build_pipeline, feature_importance
from ml.metrics import best_threshold, classification_metrics, group_fairness, oof_predict_proba

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
BASELINE_FILE = "monitoring_baseline.json"


def train(df: pd.DataFrame, settings: Settings | None = None, model_version: str = "dev") -> dict:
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
    oof_metrics = classification_metrics(y_train, oof, threshold, settings.cost_fn, settings.cost_fp)
    oof_pred = (oof >= threshold).astype(int)
    oof_fairness = {
        col: group_fairness(y_train, oof_pred, train_df[col], FAIRNESS_EXCLUDE_GROUPS.get(col)) for col in SENSITIVE
    }

    model = pipeline.fit(train_df, y_train)
    model.named_steps["model"].set_params(n_jobs=1)  # the API scores one applicant at a time

    metadata = {
        "model_version": model_version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": {"type": "random_forest", "params": settings.rf_params, "file": MODEL_FILE},
        "decision": {
            "threshold": threshold,
            "rule": f"reject when P({POSITIVE_LABEL}) >= threshold",
            "cost_false_negative": settings.cost_fn,
            "cost_false_positive": settings.cost_fp,
            "theoretical_threshold": settings.cost_fp / (settings.cost_fn + settings.cost_fp),
        },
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
        "cv": {
            "n_splits": settings.cv_splits,
            "n_repeats": settings.cv_repeats,
            "fold_roc_auc_mean": float(np.mean(fold_aucs)),
            "fold_roc_auc_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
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
            for col in MONITORED_FEATURES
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
    version = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{training_commit()[:7]}"
    result = train(load_german_credit(), Settings(), version)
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
