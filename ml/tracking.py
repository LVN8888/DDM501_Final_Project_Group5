"""Step 13 · Record the training run in MLflow (optional).

Active only when MLFLOW_TRACKING_URI is set; otherwise training is unchanged. MLflow reads
MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD for the server's basic auth.
The raw workbook and row-level predictions are never uploaded, only the workbook's sha256.
"""

import hashlib
import os
import subprocess
from pathlib import Path

from ml.config import DATE, MARGIN, ROOT, SEED, START

EXPERIMENT = "investor-credit-risk"
REGISTERED_MODEL = "investor-credit-risk"
# Aggregate tables only: credit_risk_assessment.csv and worst_errors.csv hold rows and stay local.
TABLES = (
    "model_comparison",
    "evaluation",
    "policy_summary",
    "validation_costs",
    "feature_importance",
    "training_numeric",
    "training_categories",
)


def enabled():
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def check_connection():
    """Reach the server and create the experiment before training, so a bad URI, password or
    certificate fails in seconds instead of after the whole run."""
    import mlflow

    mlflow.set_experiment(EXPERIMENT)


def load_env_file(path):
    """Set variables from a KEY=VALUE file that are not already in the environment."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        os.environ.setdefault(key, value.strip("'\""))


def file_sha256(path):
    path = Path(path)
    if not path.is_file():
        return "unknown"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit():
    for name in ("TRAIN_COMMIT", "GITHUB_SHA"):  # TRAIN_COMMIT: the trainer image has no .git
        if os.environ.get(name):
            return os.environ[name]
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    except OSError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _window(part):
    dates = part[DATE]
    return str(dates.min().date()), str(dates.max().date())


def log_training(output, report, comparison, model, train, holdout, *, trials, workbook, tags=None):
    """Log one parent run with a child run per candidate and register the model. Returns the parent run id.

    ``tags`` (e.g. data_version, batch, trigger from the retraining pipeline) override the default tags."""
    import mlflow
    import mlflow.sklearn

    output = Path(output)
    selected = report["selected_model"]
    cost, majority = report["stages"]["Calibrated cost"], report["stages"]["Majority"]
    commit = git_commit()
    train_from, train_to = _window(train)
    holdout_from, holdout_to = _window(holdout)

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"train {commit[:7]}") as run:
        trigger = os.environ.get("TRAINING_TRIGGER", "manual")
        mlflow.set_tags({"selected_model": selected, "git_commit": commit, "trigger": trigger, **(tags or {})})
        mlflow.log_params(
            {
                "trials": trials,
                "seed": SEED,
                "margin": MARGIN,
                "start": START.date().isoformat(),
                "train_rows": len(train),
                "train_from": train_from,
                "train_to": train_to,
                "holdout_rows": len(holdout),
                "holdout_from": holdout_from,
                "holdout_to": holdout_to,
                "workbook": Path(workbook).name,
                "workbook_sha256": file_sha256(workbook),
            }
        )
        mlflow.log_metrics(
            {
                **{f"holdout_{key}": float(cost[key]) for key in ("ap", "auc", "brier", "precision", "recall", "f1")},
                "holdout_false_negatives": float(cost["false_negatives"]),
                "holdout_false_positives": float(cost["false_positives"]),
                "holdout_cost": float(cost["cost"]),
                "holdout_eur": float(cost["eur"]),
                "holdout_gap_ap": float(report["gap_ap"]),
                "holdout_gap_auc": float(report["gap_auc"]),
                "majority_cost": float(majority["cost"]),
                "cost_saving": 1 - cost["cost"] / majority["cost"],
                "cost_threshold": float(report["cost_threshold"]),
                "screening_threshold": float(report["threshold"]),
                "f1_threshold": float(report["f1_threshold"]),
                "f2_threshold": float(report["f2_threshold"]),
                "previous_threshold": float(report["previous_threshold"]),
                "target_recall": float(report["target_recall"]),
                "holdout_f2": float(cost["f2"]),
                **{
                    f"{prefix}_{metric}": float(report["stages"][stage][metric])
                    for prefix, stage in [("screening", "Screening"), ("max_f2", "Maximum F2")]
                    for metric in ("precision", "recall", "f2")
                },
                "mean_predicted": float(report["predicted"]),
            }
        )
        for row in comparison.to_dict("records"):
            with mlflow.start_run(run_name=row["Model"], nested=True):
                mlflow.set_tag("selected", str(row["Model"] == selected).lower())
                mlflow.log_metrics(
                    {"cv_ap": float(row["AP"]), "cv_ap_sd": float(row["Fold SD"]), "cv_roc_auc": float(row["ROC-AUC"])}
                )
        for name in TABLES:
            if (output / f"{name}.csv").exists():
                mlflow.log_artifact(str(output / f"{name}.csv"))
        if (output / "figures").is_dir():
            mlflow.log_artifacts(str(output / "figures"), "figures")
        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=REGISTERED_MODEL,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            code_paths=[str(Path(__file__).parent)],  # the pipeline calls ml.tuning.log_odds
        )
        return run.info.run_id
