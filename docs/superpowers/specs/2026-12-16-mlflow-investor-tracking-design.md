# MLflow tracking for the investor training run

Status: approved by the user on 2026-12-16. Small change, short design.

## Intent

Each run of `python -m ml.run` should leave a record in MLflow, on the server at
`https://mlflow.140-245-112-169.sslip.io`. The team can then compare training runs and candidate models, and later
build automated retraining on top of these records. This replaces the Airflow plan: the team will use a GitHub
Actions schedule and the VPS for retraining, which is a separate design.

## Goals

- One parent run per training in the experiment `investor-credit-risk`. It holds:
  - **params:** the number of trials, the seed, the margin, `START`, the train and holdout windows (dates and row counts), the workbook name and its sha256, and the git commit;
  - **metrics:** the holdout metrics of the selected model at the cost threshold (AP, ROC-AUC, Brier, precision, recall, F1, FN, FP and cost), the majority cost, the cost saving, both thresholds, and the mean predicted rate;
  - **tags:** `selected_model`, `git_commit` and `trigger` (from `TRAINING_TRIGGER`, default `manual`);
  - **artifacts:** the CSV tables and `figures/`;
  - **the model:** logged with `mlflow.sklearn`, bundled with the `ml` package so it loads outside the repo, and registered as `investor-credit-risk`.
- One child run per row of the model comparison, with `cv_ap`, `cv_ap_sd` and `cv_roc_auc`, and the tag `selected=true` on the winner.

## Non-goals and anti-goals

- **Non-goals:** registry and manifest integration, serving the investor model, automated retraining, removing Airflow from the VM, and the three failing German tests on `main`.
- **Anti-goals:**
  - raw data or row-level predictions are uploaded to MLflow;
  - training changes behaviour, or fails, when MLflow is not configured.

## Approaches

1. **One call at the end of `run()`** (chosen): `ml/tracking.py` takes the results the run already holds and logs them in one place, so the steps of the notebook stay untouched.
2. **Autologging (`mlflow.sklearn.autolog`):** rejected. It would log hundreds of CV fits as runs and none of the cost metrics.
3. **Logging inside every step:** rejected. It spreads MLflow calls over Nghiệp's modules for no gain.

## Design

- **`ml/tracking.py`:**
  - `enabled()` is true when `MLFLOW_TRACKING_URI` is set.
  - `log_training(...)` returns the parent run id.
  - `load_env_file(path)` fills in missing environment variables from the repo's `.env`. Only the CLI calls it, so tests are not affected by a developer's `.env`.
- **Authentication:** MLflow reads `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` for Caddy's basic auth. These go in the git-ignored `.env`, with placeholders in `.env.example`.
- **Model format:** the model is serialized with cloudpickle, because MLflow 3.18 defaults to skops, which is not installed.
- **Dependencies:** `mlflow-skinny==3.18.1`, the same version as the server, goes in `requirements-ml.txt`. It is excluded from the API image, because serving does not need it.
- **Tests:**
  - `tests/test_tracking.py` runs the synthetic workflow against a temporary file store (`MLFLOW_ALLOW_FILE_STORE=true`) and checks the runs, the metrics, the artifacts and the registered model.
  - The test is skipped when mlflow is not installed (the API test job).
  - The `ml-test` CI job runs it.
