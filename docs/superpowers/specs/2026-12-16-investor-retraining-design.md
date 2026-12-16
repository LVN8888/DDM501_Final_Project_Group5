# Automated retraining of the investor model (GitHub Actions + VPS)

**Status:** approved by the user on 2026-12-16. Demo by 2026-12-19.

**Supersedes:** the Airflow design in `2026-12-12-automated-training-pipeline-design.md`, which used German Credit.

**Builds on:** `2026-12-16-mlflow-investor-tracking-design.md`, which covers `ml/tracking.py`.

## 1. Intent

Retrain the investor default model whenever a month of matured loans arrives, compare it with the approved model on the same holdout, and propose the winner through a pull request that a person merges.
- The pipeline runs unattended. Every step is recorded in MLflow (detail) and in Grafana (operations).
- The pipeline never deploys a model by itself.

## 2. Decisions

These were made by the user:
- **No Airflow.**
  - A GitHub Actions schedule (05:00 Asia/Ho_Chi_Minh every day) and a manual button start the pipeline.
  - The runner scans R2. If there is work, it starts a one-off `trainer` container on the VPS over SSH.
- **Data:** the investor Loan Dataset, real rows only. No synthetic data.
- **MLflow aliases:**
  - a winner gets `@challenger`;
  - `@champion` is set only after its pull request is merged.
- **The promotion PR** changes only `models/investor/manifest.json`. Serving the investor model in the API is separate work.
- **The PR is opened with the user's own GitHub token.** It is stored as a GitHub secret, never on the VPS. Branch protection means another teammate approves the PR.
- **Logging:** MLflow (runs, decisions, models) and Grafana via a Prometheus Pushgateway, plus a Zalo alert when retraining stalls.

## 3. Data

All keys live under `pipeline/investor/` in the existing R2 bucket.

| Key | Written by | Content |
|---|---|---|
| `datasets/v<N>/loans.parquet` | bootstrap, retrain | Canonical rows, never overwritten |
| `datasets/v<N>/dataset.json` | bootstrap, retrain | Version, parent, row counts, issue-date range, batches, sha256 |
| `source/<YYYY-MM>.parquet` | bootstrap | Held-back months, released one at a time |
| `landing/<YYYY-MM>.parquet` | release step | A batch waiting to be ingested |
| `processed/`, `rejected/<name>/{file, reason.json}` | retrain | Where a batch ends up |
| `models/<version>/investor_credit_risk.joblib` | retrain (winner) | The model bundle that `ml.export` writes |

**Canonical rows** are the output of `ml.data.select_fields` on the workbook: the required fields plus `excel_row`, with exact repeats removed. `select_fields` keeps an existing `excel_row` column, so pipeline data keeps its workbook order. It then skips de-duplication, because the data has already been de-duplicated. `ml.data.load_loans` reads `.parquet` as well as `.xlsx`.

**Bootstrap** runs once, on a machine that has the workbook and R2 write credentials: `python -m pipeline.bootstrap`.
- `v1` holds every canonical row issued before **2025-06-01**, including the unlabeled ones.
- The labeled rows of **June to October 2025** (one file per issue month) go to `source/`.
- Rows issued after October 2025 are unlabeled and are dropped.
- The script refuses to run if `datasets/v1` exists.

**Data contract** (checked when a batch is ingested). Any failure rejects the batch, which is moved to `rejected/` with every problem listed in `reason.json`:
- the required columns and `excel_row` are present, and numeric columns parse;
- every issue date falls in one calendar month, later than the newest issue date in the latest version;
- the outcome is 0 or 1 on every row, and both values occur;
- at least 100 rows;
- `excel_row` is unique within the batch and does not occur in the latest version.

## 4. One retraining run

Command: `python -m pipeline.retrain` in the `trainer` container. It writes `result.json`.

1. **Check:** MLflow (`tracking.check_connection`) and R2 are reachable.
2. **Find work.** Release first if `--release-next` is given: copy the oldest month in `source/` that is not yet in `processed/` or `landing/` into `landing/`. Then:
   - take the oldest file in `landing/`;
   - with no file and an existing `@champion`, stop with `status=no_batch`;
   - with no `@champion` at all, train on the latest version (`trigger=bootstrap`).
3. **Ingest:** run the contract.
   - On failure: write to `rejected/`, log a run in MLflow experiment `investor-ingest`, and stop with `status=rejected` and exit code 2, so the job shows red.
   - On success: write `v<N+1>` = `v<N>` + batch, then move the batch to `processed/`.
4. **Train:** `ml.run.run(workbook=<local v<N+1> parquet>, trials=RETRAIN_TRIALS)` with tracking on. Its parent run gets tags `data_version`, `batch` and `trigger`.
5. **Score both models on the challenger's holdout** with the same function, `pipeline.compare.score(model, threshold, holdout)`.
   - The holdout is the newest 20% of `v<N+1>`.
   - The champion's model is `models:/investor-credit-risk@champion`, and its threshold is the `cost_threshold` metric of its run.
   - **No leakage:** the champion was trained on older rows, because the 80% boundary only moves forward.
6. **Decide** (`pipeline/config.py`). The challenger wins when both hold, or when there is no champion:
   - `cost ≤ champion cost × (1 − 0.01)`;
   - `AP ≥ champion AP − 0.01`.

   The pipeline logs `champion_*` metrics, the deltas and the tag `decision=promote|keep_champion` on the challenger run.
7. **Winner:** upload the bundle to `models/<version>/`, record its sha256, and set alias `@challenger` on the new MLflow version.
8. **Always**, including on failure: push to the Pushgateway and write `result.json`. It holds `status`, `version`, `mlflow_run_id`, `mlflow_model_version`, `data_version`, `batch`, the metrics of both models and the R2 files.

## 5. GitHub Actions (`.github/workflows/retrain.yml`)

- **Triggers:**
  - `schedule: cron "0 22 * * *"` (05:00 in Vietnam);
  - `workflow_dispatch` with an input `release_next` (boolean, for demos).
- **Concurrency:** `concurrency: retrain` (never two at once), `timeout-minutes: 90`.
- **Job `scan`:**
  - lists `landing/` and `source/` with the read-only R2 secrets, and checks for `@champion`;
  - continues only if there is a batch, `release_next` is set, or no champion exists.
- **Job `train`:**
  - SSH into the VM with the existing `DEPLOY_*` secrets;
  - run `docker compose run --rm trainer python -m pipeline.retrain [--release-next]`;
  - copy `result.json` back and upload it as an artifact.
- **Job `promote`** (only if `status=promote`), using secret `PIPELINE_PR_TOKEN`, the user's PAT:
  - create branch `pipeline/promote-<version>` from `main`;
  - commit `models/investor/manifest.json`, which holds the version, R2 key and sha256, data version, MLflow run and model version, metrics of both models, and the training commit;
  - open the PR "Promote investor model <version>" with a champion vs challenger table and links to the MLflow run and the Actions run;
  - close older open `pipeline/promote-*` PRs.
- **CI on the PR (new job `investor-model`)**, run when `models/investor/manifest.json` changes:
  - download the bundle and dataset from R2 and verify the sha256;
  - re-score on the holdout;
  - fail if the cost or AP differs from the manifest by more than 1e-6.
- **After merge** (push to `main` that changes the manifest): set alias `@champion` to the manifest's MLflow version, with secrets `MLFLOW_TRACKING_URI/USERNAME/PASSWORD`.

## 6. VPS

- **Remove:** the four Airflow services, `airflow-init`, `Dockerfile.airflow`, `pipeline/dags/`, `requirements-pipeline.txt`, the Caddy `airflow.` host, the `AIRFLOW_*` settings and the CI job "Training pipeline stack". The Airflow volume becomes unused. Postgres stays for MLflow.
- **`trainer` service:**
  - image `Dockerfile.trainer` (`python:3.12-slim`, `requirements-ml.txt`, `ml/`, `pipeline/`);
  - compose profile `jobs`, so `up` never starts it;
  - host network, `cpus: 1.0`, `mem_limit: 4g`, command run under `nice -n 10`;
  - environment: `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`, `R2_*`, `PUSHGATEWAY_URL=http://127.0.0.1:9091`.
- **`pushgateway` service** (`prom/pushgateway`, pinned), listening on 127.0.0.1:9091. Prometheus scrapes it with `honor_labels: true`.
- **Metrics** (job `investor_retrain`):
  - `retrain_last_run_timestamp_seconds{status}`, `retrain_last_success_timestamp_seconds`, `retrain_duration_seconds`;
  - `retrain_dataset_rows`;
  - `retrain_holdout_cost{model}`, `retrain_holdout_ap{model}`, with `model` = challenger or champion;
  - `retrain_promoted`, 1 when the last run proposed a model.
- **Grafana:** a "Retraining" row in the existing dashboard.
- **Alert:** `CreditRetrainStale`. It fires when no run has succeeded for 2 days. A Zalo message text is added to the receiver.

## 7. Testing

- **Unit tests** on synthetic frames, with fakes for R2, GitHub and the Pushgateway:
  - each contract rule;
  - dataset versioning (append-only, parent, sha256);
  - release order;
  - the compare rule at its edges;
  - building the manifest and the PR body;
  - `retrain` end to end against a local MLflow store and a fake R2. Cases: no batch, rejected batch, bootstrap without a champion, promote, and keep.
- `promtool` tests for the new alert.
- **End to end on the VPS** (manual, for the demo):
  1. bootstrap;
  2. first run, which opens a bootstrap PR;
  3. merge it, which sets `@champion`;
  4. release June 2025, then expect `promote` or `keep_champion`;
  5. drop a broken file and expect `rejected`.

## 8. Setup the user does

- An **R2 token for the VPS** (Object Read & Write on the bucket), as `R2_*` in `~/credit-risk/shared/.env`.
- **GitHub secrets:**
  - `PIPELINE_PR_TOKEN`: the user's PAT, with contents and pull requests write;
  - `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`.
- **Branch protection** on `main` (owner LVN8888).

## 9. Left to the builder

- Panel layout.
- The exact `RETRAIN_TRIALS` value. The default is 1, to keep a VPS run near 20–30 minutes.
- Logging format.
