# Investor Retraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Retrain the investor model on each released month of real loans.
- Compare the challenger with the approved champion on the same holdout.
- Propose the winner through a pull request.
- Record everything in MLflow, and in Grafana through a Pushgateway.

**Architecture:**
- **Schedule:** a GitHub Actions workflow (daily at 05:00 Vietnam time, plus a manual button) scans R2. When there is work, it runs a one-off `trainer` container on the VPS over SSH.
- **Trainer:** `pipeline.retrain` validates the batch, versions the data in R2, trains with `ml.run` (tracked by `ml/tracking.py`), scores both models, uploads a winner and writes `result.json`.
- **Promotion:** the runner turns a winner into a PR that changes `models/investor/manifest.json`. After the merge, CI sets MLflow `@champion`.
- **Cleanup:** Airflow is removed.

**Tech Stack:** Python 3.12, pandas and pyarrow, boto3 (R2), mlflow-skinny 3.18.1, Prometheus Pushgateway, Grafana, GitHub Actions, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-12-16-investor-retraining-design.md` (builds on `2026-12-16-mlflow-investor-tracking-design.md`).

## Global Constraints

- **Data:** real rows from the investor workbook only. No synthetic data outside tests. The workbook and row-level data never go into git or MLflow.
- **R2:** keys live under `pipeline/investor/` in the existing bucket. Datasets and models are never overwritten; the code refuses an existing key.
- **Holdout:** the newest 20% of the eligible labeled loans in the data version, from `ml.split.split_loans`. The compare rule is `cost ≤ champion_cost × 0.99` and `AP ≥ champion_AP − 0.01`, or there is no champion.
- **MLflow:**
  - model `investor-credit-risk`; experiments `investor-credit-risk` (training) and `investor-ingest` (rejections);
  - a winner gets alias `@challenger`; `@champion` is set only by CI after merge;
  - on the VPS the URI is `http://127.0.0.1:5000`.
- **Commit and PR messages:** no AI or Claude attribution lines.
- **Tests:** Python unittest (`python -m unittest`). Tests that need mlflow skip when it is missing.
- **Trainer limits:** `cpus: 1.0`, `nice -n 10`, `RETRAIN_TRIALS` default 1, job timeout 90 minutes.
- **Secrets:**
  - the GitHub PAT exists only as the GitHub secret `PIPELINE_PR_TOKEN`;
  - the VPS holds `R2_*` and nothing for GitHub.

## Review Focus

- **Two runs at once** (a manual click during the scheduled run). Expect the second run to queue, not interleave. This is the workflow `concurrency` in Task 9, and it is checked by `actionlint` and by reading the YAML.
- **A failure half-way through.** A crash after `v<N+1>` is written but before the batch leaves `landing/` must not create `v<N+2>` with the same rows on the next run.
  - The contract rejects rows whose `excel_row` is already in the latest version.
  - **But** a batch that is already fully in the latest version is moved to `processed/` with status `already_ingested`, not rejected.
  - Test in Task 6: `test_rerun_after_crash_skips_ingested_batch`.
- **The champion cannot be loaded** (the alias points to a version whose artifacts are missing). Expect a red run with a clear message, never a silent promotion. Test in Task 6: `test_unloadable_champion_fails`.
- **The workbook has unlabeled rows inside v1** (issued after November 2024 but not matured). `prepare_loans` already drops them, so the challenger and champion holdouts stay identical. Test in Task 1: `test_select_fields_keeps_excel_row_and_drops_unlabeled_in_prepare`.
- **A PR for a model that is already proposed** (the run is re-run). Expect the existing branch and PR to be updated, not a duplicate. Test in Task 7: `test_open_pr_reuses_existing_branch`.

---

### Task 1: Data loading accepts canonical parquet

**Files:**
- Modify: `ml/data.py` (`load_loans`, `select_fields`), `requirements-ml.txt` (add `pyarrow`, pinned to the version installed by uv at execution time)
- Test: `tests/test_pipeline_data.py`

**Interfaces:**
- Produces:
  - `ml.data.load_loans(source)` reads `.parquet` when the suffix is `.parquet`, else the Excel sheet as today;
  - `ml.data.select_fields(raw)`: when `"excel_row"` is a column, it keeps it as is and skips de-duplication.

- [ ] **Step 1: Write the failing tests.** Use the synthetic frame `tests.test_investor.loans()` and add `excel_row = 10..`.
  - `test_load_loans_reads_parquet`: write the frame to parquet, then `load_loans(path)` equals the frame.
  - `test_select_fields_keeps_excel_row_and_drops_unlabeled_in_prepare`: the result's `excel_row` equals the input's, the row count is unchanged, and `ml.split.prepare_loans` drops the rows with a NaN target.
  - `test_select_fields_without_excel_row_unchanged`: today's behaviour, where `excel_row == index + 2` and exact repeats are removed.
- [ ] **Step 2: Run the tests.** `python -m unittest tests.test_pipeline_data -v` must FAIL.
- [ ] **Step 3: Implement.**
  - Branch on `Path(source).suffix == ".parquet"` in `load_loans`.
  - In `select_fields`, when `excel_row` is present, select `["excel_row", *required]` and skip `duplicated()`.
- [ ] **Step 4: Run the tests.** The new tests and `tests.test_investor` must PASS.
- [ ] **Step 5: Commit** with message "Load canonical loan parquet with its workbook row numbers".

### Task 2: R2 storage and dataset versions

**Files:**
- Create: `pipeline/__init__.py` (replaces the Airflow one), `pipeline/config.py`, `pipeline/storage.py`, `pipeline/datasets.py`
- Test: `tests/test_pipeline_datasets.py`

**Interfaces:**
- **Produces `pipeline.config`:**
  - `PREFIX = "pipeline/investor/"`;
  - `HOLD_FROM = "2025-06"` and `HOLD_TO = "2025-10"`;
  - `MIN_BATCH_ROWS = 100`;
  - `COST_IMPROVEMENT = 0.01` and `AP_TOLERANCE = 0.01`;
  - `RETRAIN_TRIALS = int(os.environ.get("RETRAIN_TRIALS", "1"))`.
- **Produces `pipeline.storage.Store`**, a protocol. `R2Store(env)` implements it with boto3 (`R2_*` variables as in `ml.registry`), and `MemoryStore()` (dict-backed) implements it for tests:
  - `list(prefix) -> list[str]` (sorted keys);
  - `exists(key) -> bool`;
  - `get_bytes(key) -> bytes` and `put_bytes(key, data, *, overwrite=False)`, which raises `FileExistsError` when the key exists and overwrite is false;
  - `delete(key)`;
  - `move(src, dst)` (put then delete).
- **Produces `pipeline.datasets`:**
  - `latest_version(store) -> int | None`;
  - `read_version(store, n) -> tuple[pd.DataFrame, dict]`;
  - `write_version(store, n, frame, *, parent, batch) -> dict`. It writes `loans.parquet` and `dataset.json` with the keys `version`, `parent`, `rows`, `labeled_rows`, `issued_from`, `issued_to`, `batches` (a list) and `sha256`.
  - `split_for_bootstrap(canonical, hold_from, hold_to) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]`. It returns v1 (issued before `hold_from`) and the labeled months `{YYYY-MM: frame}`; rows after `hold_to` are dropped.

- [ ] **Step 1: Write the failing tests.**
  - `test_write_and_read_version_roundtrip`: also checks the sha256 of the stored parquet bytes.
  - `test_write_version_refuses_existing`: expects `FileExistsError`.
  - `test_latest_version_picks_highest`: v1, v2 and v10 give 10.
  - `test_split_for_bootstrap_months_labeled_only`: the month keys are sorted, the held months contain no NaN target, and v1's maximum issue date is earlier than `hold_from`.
- [ ] **Step 2: Run the tests** and verify they FAIL.
- [ ] **Step 3: Implement** the three modules. `R2Store` uses `list_objects_v2` with pagination.
- [ ] **Step 4: Run the tests** and verify they PASS.
- [ ] **Step 5: Commit** with message "Version investor loan data in R2".

### Task 3: Data contract for a batch

**Files:**
- Create: `pipeline/contract.py`
- Test: `tests/test_pipeline_contract.py`

**Interfaces:**
- Produces `pipeline.contract.check_batch(batch, latest) -> list[str]`, the problems found (empty means valid). The rules are the spec's section 3 list, one message each.

- [ ] **Step 1: Write the failing tests**, one per rule. Each mutates a valid synthetic batch, one month after `latest`:
  - `test_valid_batch_has_no_problems`;
  - `test_missing_column`;
  - `test_non_numeric_amount`;
  - `test_two_months`;
  - `test_not_newer_than_latest`;
  - `test_target_not_binary`;
  - `test_single_class`;
  - `test_too_few_rows`;
  - `test_duplicate_excel_row`;
  - `test_excel_row_already_ingested`.

  Every test asserts the list contains a message with the rule's keyword, for example `"excel_row already in"`.
- [ ] **Step 2: Run the tests** and verify they FAIL.
- [ ] **Step 3: Implement.** Collect every problem; do not stop at the first one.
- [ ] **Step 4: Run the tests** and verify they PASS.
- [ ] **Step 5: Commit** with message "Check each loan batch against a data contract".

### Task 4: Scoring and the compare rule

**Files:**
- Create: `pipeline/compare.py`
- Test: `tests/test_pipeline_compare.py`

**Interfaces:**
- **Produces `pipeline.compare.score(model, threshold, holdout) -> dict`** with the keys `rows`, `ap`, `auc`, `precision`, `recall`, `false_negatives`, `false_positives` and `cost`.
  - Cost is `5·FN + FP`, where a prediction is positive when `predict_proba ≥ threshold`.
  - The model inputs are `LOAN_INPUTS`, and the target is the `risk` column.
  - It must equal the "Calibrated cost" stage of `ml.evaluate` for the same model and threshold.
- **Produces `pipeline.compare.decide(challenger, champion) -> dict`** with the keys `decision` (`"promote"` or `"keep_champion"`), `cost_delta` and `ap_delta`. `champion=None` gives `promote`.

- [ ] **Step 1: Write the failing tests.**
  - `test_score_matches_evaluate_stage`: run `ml.run.run` on synthetic data in a temporary directory, then compare with `report["stages"]["Calibrated cost"]`.
  - `test_decide_without_champion_promotes`.
  - `test_decide_needs_one_percent_cost`: 0.99× gives promote, 0.995× gives keep.
  - `test_decide_ap_tolerance`: −0.01 gives promote, −0.0101 gives keep.
- [ ] **Step 2: Run the tests** and verify they FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests** and verify they PASS.
- [ ] **Step 5: Commit** with message "Score models on one holdout and decide promotion".

### Task 5: Pushgateway metrics

**Files:**
- Create: `pipeline/metrics.py`
- Test: `tests/test_pipeline_metrics.py`

**Interfaces:**
- **Produces `pipeline.metrics.render(result, duration) -> str`**, in Prometheus text format, with the metric names of spec section 6.
- **Produces `pipeline.metrics.push(text, url=os.environ.get("PUSHGATEWAY_URL"))`.** It sends `PUT {url}/metrics/job/investor_retrain` with `urllib`. It does nothing when `url` is empty, and a push failure is logged, never raised.

- [ ] **Step 1: Write the failing tests.**
  - `test_render_promote_result`: contains `retrain_promoted 1`, both `retrain_holdout_cost{model="champion"}` and `{model="challenger"}`, and `retrain_last_success_timestamp_seconds`.
  - `test_render_rejected_has_no_success_timestamp`.
  - `test_push_without_url_is_noop`.
  - `test_push_failure_does_not_raise`: patch `urllib.request.urlopen` to raise.
- [ ] **Step 2: Run the tests** and verify they FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests** and verify they PASS.
- [ ] **Step 5: Commit** with message "Push retraining metrics to the Pushgateway".

### Task 6: `pipeline.retrain` and `pipeline.bootstrap`

**Files:**
- Create: `pipeline/retrain.py`, `pipeline/bootstrap.py`
- Modify: `ml/tracking.py`. `log_training` gains an optional `tags: dict | None = None` that is merged into the parent's tags; `ml/run.py` passes `tags=` through from a new `run(..., tags=None)` keyword.
- Test: `tests/test_pipeline_retrain.py` (skipped without mlflow)

**Interfaces:**
- **Consumes:** Tasks 1–5, `ml.run.run`, `ml.tracking`, `ml.split.prepare_loans` and `ml.split.split_loans`.
- **Produces `pipeline.retrain.retrain(store, *, release_next=False, workdir: Path) -> dict`**, which is the result. CLI: `python -m pipeline.retrain [--release-next] [--result result.json]`. The exit code is 0, or 2 when the status is `rejected` or `failed`.
  - `status` is one of `no_batch`, `rejected`, `already_ingested`, `promote`, `keep_champion` or `failed`.
  - The other keys are `version`, `mlflow_run_id`, `mlflow_model_version`, `data_version`, `batch`, `trigger`, `metrics: {"challenger": score, "champion": score | None}`, `decision`, `model_key`, `model_sha256`, `train_commit` and `error`.
- **Produces `pipeline.bootstrap.main()`**, CLI `python -m pipeline.bootstrap [--workbook PATH]`. It reads the workbook, applies `select_fields`, calls `split_for_bootstrap`, then writes v1 and `source/<YYYY-MM>.parquet`, and refuses if v1 exists.
- **Champion:**
  - the model is `mlflow.sklearn.load_model("models:/investor-credit-risk@champion")`;
  - the threshold is `MlflowClient().get_run(version.run_id).data.metrics["cost_threshold"]`;
  - when the alias is missing, the champion is `None` and `trigger=bootstrap`.
- **Version:** `<UTC %Y%m%dT%H%M%SZ>-<train_commit[:7]>`. `train_commit` comes from the environment variable `TRAIN_COMMIT`, else `unknown`.

- [ ] **Step 1: Write the failing tests.** Use `MemoryStore`, a temporary `MLFLOW_TRACKING_URI` file store and synthetic loans spread over 2023-10 to 2025-10, then bootstrap them into v1 and months.
  - `test_no_batch_with_champion`;
  - `test_bootstrap_without_champion_promotes_and_sets_challenger_alias`;
  - `test_release_next_moves_oldest_unreleased_month`;
  - `test_rejected_batch_goes_to_rejected_with_reason`;
  - `test_accepted_batch_creates_next_version_and_moves_to_processed`;
  - `test_keep_champion_uploads_nothing`: patch `pipeline.compare.decide` to return `keep_champion`;
  - `test_rerun_after_crash_skips_ingested_batch`;
  - `test_unloadable_champion_fails`.
- [ ] **Step 2: Run the tests** and verify they FAIL.
- [ ] **Step 3: Implement** in the order of spec section 4. Push the metrics and write the result in a `finally` block.
- [ ] **Step 4: Run the tests** and verify they PASS. Then run the full suite: no new failures beyond the three German ones already on main.
- [ ] **Step 5: Commit** with message "Retrain on each released month and propose winners".

### Task 7: Promotion PR and the champion alias

**Files:**
- Create: `pipeline/promote.py`, `pipeline/verify.py`
- Test: `tests/test_pipeline_promote.py`

**Interfaces:**
- **Produces `pipeline.promote.build_manifest(result) -> dict`**, the content of `models/investor/manifest.json`. It holds the keys `model_version`, `model_key`, `sha256`, `data_version`, `mlflow_run_id`, `mlflow_model_version`, `train_commit`, `metrics`, `decision` and `promoted_at`.
- **Produces `pipeline.promote.pr_body(result, run_url, mlflow_url) -> str`**, Markdown with a champion vs challenger table. Columns: metric, champion, challenger and delta. Rows: AP, ROC-AUC, recall, precision, FN, FP and cost.
- **Produces `pipeline.promote.open_pr(api, result, manifest)`.** `api` is a small class `GitHub(token, repo)` with methods `get_ref`, `create_or_update_branch`, `put_file`, `find_open_prs(prefix)`, `create_pr`, `comment` and `close_pr`, all backed by `urllib`. It reuses an existing PR for the same branch and closes older `pipeline/promote-*` PRs with a comment.
  - CLI: `python -m pipeline.promote --result result.json`, using the environment variables `PIPELINE_PR_TOKEN`, `GITHUB_REPOSITORY`, `GITHUB_SERVER_URL`, `GITHUB_RUN_ID` and `MLFLOW_PUBLIC_URL`.
- **Produces `python -m pipeline.verify --manifest models/investor/manifest.json`** (for CI). It downloads the model and the data version through `R2Store`, checks the sha256, re-scores with `compare.score`, and exits 1 on a mismatch above 1e-6.
- **Produces `python -m pipeline.verify --set-champion`.** After the merge, it sets `@champion` to `mlflow_model_version`.

- [ ] **Step 1: Write the failing tests.**
  - `test_manifest_fields`;
  - `test_pr_body_table`;
  - `test_open_pr_creates_branch_file_and_pr`: uses a fake `GitHub` that records calls;
  - `test_open_pr_reuses_existing_branch`;
  - `test_open_pr_closes_older_promotions`;
  - `test_verify_detects_sha_mismatch`: `MemoryStore`.
- [ ] **Step 2: Run the tests** and verify they FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests** and verify they PASS.
- [ ] **Step 5: Commit** with message "Open promotion PRs and verify the investor manifest".

### Task 8: VPS services and monitoring (remove Airflow)

**Files:**
- Delete: `Dockerfile.airflow`, `pipeline/dags/infra_check.py`, `requirements-pipeline.txt`
- Create: `Dockerfile.trainer` (`python:3.12-slim`, `pip install -r requirements-ml.txt`, copies `ml/` and `pipeline/`, runs as a non-root user)
- Modify:
  - `deploy/docker-compose.yml`:
    - drop `x-airflow` and the five Airflow services;
    - add `trainer` (profile `jobs`, `cpus: 1.0`, `mem_limit: 4g`, command `nice -n 10 python -m pipeline.retrain`, env `MLFLOW_TRACKING_URI`, `R2_*`, `PUSHGATEWAY_URL`, `TRAIN_COMMIT`, `RETRAIN_TRIALS`);
    - add `pushgateway` (`prom/pushgateway` pinned, `--web.listen-address=127.0.0.1:9091`);
    - drop the `airflow-logs` volume;
  - `deploy/Caddyfile`: remove the `{$AIRFLOW_HOST}` block;
  - `deploy/.env.example`: remove the `AIRFLOW_*` settings, add commented `R2_*` with a note that the trainer needs them;
  - `deploy/remote-deploy.sh`: the pipeline services are `postgres|mlflow|pushgateway`. Also run `compose build trainer` and export `TRAIN_COMMIT` from the release directory name;
  - `.dockerignore`;
  - `monitoring/prometheus.yml`: job `pushgateway`, `honor_labels: true`, target `127.0.0.1:9091`;
  - `monitoring/alert_rules.yml` and `alert_rules.test.yml`: `CreditRetrainStale` fires when `time() - retrain_last_success_timestamp_seconds > 2*86400` for 10m, or when the metric is absent for 2 days;
  - `monitoring/webhook.py`: a Zalo text for `CreditRetrainStale`;
  - `monitoring/grafana/dashboards/credit-risk.json`: a "Retraining" row with panels for the last success age, last status, champion vs challenger cost, dataset rows, and duration;
  - `deploy/README.md`.

- [ ] **Step 1: Write the failing alert test.** Add the `CreditRetrainStale` cases to `alert_rules.test.yml`: stale fires, fresh does not. Run promtool in Docker as `make monitoring-check` does; it FAILS.
- [ ] **Step 2: Make the edits above.**
- [ ] **Step 3: Verify.**
  - `make monitoring-check` passes;
  - `docker compose config --quiet` with a dummy env passes, `--profile jobs config --services` lists `trainer`, and no `airflow` appears;
  - `docker build -f Dockerfile.trainer .` succeeds and `docker run --rm <img> python -c "import pipeline.retrain, ml.run"` exits 0;
  - Caddy validates;
  - shellcheck passes on `remote-deploy.sh`.
- [ ] **Step 4: Commit** with message "Replace Airflow with a trainer job and a Pushgateway".

### Task 9: Workflows and CI

**Files:**
- Create: `.github/workflows/retrain.yml`
- Modify:
  - `.github/workflows/ci-cd.yml`: remove the job `pipeline` (Airflow stack). Add the job `investor-model`, which runs `pipeline.verify` when `models/investor/manifest.json` changes on a PR, and the `--set-champion` step after a push to `main` changes it. Add the pipeline tests to `ml-test`;
  - `.github/scripts/changed-areas.sh`: `pipeline/*` and `Dockerfile.trainer` map to `pipeline`; `models/investor/manifest.json` maps to `investor_model`;
  - `README.md`.
- **`retrain.yml`:**
  - triggers: `schedule: [{cron: "0 22 * * *"}]`, `workflow_dispatch: {inputs: {release_next: {type: boolean, default: false}}}`;
  - `concurrency: {group: retrain, cancel-in-progress: false}`, `permissions: contents: read`;
  - **job `scan`:** `python -m pipeline.retrain --scan-only` with the read-only `R2_*` secrets. It prints `work=true|false`. `--scan-only` lists `landing/` and `source/` and checks the champion alias through `MLFLOW_*` secrets. **Add `--scan-only` to Task 6's CLI.**
  - **job `train`** (`if: needs.scan.outputs.work == 'true'`, `timeout-minutes: 90`):
    - SSH with `DEPLOY_*` (the same setup as `deploy.yml`) and `-o ServerAliveInterval=60`;
    - run `cd ~/credit-risk/current/deploy && TRAIN_COMMIT=$(basename "$(readlink -f ~/credit-risk/current)") docker compose --project-name credit-risk --env-file ~/credit-risk/shared/.env --profile jobs run --rm trainer python -m pipeline.retrain [--release-next] --result /work/result.json`, with a bind mount so the result reaches the host;
    - `scp` the result back and upload it as an artifact;
    - set the job output `status`.
  - **job `promote`** (`if: status == 'promote'`): checkout, then `python -m pipeline.promote --result result.json` with `PIPELINE_PR_TOKEN`.

- [ ] **Step 1: Write the change-filter test.** Extend the existing simulation in `.github/scripts` if one exists; otherwise add cases to `tests/test_changed_areas.sh`, run with bash: `models/investor/manifest.json` gives `investor_model=true`; `pipeline/retrain.py` gives `pipeline=true` and `ml_tests=true`.
- [ ] **Step 2: Implement** the workflows and the script.
- [ ] **Step 3: Verify.** `actionlint` (Docker) passes, shellcheck passes, and the filter cases pass.
- [ ] **Step 4: Commit** with message "Schedule retraining and verify promoted investor models in CI".

### Task 10: Deploy and the end-to-end demo run (manual, with the user)

- [ ] **Step 1: User setup.**
  - The R2 token goes in the VPS `shared/.env`.
  - The GitHub secrets are `PIPELINE_PR_TOKEN` and `MLFLOW_TRACKING_URI/USERNAME/PASSWORD`.
- [ ] **Step 2: Bootstrap.** Run `python -m pipeline.bootstrap` locally, where the workbook is. Expected: v1 and 5 month files in R2.
- [ ] **Step 3: First run.** Merge the code PR, then click Run on the retrain workflow. Expected: `trigger=bootstrap`, `status=promote`, a PR "Promote investor model …", the MLflow run, `@challenger`, and the Grafana panels filled in.
- [ ] **Step 4: Merge the promotion PR.** Expected: CI `investor-model` is green and `@champion` is set.
- [ ] **Step 5: Release June 2025.** Run with `release_next=true`. Expected: `v2`, then `promote` or `keep_champion` with the deltas in MLflow.
- [ ] **Step 6: Reject a broken file.** Upload a broken file to `landing/` and run. Expected: a red run, the file in `rejected/` with `reason.json`, and an `investor-ingest` run in MLflow.
