# Automated training pipeline: data ingest, Airflow, MLflow, champion vs challenger

Date: 2026-12-12. Status: draft for approval.

## 1. Intent

Training is manual today. A team member runs `make train` and then `make push-model` on their own machine and opens a PR that updates `models/manifest.json`. CI then evaluates that registered model against seven fixed gates (`ml/evaluate.py`). Two things are missing: nothing reacts when new data arrives, and nothing compares a new model with the one in production.

The goal is a continuous-training pipeline (MLOps maturity level 1) that runs on the existing Oracle VM:

1. New labelled data arrives as a batch file.
2. The pipeline validates the batch and versions the training data.
3. It retrains, evaluates on the fixed test split, and compares the challenger with the production model (the champion).
4. If the challenger wins, it registers the model and opens a promotion PR.
5. A person reviews and merges the PR. The existing CI/CD deploys it.

Every run is recorded in MLflow, so the team can see which data, code and settings produced each model and how the versions compare.

Credit scoring is a regulated decision, so promotion always goes through a person: the pipeline is automatic up to the PR and never deploys by itself.

## 2. Goals, non-goals, anti-goals

Goals
- New data is ingested automatically: a sensor detects new batch files, then validation, data versioning and training follow without anyone running a command.
- Every training run is logged to MLflow with its data version, parameters, cross-validation results, test metrics, gate results and the model file.
- Each challenger is compared with the champion on the same 200 test rows, under a written rule (section 6.5).
- A winning challenger produces a promotion PR containing a comparison table and a link to its MLflow run.
- The production path (R2 registry, `manifest.json`, CI evaluation, deploy, health check and rollback) keeps working as it does now.

Non-goals (this version)
- Retraining when training code changes. The server only holds the deployed code, so code changes keep today's flow: train locally, push the model, open a PR (section 9).
- Retraining when a monitoring alert fires. This is possible later as a further trigger of the same DAG.
- Hyper-parameter search inside the pipeline. `experiments/` stays the place for that.
- Data lake or warehouse tooling (stretch goal only, see the project scope).

Anti-goals: the work counts as failed if any of these happen, even when the pipeline technically runs.
- Synthetic or generated rows are used anywhere. Every batch consists of real German Credit rows.
- A test row leaks into the training data, or the test split changes. Comparisons would then be meaningless.
- A model reaches production without a merged PR.
- The API depends on Airflow or MLflow at runtime. If either goes down, serving must be unaffected.
- Training slows the API noticeably, for example by taking both CPU cores.

## 3. Constraints

- **VM:** Oracle, 2 vCPU (Xeon 8358), 7.9 GB RAM plus a 4 GB swapfile (added 2026-12-12, `vm.swappiness=10`), 36 GB free disk.
  - The current stack uses about 560 MB.
  - Only ports 22, 80 and 443 are open. Every service listens on 127.0.0.1, uses the host network, and is reached through Caddy.
- **Deploy:** GitHub Actions uploads a `git archive` of the merged commit to `~/credit-risk/releases/<commit>/`.
  - `remote-deploy.sh` then runs `docker compose up -d --build --remove-orphans` with `~/credit-risk/shared/.env` and health-checks the API and UI.
  - The server has no `.git` directory. The release directory name is the commit hash.
- **Exact pins:** `requirements-ml.txt` pins exact versions, because models are pickled.
  - `ml.registry check` (run in CI) fails if the Python or package versions differ from those recorded in the manifest.
  - The training environment must therefore match `requirements-ml.txt` and Python 3.12 exactly.
- **Data:** German Credit, OpenML 31, 1,000 rows, with labels corrected by `ml.data.correct_labels`. It is downloaded at run time and never committed to git.
- **Test split:** a stratified 80/20 split with seed 42 gives 200 test rows, identified by `fingerprint()`. This split must not change.
- **Secrets:** stored only in `shared/.env` (mode 600) on the server and in GitHub secrets. They never go into git and are never printed in logs.

## 4. Approaches considered

### Orchestrator

| Option | Trade-off | Decision |
|---|---|---|
| GitHub Actions only (cron) | No new infrastructure. No sensor, no pipeline graph and no per-task retry. | Not chosen |
| **Airflow on the VM** | Sensors, data-aware scheduling (Assets), a visible DAG, per-task retry and a UI to demo. Costs 4–5 extra containers (about 1.5–3 GB RAM) and more to operate. | **Chosen by the user** |
| Managed service (Astronomer, Cloud Composer) | Nothing to operate. Costs money and adds an external dependency. | Not chosen |

### Source of new data

| Option | Trade-off | Decision |
|---|---|---|
| **Replay real rows in batches** | Labels are real, so comparisons are honest. The batches are small. | **Chosen** |
| Synthetic generator (SDV, CTGAN, sampling) | Unlimited data and controllable drift, but fake labels. | **Rejected by the user** ("no fake data") |
| Feedback loop from API requests | Most realistic, but labels would still have to be invented. | Rejected (same reason) |

### Where training runs

| Option | Trade-off | Decision |
|---|---|---|
| **A. Inside Airflow (LocalExecutor) on the VM** | Simplest. No new privileges. The Airflow image becomes heavier. | **Chosen by the user** |
| B. Separate trainer container (DockerOperator) | Clean, isolated environment. Needs `docker.sock`, which is root-equivalent on the VM. | Rejected |
| C. Airflow triggers a GitHub Actions run | Keeps the VM light. Needs a token that can dispatch workflows and makes the flow cross systems. | Kept as the upgrade path if the data grows |

### Promotion

| Option | Trade-off | Decision |
|---|---|---|
| Auto-promote and deploy | Fully automatic, but nobody signs off on a credit model. | Rejected |
| **Automatic PR, human merge** | Matches the current PR flow and leaves an audit trail. | **Chosen** |

## 5. Architecture

```
R2 (existing bucket)
  pipeline/source/batch_01..06.csv   real rows, written once by the bootstrap script
  pipeline/landing/                  where batches arrive (replay DAG or manual drop)
  pipeline/processed/  pipeline/rejected/<batch>/{file,reason.json}
  pipeline/datasets/v<N>/train.parquet + dataset.json   versioned training data
  models/<version>/...               existing model registry (unchanged layout)
  mlflow/                            MLflow artifact store

VM (docker compose project credit-risk, host network, 127.0.0.1 only)
  existing: api :8000 · ui :8501 · prometheus · alertmanager · alert-receiver · grafana · caddy
  new:      postgres :5432        databases airflow and mlflow
            mlflow :5000          backend postgres, artifacts proxied to R2 (--serve-artifacts)
            airflow-init          one-shot: airflow db migrate, create admin user
            airflow-api-server :8080 · airflow-scheduler (LocalExecutor) · airflow-dag-processor · airflow-triggerer
  Caddy:    airflow.<ip>.sslip.io -> 127.0.0.1:8080 (Airflow login)
            mlflow.<ip>.sslip.io  -> 127.0.0.1:5000 (Caddy basic_auth)

DAGs (pipeline/dags/)
  replay_upstream   weekly or manual: copy the next source batch to landing/   (simulates the upstream system)
  ingest_batches    deferrable S3KeySensor on landing/*.csv -> validate -> version -> emit Asset
  train_and_compare scheduled on the Asset (and manual): train -> evaluate -> compare -> register -> PR
```

## 6. Design

### 6.1 Bootstrap (one-time script, `python -m pipeline.bootstrap`)

1. Load the 1,000 corrected rows and apply the existing split (seed 42). The test split is the existing 200 rows; check the fingerprint against `models/metadata.json`.
2. Split the 800 train rows, stratified and with a fixed seed, into:
   - an initial set of 500 rows, which becomes `datasets/v1`;
   - 300 remaining rows, which become six batches of 50 in `source/`.
3. Every row gets a stable `row_id`: its OpenML row index. Validation uses it to reject duplicates and test rows.
4. Write `dataset.json` for v1: version, row count, bad rate, sha256 of the parquet file, `row_id` list, and the parent version (none).
5. Run the training flow on v1 (section 6.3) with `trigger=bootstrap` and open the first promotion PR. When it is merged, v1 becomes the first champion of the pipeline chain.
   - The current model, trained on all 800 rows, is logged to MLflow as a reference run tagged `legacy`.
   - **Reset accepted by the user.** v1 has fewer rows, so it will probably score lower than the current model, and production gets slightly worse until later batches arrive. The bootstrap PR says this plainly in its body.
   - **If v1 fails a gate** (the sex parity gap ≤ 0.10 is the likeliest): bootstrap stops and prints the failing gates, without writing anything to R2. To make this possible, it trains and evaluates v1 locally before uploading `source/` and `datasets/v1` in steps 2–4. The fallback split is 600 initial rows plus 4 batches × 50, selected with `--initial-rows 600`. No PR is opened for a failing v1.

The script is idempotent. It refuses to overwrite `source/` or `datasets/v1` if they already exist.

### 6.2 Ingest (`ingest_batches` DAG)

**Trigger:** `S3KeySensor` on `pipeline/landing/*.csv`, in deferrable mode. It pokes every 5 minutes, and waiting does not hold a worker slot.

**Steps:**
1. **`validate_batch`** reuses `ml.data.correct_labels` and `validate`, then adds batch checks:
   - **Shape:** the expected columns plus `row_id`; at least 20 rows; both labels present.
   - **Leakage:** no `row_id` already in the latest data version; no `row_id` in the test split.
   - **Batch-level:** no duplicate `row_id` within the batch.
2. **On failure:**
   - move the file to `rejected/<batch>/`, together with a `reason.json` that lists every problem;
   - log a failed run to MLflow (experiment `credit-risk-ingest`);
   - mark the task failed, so it shows red in the Airflow UI;
   - do not train.
3. **`version_data`** creates `datasets/v<N+1>` as the previous version plus the batch, writes `dataset.json` with its parent, then moves the batch to `processed/`.
   - Data versions are append-only and never overwritten.
4. **Emit** the Airflow Asset `credit_train_data`. This triggers `train_and_compare`.

### 6.3 Train (`train_and_compare` DAG, first task)

`ml.train` is extended so the training rows come from a data version, while the test split stays the fixed 200 rows.

- The data version's rows must be a subset of the 800 train rows. Training fails if they are not.
- CV, threshold, refit, metadata and baseline work as today.
- `metadata.json` gains `data.version` and `data.sha256`. `test_fingerprint` stays.
- **Manual training follows the same data.** Once `pipeline/datasets/` exists in R2, `make train` trains on the latest data version by default (the developer `.env` already holds R2 credentials). `DATA_VERSION=vN` picks another version. Before bootstrap it trains on all 800 rows, as today.
  - Why: a model trained by hand after a code change then uses the same rows as the chain, so later pipeline challengers are compared with it fairly.
- **The first implementation PR changes `ml/`**, so `ml.registry check` marks the registered model stale. That PR ships a model retrained by hand on all 800 rows, as today. Bootstrap runs after it is merged and deployed.

Training runs through Airflow's `ExternalPythonOperator`, using a separate virtualenv in the Airflow image (`/opt/ml-venv`) built from `requirements-ml.txt` on Python 3.12.

- **Why a separate virtualenv:** Airflow's own constraint file pins pandas, numpy and others, which would clash with the exact ML pins.
- **CPU and threads:** the Airflow containers are limited to `cpus: 1.0`. Training uses `n_jobs=1`, so the API always keeps one core.
- **Commit and version:** `train_commit` is the release commit, read from the deploy path and passed in as an environment variable, because the server has no `.git`. The model version format stays `<UTC timestamp>-<commit[:7]>`.

**MLflow (experiment `credit-risk`), one run per training:**
- **params:** RF params, CV settings, cost weights, `data_version`, `data_rows`;
- **tags:** `git_commit`, `trigger` (asset/manual/bootstrap), `batch`, `airflow_dag_run_id`;
- **dataset:** recorded with `mlflow.log_input`, pointing at `pipeline/datasets/vN/` with its sha256;
- **metrics:** CV ROC-AUC mean/std, OOF recall, approval rate, cost, threshold, fairness gaps;
- **artifacts:** `metadata.json`, `monitoring_baseline.json`, and the model, logged with `mlflow.sklearn`.

### 6.4 Evaluate

The challenger is scored with `ml.evaluate.evaluate`: the same function, test split and gates that CI uses. The champion is scored in the same task: it is downloaded from R2 using the manifest on `origin/main` (fetched through the GitHub API) and scored on the same 200 rows.

**Why score both in the same run:** the comparison never depends on numbers stored somewhere else, and both models are scored by identical code.

All test metrics and gate results are logged to the challenger's run. The champion's metrics are logged under a `champion_` prefix, and `evaluation.md` is attached.

### 6.5 Compare (rule in `pipeline/config.py`)

The rule lives in `pipeline/`, not in `ml/config.py`. `ml/` is training code for `ml.registry check`, so a change to the margins there would mark the production model stale.

The challenger wins only if all three hold:
1. All 7 gates pass.
2. Test business cost ≤ champion cost − 0.01. Cost is 5·FN + 1·FP per applicant, the business objective.
3. Test ROC-AUC ≥ champion ROC-AUC − 0.01.

The decision is logged as tags: `decision=promote|keep_champion`, together with the cost and AUC deltas.

Rule 1 alone decides only for a run with `trigger=bootstrap`. Every other run compares against the model in `manifest.json` on `main`, whoever trained it: the pipeline or a person by hand.

A losing run stays in MLflow for the record. Nothing else happens.

### 6.6 Register and open the promotion PR (winners only)

1. Push the model files to R2 under `models/<version>/` with the existing `ml.registry` push logic. It is refactored so that it can run without a git checkout:
   - the commit is passed in;
   - the staleness check uses the GitHub compare API instead of local git.
2. Register MLflow model `credit-risk` version K from the run, and set alias `@challenger`.
3. Create branch `pipeline/promote-<version>` from `main` HEAD through the GitHub REST API. Commit only `models/manifest.json` to it. The manifest gains `data_version`, `mlflow_run_id` and `mlflow_model_version`.
4. Open the PR "Promote model <version>". The body holds:
   - a champion vs challenger table (cost, ROC-AUC, recall, approval rate, gates);
   - the data version and row counts;
   - links to the MLflow run and the Airflow DAG run.
5. Close any older open `pipeline/promote-*` PR with a comment saying which PR supersedes it.

The token is a fine-grained GitHub PAT that belongs to a **dedicated bot account** (chosen by the user), not to a team member. It is scoped to this repository only, with Contents read/write and Pull requests read/write. Because the PRs come from the bot, any team member can approve them. PRs opened with a PAT trigger CI, unlike PRs opened with `GITHUB_TOKEN`.

**`main` is protected** (chosen by the user): a pull request is required, and the CI checks must pass before merging. A leaked or faulty token therefore cannot push to `main` directly.

### 6.7 After merge (CI/CD changes)

- The existing `model` job evaluates the new manifest exactly as today; it needs no change.
- After a successful deploy, a new step sets MLflow alias `@champion` to `mlflow_model_version` from the manifest. This step:
  - uses GitHub secrets `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`;
  - is skipped with a notice if the manifest has no MLflow version (a manually trained model).

### 6.8 Replay (`replay_upstream` DAG)

- **Schedule:** weekly, plus manual triggering for demos.
- **Action:** copies the lowest-numbered batch in `source/` that has not been released yet into `landing/`. It does nothing once all six batches are released.
- **Demo helper:** a Make target `make drop-batch FILE=...` uploads any CSV to `landing/`, for example a deliberately broken file that shows rejection.

### 6.9 Deploy and operations

- **Compose:** the new services join `deploy/docker-compose.yml`.
  - **Airflow image** (`Dockerfile.airflow`): the official `apache/airflow` image, Python 3.12, a pinned version with its constraint file, plus `apache-airflow-providers-amazon` and the `/opt/ml-venv` virtualenv. The DAGs and `ml/` are baked into the image from the release.
  - **MLflow image:** official MLflow plus `psycopg2` and `boto3`, version pinned.
  - **Postgres:** official image with a named volume, so data survives releases because the project name is fixed. The volume is dumped nightly to R2 by a small Airflow DAG.
- **Health check and rollback:** `remote-deploy.sh` keeps gating on the API and UI only. Airflow and MLflow health is reported but does not trigger a rollback, because serving does not depend on them.
- **Deploy during a pipeline run:** compose restarts Airflow, so a running task can be killed. Each step is idempotent:
  - a batch is not moved out of `landing/` until its data version is written;
  - re-running `train_and_compare` on the same Asset event retrains and recompares.
- **R2 credentials on the server** (chosen by the user: share the existing bucket). This reverses today's rule that "the server never holds R2 credentials", so `deploy.yml` and `deploy/README.md` must be updated to match. The VM token can write to `models/`; the accepted risk is bounded by three things:
  - registry keys are never overwritten (`push` refuses an existing key);
  - production loads only what `manifest.json` on `main` names, with sha256 checks;
  - `manifest.json` changes only through a merged PR on the protected `main`.
- **Secrets** added to `shared/.env` and `deploy/.env.example`, as placeholders only:
  - R2 credentials for the pipeline;
  - `GITHUB_TOKEN_PIPELINE`;
  - `AIRFLOW_ADMIN_PASSWORD`, `AIRFLOW_FERNET_KEY`, `AIRFLOW_API_SECRET_KEY`;
  - `POSTGRES_PASSWORD`;
  - `MLFLOW_BASIC_AUTH_USER` and `MLFLOW_BASIC_AUTH_HASH` (bcrypt);
  - `AIRFLOW_HOST` and `MLFLOW_HOST`.
- **Path filter** (`.github/scripts/changed-areas.sh`):
  - new area `pipeline` (`pipeline/*`, `Dockerfile.airflow`) maps to `deploy` and to a new CI job;
  - the new CI job imports every DAG (DagBag with no import errors) and runs the pipeline unit tests.
- **Docs:** README section "Automated training", `deploy/README.md` (new services, secrets, URLs), and an update to the architecture doc.

## 7. Testing

- **Unit tests (pytest, in CI):**
  - batch validation: each rejection reason, including a test-row leak and a duplicate `row_id`;
  - data versioning: append-only, parent chain, sha256;
  - training on a data version keeps the test fingerprint;
  - the compare rule, including edge cases at exactly −0.01;
  - building the manifest and the PR body;
  - GitHub and R2 calls behind interfaces with fakes, as `ml.registry` already does with `Storage`.
- **DAG import test:** every DAG loads and has the expected task order.
- **End-to-end on the VM** (manual, documented):
  - bootstrap, then release batch 1: expect a new data version, an MLflow run and either a PR or "keep champion";
  - drop a broken file: expect it in `rejected/` with a reason, and no training.

## 8. Decided by the user

- Airflow on the VM is the orchestrator. MLflow does tracking and the registry. Both run on the VM behind Caddy.
- New data comes from replayed real German Credit rows only. No synthetic data.
- Training runs inside Airflow on the VM (option A).
- Promotion is an automatically opened PR, merged by a person.
- A 4 GB swapfile on the VM (done).
- The bootstrap reset is accepted: production may run the weaker v1 for a while.
- `main` gets branch protection, and promotion PRs come from a bot account's token.
- The pipeline on the VM uses the existing R2 bucket with its own token.
- The demo is within one week, by 2026-12-19. Work is phased (section 11).

## 9. Calls made by the designer (open to correction)

- **Data split:** the 800 train rows become an initial 500 plus 6 batches of 50, released weekly. The pipeline chain restarts from v1, and the current model is kept as a `legacy` reference in MLflow.
- **Compare rule:** all gates pass, cost improves by at least 0.01, and ROC-AUC drops by no more than 0.01.
- **Champion scoring:** the champion is re-scored in every run instead of reading its stored metrics from MLflow, for a like-for-like comparison.
- **R2 manifest stays the source of truth** for production. MLflow aliases mirror it; they are not the source.
- **Executor:** LocalExecutor, Postgres shared by Airflow and MLflow, and no Celery or Redis.
- **CPU:** the Airflow containers are limited to `cpus: 1.0`.
- **Code-change retraining** is out of scope for this version. A manually trained model has no MLflow version, so the `@champion` alias step is skipped for it.
- **Superseded PRs:** an older open promotion PR is closed when a newer winner appears.
- **Manual training data:** `make train` uses the latest data version once the pipeline exists (section 6.3).
- **Compare rule location:** `pipeline/config.py`, outside the staleness check.
- **Fallback split:** 600 initial rows plus 4 batches × 50, if v1 fails a gate.

## 10. Left to the builder

- Exact versions of Airflow, MLflow and Postgres. Pin the latest stable releases at build time and record them.
- Names of modules inside `pipeline/` and how `ml.train` and `ml.registry` are refactored, keeping the public `make` targets working.
- The memory limits per container, after measuring on the VM.

## 11. Phasing (demo by 2026-12-19)

**Phase 1: must work at the demo.**
- Postgres, MLflow and Airflow on the VM behind Caddy.
- Bootstrap.
- The ingest DAG, including rejection of a broken file.
- Training with MLflow logging.
- Evaluation of champion and challenger, and the compare rule.
- Pushing to R2 and opening the promotion PR.
- The manual `replay_upstream` trigger, and `make drop-batch`.
- Unit tests and the DAG import test in CI.
- One end-to-end run on the VM.

**Phase 2: if time allows, otherwise documented as next steps.**
- The CI step that sets `@champion`.
- Closing superseded PRs.
- The weekly schedule of `replay_upstream`.
- The nightly Postgres backup to R2.
- `make train` on the latest data version.

## 12. Setup the user does outside the code

- **Bot account:** create a GitHub account for the pipeline and add it to the repo as a collaborator with write access. Create a fine-grained PAT for this repo with Contents and Pull requests set to read/write, and put it in `shared/.env` on the VM. The repo owner (LVN8888) has to add the collaborator.
- **Branch protection on `main`:** require a pull request, require the CI status checks, and block force pushes. The repo owner sets this.
- **R2 token for the VM:** an Object Read & Write token on the existing bucket, placed in `shared/.env`.
- **Passwords:** for Airflow admin, MLflow basic auth and Postgres, and the Fernet key. The deploy README will give the commands to generate them.
