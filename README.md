# Credit Risk MLOps · DDM501 Final Project, Group 5

An end-to-end MLOps system for **credit risk assessment** (project topic 4, Finance & Banking). For each online loan application it estimates the probability that the loan defaults within 12 months, applies a transparent credit rule set, and returns `approve`, `reject` or `refer` (to a credit officer) with the reasons. Around the model, the repository automates testing, deployment, monitoring, alerting and retraining with champion/challenger promotion.

| | |
|---|---|
| **Data** | The investor `Loan Dataset` workbook (30 columns, one row per loan). Only the 7 fields known at issue are used; the workbook is git-ignored and never uploaded |
| **Model** | scikit-learn / XGBoost pipeline chosen by average precision on time-ordered cross-validation, calibrated, with a Maximum F2 threshold ([`ml/README.md`](ml/README.md)) |
| **Serving** | FastAPI (`/predict`, Swagger UI at `/docs`) and a Streamlit interface, in Docker behind Caddy |
| **MLOps** | GitHub Actions CI/CD, MLflow tracking and registry, Cloudflare R2 for data and model versions, nightly retraining with a promotion pull request |
| **Monitoring** | Prometheus, Alertmanager, Grafana, drift and approval-rate alerts, Zalo notifications |

**Team:** Nguyễn Mạnh Cường, Trịnh Hữu Tuấn, Nguyễn Lê Tấn Nghiệp, Lê Văn Nguyên. **Lecturer:** TS. Huỳnh Công Việt Ngữ.

## Documentation

| Document | For |
|---|---|
| This README | setup, CI/CD, training, serving, monitoring |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | system architecture, data flows, service topology, ports, storage layout, and security boundaries |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | team members, local setup, code standards, testing, PR workflow, and common tasks |
| [`docs/api.md`](docs/api.md) and [`docs/openapi.json`](docs/openapi.json) | API reference: endpoints, fields, decisions, errors, metrics; OpenAPI 3.1 specification |
| [`docs/user-guide.md`](docs/user-guide.md) | user guide for deployment and operation: releasing, rolling back, retraining, alerts, troubleshooting |
| [`docs/responsible-ai.md`](docs/responsible-ai.md) | fairness analysis by country and rating, SHAP explainability, data privacy, and ethical limits |
| [`deploy/README.md`](deploy/README.md) | the single-server deployment, secrets and server commands |
| [`ml/README.md`](ml/README.md) | the training steps, model selection, and the retraining run |
| [`eda/Credit_Risk_Assessment.ipynb`](eda/Credit_Risk_Assessment.ipynb) | EDA and the model comparison, end to end |
| [`docs/superpowers/specs/`](docs/superpowers/specs/) | design documents |

## Architecture

```mermaid
flowchart LR
    user["Credit officer / client"] -->|HTTPS| caddy[Caddy]
    caddy --> ui[Streamlit UI]
    caddy --> api["FastAPI<br/>rules RB-2.0 + model"]
    ui --> api
    api -->|"/metrics"| prom[Prometheus]
    push[Pushgateway] --> prom
    prom --> am[Alertmanager] --> recv[Alert receiver] --> zalo[Zalo]
    prom --> graf[Grafana]

    subgraph GitHub
      ci[CI/CD workflow] --> ghcr[GHCR image]
      rt[Retrain workflow] --> pr["Promotion PR<br/>models/investor/manifest.json"]
    end
    ci -->|deploy over SSH| api
    rt -->|SSH| trainer[Trainer job]
    trainer --> r2[("R2: data versions,<br/>batches, model bundles")]
    trainer --> mlflow[MLflow + Postgres]
    trainer --> push
    pr -->|merge| ci
    r2 -->|"champion bundle, sha256 checked"| ci
```

- **Request path:** the client calls `/predict`. The API checks the seven fields, scores the loan with the champion model, applies the rules and returns the decision with its reasons.
- **Release path:** a merge to `main` runs the needed checks, builds the image with the verified champion bundle and deploys it, with an automatic rollback if the API or model is not ready.
- **Model path:** the nightly retrain trains a challenger on the newest data version, scores it against the champion on the same holdout and, if it wins, opens a pull request that changes only the manifest. A teammate approves it; the merge deploys the new model.

## Repository layout

```text
app/                 FastAPI service: schemas, prediction service, metrics, SHAP explainer (explain.py,
                     explain_reference.json), operating_threshold.json, rules (app/rules/rule_set.json)
credit_risk_ui.py    Streamlit interface
ml/                  training pipeline: data, split, features, tuning, calibration, thresholds, export, MLflow
pipeline/            retraining: data contract, data versions on R2, compare, promote, verify, bootstrap
models/investor/     manifest.json of the @champion (model files are never committed)
monitoring/          Prometheus, alert rules and tests, Alertmanager, Grafana, webhook receiver, external probe
deploy/              docker-compose for the server, Caddyfile, remote-deploy.sh, MLflow and Postgres images
.github/workflows/   ci-cd.yml, deploy.yml, retrain.yml
eda/, reports/       notebooks and their results
experiments/         one-off experiments (including responsible_ai.py) with their write-ups
tests/               unit and integration tests (unittest + shell tests)
docs/                API reference, user guide, OpenAPI spec, Responsible AI report, design documents
data/                the workbook, git-ignored
ARCHITECTURE.md      detailed system architecture and component topology
CONTRIBUTING.md      contributor guide, team, coding standards, and PR workflow
```

## Prerequisites

- **Python 3.12** for training and the trained model (`requirements-ml.txt` pins exact versions, because the model is pickled). The API alone also runs on newer versions.
- **Git**, and optionally **GNU Make** (`choco install make` on Windows) and **Docker**.
- For the trained model: the read-only `R2_*` values in `.env` (copy [`.env.example`](.env.example)). For training: the workbook in `data/`.

## Quick start

**1. Install.** From the repository root:

```bash
python -m venv .venv
source .venv/Scripts/activate     # Git Bash; PowerShell: .venv\Scripts\Activate.ps1; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt    # API + ML + lint + EDA; requirements.txt alone is enough for the mock API
```

**2. Run the API with the mock model** (no model files needed):

```powershell
$env:MOCK_MODEL = "true"          # bash: export MOCK_MODEL=true
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs, expand `POST /predict`, click **Try it out**, choose an example and **Execute**.

**3. Run the interface** in a second terminal:

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run credit_risk_ui.py --server.address 127.0.0.1 --server.port 8501
```

**4. Serve the trained champion** instead of the mock: fill the `R2_*` values in `.env`, load them into the shell, then

```bash
make pull-model                   # downloads the bundle named in models/investor/manifest.json and checks its sha256
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000     # MOCK_MODEL unset or false
```

**5. Train locally** (needs `data/loan_dataset_investor.xlsx`):

```bash
env -u MLFLOW_TRACKING_URI python -m ml.run      # without MLflow; set MLFLOW_TRACKING_* to log the run
```

**6. Run it in Docker:**

```bash
make docker-build && make docker-run              # mock model on 127.0.0.1:8000
```

**7. Check everything as CI does:**

```bash
make ci                           # ruff + unit tests + promtool/amtool checks (Docker)
```

## Configuration

| Variable | Used by | Default | Meaning |
|---|---|---|---|
| `MOCK_MODEL` | API | `false` | `true` serves a fixed probability of 0.25 with threshold 0.5 |
| `MODEL_DIR` | API | `models/investor` | folder with `manifest.json` and `investor_credit_risk.joblib` |
| `RULE_SET_PATH` | API | `app/rules/rule_set.json` | another credit rule set file |
| (file) `app/operating_threshold.json` | API | `0.0908` | decision threshold of the trained model; `null` serves the bundle's Maximum F2 threshold |
| `MONITORING_BASELINE_PATH` | API | from the bundle, or `monitoring/mock_baseline.json` | training baseline for drift and approval-rate metrics |
| `CREDIT_API_URL` | UI | `http://127.0.0.1:8000` | the API the interface calls |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET` | `make pull-model`, bootstrap, trainer | none | Cloudflare R2 access (read-only is enough to pull) |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | `ml.run`, trainer | none | MLflow server; leave the URI empty to skip tracking |
| `RETRAIN_TRIALS` | trainer | `25` | XGBoost search trials in a retraining run, as in `python -m ml.run`; `1` is faster but cannot produce Tuned Soft Voting |

Server-only settings (host names, passwords, Zalo) are in [`deploy/.env.example`](deploy/.env.example).

## Makefile

`make help` lists every target. The recipes only call `python` and `docker`, so they work from PowerShell, cmd or Git Bash (GNU Make, for example `choco install make`). Pass another interpreter with `PYTHON=`, for example `make test PYTHON=.venv/Scripts/python`.

```powershell
make install-dev        # API + ML + lint + EDA dependencies
make ci                 # lint + tests + Prometheus/Alertmanager checks, as in CI
```

## CI/CD

GitHub Actions runs on pull requests targeting `main`, pushes to `main`, and manually from the Actions tab. A new push to a pull request cancels its previous run.

Each job runs only when the change needs it. The first job, "Find what changed", lists the files changed by the pull request (against `main`) or by the push (against the previous commit) and maps them with `.github/scripts/changed-areas.sh`. The run summary shows the decision. A job that is not needed is skipped, and GitHub counts a skipped job as passed. Manual runs, and changes to `ci-cd.yml` or `.github/scripts/`, run every job.

| Job | What it checks | Runs when these change |
|---|---|---|
| Lint | `ruff check` (rules in `ruff.toml`); the other jobs start only when it passes | always |
| API and monitoring checks | unit tests, `promtool` and `amtool` checks | `app/`, `requirements.txt`, `tests/test_api.py`, `docs/openapi.json`, `monitoring/` |
| Training pipeline tests | `tests/test_serving.py` (the API with a real investor bundle), `tests/test_rules.py`, `tests/test_tracking.py` and `tests/test_investor.py` on Python 3.12 with `requirements-ml.txt`, on synthetic data | the ML files (`ml/`, `requirements-ml.txt`, the ML tests) or the API files |
| Verify the investor champion | pulls the bundle named in `models/investor/manifest.json` from R2, checks its sha256, re-scores it against the manifest and hands it to the image build; does nothing until that manifest exists | whenever the API image is built (it supplies the model) |
| Build and smoke-test API image | builds the container with the verified champion, then calls `/health`, `/model/info` and `/predict` with the mock model and with the champion | the API or ML files, `models/investor/manifest.json`, `Dockerfile`, `.dockerignore` |
| Build and smoke-test UI image | builds `Dockerfile.ui`, renders the page once without an API (it must not raise), then serves it on the host network and checks `/ui/_stcore/health` | `credit_risk_ui.py`, `Dockerfile.ui`, `requirements-ui.txt`, `.streamlit/`, `.dockerignore`, the API files |
| Trainer image and server configuration | resolves `deploy/docker-compose.yml` with throwaway secrets (the `trainer` only in the `jobs` profile), validates `deploy/Caddyfile`, tests `deploy/remote-deploy.sh` with docker and curl stubbed, builds `Dockerfile.trainer` and checks that a run without R2 writes `result.json` with `status=failed` and exits 2 | `pipeline/`, `Dockerfile.trainer`, `.github/workflows/retrain.yml`, `deploy/docker-compose.yml`, `deploy/Caddyfile`, `deploy/mlflow/`, `deploy/postgres/`, `deploy/remote-deploy.sh`, `.dockerignore`, the ML files |
| Retraining pipeline tests | the investor workflow, MLflow tracking and every `tests/test_pipeline_*.py` on synthetic data (R2 faked, local MLflow store) | `pipeline/`, `tests/test_pipeline_*`, `Dockerfile.trainer`, `retrain.yml`, the ML files |
| Investor model manifest | on a PR, downloads the proposed model and data version from R2, checks their sha256 and re-scores the holdout against the manifest; after the merge, sets the MLflow alias `@champion` | `models/investor/manifest.json` |
| EDA notebook runs end to end | executes `eda/eda_german_credit.ipynb` when present and warns if `eda/outputs` no longer match | `eda/`, `requirements-dev.txt` |
| Publish API image to GHCR | pushes to `main` only, after the needed checks pass | pushes to `main` that built the API image |
| Deploy | `.github/workflows/deploy.yml` (see `deploy/README.md`) | pushes to `main` that change the API, ML, the champion (`models/investor/manifest.json`), images, UI, `monitoring/`, `deploy/` or the retraining code (`pipeline/`, `Dockerfile.trainer`), after the needed checks pass; the EDA job does not block it |
| Deploy the retraining stack | `deploy.yml` with scope `pipeline`: MLflow, the Pushgateway, the trainer image and monitoring, leaving the API, its model and the UI as they are | pushes to `main` that change `pipeline/`, the ML files, `Dockerfile.trainer`, `monitoring/` or `deploy/`, after lint, the API and monitoring checks and the two retraining jobs pass; the API model checks do not block it |

A change to `README.md`, `docs/` or `experiments/` alone runs only Lint and deploys nothing. Simulate a change locally:

```bash
git diff --name-only origin/main...HEAD | bash .github/scripts/changed-areas.sh
bash tests/test_changed_areas.sh   # the filter's own cases, also run by "Find what changed"
```

### Automated retraining (investor model)

`.github/workflows/retrain.yml` runs every day at 05:00 Vietnam time and from the Actions tab ("Retrain the investor model", with the option to release the next held-back month first):

1. **Scan** (runner, read-only R2 and MLflow): is there a batch in `pipeline/investor/landing/`, a release asked for, or no `@champion` yet? If not, the run only records a healthy idle day (status `no_batch`) in the Pushgateway.
2. **Train** (server, over SSH): `docker compose --profile jobs run --rm trainer` runs `python -m pipeline.retrain`. It checks the batch against the data contract (a broken batch goes to `rejected/` and the job turns red), writes the next data version, trains with `ml.run`, scores the new model and `@champion` on the same holdout and decides: promote when the cost drops at least 1% and AP drops at most 0.01. A winner is uploaded to R2 and gets the MLflow alias `@challenger`. Every run is logged in MLflow and pushes metrics to Grafana (row "Retraining"); `CreditRetrainStale` alerts on Zalo after two days without a successful run.
3. **Promote**: opens the PR "Promote investor model <version>" that changes only `models/investor/manifest.json`, with a champion vs challenger table, using the `PIPELINE_PR_TOKEN` secret (a teammate's approval is still required). CI re-scores it ("Investor model manifest") and tests the API image with it; merging it sets `@champion` and deploys the API with the new model.

Secrets: `PIPELINE_PR_TOKEN` (a fine-grained token with contents and pull requests write), `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, plus the existing `R2_*` (read-only) and the `DEPLOY_*` secrets of the `production` environment. The server needs its own R2 token with write access (`deploy/README.md`). The one-time `python -m pipeline.bootstrap` splits the workbook into data version v1 and the held-back months June to October 2025; see `ml/README.md`.

After the checks pass on a push to `main`, the workflow publishes the tested image to `ghcr.io/lvn8888/ddm501_final_project_group5:sha-<commit-sha>`. It uses the repository's built-in `GITHUB_TOKEN`. A private package requires registry authentication to pull.

## Training and evaluation

The model predicts whether an investor loan defaults within 12 months. [`ml/README.md`](ml/README.md) describes the twelve steps of `python -m ml.run` (data checks, chronological split, issue-time feature engineering, model comparison, XGBoost tuning + weighted Soft Voting, Brier-gated calibration, Maximum F2 / recall / F1 / cost thresholds, evaluation and export). The workbook `data/loan_dataset_investor.xlsx` is git-ignored and never committed or uploaded to MLflow.

The model uses only information known when a loan is issued. It receives seven raw inputs and derives 9 features from six of them (issued amount, term, interest rate, combined income, country and customer risk rating; the issue date is accepted but no longer used): log amount, log income, rate, term, amount-to-income and monthly payment-to-income ratios, the ordinal rating, `country` and the `country_rating` interaction. Time-of-day, weekend and income-missing flags were removed because a cross-validation ablation showed they changed average precision by at most 0.0003; the notebook [`eda/Credit_Risk_Assessment.ipynb`](eda/Credit_Risk_Assessment.ipynb) (Step 6) records the comparison.

### Why most workbook columns are not used

The `Loan Dataset` sheet has 30 columns. The model uses 7 of them as inputs (`LOAN_INPUTS` in [`ml/config.py`](ml/config.py)) and 1 as the target, `has_default_within_12_months`. `select_fields` in [`ml/data.py`](ml/data.py) drops the other 22 right after loading.

The model scores a loan when it is issued, but the workbook is a snapshot taken on the extraction date. Most of its columns record what happened after issue (payments, debt, status). At scoring time a new loan has no such values, and several of them nearly give away the answer. Training on them would be data leakage: the model would look excellent in testing and be useless in production. Step 4 of the notebook records this check.

| Group | Columns | Why it is excluded |
|---|---|---|
| Inputs (used) | `loan_issued_at`, `issued_amount`, `initial_loan_duration`, `initial_interest_rate`, `combined_income`, `country`, `customer_risk_rating` | Known at issue; kept |
| Target (used) | `has_default_within_12_months` | The label; loans where it is still NULL are left out |
| Outcome and default flags | `is_default`, `months_in_default`, `days_past_due_principal`, `debt_occured_date_local`, `loan_status`, `loan_status_risk` | Describe whether the loan has already defaulted, close to the answer itself |
| Repayment history | `principal_paid_total`, `interest_paid_total`, `extra_interest_paid_total`, `late_fee_paid_total`, `maintenance_fee_paid_total`, `repaid_amount_total`, `principal_balance`, `principal_debt` | Running totals to the extraction date; low repayments and late fees reveal a default |
| Loan lifecycle and schedule | `months_on_book`, `next_payment_nr`, `next_payment_date_local`, `nr_of_payments`, `loan_last_recorded_action_date_local` | Depend on how long the loan has run and what happened to it (for example, `next_payment_nr` is 0 for a defaulted loan) |
| Early repayment | `early_repaid_at`, `is_early_repaid_within_14_days` | Future events; an early-repaid loan cannot default |
| Uncertain timing | `projected_npv_return` | Not confirmed to be known at issue; it may be recalculated from later cash flows |

Leaving these columns out makes the reported scores lower than a leaky model's, but they reflect how the model performs on new loans.

`ml.run` saves `investor_credit_risk.joblib`, a bundle with the calibrated pipeline, the **Maximum F2** active `threshold` (`threshold_rule = "Maximum F2"`), the reference `recall60_threshold` / `previous_threshold` / `f1_threshold` / `f2_threshold`, the `cost_threshold` (lowest 5 × false negatives + false positives), the holdout average precision, the input columns, the accepted `levels` of `country` and `customer_risk_rating`, and a `monitoring` baseline (mean and standard deviation of each numeric input, and the approval rate at the active threshold).

## Model release

The retraining pipeline trains, compares and promotes models (see [Automated retraining](#automated-retraining-investor-model)). Git holds only `models/investor/manifest.json`: the R2 key and sha256 of the `@champion` bundle, its data version and its metrics. Model files are never committed (`models/.gitignore`).

A model reaches the API only through the promotion PR:

1. CI re-scores the proposed bundle on the holdout of its data version and checks it against the manifest ("Investor model manifest").
2. "Verify the investor champion" downloads the bundle, checks its sha256, re-scores it, and hands it to the image build. The image is tested with that bundle.
3. After the merge, MLflow moves `@champion` and the deploy pulls the same bundle (sha256 checked) into the release on the server.

Pull the champion locally with `make pull-model` (needs `requirements-ml.txt` and the `R2_*` variables from `.env.example`, read-only is enough). `requirements-ml.txt` pins exact versions because the model is pickled and must load with the versions it was trained with.

## Serving: mock or trained model

`MOCK_MODEL` selects what the API serves:

| `MOCK_MODEL` | `/predict` returns | Needs |
|---|---|---|
| `true` | always P(default) = 0.25, version `mock`, plus the policy decision, reason codes and rule set version | nothing; no ML packages |
| `false` (default) | P(default) from the champion bundle, version from its manifest, plus the policy decision, reason codes and rule set version | `manifest.json` and `investor_credit_risk.joblib` in `MODEL_DIR` (default `models/investor`) |

The trained model takes the seven loan fields it was trained on:

| Field | Value |
|---|---|
| `loan_issued_at` | ISO date or date-time from 1990 to 2100, for example `2025-05-14` |
| `issued_amount` | EUR, above 0 and at most 1,000,000 |
| `initial_loan_duration` | whole months, 1 to 180 |
| `initial_interest_rate` | yearly rate as a fraction between 0 and 1 (`0.18` for 18%) |
| `combined_income` | monthly EUR, at least 1; `null` or absent when unknown |
| `country` | one of the training countries, for example `Finland`, `Estonia`, `Spain` |
| `customer_risk_rating` | one of the training ratings, `AA` to `G` or `HR` |

Country and rating are matched without regard to case against the `levels` stored in the bundle. A missing or invalid field answers 422 with `detail.code = "INCOMPLETE_APPLICATION"` and one message per field. If the model files cannot be loaded, the cause is logged, `/model/info` reports `ready: false` and `/predict` answers 503.

`/predict` then applies the credit rule set RB-2.0 (`app/rules/rule_set.json`; `RULE_SET_PATH` points to another file, and changing it needs no retraining). Any of these reason codes sends the application to a credit officer (`refer`):

| Code | Fires when |
|---|---|
| `HIGH_LOAN_AMOUNT` | `issued_amount` above 10,000 EUR |
| `LONG_TERM_LOAN` | `initial_loan_duration` above 120 months |
| `HIGH_RISK_RATING` | `customer_risk_rating` is `F`, `G` or `HR` |
| `INCOME_UNKNOWN` | `combined_income` is `null` or absent (the model imputes it, a person should check it) |

Without a reason code, a probability below the decision threshold is approved and the rest is rejected. For the trained model the threshold is the one the team set in [`app/operating_threshold.json`](app/operating_threshold.json) (0.0908, the Maximum F2 threshold of the evaluation in the report), not the bundle's own `threshold`, which a retrain re-selects each time; `null` there serves the bundle's. Changing it needs no retraining and deploys like any change to `app/`. The mock uses 0.5. So an application at 40% that fires a rule goes to a credit officer, while one at 20% that fires none can be rejected. The response also carries that `threshold` and the `rule_limits` applied, so a client can explain the decision. A rule whose field is missing or not usable (possible with the mock) does not fire and is listed in `rules_not_evaluated`.

`/predict` also explains rejected applications from the trained model: `app/explain.py` computes exact SHAP (Shapley) values over the six business fields against a synthetic typical applicant built from training aggregates (from the bundle, falling back to `app/explain_reference.json`) and returns the top three factors that raised the probability most in `explanation`. Explanations never alter the decision or fail the request.

`/metrics` counts the policy beside the model metrics:

- `credit_policy_decisions_total{rule_set_version, decision}`: decisions returned by `/predict`.
- `credit_rule_hits_total{rule_set_version, code}`: reason codes returned, one count per code.

The monitoring baseline follows the mode: the bundle's `monitoring` for the trained model, `monitoring/mock_baseline.json` for the mock. `MONITORING_BASELINE_PATH` overrides it.

The image uses Python 3.12 and the pinned packages of `requirements-ml.txt` (without boto3 and mlflow-skinny), the versions the model was trained with. It contains `models/investor/` as it is at build time, so pull the model first:

```powershell
make pull-model
docker build -t credit-api .
docker run --rm -p 127.0.0.1:8000:8000 credit-api                     # trained model
docker run --rm -p 127.0.0.1:8000:8000 -e MOCK_MODEL=true credit-api  # mock
```

CI builds the image with the bundle that "Verify the investor champion" checked. The deployment workflow pulls the same bundle and bakes it into the image on the server (see `deploy/README.md`).

## API documentation

The full reference is [`docs/api.md`](docs/api.md); the OpenAPI specification is committed as [`docs/openapi.json`](docs/openapi.json) (`make openapi` regenerates it). To try the API locally, start FastAPI from the repository root in PowerShell with the mock model.

```powershell
python -m pip install -r requirements.txt
$env:MOCK_MODEL = "true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and expand `POST /predict`. Click **Try it out**, select the
**Mock model** example, and click **Execute**. The response includes a probability of `0.25`,
`model_version: "mock"` and `decision: "refer"` with `INCOME_UNKNOWN`, because the example sends no income. When serving the trained
model, choose the **Investor loan** example to fill all seven fields. The [OpenAPI specification](http://127.0.0.1:8000/openapi.json) is available as JSON.

## Credit risk interface

The Streamlit interface calls `/predict`. Its form opens with a sample loan and asks for
the seven loan fields: issue date, amount in EUR, term in months, yearly interest rate in percent, monthly income
(or "Chưa rõ thu nhập", which sends no income), country and risk rating. It shows the decision and
its reason, then the two steps behind it: each rule with its limit, and the probability of default against the model's
threshold. For a referred application it also says what the probability alone would have decided. For a rejection
by the trained model it lists the fields that raised the probability most against a typical applicant (the API's
`explanation`).
From the repository root in PowerShell, install the interface dependencies and start FastAPI in mock mode.

```powershell
python -m pip install -r requirements-ui.txt
$env:MOCK_MODEL = "true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open a second terminal in the repository root and run the UI.

```powershell
python -m streamlit run credit_risk_ui.py --server.address 127.0.0.1 --server.port 8501
```

Open the [interface](http://127.0.0.1:8501) and click **Đánh giá hồ sơ** to submit the sample. Mock mode
returns a fixed 25% probability. To use another API instance, set `CREDIT_API_URL` before starting the UI.
The UI also works with the trained model once the API reports that it is ready.
On the deployed server, open the UI at `https://<API_HOST>/ui/`.

## Run Prometheus locally

Start FastAPI with the mock model as shown in [API documentation](#api-documentation).

With `prometheus` and `promtool` on your PATH, open another terminal in the repository root.

```powershell
promtool check config monitoring/prometheus.yml
promtool test rules monitoring/alert_rules.test.yml
$prometheusData = Join-Path $env:TEMP 'ddm501-prometheus-data'
prometheus --config.file=monitoring/prometheus.yml --web.listen-address=127.0.0.1:9090 --storage.tsdb.path=$prometheusData
```

Check the `credit-api` job on the [Prometheus Targets page](http://127.0.0.1:9090/targets)
and see the eight rules on the [Alerts page](http://127.0.0.1:9090/alerts) (four system, three model/business, and `CreditRetrainStale`).
Scrapes and rule evaluations run every 15 seconds. The 5xx rate and p95
latency use five-minute windows and need traffic to `/predict` or other measured routes.

### Grafana dashboard and webhook demo

Run the local webhook receiver from the repository root in its own PowerShell terminal.

```powershell
python -m uvicorn monitoring.webhook:app --host 127.0.0.1 --port 9095
```

With Alertmanager and `amtool` on your PATH, start Alertmanager in another terminal.

```powershell
amtool check-config monitoring/alertmanager.yml
$alertmanagerData = Join-Path $env:TEMP 'ddm501-alertmanager-data'
alertmanager --config.file=monitoring/alertmanager.yml --web.listen-address=127.0.0.1:9093 --cluster.listen-address= --storage.path=$alertmanagerData
```

To provision Grafana, set `$grafanaHome` to its installation directory and run these commands from the repository root in a separate terminal. [Grafana Windows installation](https://grafana.com/docs/grafana/latest/setup-grafana/installation/windows/)

```powershell
$grafanaHome = 'C:\path\to\grafana'
$env:GF_SERVER_HTTP_ADDR = '127.0.0.1'
$env:GF_PATHS_DATA = Join-Path $env:TEMP 'ddm501-grafana-data'
$env:GF_PATHS_LOGS = Join-Path $env:GF_PATHS_DATA 'log'
New-Item -ItemType Directory -Path $env:GF_PATHS_LOGS -Force | Out-Null
$env:GF_PATHS_PROVISIONING = (Resolve-Path 'monitoring/grafana/provisioning').Path
$env:CREDIT_GRAFANA_DASHBOARD_DIR = (Resolve-Path 'monitoring/grafana/dashboards').Path
& (Join-Path $grafanaHome 'bin\grafana.exe') server --homepath $grafanaHome
```

Open the [Credit Risk API Monitoring dashboard](http://127.0.0.1:3000/d/credit-risk-monitoring) and sign in to Grafana. The provisioned Prometheus data source supplies all seven panels.

Once the API is `UP`, stop FastAPI and watch `CreditAPIDown` move from `pending` to `firing` in Prometheus. The receiver terminal prints a JSON line with the alert name, instance, status, and summary. Restart FastAPI with `MOCK_MODEL=true` to see a `resolved` notification. To exercise `CreditModelNotReady`, start FastAPI with `MOCK_MODEL=false` while keeping Prometheus and Alertmanager running.

`monitoring/alertmanager.yml` sends events to the local receiver. To send API outage and recovery messages to a chat, [configure Zalo Bot on the receiver](deploy/README.md#send-alerts-through-zalo-bot).

### Model and approval monitoring

- `CreditFeatureDrift` checks whether the absolute z-score of a numeric feature stays above 1 for five minutes. FastAPI compares the mean of the latest 100 valid observations per feature within five minutes against its training mean and standard deviation. It publishes a score once it has at least 20 observations.
- `CreditMedianPDHigh` checks the histogram estimate of median probability of default over the last ten minutes against `0.6`. It uses successful predictions for the active model and requires an estimated 20 or more predictions in that window.
- `CreditApprovalRateDeviation` compares the ten-minute approval rate against the active model's training approval rate. It requires an estimated 20 or more decisions and fires for a deviation greater than 15 percentage points. Here, an approval means the prediction's probability of default is below the model's decision threshold.

Drift and approval metrics need no setting. The mock model uses the [mock baseline](monitoring/mock_baseline.json); the trained model's baseline is built from its bundle (its version, the decision threshold above, the approval rate the bundle recorded at its own threshold, and the training mean and standard deviation of the four numeric inputs). When `app/operating_threshold.json` differs from the bundle's threshold, that training approval rate was measured at the bundle's threshold, so `CreditApprovalRateDeviation` compares against a slightly different reference. To use another baseline, set `MONITORING_BASELINE_PATH` to a JSON file in the format of the mock baseline before starting FastAPI.

```powershell
$env:MOCK_MODEL = "true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

To exercise drift and approval alerts, wait for an initial scrape, then send ten predictions every 15 seconds for six minutes. The example duration below is six standard deviations above the mock training mean. The mock model's PD of 0.25 produces a 100% approval rate with the mock threshold of 0.5.

```powershell
$body = '{"features":{"initial_loan_duration":30}}'
for ($batch = 0; $batch -lt 24; $batch++) {
    for ($i = 0; $i -lt 10; $i++) {
        Invoke-RestMethod 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body $body | Out-Null
    }
    Start-Sleep -Seconds 15
}
```

`promtool test rules monitoring/alert_rules.test.yml` exercises high and normal PD values with simulated data.
