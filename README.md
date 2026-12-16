# DDM501_Final_Project_Group5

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
| API and monitoring checks | unit tests, `promtool` and `amtool` checks | `app/`, `requirements.txt`, `tests/test_api.py`, `monitoring/` |
| Training pipeline tests | `tests/test_ml.py`, `tests/test_registry.py` and `tests/test_serving.py` on Python 3.12 with `requirements-ml.txt`, on synthetic data | the ML files (`ml/`, `requirements-ml.txt`, `models/manifest.json`, the ML tests) or the API files |
| Evaluate the registered model | see [Model release](#model-release); does nothing until `models/manifest.json` exists | whenever the API image is built (it supplies the model) |
| Build and smoke-test API image | builds the container with the evaluated model, then calls `/health`, `/model/info` and `/predict` with the mock model and with the trained model | the API or ML files, `Dockerfile`, `.dockerignore` |
| Build and smoke-test UI image | builds `Dockerfile.ui`, renders the page once without an API (it must not raise), then serves it on the host network and checks `/ui/_stcore/health` | `credit_risk_ui.py`, `Dockerfile.ui`, `requirements-ui.txt`, `.streamlit/`, `.dockerignore`, the API files |
| Trainer image and server configuration | resolves `deploy/docker-compose.yml` with throwaway secrets (the `trainer` only in the `jobs` profile), validates `deploy/Caddyfile`, tests `deploy/remote-deploy.sh` with docker and curl stubbed, builds `Dockerfile.trainer` and checks that a run without R2 writes `result.json` with `status=failed` and exits 2 | `pipeline/`, `Dockerfile.trainer`, `.github/workflows/retrain.yml`, `deploy/docker-compose.yml`, `deploy/Caddyfile`, `deploy/mlflow/`, `deploy/postgres/`, `deploy/remote-deploy.sh`, `.dockerignore`, the ML files |
| Retraining pipeline tests | the investor workflow, MLflow tracking and every `tests/test_pipeline_*.py` on synthetic data (R2 faked, local MLflow store) | `pipeline/`, `tests/test_pipeline_*`, `Dockerfile.trainer`, `retrain.yml`, the ML files |
| Investor model manifest | on a PR, downloads the proposed model and data version from R2, checks their sha256 and re-scores the holdout against the manifest; after the merge, sets the MLflow alias `@champion` | `models/investor/manifest.json` |
| EDA notebook runs end to end | executes `eda/eda_german_credit.ipynb` when present and warns if `eda/outputs` no longer match | `eda/`, `requirements-dev.txt` |
| Publish API image to GHCR | pushes to `main` only, after the needed checks pass | pushes to `main` that built the API image |
| Deploy | `.github/workflows/deploy.yml` (see `deploy/README.md`) | pushes to `main` that change the API, ML, images, UI, `monitoring/`, `deploy/` or the retraining code (`pipeline/`, `Dockerfile.trainer`), after the needed checks pass; the EDA job does not block it |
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
3. **Promote**: opens the PR "Promote investor model <version>" that changes only `models/investor/manifest.json`, with a champion vs challenger table, using the `PIPELINE_PR_TOKEN` secret (a teammate's approval is still required). CI re-scores it ("Investor model manifest"); merging it sets `@champion`. The API keeps serving its current model.

Secrets: `PIPELINE_PR_TOKEN` (a fine-grained token with contents and pull requests write), `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, plus the existing `R2_*` (read-only) and the `DEPLOY_*` secrets of the `production` environment. The server needs its own R2 token with write access (`deploy/README.md`). The one-time `python -m pipeline.bootstrap` splits the workbook into data version v1 and the held-back months June to October 2025; see `ml/README.md`.

After the checks pass on a push to `main`, the workflow publishes the tested image to `ghcr.io/lvn8888/ddm501_final_project_group5:sha-<commit-sha>`. It uses the repository's built-in `GITHUB_TOKEN`. A private package requires registry authentication to pull.

## Training and evaluation

The default workflow follows [Credit Risk Assessment Sample](eda/Credit_Risk_Assessment_Sample.ipynb).
It uses the [Kaggle German Credit Risk CSV](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk).
KaggleHub downloads and caches the dataset. Pass `--csv data/raw/german_credit_data.csv` to each command to use a local copy.

```bash
python -m pip install -r requirements-ml.txt
python -m ml.run
```

`ml.run` writes the full notebook run to `reports/sample/`, including the calibrated
`german_credit_risk_model.joblib` bundle, EDA, model comparison, threshold sweep, evaluation plots,
risk distribution and permutation importance. Use `--output` to change the directory, `--jobs` for parallel
workers and `--export-predictions` to include individual holdout predictions.

For an API model, run `python -m ml.train` followed by `python -m ml.evaluate`. These use the same workflow.

1. Normalize the CSV, encode bad credit as 1, and reserve a stratified 10% holdout with seed 42.
2. Summarize the training rows and engineer monthly and log credit amounts and missing-account flags.
   Apply imputation, scaling, SMOTENC and one-hot encoding inside each training fold.
3. Compare logistic regression, random forest and XGBoost by five-fold ROC-AUC. Select tuned XGBoost if its grid search beats the best candidate.
4. Fit sigmoid calibration and minimize 5 × false negatives + false positives on out-of-fold predictions.
   Audit sex and age group separately from the model inputs.
5. Save the calibrated pipeline, metadata and monitoring baseline in `models/`. Evaluation verifies the holdout
   fingerprint, compares probabilities before and after calibration, and applies the gates below.

| Gate | Rule |
|---|---|
| Test ROC-AUC | >= 0.70 |
| Test recall on bad | >= 0.60 |
| Test cost per applicant | below the cheaper of approving or rejecting everyone (0.70 at a 30% bad rate) |
| OOF demographic parity / equalized odds difference, sex | <= 0.10 / <= 0.20 |
| OOF demographic parity / equalized odds difference, age group | <= 0.30 / <= 0.35 |

Fairness gates use OOF predictions because the test groups are small. Test fairness is reported with 95% Wilson intervals. The results are written to `reports/evaluation.json` and `reports/evaluation.md`, and shown in the CI job summary.

## Model release

Models are trained locally, stored in Cloudflare R2, and evaluated by CI. Git only holds `models/manifest.json`, which says which version in R2 to use. Model files are never committed (`models/.gitignore`).

1. Copy `.env.example` to `.env` (git-ignored) and fill in the R2 account ID, bucket and an "Object Read & Write" API token.
2. Commit the training code, then run `make train`. It refuses to start while `ml/`, `configs/` or `requirements-ml.txt` have uncommitted changes, and remembers the commit the model is trained from. `python -m ml.train` saves the model files into `models/`.
3. Run `make push-model`. It uploads every file of `models/` to `models/<version>/` in R2 and never overwrites an existing version. The version is the one `ml.train` wrote into `metadata.json`: the UTC training time plus the training commit. It writes `models/manifest.json` with each file's sha256, the training commit, and the Python and package versions.
4. Commit and push `models/manifest.json`.

CI then checks that the training code has not changed since the training commit and that Python and the packages in `requirements-ml.txt` match the manifest (`make check-model`). It downloads the files and verifies their sha256 (`make pull-model`), runs `python -m ml.evaluate` and uploads `reports/` as an artifact. If the code changed after training, the job fails and asks for a retrain. `make ci-model` runs the same steps locally.

Repository secrets needed by CI: `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`. Give CI an "Object Read" token; only the training machine needs write access. `requirements-ml.txt` pins exact versions because the model is pickled and must load with the versions it was trained with.

## Serving: mock or trained model

`MOCK_MODEL` selects what the API serves:

| `MOCK_MODEL` | `/predict` returns | Needs |
|---|---|---|
| `true` | always P(bad) = 0.25, version `mock`, plus the policy decision, reason codes and rule set version | nothing; no ML packages |
| `false` (default) | P(bad) from the trained pipeline, version from `metadata.json`, plus the policy decision, reason codes and rule set version | `model.joblib` and `metadata.json` in `MODEL_DIR` (default `models/`) |

`/predict` also applies the credit rule set (RB-1.1) and returns `decision`, `reason_codes`,
`rules_not_evaluated` and `rule_set_version`. The order is: an incomplete application (missing or
invalid model fields, an unknown policy level, `installment_commitment` outside 1–4, age under 18)
answers 422 with `detail.code = "INCOMPLETE_APPLICATION"`; a negative balance with a term over 24
months (`NEGATIVE_BALANCE_LONG_TERM`) is rejected; a probability below the model's threshold
(`metadata.json` `decision.threshold`, 0.5 for the mock) is approved; otherwise reason codes
(`HIGH_LOAN_AMOUNT`, `LONG_TERM_LOAN`, `HIGH_INSTALMENT_NO_BUFFER`, `UNSTABLE_INCOME`,
`NO_LIQUIDITY`) or an applicant under 25 (`YOUNG_APPLICANT_REVIEW`, a review trigger, not an adverse
reason) send the application to a credit officer (`refer`), and the rest is rejected. The parameters
live in `app/rules/rule_set.json` (`RULE_SET_PATH` points to another file); changing them needs no
retraining. The rules read their own policy fields, sent beside the model inputs: `checking_status`,
`savings_status`, `employment`, `installment_commitment`, `age`, `duration` and `credit_amount`
(with the Kaggle model the first five are extra fields the model ignores). A rule whose fields are
missing or not usable does not fire and is listed in `rules_not_evaluated`.

`/metrics` counts the policy beside the model metrics:

- `credit_policy_decisions_total{rule_set_version, decision}`: decisions returned by `/predict`.
- `credit_rule_hits_total{rule_set_version, code}`: reason codes returned, one count per code.

The notebook model requires `credit_amount`, `duration`, `job`, `housing`, `saving_accounts`,
`checking_account` and `purpose`. Use positive numbers for amount and duration, job codes 0–3 and
`unknown` for missing accounts. The API checks categories against training metadata. The legacy
OpenML model still accepts its original 13 fields. Swagger provides examples for both. If the model files cannot be loaded, the cause is logged, `/model/info` reports `ready: false` and `/predict` answers 503.

The monitoring baseline follows the mode: `models/monitoring_baseline.json` for the trained model, `monitoring/mock_baseline.json` for the mock. `MONITORING_BASELINE_PATH` overrides it.

The image uses Python 3.12 and the pinned packages of `requirements-ml.txt` (without boto3), the versions the model was trained with. It contains `models/` as it is at build time, so pull the model first:

```powershell
make pull-model
docker build -t credit-api .
docker run --rm -p 127.0.0.1:8000:8000 credit-api                     # trained model
docker run --rm -p 127.0.0.1:8000:8000 -e MOCK_MODEL=true credit-api  # mock
```

CI builds the image with the model that the evaluation job pulled and checked. The deployment workflow pulls the same files and bakes them into the image on the server (see `deploy/README.md`).

## API documentation

To try the API locally, start FastAPI from the repository root in PowerShell with the mock model.

```powershell
python -m pip install -r requirements.txt
$env:MOCK_MODEL = "true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and expand `POST /predict`. Click **Try it out**, select the
**Mock model** example, and click **Execute**. The response includes a probability of `0.25`,
`model_version: "mock"` and `decision: "approve"`. When serving the trained model, choose the **Trained model** example to fill all
required fields. The [OpenAPI specification](http://127.0.0.1:8000/openapi.json) is available as JSON.

## Credit risk interface

The Streamlit interface calls `/health`, `/model/info`, and `/predict`. Its form opens with a sample applicant.
Loan amounts can be entered in DM or VND. For VND, enter the VND-per-DM conversion rate. The interface
converts and rounds the amount to DM before sending it to the model, which was trained on the German Credit dataset.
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
returns a fixed 25% probability. To use another API instance, enter its address in the UI.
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
and see the seven rules on the [Alerts page](http://127.0.0.1:9090/alerts).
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
- `CreditApprovalRateDeviation` compares the ten-minute approval rate against the active model's training approval rate (D8). It requires an estimated 20 or more decisions and fires for a deviation greater than 15 percentage points. Here, an approval means the prediction's probability of default is below the model's decision threshold.

Set `MONITORING_BASELINE_PATH` before starting FastAPI to enable drift and approval metrics. Use the [mock baseline](monitoring/mock_baseline.json) for the mock model. For a trained model, supply a JSON file in the same format with its exact model version, decision threshold, D8 approval rate computed with that threshold, and training mean and positive standard deviation for each numeric request feature to monitor.

```powershell
$env:MOCK_MODEL = "true"
$env:MONITORING_BASELINE_PATH = "monitoring/mock_baseline.json"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

To exercise drift and approval alerts, wait for an initial scrape, then send ten predictions every 15 seconds for six minutes. The example duration below is six standard deviations above the mock training mean. The mock model's PD of 0.25 produces a 100% approval rate with the mock threshold of 0.5.

```powershell
$body = '{"features":{"duration":30}}'
for ($batch = 0; $batch -lt 24; $batch++) {
    for ($i = 0; $i -lt 10; $i++) {
        Invoke-RestMethod 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body $body | Out-Null
    }
    Start-Sleep -Seconds 15
}
```

`promtool test rules monitoring/alert_rules.test.yml` exercises high and normal PD values with simulated data.
