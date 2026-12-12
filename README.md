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
| Training pipeline stack (Airflow, MLflow, Postgres) | starts Postgres, MLflow and Airflow from `deploy/docker-compose.yml` as on the server, checks that no DAG fails to import, runs the `infra_check` DAG through the scheduler, and validates `deploy/Caddyfile` | `pipeline/`, `Dockerfile.airflow`, `requirements-pipeline.txt`, `deploy/docker-compose.yml`, `deploy/Caddyfile`, `deploy/mlflow/`, `deploy/postgres/`, `.dockerignore`, the ML files |
| EDA notebook runs end to end | executes `eda/eda_german_credit.ipynb` when present and warns if `eda/outputs` no longer match | `eda/`, `requirements-dev.txt` |
| Publish API image to GHCR | pushes to `main` only, after the needed checks pass | pushes to `main` that built the API image |
| Deploy | `.github/workflows/deploy.yml` (see `deploy/README.md`) | pushes to `main` that change the API, ML, images, UI, `monitoring/`, `deploy/` or the training pipeline, after the needed checks pass; the EDA job does not block it |

A change to `README.md`, `docs/` or `experiments/` alone runs only Lint and deploys nothing. Simulate a change locally:

```bash
git diff --name-only origin/main...HEAD | bash .github/scripts/changed-areas.sh
```

After the checks pass on a push to `main`, the workflow publishes the tested image to `ghcr.io/lvn8888/ddm501_final_project_group5:sha-<commit-sha>`. It uses the repository's built-in `GITHUB_TOKEN`. A private package requires registry authentication to pull.

## Training and evaluation

The settings live in `ml/config.py` and follow the EDA (`eda/eda_german_credit.ipynb`, sections 1.2, 8 and 9).

`python -m ml.train` (run through `make train`):

1. Loads German Credit (OpenML 31, cached in `data/raw/`, never committed) and translates the OpenML labels to the corrected ones (Groemping 2019). It validates every column, level and range.
2. Splits the rows 80/20, stratified, seed 42. The 20% test part is not touched here.
3. Runs stratified 5-fold cross-validation three times on the 80% part. Each training row gets an out-of-fold (OOF) probability from models that never saw it.
4. Picks the decision threshold with the lowest business cost on the OOF probabilities: 5 per approved defaulter, 1 per rejected good client. An applicant is rejected when P(bad) >= threshold. Fairness is measured on the same OOF predictions: approval-rate and error-rate gaps by sex (on the rows where sex is known) and by age group (<25 / >=25).
5. Refits a random forest (300 trees, depth 8) on the 80% part and saves three files into `models/`:
   - `model.joblib`: an sklearn pipeline that takes raw applicant columns and returns P(bad). It builds `monthly_payment` and `log_credit_amount` itself and merges the rare `purpose` levels. `personal_status` and `foreign_worker` are never used.
   - `metadata.json`: the version, threshold, cost matrix, CV results, OOF fairness, feature importance, and a sha256 fingerprint of the test rows.
   - `monitoring_baseline.json`: the threshold, OOF approval rate and training mean / standard deviation of the monitored request fields, in the format `MONITORING_BASELINE_PATH` expects.

`python -m ml.evaluate` (`make evaluate`; CI runs it on the registered model):

1. Re-creates the split and checks the fingerprint, so the test rows are exactly the ones held out at training time.
2. Scores them once and applies the gates. The run fails when any gate fails.

| Gate | Rule |
|---|---|
| Test ROC-AUC | >= 0.70 |
| Test recall on bad | >= 0.60 |
| Test cost per applicant | below the cheaper of approving or rejecting everyone (0.70 at a 30% bad rate) |
| OOF demographic parity / equalized odds difference, sex | <= 0.10 / <= 0.20 |
| OOF demographic parity / equalized odds difference, age group | <= 0.30 / <= 0.35 |

Fairness gates use OOF predictions because the test groups are small (about 30 applicants under 25). Test fairness is reported with 95% Wilson intervals. The results are written to `reports/evaluation.json` and `reports/evaluation.md`, and shown in the CI job summary.

## Model release

Models are trained locally, stored in Cloudflare R2, and evaluated by CI. Git only holds `models/manifest.json`, which says which version in R2 to use. Model files are never committed (`models/.gitignore`).

1. Copy `.env.example` to `.env` (git-ignored) and fill in the R2 account ID, bucket and an "Object Read & Write" API token.
2. Commit the training code, then run `make train`. It refuses to start while `ml/`, `configs/` or `requirements-ml.txt` have uncommitted changes, and remembers the commit the model is trained from. `python -m ml.train` saves the model files into `models/`.
3. Run `make push-model`. It uploads every file of `models/` to `models/<version>/` in R2 and never overwrites an existing version. The version is the one `ml.train` wrote into `metadata.json`: the UTC training time plus the training commit. It writes `models/manifest.json` with each file's sha256, the training commit, and the Python and package versions.
4. Commit and push `models/manifest.json`.

CI then checks that the training code has not changed since the training commit and that Python and the packages in `requirements-ml.txt` match the manifest (`make check-model`). It downloads the files and verifies their sha256 (`make pull-model`), runs `python -m ml.evaluate` and uploads `reports/` as an artifact. If the code changed after training, the job fails and asks for a retrain. `make ci-model` runs the same steps locally.

Repository secrets needed by CI: `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`. Give CI an "Object Read" token; only the training machine needs write access. `requirements-ml.txt` pins exact versions because the model is pickled and must load with the versions it was trained with.

## Credit Risk Assessment Sample

The [sample notebook](eda/Credit_Risk_Assessment_Sample.ipynb) also runs as Python modules under [`ml/sample/`](ml/sample/). It uses `german_credit_data.csv` from the [Kaggle German Credit Risk dataset](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk).

```powershell
python -m pip install -r ml/sample/requirements.txt
python -m ml.sample.run
```

KaggleHub downloads the CSV on the first run and caches it locally. To use an existing copy, run `python -m ml.sample.run --csv data/raw/german_credit_data.csv`.

The workflow writes EDA, model comparisons, a threshold sweep, holdout metrics and plots, permutation importance, and a calibrated model bundle to `reports/sample/`. Use `--output` to choose a different folder or `--export-predictions` to save individual holdout scores. The bundle takes the normalized sample input columns listed in its `features` field and predicts the probability of bad credit. The sample's outputs go in `reports/`, outside the registered API model's `models/` directory.

## Serving: mock or trained model

`MOCK_MODEL` selects what the API serves:

| `MOCK_MODEL` | `/predict` returns | Needs |
|---|---|---|
| `true` | always P(bad) = 0.25, version `mock` | nothing; no ML packages |
| `false` (default) | P(bad) from the trained pipeline, version from `metadata.json` | `model.joblib` and `metadata.json` in `MODEL_DIR` (default `models/`) |

With the trained model, `/predict` checks the model's 13 input columns: every one is required, categorical values must be the corrected labels in `ml/data.py` (`CATEGORIES`), and numbers must be positive. Other fields are ignored. A request that breaks these rules gets a 422 that lists each problem, because the encoders would otherwise treat an unknown label as missing and still return a probability. If the model files cannot be loaded, the cause is logged, `/model/info` reports `ready: false` and `/predict` answers 503.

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
**Mock model** example, and click **Execute**. The response includes a probability of `0.25` and
`model_version: "mock"`. When serving the trained model, choose the **Trained model** example to fill all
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
