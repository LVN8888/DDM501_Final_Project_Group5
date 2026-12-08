# DDM501_Final_Project_Group5

## Makefile

`make help` lists every target. The recipes only call `python` and `docker`, so they work from PowerShell, cmd or Git Bash (GNU Make, for example `choco install make`). Pass another interpreter with `PYTHON=`, for example `make test PYTHON=.venv/Scripts/python`.

```powershell
make install-dev        # API + ML + lint + EDA dependencies
make ci                 # lint + tests + Prometheus/Alertmanager checks, as in CI
```

## CI/CD

GitHub Actions runs on pull requests targeting `main`, pushes to `main`, and manually from the Actions tab. A new push to a pull request cancels its previous run.

| Job | What it checks |
|---|---|
| Lint | `ruff check` (rules in `ruff.toml`); the other jobs start only when it passes |
| API and monitoring checks | unit tests, `promtool` and `amtool` checks |
| Build and smoke-test API image | builds the container and calls `/health` and `/predict` with the mock model |
| EDA notebook runs end to end | executes `eda/eda_german_credit.ipynb` when present and warns if `eda/outputs` no longer match |
| Evaluate the registered model | see [Model release](#model-release); does nothing until `models/manifest.json` exists |
| Publish API image to GHCR | pushes to `main` only, after the API, container and model jobs pass |

After the checks pass on a push to `main`, the workflow publishes the tested image to `ghcr.io/lvn8888/ddm501_final_project_group5:sha-<commit-sha>`. It uses the repository's built-in `GITHUB_TOKEN`. A private package requires registry authentication to pull.

## Model release

Models are trained locally, stored in Cloudflare R2, and evaluated by CI. Git only holds `models/manifest.json`, which says which version in R2 to use. Model files are never committed (`models/.gitignore`).

1. Copy `.env.example` to `.env` (git-ignored) and fill in the R2 account ID, bucket and an "Object Read & Write" API token.
2. Commit the training code, then run `make train`. It refuses to start while `ml/`, `configs/` or `requirements-ml.txt` have uncommitted changes, and remembers the commit the model is trained from. `python -m ml.train` saves the model files into `models/`.
3. Run `make push-model`. It uploads every file of `models/` to `models/<version>/` in R2, where the version is the UTC time plus the training commit, and never overwrites an existing version. It writes `models/manifest.json` with each file's sha256, the training commit, and the Python and package versions.
4. Commit and push `models/manifest.json`.

CI then checks that the training code has not changed since the training commit and that Python and the packages in `requirements-ml.txt` match the manifest (`make check-model`). It downloads the files and verifies their sha256 (`make pull-model`), runs `python -m ml.evaluate` and uploads `reports/` as an artifact. If the code changed after training, the job fails and asks for a retrain. `make ci-model` runs the same steps locally.

Repository secrets needed by CI: `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`. Give CI an "Object Read" token; only the training machine needs write access. `requirements-ml.txt` pins exact versions because the model is pickled and must load with the versions it was trained with.

To build and run the same container locally in demo mode, run these commands from the repository root.

```powershell
docker build -t credit-api .
docker run --rm -p 127.0.0.1:8000:8000 -e MOCK_MODEL=true credit-api
```

The mock model returns a fixed probability. Without `MOCK_MODEL=true`, the API reports that the model is unavailable until a trained-model adapter is implemented. The pipeline delivers the image to the registry. Live deployment requires a hosting target.

## Run Prometheus locally

From the repository root, start FastAPI in PowerShell with the mock model.

```powershell
python -m pip install -r requirements.txt
$env:MOCK_MODEL = "true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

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

`monitoring/alertmanager.yml` points to the local demo receiver. Set its webhook URL to the operations endpoint when deploying the monitoring stack.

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
