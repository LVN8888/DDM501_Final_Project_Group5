# User guide: deployment and operation

This guide is for the people who run the Credit Risk MLOps system: the team members who deploy it, watch it and release new models. Part 1 explains how the system is used. Part 2 covers deployment. Part 3 covers day-to-day operation and what to do when something goes wrong.

Reference documents:

- [README](../README.md): setup, CI/CD jobs, training, serving and monitoring.
- [API reference](api.md): endpoints, fields, decisions and errors.
- [Server deployment](../deploy/README.md): every command for the server, secrets and one-time setup.
- [ML pipeline](../ml/README.md): the twelve training steps and the retraining run.

## 1. Using the system

### 1.1 What it decides

For each loan application the system returns:

- the **probability of default** within 12 months, from the champion model;
- a **decision** under rule set RB-2.0:
  - `refer`: a credit officer must review it, because a rule fired (amount above 10,000 EUR, term above 120 months, rating `F`/`G`/`HR`, or unknown income);
  - `approve`: no rule fired and the probability is below the model's threshold;
  - `reject`: no rule fired and the probability is at or above the threshold;
- the **reason codes** and limits behind the decision, so the answer can be explained to the applicant.

### 1.2 The web interface

Open `https://<API_HOST>/ui/` on the server, or http://127.0.0.1:8501 locally (see [Credit risk interface](../README.md#credit-risk-interface)).

1. The form opens with a sample loan. Enter the issue date, amount (EUR), term (months), yearly interest rate (%), monthly income, country and risk rating. Tick **Chưa rõ thu nhập** if the income is unknown.
2. Click **Đánh giá hồ sơ**.
3. Read the result from the top:
   - the decision and its main reason;
   - **step 1, rules**: each rule with its limit and whether it fired;
   - **step 2, model**: the probability of default against the threshold;
   - for a referred application, what the probability alone would have decided.
   - for a rejected application, **step 3**: the fields that raised the probability most compared with a typical applicant, in percentage points.

### 1.3 The API

Client systems call `POST /predict` with the seven loan fields. Swagger UI at `/docs` lets you try requests in the browser. See the [API reference](api.md) for fields, responses and error codes.

## 2. Deployment

### 2.1 Environments

| Environment | What runs | How to start it |
|---|---|---|
| Local, mock | API with a fixed probability of 0.25, optional UI | `MOCK_MODEL=true python -m uvicorn app.main:app` ([Quick start](../README.md#quick-start)) |
| Local, trained model | API with the champion pulled from R2 | `make pull-model`, then start the API without `MOCK_MODEL` |
| Local container | the same image CI builds | `make docker-build` then `make docker-run` (mock), or `docker run` without `MOCK_MODEL` after `make pull-model` |
| Server (production) | Caddy, API, UI, Prometheus, Alertmanager, Grafana, Postgres, MLflow, Pushgateway, trainer job | GitHub Actions on every merge to `main` ([deploy/README.md](../deploy/README.md)) |

### 2.2 First-time server setup

Do this once per server. [`deploy/README.md`](../deploy/README.md#one-time-setup) has the exact commands.

1. Create a Linux VM with Docker and the Compose plugin. Open only ports 80 and 443 in the cloud firewall.
2. Point three DNS names at it: `API_HOST`, `GRAFANA_HOST`, `MLFLOW_HOST`. Without a domain, use sslip.io names such as `api.<ip-with-dashes>.sslip.io`.
3. Create `~/credit-risk/shared/.env` from [`deploy/.env.example`](../deploy/.env.example) with `chmod 600`: host names, Grafana password, MLflow login, Postgres password, the R2 read-write token for the trainer, and optionally the Zalo bot token and chat id.
4. Create a deploy SSH key used only by GitHub Actions and authorize it on the server.
5. In GitHub, create the `production` environment with `DEPLOY_SSH_KEY`, `DEPLOY_KNOWN_HOSTS`, `DEPLOY_HOST`, `DEPLOY_USER` and the variable `PUBLIC_HEALTH_URL`.
6. Add the repository secrets: `R2_*` (read-only), `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` and `PIPELINE_PR_TOKEN`.
7. Run `python -m pipeline.bootstrap` once from a machine that has the workbook. It writes data version v1 and the held-back months to R2.
8. Start the first deployment: Actions > **Deploy to the server** > Run workflow on `main`.

### 2.3 Releasing a code change

1. Open a pull request into `main`. CI runs only the jobs the change needs (see [CI/CD](../README.md#cicd)).
2. A teammate reviews and approves it. Merge it once every check is green.
3. On the push to `main`, CI publishes the image to GHCR and calls `deploy.yml`:
   - the champion bundle is pulled from R2 and its sha256 checked;
   - the commit and the bundle are uploaded to `~/credit-risk/releases/<commit>`;
   - `remote-deploy.sh` builds and starts the serving stack, then waits up to 60 seconds for `/health`, `/model/info` `ready: true` and the UI;
   - if a check fails, the previous release is started again and the job turns red.
4. Check the public health URL and the Grafana dashboard.

A change to `README.md`, `docs/` or `experiments/` alone only runs lint and deploys nothing.

### 2.4 Rolling back

- **Automatic:** a release whose API or model is not ready within 60 seconds is rolled back by `remote-deploy.sh`.
- **By hand:** Actions > **Deploy to the server** > Run workflow, and enter the older commit. The older commit's model comes back with it, because the model is pinned in `models/investor/manifest.json`.
- **A bad model only:** revert the promotion PR (the commit that changed `models/investor/manifest.json`) and merge the revert. CI deploys the previous champion again.

## 3. Operation

### 3.1 Daily checks

| Where | What to look at | Healthy |
|---|---|---|
| `https://<API_HOST>/health` | API answers | `{"status": "ok"}` |
| `https://<API_HOST>/model/info` | model loaded | `ready: true` and the version in `models/investor/manifest.json` |
| Grafana, **Credit Risk API Monitoring** | traffic, 5xx rate, p95 latency, PD distribution, approval rate, drift, row **Retraining** | no panel in red; last retraining run less than a day old |
| Zalo group | alert messages | no open alert |
| GitHub Actions, **Retrain the investor model** | nightly run at 05:00 Vietnam time | green, status `no_batch`, `keep_champion` or `promote` |

### 3.2 Model lifecycle

The model is retrained by `.github/workflows/retrain.yml`, never by hand on a laptop.

**When a run trains.** Every night at 05:00 Vietnam time the workflow scans R2. It trains only if there is a new batch in `pipeline/investor/landing/`, or if no champion exists. Otherwise it records a healthy idle day (`no_batch`).

**New data.** Put a monthly batch (one calendar month newer than the data, with the outcome column filled) in `pipeline/investor/landing/`. For a demo, run the workflow from the Actions tab with **release_next** ticked: it moves the next held-back month (June to October 2025) into `landing/` first. Each tick releases one month for good.

**What a run does.**

1. Checks the batch against the data contract. A broken batch goes to `rejected/` and the run turns red.
2. Writes the next data version and trains with `ml.run` (`RETRAIN_TRIALS` XGBoost search trials, 25 by default).
3. Scores the new model (challenger) and the current champion on the same holdout, the newest 20% of the data.
4. Promotes only when the challenger's cost (5 × false negatives + false positives, at its cost threshold) is at least 1% lower and its AP at most 0.01 lower. Otherwise the result is `keep_champion` and nothing changes for the API.
5. Logs the run in MLflow (`https://<MLFLOW_HOST>`) and pushes its metrics to the Pushgateway.

The run's `result.json` is attached to the workflow run as the artifact **retrain-result**. It holds the status, the metrics of both models and the deltas.

**Reviewing a promotion PR.** A winning run opens "Promote investor model <version>". It changes only `models/investor/manifest.json`. Before approving it:

- read the champion vs challenger table in the PR description: cost lower, AP and recall acceptable;
- check that **Investor model manifest** is green: CI downloaded the bundle and data version, checked both sha256 and re-scored the holdout;
- check that **Build and smoke-test API image** is green with the new model.

Merging moves the MLflow alias `@champion` and deploys the API with the new model. To undo it, see [Rolling back](#24-rolling-back).

### 3.3 Changing the credit rules

The limits of RB-2.0 are in [`app/rules/rule_set.json`](../app/rules/rule_set.json). Change them in a pull request; the merge redeploys the API. No retraining is needed. Bump `version` in the file so that responses and metrics show which rule set decided.

### 3.4 Alerts and first response

Alerts go from Prometheus to Alertmanager to the receiver, which logs them and sends Zalo messages when configured.

| Alert | Fires when | First response |
|---|---|---|
| `CreditAPIDown` | Prometheus cannot scrape the API for 1 minute | `dc ps` and `dc logs api` on the server; restart with `dc up -d api`; if a deployment caused it, roll back |
| `CreditServerUnreachable` | the external probe cannot reach the public health URL for 1 minute | check the VM, the network and Caddy (`dc logs caddy`) |
| `CreditAPIHighErrorRate` | more than 5% of requests return 5xx over 5 minutes | `dc logs api` for the traceback; a 503 burst means the model is not ready |
| `CreditAPIHighLatency` | p95 latency above 500 ms over 5 minutes | check CPU on the server (a retraining run takes 1 CPU); check traffic in Grafana |
| `CreditModelNotReady` | the API runs but its model is not loaded | `GET /model/info`, then `dc logs api` for the load error; redeploy or roll back |
| `CreditFeatureDrift` | a numeric input's recent mean is more than 1 training standard deviation away for 5 minutes | look at the drift panel to see which feature; confirm with the business whether applicants changed; collect labeled data for retraining |
| `CreditMedianPDHigh` | median predicted PD above 0.6 over 10 minutes (at least 20 predictions) | check whether the incoming applications are unusual or malformed; compare with drift |
| `CreditApprovalRateDeviation` | approval rate more than 15 points away from training over 10 minutes (at least 20 decisions) | same checks as drift; a sudden change after a deployment points at the model or threshold |
| `CreditRetrainStale` | no successful retraining run for 2 days | open the latest **Retrain the investor model** run; check R2 and MLflow credentials and the trainer logs |

`dc` is the alias from [`deploy/README.md`](../deploy/README.md#check-the-alerting-path): `docker compose --project-name credit-risk --env-file ~/credit-risk/shared/.env`, run from `~/credit-risk/current/deploy`.

### 3.5 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `/predict` answers 503 | model files missing or not loadable | `make pull-model` locally; on the server check `dc logs api` and redeploy |
| `/predict` answers 422 `INCOMPLETE_APPLICATION` | a field is missing or out of range, or the country or rating was not seen in training | fix the request; the `errors` list names each field |
| UI shows "Không nhận được kết quả từ hệ thống chấm điểm" | the API is down or `CREDIT_API_URL` is wrong | check `/health`; set `CREDIT_API_URL` before starting the UI |
| Deployment job red at "public health" | Caddy has no certificate yet, or DNS does not point to the server | check DNS; `dc logs caddy` |
| Retraining run red with `status=failed` | R2 token missing or without write access on the server, or MLflow down | check `~/credit-risk/shared/.env`; `dc ps mlflow postgres` |
| Retraining finished but no PR | the challenger did not beat the champion (`keep_champion`) | expected; read the deltas in the **retrain-result** artifact or in MLflow (`cost_delta`, `ap_delta`) |
| `make pull-model` fails on sha256 | the bundle in R2 does not match the manifest | do not serve it; ask the team who changed R2 |

### 3.6 Data and backups

- The workbook `data/loan_dataset_investor.xlsx` is git-ignored and never committed or uploaded to MLflow.
- R2 holds the data versions, the batches (`landing/`, `processed/`, `rejected/`) and the model bundles.
- Named Docker volumes hold Prometheus (15 days), Grafana, the Pushgateway, Postgres (MLflow history) and MLflow artifacts. They survive deployments. `dc down -v` deletes them all.
- Container logs are capped at 3 × 10 MB per service. Containers restart on failure and after a reboot.
