# System Architecture

This document describes the architecture of the **Credit Risk MLOps** platform (DDM501 Final Project, Group 5). It covers the serving path, training and automated retraining pipelines, monitoring stack, single-server deployment topology, storage layout, and security/privacy boundaries.

For quick-start commands see [README.md](README.md). For contributor workflows see [CONTRIBUTING.md](CONTRIBUTING.md). For operational runbooks see [docs/user-guide.md](docs/user-guide.md) and [deploy/README.md](deploy/README.md).

---

## 1. Design Principles

- **No data leakage at training or serving time:** Only the 7 issue-time fields (`LOAN_INPUTS` in [`ml/config.py`](ml/config.py)) are selected from the 30-column `Loan Dataset` workbook; 22 post-issue columns are dropped immediately after loading.
- **Hybrid decisioning (ML + transparent rules):** A calibrated probability of default (PD) is paired with the declarative credit policy rule set (`RB-2.0` in [`app/rules/rule_set.json`](app/rules/rule_set.json)) so edge cases (`HIGH_LOAN_AMOUNT`, `LONG_TERM_LOAN`, `HIGH_RISK_RATING`, `INCOME_UNKNOWN`) are always referred to a human credit officer.
- **Explainable rejections:** Every rejected prediction from the trained model includes exact SHAP (Shapley) contributions over the six active business fields compared against a synthetic typical applicant ([`app/explain.py`](app/explain.py)).
- **Decoupled operating threshold:** The serving threshold is configured in [`app/operating_threshold.json`](app/operating_threshold.json) (currently `0.0908`), allowing policy adjustments without retraining.
- **Champion/challenger governance:** Models are never committed to Git. Git tracks only [`models/investor/manifest.json`](models/investor/manifest.json), while model bundles and versioned datasets live in Cloudflare R2 and experiments/registry live in MLflow.
- **Zero raw data in Git or MLflow:** Only aggregate metrics, charts, and SHA-256 checksums leave private storage.

---

## 2. High-Level Architecture

```mermaid
flowchart LR
    user["Credit officer / client"] -->|HTTPS| caddy[Caddy Reverse Proxy]
    caddy -->|"/ui/*"| ui[Streamlit UI]
    caddy -->|"/*"| api["FastAPI<br/>rules RB-2.0 + model + SHAP"]
    ui --> api
    api -->|"/metrics (internal)"| prom[Prometheus]
    push[Pushgateway] --> prom
    prom --> am[Alertmanager] --> recv[Alert Receiver] --> zalo[Zalo Bot]
    prom --> graf[Grafana]

    subgraph GitHub["GitHub Actions"]
      ci["CI/CD (ci-cd.yml)"] --> ghcr["GHCR Image"]
      rt["Retrain (retrain.yml)"] --> pr["Promotion PR<br/>models/investor/manifest.json"]
    end

    ci -->|deploy over SSH| api
    rt -->|SSH| trainer["Trainer Job (profile: jobs)"]
    trainer --> r2[("Cloudflare R2<br/>data versions, batches, bundles")]
    trainer --> mlflow["MLflow + Postgres"]
    trainer --> push
    pr -->|merge| ci
    r2 -->|"champion bundle (sha256 verified)"| ci
```

The system has three main planes:

1. **Request path (online serving):** Clients or the Streamlit UI send loan applications to FastAPI over HTTPS via Caddy. The API validates inputs, scores PD, computes SHAP explanations on rejection, applies RB-2.0 rules, records Prometheus metrics, and returns the decision.
2. **Release path (CI/CD):** Pushes and PRs to `main` trigger path-filtered checks (`.github/scripts/changed-areas.sh`). Verified merges build the container with the SHA-256-checked champion bundle, push to GHCR, and deploy over SSH with automatic rollback if `/health` or `/model/info` reports not ready.
3. **Model path (automated retraining):** A daily scheduled workflow (`05:00` Vietnam time) scans R2 for new batches (or a manual release of held-back months). When work exists, the one-off `trainer` container ingests the batch, runs the training pipeline, compares challenger vs `@champion` on the same holdout, logs to MLflow, pushes metrics to Pushgateway, and opens a promotion PR if the challenger wins.

---

## 3. Request & Decision Flow

```mermaid
sequenceDiagram
    participant C as Client / Streamlit UI
    participant P as Caddy (:443)
    participant A as FastAPI (:8000)
    participant M as Model (TrainedModel / MockModel)
    participant E as ReferenceExplainer (SHAP)
    participant R as Rule Set (RB-2.0)
    participant O as Prometheus Metrics

    C->>P: POST /predict (7 loan fields)
    P->>A: Reverse proxy to 127.0.0.1:8000
    A->>A: Validate payload & schema
    alt Incomplete / invalid fields
        A-->>C: 422 INCOMPLETE_APPLICATION
    else Valid application
        A->>M: Predict P(default)
        M-->>A: probability, threshold, model_version
        A->>R: Evaluate rules (amount, term, rating, income)
        R-->>A: reason_codes, rules_not_evaluated
        Note over A: Any reason code => "refer"<br/>else PD < threshold => "approve"<br/>else => "reject"
        opt Decision is "reject" (trained model)
            A->>E: Exact SHAP vs typical applicant
            E-->>A: Top 3 risk-increasing factors
        end
        A->>O: Update PD, drift, approval & rule counters
        A-->>C: 200 PredictionResponse
    end
```

Key endpoints exposed by [`app/main.py`](app/main.py):

| Endpoint | Visibility | Purpose |
|---|---|---|
| `GET /health` | Public | Liveness check (`{"status": "ok"}`) |
| `GET /model/info` | Public | Active `model_version` and `ready` flag |
| `POST /predict` | Public | Returns PD, `decision` (`approve` / `reject` / `refer`), `threshold`, `rule_limits`, `reason_codes`, and `explanation` (for trained-model rejections) |
| `GET /metrics` | Internal only (`404` at Caddy) | Prometheus scrape target for HTTP, model, drift, approval, and rule metrics |
| `GET /docs`, `/openapi.json` | Public | Swagger UI and OpenAPI 3.1 schema (committed copy at [`docs/openapi.json`](docs/openapi.json)) |

---

## 4. Component Breakdown

### 4.1 Serving Layer (`app/` & `credit_risk_ui.py`)

- [`app/main.py`](app/main.py): FastAPI application, request metrics middleware, dependency injection, and HTTP error mapping (`422` for incomplete applications, `503` when model is not ready).
- [`app/schemas.py`](app/schemas.py): Pydantic request/response models and OpenAPI examples (Mock and Investor loan).
- [`app/service.py`](app/service.py): Model lifecycle (`MockModel` vs `TrainedModel`), validation against stored category `levels`, operating threshold override from [`app/operating_threshold.json`](app/operating_threshold.json), and prediction orchestration.
- [`app/rules/`](app/rules/): Declarative rule engine and [`rule_set.json`](app/rules/rule_set.json) (`RB-2.0`: `max_auto_amount = 10000`, `max_auto_term_months = 120`, `high_risk_ratings = ["F", "G", "HR"]`, plus `INCOME_UNKNOWN` when `combined_income` is missing).
- [`app/explain.py`](app/explain.py) & [`app/explain_reference.json`](app/explain_reference.json): Exact Shapley explainer using `shap.ExactExplainer` over the 6 business fields against training-aggregate medians/modes. Falls back to `explain_reference.json` for older bundles.
- [`app/metrics.py`](app/metrics.py) & [`app/prediction_metrics.py`](app/prediction_metrics.py): HTTP latency/error counters, rolling 5-minute feature drift z-score tracker (last 100 valid observations, minimum 20), PD histogram, approval-rate counters, and rule hit counters.
- [`credit_risk_ui.py`](credit_risk_ui.py): Streamlit web interface served under `/ui/`, presenting loan inputs, final decision, rule breakdown, PD vs threshold comparison, and SHAP rejection factors.

### 4.2 ML Training Pipeline (`ml/`)

Each module maps to a step in [`eda/Credit_Risk_Assessment.ipynb`](eda/Credit_Risk_Assessment.ipynb), orchestrated by [`ml/run.py`](ml/run.py):

| Step | Module | Responsibility |
|---|---|---|
| 1 | `ml/config.py` | Target (`has_default_within_12_months`), 7 raw inputs, thresholds, and parameters |
| 2 | `ml/data.py` | Workbook loading, schema validation, deduplication, and post-issue column removal |
| 3 | `ml/split.py` | Chronological split reserving the newest 20% of labeled loans as holdout |
| 4 | `ml/eda.py` | Training-set distributions and default-rate summaries |
| 5 | `ml/data_cleaning.py` | Input cleaning and missing-value audit |
| 6 | `ml/feature_engineering.py` | Derives 9 issue-time features (`log_amount`, `log_income`, rate, term, amount/income and payment/income ratios, ordinal rating, `country`, `country_rating`) and preprocessing pipelines |
| 7 | `ml/baseline.py` | Majority baseline across 5 expanding time-ordered CV folds |
| 8 | `ml/model_build.py` | Compares four regularized classifier families and Soft Voting |
| 9 | `ml/balancing.py` | Evaluates class weights / `scale_pos_weight` and nominal-only SMOTENC |
| 10 | `ml/tuning.py` | Tunes shallow XGBoost (default 25 trials), evaluates weighted `Tuned Soft Voting` (Logistic + RF + Tuned XGBoost, weights 1:1:2), Brier-gated calibration (`None`, unregularized `Platt`, or `Isotonic`), and cutoff selection (`Maximum F2`, `recall60`, `previous`, `f1`, `cost`) |
| 11 | `ml/evaluate.py` | Holdout evaluation across metrics, review volume, and error analysis |
| 12 | `ml/export.py` | Feature importance, monitoring baseline, explain reference, and `investor_credit_risk.joblib` bundle |
| 13 | `ml/tracking.py` | Optional MLflow experiment logging (parent + candidate child runs) and model registration |

### 4.3 Automated Retraining Pipeline (`pipeline/`)

Unattended monthly retraining driven by [`.github/workflows/retrain.yml`](.github/workflows/retrain.yml):

- `pipeline/bootstrap.py`: One-time split of the workbook into initial dataset `v1` and held-back labeled monthly batches (`source/YYYY-MM.parquet`).
- `pipeline/contract.py`: Data contract enforcement (schema, monotonic calendar month, both target classes present, minimum 100 rows, unique new `excel_row`). Invalid batches move to `rejected/<month>/` with `reason.json`.
- `pipeline/datasets.py` & `pipeline/storage.py`: Immutable versioned dataset creation and Cloudflare R2 S3-compatible client.
- `pipeline/retrain.py`: End-to-end orchestrator (`--scan-only` or full run with optional `--release-next`), invoking `ml.run` and writing `/out/result.json`.
- `pipeline/compare.py`: Evaluates challenger and `@champion` on the exact same holdout; promotes when cost (`5*FN + FP`) decreases by ≥ 1% and AP drops by ≤ 0.01.
- `pipeline/promote.py`: Uploads winning bundle, registers `@challenger` alias in MLflow, and produces manifest metadata for the promotion PR.
- `pipeline/verify.py`: Downloads and verifies bundle SHA-256 against `models/investor/manifest.json` (`make pull-model` and CI).
- `pipeline/metrics.py`: Pushes retraining run status, duration, and timestamps to Prometheus Pushgateway.

### 4.4 Monitoring & Alerting (`monitoring/`)

- **Prometheus** (`monitoring/prometheus.yml`): Scrapes FastAPI (`127.0.0.1:8000/metrics`) and Pushgateway (`127.0.0.1:9091`) every 15 seconds with 15-day retention.
- **Alert Rules** (`monitoring/alert_rules.yml`, verified by `monitoring/alert_rules.test.yml`):
  - *System:* `CreditAPIDown`, `CreditAPIHighErrorRate` (> 5% 5xx over 5m), `CreditAPIHighLatency` (p95 > 500 ms over 5m), `CreditModelNotReady`.
  - *Model & Business:* `CreditFeatureDrift` (|z-score| > 1 for 5m), `CreditMedianPDHigh` (median PD > 0.6 over 10m, ≥ 20 predictions), `CreditApprovalRateDeviation` (> 15 percentage points from training baseline over 10m, ≥ 20 decisions).
  - *Retraining:* `CreditRetrainStale` (no successful run for 2 days).
- **Alertmanager** (`monitoring/alertmanager.yml`) & **Webhook Receiver** (`monitoring/webhook.py`): Routes alerts to JSON logs and Zalo Bot notifications.
- **Grafana** (`monitoring/grafana/`): Pre-provisioned Prometheus datasource and `credit-risk-monitoring` dashboard.
- **External Probe** (`monitoring/external/`): Optional blackbox monitoring stack configuration for external availability checks.

### 4.5 Deployment & Edge (`deploy/`)

Single-server Docker Compose deployment ([`deploy/docker-compose.yml`](deploy/docker-compose.yml)) using host networking behind Caddy ([`deploy/Caddyfile`](deploy/Caddyfile)) with automatic Let's Encrypt TLS.

---

## 5. Service Topology & Ports

All services run with `network_mode: host`. Only Caddy binds publicly (`80`/`443`); internal services listen on `127.0.0.1`.

| Service | Port | Exposure | Backing Volume / Notes |
|---|---|---|---|
| `caddy` | `80`, `443` | Public (TLS) | `caddy-data`; routes `API_HOST` (`/` → API, `/ui/*` → UI), `GRAFANA_HOST`, `MLFLOW_HOST` (Basic Auth) |
| `api` | `8000` | `127.0.0.1` | FastAPI + bundled `models/investor/` |
| `ui` | `8501` | `127.0.0.1` | Streamlit served with `--server.baseUrlPath=ui` |
| `prometheus` | `9090` | `127.0.0.1` (SSH tunnel) | `prometheus-data` (15d retention) |
| `pushgateway` | `9091` | `127.0.0.1` | `pushgateway-data` (persisted across restarts) |
| `alertmanager` | `9093` | `127.0.0.1` (SSH tunnel) | `alertmanager-data` |
| `alert-receiver` | `9095` | `127.0.0.1` | FastAPI webhook → Zalo Bot |
| `grafana` | `3000` | `127.0.0.1` via Caddy | `grafana-data` (admin password required, sign-up off) |
| `postgres` | `5432` | `127.0.0.1` | `postgres-data` (MLflow backend store) |
| `mlflow` | `5000` | `127.0.0.1` via Caddy | `mlflow-artifacts` or R2 S3 (`--serve-artifacts`) |
| `trainer` | — | One-off (`profile: jobs`) | Capped at `1.0` CPU and `4g` RAM; writes `/out/result.json` |

---

## 6. Storage & Artifact Architecture

| Store | Path / Key | Contents |
|---|---|---|
| **Git repository** | `models/investor/manifest.json` | Pointer to `@champion`: version, R2 key, SHA-256, data version, batch, MLflow run/version, metrics, and promotion decision |
| **Cloudflare R2** | `pipeline/investor/datasets/v<N>/` | Immutable `loans.parquet` and `dataset.json` metadata |
| **Cloudflare R2** | `pipeline/investor/source/<YYYY-MM>.parquet` | Held-back labeled months for simulated arrival |
| **Cloudflare R2** | `pipeline/investor/landing/`, `processed/`, `rejected/` | Incoming, ingested, and contract-rejected batches |
| **Cloudflare R2** | `pipeline/investor/models/<version>/investor_credit_risk.joblib` | Versioned trained model bundles |
| **MLflow + Postgres** | Experiment `investor-credit-risk` | Parameters, CV child runs, aggregate CSVs/figures, model registry aliases (`@champion`, `@challenger`) |

Model pickles are built and served on **Python 3.12** with exact dependency pins in [`requirements-ml.txt`](requirements-ml.txt) to prevent deserialization drift.

---

## 7. Security, Privacy & Responsible AI

- **Network isolation:** Only Caddy exposes public ports. `/metrics` returns `404` on public hosts. Prometheus and Alertmanager have no authentication and are accessible only via SSH tunnel.
- **Authentication:** Grafana enforces its own login with sign-up disabled; MLflow is protected by Caddy HTTP Basic Auth (`bcrypt` hash).
- **Least-privilege tokens:** CI/CD and local `make pull-model` use read-only R2 credentials; only the server-side `trainer` uses a write-scoped R2 token. Promotion PRs require a scoped `PIPELINE_PR_TOKEN` and peer approval.
- **Data minimization & privacy:** No direct personal identifiers exist in the 7 model inputs. Row-level data is never committed to Git, uploaded to MLflow, or embedded in model bundles. The API is stateless, and SHAP explanations compare against a synthetic aggregate applicant.
- **Fairness & governance:** See [`docs/responsible-ai.md`](docs/responsible-ai.md) for the empirical fairness analysis by country and risk rating, calibration across markets, the trade-off of retaining `country`, and EU AI Act high-risk considerations.

---

## 8. Related Specifications

Design documents and implementation plans live under [`docs/superpowers/`](docs/superpowers/):

- [`2026-12-12-automated-training-pipeline-design.md`](docs/superpowers/specs/2026-12-12-automated-training-pipeline-design.md)
- [`2026-12-13-rule-based-policy-design.md`](docs/superpowers/specs/2026-12-13-rule-based-policy-design.md)
- [`2026-12-16-investor-api-design.md`](docs/superpowers/specs/2026-12-16-investor-api-design.md)
- [`2026-12-16-investor-retraining-design.md`](docs/superpowers/specs/2026-12-16-investor-retraining-design.md)
- [`2026-12-16-mlflow-investor-tracking-design.md`](docs/superpowers/specs/2026-12-16-mlflow-investor-tracking-design.md)
- [`2026-12-21-ui-decision-explanation-design.md`](docs/superpowers/specs/2026-12-21-ui-decision-explanation-design.md)
- [`2026-12-24-shap-reject-explanations-design.md`](docs/superpowers/specs/2026-12-24-shap-reject-explanations-design.md)
