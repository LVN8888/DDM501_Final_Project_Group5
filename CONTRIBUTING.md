# Contributor Guide

Thank you for contributing to **Credit Risk MLOps** (DDM501 Final Project, Group 5). This guide covers team information, local setup, repository conventions, testing, pull request workflow, and common maintenance tasks.

---

## 1. Team & Responsibilities

**Group 5 — DDM501 Final Project** · **Lecturer:** TS. Huỳnh Công Việt Ngữ

The table below summarizes each member's primary areas of ownership based on repository history and project deliverables.

| Member | Primary Role | Key Areas / Modules |
|---|---|---|
| **Trịnh Hữu Tuấn** | MLOps, Retraining, Serving Policy & Explainability | `pipeline/`, `deploy/`, `.github/`, `app/` (rules, investor serving, SHAP, threshold), `docs/responsible-ai.md`, `docs/superpowers/`, `tests/` |
| **Nguyễn Lê Tấn Nghiệp** | ML Pipeline, Modeling & Core Monitoring | `ml/`, `eda/Credit_Risk_Assessment.ipynb`, `monitoring/` (Prometheus, alerts, Grafana dashboard, Alertmanager), initial CI/CD |
| **Lê Văn Nguyên** | Backend API, Streamlit UI & Alert Notifications | `app/` (initial API & Swagger), `credit_risk_ui.py`, `Dockerfile.ui`, `monitoring/webhook.py` (Zalo Bot), `experiments/random_forest_tuning.*` |
| **Nguyễn Mạnh Cường** | Requirements, HLD & Rule-Based Policy Docs | Project requirements, high-level design (HLD) & continuous-training diagrams, rule-based policy documentation *(on documentation branches)* |

### Detailed Contributions

#### Trịnh Hữu Tuấn
- **Automated retraining (`pipeline/`):** Designed and built the investor retraining pipeline — data contract validation (`contract.py`), immutable R2 dataset versioning (`datasets.py`, `storage.py`), champion/challenger holdout comparison (`compare.py`), MLflow tracking and model registry (`ml/tracking.py`, `promote.py`), Pushgateway metrics (`metrics.py`), and R2 bundle verification (`verify.py`).
- **Deployment & CI/CD (`deploy/`, `.github/`):** Replaced Airflow with the one-off `trainer` job and Pushgateway; set up Docker Compose, Caddy, Postgres, MLflow, and `remote-deploy.sh`; built path-filtered GitHub Actions (`changed-areas.sh`, `ci-cd.yml`, `deploy.yml`, `retrain.yml`) and `Makefile`.
- **Serving, policy & explainability (`app/`, `credit_risk_ui.py`):** Implemented rule sets `RB-1.1` → `RB-2.0`, investor champion serving, the operating threshold override (`app/operating_threshold.json`), exact SHAP reject explanations (`app/explain.py`, `app/explain_reference.json`), and rejection reason display in the UI.
- **Responsible AI & documentation:** Authored the fairness, explainability, privacy, and ethics analysis (`experiments/responsible_ai.py`, `docs/responsible-ai.md`), design specs (`docs/superpowers/`), API docs, user guide, and test coverage.

#### Nguyễn Lê Tấn Nghiệp
- **ML training pipeline (`ml/`, `eda/`):** Adapted `eda/Credit_Risk_Assessment.ipynb` to the investor loan dataset and modularized it into the 12-step `ml/` training pipeline; handled class imbalance; added Soft Voting, target recall (`0.6`) tuning, and metric-based model selection; removed weak issue-time features after ablation; applied rule-based evaluation to the model.
- **Monitoring & alerting (`monitoring/`):** Exposed `/metrics` in FastAPI; configured Prometheus scraping and system alerts; added feature drift, median PD, and approval-rate alerts; built the initial Grafana dashboard and Alertmanager webhook routing.
- **CI/CD & fixes:** Configured the initial CI/CD workflow, resolved Ruff lint and retraining pipeline errors, and updated README/docs.

#### Lê Văn Nguyên
- **API foundation (`app/`):** Initialized the repository, implemented the initial FastAPI credit risk service (`/health`, `/predict`), and added Swagger/OpenAPI examples.
- **Streamlit UI (`credit_risk_ui.py`, `Dockerfile.ui`):** Built and containerized the credit risk web interface, deployed it behind Caddy (`/ui/`), and redesigned the UI to explain credit decisions step by step.
- **Zalo alerting & dashboards (`monitoring/`):** Implemented Zalo Bot notifications (`monitoring/webhook.py`) for API outage, recovery, overload, and external outages, and restored Grafana retraining/holdout panels.
- **Experiments (`experiments/`):** Ran the Random Forest configuration comparison (`experiments/random_forest_tuning.py`, `experiments/random_forest_tuning.md`).

#### Nguyễn Mạnh Cường
- **Requirements & design documentation:** Produced the project requirements, high-level design (HLD) documents (including the continuous-training flow diagram), and rule-based policy documentation aligned with `RB-1.1` and updated for the investor-loan problem *(committed on separate documentation branches in git history)*.

---

## 2. Development Setup

### Prerequisites

- **Python 3.12** (recommended; required to match pinned ML dependencies in [`requirements-ml.txt`](requirements-ml.txt) when loading pickled models)
- **Git**
- Optional: **Docker** (for `promtool`/`amtool` checks and container builds) and **GNU Make** (`choco install make` on Windows)

### Environment Setup

```bash
python -m venv .venv
source .venv/Scripts/activate     # Git Bash; PowerShell: .venv\Scripts\Activate.ps1; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

If you only need to work on the API in mock mode, `requirements.txt` is sufficient. For the Streamlit UI, also install `requirements-ui.txt`.

To pull the current champion model locally or log runs to MLflow, copy [`.env.example`](.env.example) to `.env` and fill in the required values (`R2_*` read-only keys are enough for `make pull-model`).

### Run Locally

```powershell
# API (mock mode)
$env:MOCK_MODEL = "true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Streamlit UI (second terminal)
python -m streamlit run credit_risk_ui.py --server.address 127.0.0.1 --server.port 8501
```

---

## 3. Repository Conventions

### Never Commit

- Raw datasets (`data/loan_dataset_investor.xlsx`, parquet batches)
- Trained model artifacts (`models/investor/*.joblib` — git-ignored via `models/.gitignore`)
- Secrets, tokens, or `.env` files
- Row-level predictions or personally identifiable data

Git tracks only metadata pointers such as [`models/investor/manifest.json`](models/investor/manifest.json) and aggregate reports/CSVs.

### Keep OpenAPI in Sync

Whenever you change request/response schemas or routes in `app/`, regenerate the committed OpenAPI specification:

```bash
make openapi
```

`tests/test_api.py` fails in CI if [`docs/openapi.json`](docs/openapi.json) is out of date.

---

## 4. Code Quality & Testing

Linting and formatting are configured in [`ruff.toml`](ruff.toml):

- Line length: `120`
- Rule sets: `E`, `F`, `W`, `I`, `B`, `UP` (pycodestyle, pyflakes, import order, flake8-bugbear, pyupgrade)

### Local Checks

```bash
make lint               # ruff check .
make format             # ruff format . && ruff check --fix .
make test               # python -m unittest discover -s tests -v
make monitoring-check   # promtool & amtool validation (requires Docker)
make ci                 # lint + test + monitoring-check
```

Pass a custom Python interpreter if needed, for example:

```powershell
make test PYTHON=.venv/Scripts/python
```

### Shell Script Tests

If you modify CI area filtering or deployment scripts, run their shell test suites (in Git Bash / bash):

```bash
bash tests/test_changed_areas.sh
bash tests/test_remote_deploy.sh
```

Preview which CI jobs your branch will trigger:

```bash
git diff --name-only origin/main...HEAD | bash .github/scripts/changed-areas.sh
```

---

## 5. Branching & Pull Request Workflow

1. **Create a feature branch** from the latest `main`:
   ```bash
   git checkout main && git pull origin main
   git checkout -b <your-handle>/<short-topic>
   ```
2. **Make focused commits** with clear, imperative messages describing *why* the change is made.
3. **Run local checks** (`make lint` and relevant unit tests) before pushing.
4. **Open a Pull Request targeting `main`:**
   - CI runs **Lint** on every PR, then only the jobs relevant to the changed files (via [`.github/scripts/changed-areas.sh`](.github/scripts/changed-areas.sh)).
   - Documentation-only changes (`README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `docs/`) run only Lint and do not trigger deployment.
   - Wait for all required checks to pass and obtain a **teammate's review/approval** before merging.
5. **Model Promotion PRs:** Automated retraining opens PRs named `Promote investor model <version>` touching only [`models/investor/manifest.json`](models/investor/manifest.json). Verify the champion vs challenger comparison table in the PR description and confirm the `Investor model manifest` check passes before approving.

---

## 6. Common Contribution Tasks

| Task | Files to update | Verification |
|---|---|---|
| Change API behavior or schema | `app/main.py`, `app/schemas.py`, `app/service.py`, `docs/api.md` | `make openapi`, `make test`, `make lint` |
| Adjust credit policy rules | [`app/rules/rule_set.json`](app/rules/rule_set.json) | `python -m unittest tests/test_rules.py tests/test_api.py` |
| Change serving decision threshold | [`app/operating_threshold.json`](app/operating_threshold.json) (`null` uses bundle's) | `python -m unittest tests/test_serving.py` |
| Update SHAP explanation logic | `app/explain.py`, `app/explain_reference.json` | `python -m unittest tests/test_explain.py` |
| Modify ML training pipeline | `ml/*.py`, `ml/README.md` | `python -m unittest tests/test_investor.py tests/test_serving.py tests/test_tracking.py` |
| Modify automated retraining | `pipeline/*.py`, `.github/workflows/retrain.yml` | `python -m unittest discover -s tests -p "test_pipeline_*.py"` |
| Edit Prometheus alerts or Grafana | `monitoring/alert_rules.yml`, `monitoring/alert_rules.test.yml`, `monitoring/grafana/` | `make monitoring-check` |
| Update Streamlit UI | `credit_risk_ui.py`, `Dockerfile.ui` | `python -m unittest tests/test_ui.py` |
| Update documentation | `README.md`, `ARCHITECTURE.md`, `CONTRIBUTING.md`, `docs/*.md` | `make lint` |

---

## 7. Further Reading

- [README.md](README.md) — project overview, quick start, configuration, CI/CD
- [ARCHITECTURE.md](ARCHITECTURE.md) — system architecture, flows, topology, storage, and security
- [docs/api.md](docs/api.md) — API reference
- [docs/user-guide.md](docs/user-guide.md) — deployment and operations guide
- [docs/responsible-ai.md](docs/responsible-ai.md) — fairness, explainability, privacy, and ethics
- [ml/README.md](ml/README.md) — training steps and retraining pipeline
- [deploy/README.md](deploy/README.md) — server deployment and secrets
