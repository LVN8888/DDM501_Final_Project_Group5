# Serve the investor champion from the API — design

Date: 2026-12-16 · Demo: 2026-12-19 · Branch: `tuanth1/investor-api` (on top of PR #24)

## Why

`ml/` now trains the investor loan model, but the API, its rules and the UI still serve the German Credit
model. `app/service.py` imports `ml.data.CATEGORIES`, which no longer exists, so an API built from `main`
cannot load any model. Two CI jobs ("Training pipeline tests", "Evaluate the registered model") are red
for this reason, and every full deploy is blocked. The server still runs release `d7ef667` (German).

The retraining pipeline already promotes an investor model by PR (`models/investor/manifest.json`,
MLflow `@champion`). The API should serve exactly that model, so the demo shows one loop:
new month → retrain → promotion PR → merge → the API serves the new champion.

## Flow

From a new month of loans to the API serving the new champion:

```mermaid
flowchart TD
    subgraph retrain["Retrain · GitHub Actions + trainer job on the VPS"]
        direction LR
        A["1 · New month<br/>in R2 landing/"] --> B["2 · Daily scan<br/>05:00 or by hand"]
        B --> C["3 · Contract · dataset v N+1<br/>train · score both models"]
        C --> D{"4 · Challenger<br/>wins?"}
        D -- "no" --> K["keep_champion<br/>MLflow · Grafana"]
        D -- "yes" --> P["5 · Bundle to R2<br/>@challenger · open PR"]
    end
    subgraph release["Release · PR + CI/CD on main"]
        direction LR
        M["6 · Teammate<br/>merges the PR"] --> V["7 · Verify champion<br/>sha256 · re-score"]
        V --> I["8 · API image<br/>smoke test"]
        I --> X["9 · Deploy full<br/>rollback on failure"]
        X --> API["10 · API serves<br/>the new champion"]
        M --> S["MLflow<br/>@champion"]
    end
    retrain -- "promotion PR" --> release
```

One `POST /predict`:

```mermaid
flowchart LR
    req["features: 7 investor fields"] --> validate{"valid?<br/>types · ranges · levels from the bundle"}
    validate -- "no" --> e422["422 INCOMPLETE_APPLICATION<br/>one error per field"]
    validate -- "yes" --> model["model.predict_proba → probability"]
    model --> rules["RB-2.0 rules<br/>HIGH_LOAN_AMOUNT · LONG_TERM_LOAN<br/>HIGH_RISK_RATING · INCOME_UNKNOWN"]
    rules --> hit{"any reason code?"}
    hit -- "yes" --> refer["refer"]
    hit -- "no" --> score{"probability &lt; cost_threshold?"}
    score -- "yes" --> approve["approve"]
    score -- "no" --> reject["reject"]
    refer & approve & reject --> metrics["Prometheus: decision, rule hits,<br/>PD histogram, drift vs bundle baseline"]
```

## Goals

- The API serves the investor champion named in `models/investor/manifest.json`.
- Inputs are the 7 investor fields; decisions use a new rule set RB-2.0.
- The Streamlit UI asks for the investor fields.
- CI: the model job verifies the champion and hands it to the image build; deploy pulls the same file.
- The German model, its registry and its tests are removed; CI is green.

Non-goals: batch scoring, SHAP, a new Grafana dashboard, changes to training or the compare rule.

## Decisions

| Topic | Decision | Who |
|---|---|---|
| Model source | `models/investor/manifest.json` (`model_key`, `sha256`) → R2 bundle `investor_credit_risk.joblib` | proposed, accepted |
| Threshold | the bundle's `cost_threshold` (minimises 5·FN + FP, the compare rule's cost) | my call |
| Policy | rule set RB-2.0 (below) | user |
| German code | removed: `models/manifest.json`, `ml/registry.py`, `make train/push-model/check-model/pull-model/ci-model`, `tests/test_ml.py`, `tests/test_serving.py`, `tests/test_registry.py`, German rules and examples | user |

## API contract

`POST /predict` keeps its shape: `{"features": {...}}` → `probability`, `model_version`, `decision`,
`reason_codes`, `rules_not_evaluated`, `rule_set_version`. Features:

| Field | Type | Check |
|---|---|---|
| `loan_issued_at` | ISO date or datetime string | parses |
| `issued_amount` | number, EUR | > 0 |
| `initial_loan_duration` | integer, months | 1–180 |
| `initial_interest_rate` | number, fraction | 0 < x < 1 |
| `combined_income` | number, EUR, or null | > 0 when given; null is allowed (the model imputes it) |
| `country` | string | one of the levels seen in training (stored in the bundle) |
| `customer_risk_rating` | string | one of the levels seen in training (stored in the bundle) |

A missing or invalid field answers 422 `INCOMPLETE_APPLICATION` with one error per field, as today.

## Rule set RB-2.0

Reason codes (all `refer`):

- `HIGH_LOAN_AMOUNT`: `issued_amount > 10000` (about the top 2 % of loans since 2023-10)
- `LONG_TERM_LOAN`: `initial_loan_duration > 120`
- `HIGH_RISK_RATING`: `customer_risk_rating` in F, G, HR (default rates 17.9 %, 21.9 %, HR is rare)
- `INCOME_UNKNOWN`: `combined_income` is null

Decision: any reason code → `refer`; otherwise score < `cost_threshold` → `approve`, else `reject`.
Limits live in `app/rules/rule_set.json` as today, validated on load (a bad file stops the app).

## Bundle additions (ml/export.py)

The bundle keeps its keys and adds:

- `levels`: `{country: [...], customer_risk_rating: [...]}` from the training rows;
- `monitoring`: `numeric_features` mean/stddev of the 4 numeric inputs on the training rows, and
  `approval_rate`, the share of holdout loans scored below `cost_threshold`.

The API builds its drift baseline from `monitoring` and the manifest's `model_version`; there is no
separate `monitoring_baseline.json`. The trainer image picks up the change on the next pipeline deploy,
so the first champion trained after that has both keys. A bundle without them still loads: no level
check beyond "non-empty string" and no drift baseline, with a warning in the log.

## Files on disk

`MODEL_DIR` defaults to `models/investor`: `manifest.json` (tracked) and `investor_credit_risk.joblib`
(pulled before the image build, git-ignored). `/model/info` reports `name` = the bundle's `name`
(e.g. "Logistic SMOTENC") and `version` = the manifest's `model_version`. No manifest or no bundle →
`ready: false`, as today; `MOCK_MODEL=true` still works without ML packages.

## CI and deploy

- `pipeline/verify.py` gains `--save PATH` (write the verified bundle) and `--pull PATH` (download and
  check the sha256 only, no re-score).
- Job "Evaluate the registered model" → "Verify the investor champion": when the manifest exists,
  `verify --save models/investor/investor_credit_risk.joblib` (sha256 of model and data, re-score with
  this commit's code) and upload it as `evaluated-model`. It runs whenever the image is built, so an
  `ml/` change that breaks the champion fails here.
- "Build and smoke-test API image": the trained-model smoke test posts an investor applicant and checks
  version, probability in (0, 1) and a 422 for a bad request.
- `deploy.yml` (scope full): `verify --pull` instead of `ml.registry pull`; uploads the bundle into
  `models/investor/` of the release.
- `ml-test` runs the investor tests; the change filter maps `models/investor/manifest.json` to the image
  too (a merged promotion PR now redeploys the API).

## Order on the server

Until the first champion is merged, `main` has no investor manifest: the image has no model and a full
deploy would roll back, so the API stays on `d7ef667`. Steps: merge #24 → run retrain → merge the
promotion PR → the full deploy serves the investor champion.

## Left to the builder

Exact UI layout (Vietnamese labels, 7 inputs, result card as today), error message wording, test
fixtures (a small synthetic bundle trained in the test).
