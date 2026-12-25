# API reference

The Credit Risk Assessment API scores one loan application at a time. It returns the probability that the loan defaults within 12 months and the decision of credit rule set RB-2.0: `approve`, `reject` or `refer` (send to a credit officer).

- **Interactive docs (Swagger UI):** `/docs` on any running instance, for example http://127.0.0.1:8000/docs locally or `https://<API_HOST>/docs` on the server.
- **ReDoc:** `/redoc`.
- **OpenAPI 3.1 specification:** `/openapi.json` at runtime, and the committed copy [`docs/openapi.json`](openapi.json). Regenerate the copy with `make openapi` after changing `app/`; `tests/test_api.py` fails while it is out of date.

The API has no authentication. On the server, Caddy terminates HTTPS in front of it and never exposes `/metrics` publicly (see [`deploy/README.md`](../deploy/README.md)).

## Endpoints

| Method | Path | Tag | Purpose |
|---|---|---|---|
| `GET` | `/health` | System | Liveness: the process answers |
| `GET` | `/model/info` | Model | Readiness: which model is loaded and whether it can score |
| `POST` | `/predict` | Prediction | Probability of default and the policy decision |
| `GET` | `/metrics` | (hidden) | Prometheus metrics, scraped by Prometheus on the server |

### `GET /health`

Always `200` while the process runs. It does not load the model, so use `/model/info` to check readiness.

```json
{"status": "ok"}
```

### `GET /model/info`

| Field | Type | Meaning |
|---|---|---|
| `ready` | boolean | `true` when `/predict` can score |
| `name` | string or null | Registered model name, `investor-credit-risk` for the trained model, `mock-model` for the mock |
| `version` | string or null | Model version from `models/investor/manifest.json`, or `mock` |

```json
{"ready": true, "name": "mock-model", "version": "mock"}
```

When the model files cannot be loaded, the answer is `{"ready": false, ...}` and the cause is in the API log. The deployment rolls back a release whose model is not ready.

### `POST /predict`

**Request body**

```json
{
  "features": {
    "loan_issued_at": "2025-06-01",
    "issued_amount": 2500,
    "initial_loan_duration": 36,
    "initial_interest_rate": 0.18,
    "combined_income": 2500.0,
    "country": "Finland",
    "customer_risk_rating": "B"
  }
}
```

`features` must hold at least one field. The trained model needs these seven fields, all known when the loan is issued:

| Field | Type | Rule | Example |
|---|---|---|---|
| `loan_issued_at` | string | ISO date or date-time, years 1990 to 2100 | `"2025-06-01"` |
| `issued_amount` | number | EUR, above 0 and at most 1,000,000 | `2500` |
| `initial_loan_duration` | integer | whole months, 1 to 180 | `36` |
| `initial_interest_rate` | number | yearly rate as a fraction, strictly between 0 and 1 (`0.18` = 18%) | `0.18` |
| `combined_income` | number or null | monthly EUR, at least 1; `null` or absent when unknown (the model imputes it) | `2500.0` |
| `country` | string | a country seen in training, matched without regard to case | `"Finland"`, `"Estonia"`, `"Spain"` |
| `customer_risk_rating` | string | a rating seen in training, `AA` to `G` or `HR`, matched without regard to case | `"B"` |

Swagger UI offers three ready examples: **Investor loan**, **Investor loan, income unknown (referred)** and **Mock model**.

**Response `200`**

| Field | Type | Meaning |
|---|---|---|
| `probability` | number 0–1 | Estimated probability of default within 12 months (calibrated) |
| `model_version` | string | Version of the model that scored the request |
| `decision` | `approve` / `reject` / `refer` | The policy decision, see below |
| `reason_codes` | list of strings | Rules that fired, in rule order |
| `rules_not_evaluated` | list of strings | Rules whose field was missing or unusable (only possible with the mock) |
| `rule_set_version` | string | `RB-2.0` |
| `threshold` | number 0–1 | The decision threshold applied: for the trained model the value in `app/operating_threshold.json` (or the bundle's Maximum F2 threshold when that is `null`), `0.5` for the mock |
| `rule_limits` | object | `max_auto_amount`, `max_auto_term_months`, `high_risk_ratings` as applied |
| `explanation` | object or null | Only for `reject` from the trained model: the fields that raised the probability most, see below. `null` otherwise, or if it could not be computed |

```json
{
  "probability": 0.25,
  "model_version": "mock",
  "decision": "approve",
  "reason_codes": [],
  "rules_not_evaluated": [],
  "rule_set_version": "RB-2.0",
  "threshold": 0.5,
  "rule_limits": {"max_auto_amount": 10000.0, "max_auto_term_months": 120, "high_risk_ratings": ["F", "G", "HR"]}
}
```

**How the decision is made (RB-2.0, `app/rules/rule_set.json`)**

1. Each rule below is checked. Any hit sends the application to a credit officer: `decision = "refer"`, whatever the probability.

   | Code | Fires when |
   |---|---|
   | `HIGH_LOAN_AMOUNT` | `issued_amount` above 10,000 EUR |
   | `LONG_TERM_LOAN` | `initial_loan_duration` above 120 months |
   | `HIGH_RISK_RATING` | `customer_risk_rating` is `F`, `G` or `HR` |
   | `INCOME_UNKNOWN` | `combined_income` is `null` or absent |

2. Without a hit, `probability < threshold` gives `approve` and `probability >= threshold` gives `reject`.

Example, 15,000 EUR to an `HR` customer with no income:

```json
{
  "probability": 0.25,
  "model_version": "mock",
  "decision": "refer",
  "reason_codes": ["HIGH_LOAN_AMOUNT", "HIGH_RISK_RATING", "INCOME_UNKNOWN"],
  "rules_not_evaluated": [],
  "rule_set_version": "RB-2.0",
  "threshold": 0.5,
  "rule_limits": {"max_auto_amount": 10000.0, "max_auto_term_months": 120, "high_risk_ratings": ["F", "G", "HR"]}
}
```

**Why a rejection was made (`explanation`)**

For a `reject` the trained model also says which fields pushed the probability up. It compares the application with a typical applicant (medians of the training data, the most common country and the median rating: 1,036 EUR, 60 months, 18.05%, 2,342.89 EUR income, Finland, rating B) and splits the difference in probability between the six fields with exact SHAP values. `reference_probability` + the contributions + `other_contribution` = `probability`.

Example, the champion on a made-up applicant (6,000 EUR, 60 months, 32%, 900 EUR income, Spain, rating E):

```json
"explanation": {
  "reference_probability": 0.0765,
  "top_factors": [
    {"field": "customer_risk_rating", "value": "E", "reference_value": "B", "contribution": 0.1705},
    {"field": "country", "value": "Spain", "reference_value": "Finland", "contribution": 0.1135},
    {"field": "issued_amount", "value": 6000.0, "reference_value": 1036.0, "contribution": 0.0892}
  ],
  "other_contribution": 0.0936
}
```

`top_factors` lists up to three fields with a positive contribution, largest first. The explanation never changes the decision. The design is in [`docs/responsible-ai.md`](responsible-ai.md), section 2.

The limits live in `app/rules/rule_set.json`; `RULE_SET_PATH` points the API to another file. Changing them needs no retraining, only a restart.

**Errors**

| Status | When | Body |
|---|---|---|
| `422` | The body is not valid JSON, or `features` is missing or empty (FastAPI validation) | `{"detail": [{"type": "too_short", "loc": ["body", "features"], "msg": "...", ...}]}` |
| `422` | The trained model finds a missing or invalid field | `{"detail": {"code": "INCOMPLETE_APPLICATION", "errors": [...], "rule_set_version": "RB-2.0"}}` |
| `503` | The model is not configured or failed to load | `{"detail": "<reason>"}` |

`INCOMPLETE_APPLICATION` lists one message per field, so a client can show them all at once:

```json
{
  "detail": {
    "code": "INCOMPLETE_APPLICATION",
    "errors": [
      "issued_amount: required",
      "initial_interest_rate: must be a fraction between 0 and 1, got 18",
      "country: must be one of [...], got 'Germany'"
    ],
    "rule_set_version": "RB-2.0"
  }
}
```

### `GET /metrics`

Prometheus text format. It is hidden from the OpenAPI schema and only reachable on the server's loopback interface.

| Metric | Type | Meaning |
|---|---|---|
| `http_requests_total{route, status_code}` | counter | Requests by route and status |
| `http_request_duration_seconds{route}` | histogram | Request latency |
| `credit_model_ready` | gauge | 1 when the model is ready |
| `credit_model_active{model_version}` | gauge | Version of the ready model |
| `credit_model_pd{model_version}` | histogram | Predicted probabilities of default |
| `credit_approval_decisions_total{model_version, decision}` | counter | `approved` or `declined` by the model threshold alone |
| `credit_policy_decisions_total{rule_set_version, decision}` | counter | Decisions returned by `/predict` |
| `credit_rule_hits_total{rule_set_version, code}` | counter | Reason codes returned |
| `credit_training_approval_rate{model_version}` | gauge | Approval rate on training data at the threshold |
| `credit_feature_drift_z_score{model_version, feature}` | gauge | Recent mean of a numeric input against its training mean |

The alert rules built on them are described in the [README](../README.md#model-and-approval-monitoring).

## Calling the API

**curl**

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"loan_issued_at": "2025-06-01", "issued_amount": 2500, "initial_loan_duration": 36,
       "initial_interest_rate": 0.18, "combined_income": 2500, "country": "Finland", "customer_risk_rating": "B"}}'
```

**PowerShell**

```powershell
$body = @{ features = @{ loan_issued_at = "2025-06-01"; issued_amount = 2500; initial_loan_duration = 36;
  initial_interest_rate = 0.18; combined_income = 2500; country = "Finland"; customer_risk_rating = "B" } } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

**Python**

```python
import requests

loan = {
    "loan_issued_at": "2025-06-01", "issued_amount": 2500, "initial_loan_duration": 36,
    "initial_interest_rate": 0.18, "combined_income": 2500, "country": "Finland", "customer_risk_rating": "B",
}
response = requests.post("http://127.0.0.1:8000/predict", json={"features": loan}, timeout=10)
response.raise_for_status()
print(response.json()["decision"], response.json()["probability"])
```

## Mock and trained model

`MOCK_MODEL=true` serves a fixed probability of `0.25` with threshold `0.5` and needs no ML packages. It accepts partial features and lists the rules it could not check in `rules_not_evaluated`. `MOCK_MODEL=false` (the default) serves the champion bundle from `MODEL_DIR` (default `models/investor`) and validates all seven fields. See [Serving: mock or trained model](../README.md#serving-mock-or-trained-model).
