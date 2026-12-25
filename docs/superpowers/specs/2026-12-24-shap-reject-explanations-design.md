# SHAP explanations for rejected applications — design

Date: 2026-12-24, revised 2026-12-25 · Size: small change

## Intent

A `refer` already says why (RB-2.0 reason codes). A `reject` (probability at or above the model's threshold, no rule
fired) said nothing. `/predict` now returns, for a rejection, the fields that pushed the probability up the most,
compared with a typical applicant.

## Goals / non-goals / anti-goals

- Goal: every `reject` from the trained model returns an explanation, including the current champion (20261216).
- Non-goals: explanations for `approve` / `refer`; showing it in the Streamlit UI; per-application explanations of
  the encoded model features (they are in the offline analysis, `docs/responsible-ai.md`).
- Anti-goals: an explanation never changes the decision and never makes `/predict` fail; no real loan ever goes
  into a model bundle, the API image or MLflow.

## Decisions

| Question | Decision | Why |
|---|---|---|
| Library | `shap` (`ExactExplainer`, `Independent` masker) | standard and checkable; adds only `shap` and `slicer` to the pins |
| What is compared | the six business fields (amount, term, rate, income, country, rating); the issue date is passed through | the model does not use the date; six fields give exact values over 2⁶ coalitions |
| Background | **one typical applicant**: medians of the numeric inputs, the most common country, the median rating | the first draft sampled 100 training loans into the bundle, which would copy customer data to R2, MLflow and the image. A single synthetic row keeps only aggregates and reads as "compared with a typical applicant" |
| Units | probability points | `reference_probability` + all contributions = served probability, exactly |

## Design

**Response.** `PredictionResponse.explanation: Explanation | None`, set only when `decision == "reject"`:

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

`top_factors` holds up to three fields with a positive contribution, largest first; `other_contribution` is the sum
of the rest, so the parts add up to `probability`.

**Reference.** `ml/export.py` writes `explain_reference` into new bundles (`explain_reference(X_train)`). Bundles
exported before it fall back to `app/explain_reference.json`, the same aggregates of the main pipeline's training
split: 1,036 EUR, 60 months, 18.05%, 2,342.89 EUR income, Finland, rating B.

**Service.** `app/explain.py` holds `ReferenceExplainer`. `TrainedModel` builds it at load (imports `shap` there, so
the mock mode needs no ML packages) and logs a warning and serves without explanations if it cannot.
`PredictionService` asks for an explanation only on `reject`; any exception is logged and gives `null`.

**Dependency.** `shap==0.54.1` in `requirements-ml.txt` (trainer, CI and API image).

**Tests.** `tests/test_explain.py`: exact values and additivity on an additive model; only positive factors;
bundle reference vs committed fallback; `reject` has an explanation, `approve` / `refer` have `null`; an explainer
error or a missing explainer keeps the decision. `tests/test_investor.py` checks `explain_reference` in an exported
bundle.

**Measured.** With the champion (Logistic) a rejection takes about 0.3 s including the explanation.
