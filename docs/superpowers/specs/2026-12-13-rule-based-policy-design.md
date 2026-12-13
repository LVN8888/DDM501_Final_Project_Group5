# Rule-based credit policy in the prediction API

Date: 2026-12-13. Status: draft for approval.

## Intent

The API returns only a probability of default. The credit policy written up as rule set RB-1.0
(the "Rule-based: bộ rule tín dụng theo APS 220 và APG 223" tab and its "Đánh giá bộ rule"
sub-tab) asks for a decision with plain reasons: hard stops before the model, reason codes beside
the model's score, and a human review for some rejected applicants. This change puts that policy
into the API, written against the corrected German Credit labels the code already uses.

The comparison document "So sánh bộ rule RB-1.0 với source code" holds the analysis this design
rests on. Two of its findings shape the design:

- The rules add almost nothing to the model's cost (R1 + random forest 0.549 vs 0.547 alone, 4 seeds),
  so their value is the explanation, not the score. The model keeps the final say.
- RB-1.0 as written reads the OpenML labels literally. The rules here use the corrected meaning.

### Policy fields are independent of the model's inputs

Since PR #19 the default training workflow uses the Kaggle German Credit schema (seven inputs:
`credit_amount`, `duration`, `job`, `housing`, `saving_accounts`, `checking_account`, `purpose`);
the registered OpenML model (13 inputs) is still served until the next release. The user chose
(2026-12-13) that the rules read their own **policy fields**, named and labelled as the corrected
OpenML columns (`checking_status`, `savings_status`, `employment`, `installment_commitment`,
`credit_amount`, `duration`, `age`), from the request's `features`. They do not depend on which
model is served: models ignore fields they do not use, so a client sends the policy fields beside
the model's inputs. A rule whose fields are absent does not fire and is listed in
`rules_not_evaluated`, so nobody mistakes "not checked" for "passed". No mapping from Kaggle levels
(`little`, `moderate`, ...) to policy levels is attempted: that mapping is unverified.

## Goals

- `POST /predict` returns a decision (`approve`, `reject`, `refer`), reason codes, the rules that
  could not be evaluated, and the rule set version, next to the probability and model version it
  returns today.
- R0 returns an incomplete application with the code `INCOMPLETE_APPLICATION` (HTTP 422).
- Rule parameters live in one versioned file, not in code.
- Changing a rule parameter does not mark the model stale (no retraining).
- Each rule is unit tested; the API tests cover every decision branch.
- An experiment script reproduces the policy's cost, approval, referral and age-fairness numbers.
- Prometheus counts decisions and rule hits, so a change in hit rates can be seen.

## Non-goals

- SHAP explanations (still the TODO in `PredictionService.predict`).
- Recording reviewer decisions, approval authority, exception reports (APS 220 section of the rule
  document): the system has no reviewer workflow yet.
- Streamlit UI changes. The UI keeps showing the probability; new response fields have defaults,
  so it does not break.
- Grafana panels for the new counters.
- Rule R7 (adverse credit history). Proposed in the comparison document, not adopted.
- Updating the Claude Docs tabs. Done separately once the numbers from the experiment exist.

## Anti-goals

- A rule change that forces a model retrain or touches `ml/`.
- Rules that read age, sex, `personal_status` or `foreign_worker` as a condition. Age is used only
  for the under-25 review safeguard (D9), which can only move a rejection to a review.
- A mock mode that needs the ML packages.

## Constraints

- `ml.registry.CODE_PATHS` treats `ml/` and `configs/` as training code. Rule code and parameters
  therefore live under `app/`.
- `MOCK_MODEL=true` must run without pandas or scikit-learn, so the rule engine is pure Python and
  does not import `ml`.
- The mock model takes any non-empty feature dict (the example sends only `duration`).
- Categorical values arrive with the corrected labels (`ml.data.CATEGORIES`), checked by
  `TrainedModel.validate` before scoring.
- The current branch (`tuanth1/ct-pipeline-design`) holds uncommitted CT pipeline work. This work
  goes on its own branch from `main`, in a separate worktree; this design file moves there with it
  and is committed on that branch.

## Approaches

1. **`app/rules/` package with a JSON parameter file (chosen).** Pure-Python engine, parameters in
   `app/rules/rule_set.json`, combined with the model in `PredictionService`. No Dockerfile change,
   no retrain on a rule change; CI runs the API tests and rebuilds the image, as for any `app/`
   change.
2. Top-level `policy/` package. Cleaner separation, but needs `COPY policy/` in the Dockerfile and a
   new CI path area for no practical gain.
3. Rules under `ml/`. Rejected: every rule change would make the registered model stale.

The user chose approach 1, and policy option B below over option A.

### Policy options

- A (Rule-based tab, section 5): R2–R6 hits are referred before the model decides. About 28% of
  applicants referred, most of them by R5.
- **B (Đánh giá tab, section 5; chosen):** R0 and R1 run before the model; R2–R6 are only reason
  codes; an applicant the model rejects is referred when a reason code is present or the applicant
  is under 25. About 26% referred; cost measured equal to the model alone.

## Business decisions taken (defaults the user accepted)

- R1 and R6 use checking status `< 0 DM` (the real negative balance), not `no account`.
- Low savings means `< 100 DM` only; `unknown / none` does not count.
- High instalment means instalment code `<= 1` (code 1 = at least 35% of disposable income). The
  RB-1.0 value of 4 was inverted.
- No R7.

Because the instalment parameter and its comparison change, the rule set version is **RB-1.1**
(the rule document says any parameter change makes a new version).

## Design

### Rules (corrected labels, RB-1.1)

| Rule | Condition | Action | Code |
|---|---|---|---|
| R0 | Field missing, unknown level, non-positive number (the model's `validate`), or a policy field present with a level outside `field_levels`, or `installment_commitment` not an integer in 1–4, or `age` < `min_age` | Return the application (HTTP 422) | `INCOMPLETE_APPLICATION` |
| R1 | `checking_status` in `negative_balance_levels` and `duration` > `long_term_months` | Reject | `NEGATIVE_BALANCE_LONG_TERM` |
| R2 | `credit_amount` > `max_auto_amount` | Reason code | `HIGH_LOAN_AMOUNT` |
| R3 | `duration` > `max_auto_term_months` | Reason code | `LONG_TERM_LOAN` |
| R4 | `installment_commitment` <= `high_instalment_max_code` and `savings_status` in `low_savings_levels` | Reason code | `HIGH_INSTALMENT_NO_BUFFER` |
| R5 | `employment` in `unstable_employment_levels` | Reason code | `UNSTABLE_INCOME` |
| R6 | `checking_status` in `negative_balance_levels` and `savings_status` in `low_savings_levels` | Reason code | `NO_LIQUIDITY` |

Out-of-training-range values that are still meaningful (for example a loan above 18,424 DM, the
largest in the data) are not returned by R0: they reach R2/R3 and the model.

### Decision

```
R0 fails                               -> HTTP 422, code INCOMPLETE_APPLICATION
model scores p (always, also on an R1 hit, so monitoring sees every scored request)
codes = hits of R1..R6, in rule order
R1 hit                                 -> reject
p < threshold                          -> approve   (codes still returned)
codes from R2..R6, or age < young_age  -> refer     (under-25 adds YOUNG_APPLICANT_REVIEW)
otherwise                              -> reject
```

`threshold` is the model's: `metadata.json` `decision.threshold` for the trained model (0.21 now),
0.5 for the mock model (as in `monitoring/mock_baseline.json`).

`YOUNG_APPLICANT_REVIEW` marks a review trigger, not an adverse reason; the API documentation says
so.

### Parameter file `app/rules/rule_set.json`

```json
{
  "version": "RB-1.1",
  "min_age": 18,
  "long_term_months": 24,
  "max_auto_term_months": 36,
  "max_auto_amount": 10000,
  "high_instalment_max_code": 1,
  "negative_balance_levels": ["< 0 DM"],
  "low_savings_levels": ["< 100 DM"],
  "unstable_employment_levels": ["unemployed", "<1"],
  "young_applicant_age": 25,
  "field_levels": {
    "checking_status": ["no account", "< 0 DM", "0-200 DM", ">= 200 DM / salary"],
    "savings_status": ["unknown / none", "< 100 DM", "100-500 DM", "500-1000 DM", ">= 1000 DM"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
  }
}
```

`field_levels` is the domain of each categorical policy field (a copy of the corrected
`ml.data.CATEGORIES`; a unit test keeps them equal).

Loaded once at startup into a frozen pydantic model (`extra="forbid"`). A bad file stops the API
from starting, like a bad monitoring baseline would. `RULE_SET_PATH` overrides the path (tests,
experiments). A unit test checks that every level named in the file is a level of
`ml.data.CATEGORIES`, so a typo cannot silently disable a rule; the runtime does not import `ml`.

### Code layout

- `app/rules/__init__.py`: `RuleSet` (parameters), `load_rule_set(path)`, `evaluate(features, rule_set)`
  returning the R0 errors and the ordered hits; each rule a small named function.
- `app/rules/rule_set.json`: the parameters above.
- `app/service.py`: adapters expose `threshold` and `predict` returns an internal
  `ModelScore(probability, model_version)` instead of the API response; `PredictionService.predict`
  runs R0, the model, then the decision table, and builds the response; raises
  `InvalidFeaturesError` with the R0 code. Test doubles that return `PredictionResponse` today are
  updated to return `ModelScore`.
- `app/schemas.py`: `PredictionResponse` gains required `decision`
  (`Literal["approve","reject","refer"]`), `reason_codes: list[str]`,
  `rules_not_evaluated: list[str]` (codes of the rules, and of the under-25 review, whose fields are
  absent or not usable), `rule_set_version: str`. The Kaggle request example gains the policy fields. Only
  the service builds it, so no default can hide a missing decision; JSON clients that read only
  `probability` are unaffected.
- `app/main.py`: the 422 body becomes `{"code": "INCOMPLETE_APPLICATION", "errors": [...],
  "rule_set_version": "RB-1.1"}` for R0 failures (FastAPI's own body validation errors stay as they
  are).
- `app/prediction_metrics.py`: keep `credit_approval_decisions_total` unchanged (model view); add
  `credit_policy_decisions_total{rule_set_version, decision}` and
  `credit_rule_hits_total{rule_set_version, code}`.
- `experiments/rule_based_evaluation.py` + `.md`: 4 seeds (42, 7, 1, 2024), stratified 80/20, threshold
  from OOF on the train part, cost 5·FN + 1·FP with a referral counted as a reject (strict) and as an
  approval (lenient); policies: rules alone, model alone, R1 + model, policy B; per-rule hit and bad
  rates; referral share; age approval gap and ratio.
- `.github/scripts/changed-areas.sh`: `tests/test_rules.py` joins the `api` area.
- Tests: `tests/test_rules.py` (each rule on, off and at its threshold; the parameter file; level
  names exist in `CATEGORIES`), `tests/test_api.py` (each decision branch through the mock and an
  injected model; R0 body; mock with only `duration`), `tests/test_serving.py` (trained model returns
  a decision and the RB-1.1 version).

### Mock mode

Rules read fields with `.get()`. A rule whose fields are missing does not fire and is listed in
`rules_not_evaluated`; R0's extra checks run only on fields that are present; the trained model's
`validate` still requires its own input columns. The mock example (`{"duration": 12}`) returns
`approve` (0.25 < 0.5) with no codes; only R3 is evaluated.

## Left to the builder

- Function and test names, helper structure inside `app/rules/`.
- Exact wording of the API field descriptions.
- Report layout of the experiment `.md`, following `experiments/random_forest_tuning.md`.
