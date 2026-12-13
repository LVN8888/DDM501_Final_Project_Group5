# Rule-based Credit Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `POST /predict` returns a policy decision (`approve` / `reject` / `refer`), reason codes and the rule set version, using rule set RB-1.1 on top of the model's probability.

**Architecture:** A pure-Python package `app/rules/` holds the parameters (`rule_set.json`), the R0 checks, the R1–R6 hits and the decision table. `PredictionService` runs R0, scores with the model adapter (which now returns an internal `ModelScore` and exposes its threshold), then calls `decide`. Prometheus gets two new counters. An experiment script measures the policy on German Credit.

**Tech Stack:** Python 3.12, FastAPI, pydantic v2, prometheus_client, unittest; pandas / scikit-learn only in the experiment.

**Spec:** `docs/superpowers/specs/2026-12-13-rule-based-policy-design.md`

## Global Constraints

- Work on branch `tuanth1/rule-based-policy` from `main`, in its own worktree (the current branch holds uncommitted CT pipeline work).
- Nothing under `ml/` or `configs/` changes (`ml.registry.CODE_PATHS` would mark the model stale).
- `app/rules/` imports only the standard library and pydantic; never `ml`, pandas or scikit-learn (mock mode runs without them).
- Rule set version string: `RB-1.1`.
- Reason codes, exact strings: `INCOMPLETE_APPLICATION`, `NEGATIVE_BALANCE_LONG_TERM`, `HIGH_LOAN_AMOUNT`, `LONG_TERM_LOAN`, `HIGH_INSTALMENT_NO_BUFFER`, `UNSTABLE_INCOME`, `NO_LIQUIDITY`, `YOUNG_APPLICANT_REVIEW`.
- Decisions, exact strings: `approve`, `reject`, `refer`.
- Rules never read `personal_status`, `foreign_worker` or sex; `age` is read only by R0 (`min_age`) and the under-25 review.
- Policy fields are read from the request by their corrected OpenML names, independent of the served model (Kaggle or OpenML); no Kaggle-to-policy level mapping.
- Tests use `unittest`; run with the worktree virtualenv's Python (`python` below = `.venv/Scripts/python.exe`). Full suite: `python -m unittest discover -s tests -v`.
- Commit messages carry no `Co-Authored-By` or other AI attribution line.
- Repo docs and reports are written in English.

## Review Focus

1. Wrong-typed values (`age: true`, `duration: "long"`) reach the rules before any validation; expected: no 500, mock mode answers 200, trained mode answers the existing 422 errors. Test in Task 1 (`test_wrong_types_do_not_fire_or_crash`) and Task 3 (`test_wrong_types_in_mock_mode_are_scored`).
2. Integral floats from JSON clients (`installment_commitment: 2.0`) are valid; `2.5` is an R0 error. Test in Task 1 (`test_check_application`).
3. Boundaries: `duration` 24 vs 25 (R1), `credit_amount` 10000 vs 10001 (R2), `duration` 36 vs 37 (R3), probability equal to the threshold (not approved). Tests in Task 1 (`test_each_rule_at_its_threshold`) and Task 2 (`test_probability_at_threshold_is_not_approved`).
4. Age 24 vs 25 and a missing age for the under-25 review. Test in Task 2 (`test_young_applicant_review_boundary`).
5. A bad rule file (extra key, missing key, typo in a level name). Expected: loading raises, and every level name exists in the corrected categories. Tests in Task 1 (`test_bad_rule_files_are_refused`, `test_levels_exist_in_corrected_categories`).

---

### Task 1: Rule set, R0 checks and R1–R6 hits

**Files:**
- Create: `app/rules/__init__.py`, `app/rules/rule_set.json`, `tests/test_rules.py`
- Modify: `.github/scripts/changed-areas.sh` (the `app/* | requirements.txt | tests/test_api.py` case gains `| tests/test_rules.py`)
- Move here and commit: the spec and this plan

**Interfaces:**
- Produces, in `app/rules/__init__.py`:
  - `RULE_SET_FILE: Path` = `rule_set.json` next to the module; env `RULE_SET_PATH` overrides it.
  - `class RuleSet(BaseModel)`, `model_config = ConfigDict(frozen=True, extra="forbid")`, fields: `version: str`, `min_age: int`, `long_term_months: int`, `max_auto_term_months: int`, `max_auto_amount: float`, `high_instalment_max_code: int`, `negative_balance_levels: list[str]`, `low_savings_levels: list[str]`, `unstable_employment_levels: list[str]`, `young_applicant_age: int`.
  - `load_rule_set(path: Path | None = None) -> RuleSet`.
  - Code constants named as the strings in Global Constraints (`INCOMPLETE_APPLICATION = "INCOMPLETE_APPLICATION"`, ...).
  - `RuleSet` also has `field_levels: dict[str, list[str]]` (domains of `checking_status`, `savings_status`, `employment`).
  - `check_application(features: dict[str, Any], rule_set: RuleSet) -> list[str]`: R0 errors in the existing `"<field>: <message>"` style; numeric checks only on fields present and numeric (not bool); a `field_levels` field present with a value outside its list → `"<field>: '<value>' is not one of [...]"` (same wording as `TrainedModel.validate`).
  - `@dataclass(frozen=True) class RuleOutcome: hits: list[str]; not_evaluated: list[str]`.
  - `evaluate_rules(features: dict[str, Any], rule_set: RuleSet) -> RuleOutcome`: `hits` = codes of R1..R6 that fire, in that order; `not_evaluated` = codes of R1..R6 whose fields are missing or of the wrong type, in rule order, then `YOUNG_APPLICANT_REVIEW` when `age` is missing or not numeric.

- [ ] **Step 1: Create the worktree and branch**

Use superpowers:using-git-worktrees to create branch `tuanth1/rule-based-policy` from `main`. Copy `docs/superpowers/specs/2026-12-13-rule-based-policy-design.md` and `docs/superpowers/plans/2026-12-13-rule-based-policy.md` from the original checkout into the worktree. Delete both files from the original checkout. Commit both files in the worktree: `docs: add rule-based policy design and plan`.

- [ ] **Step 2: Write the failing tests in `tests/test_rules.py`**

Base applicant that fires nothing:

```python
BASE = {"checking_status": ">= 200 DM / salary", "duration": 12, "credit_amount": 2500,
        "savings_status": "100-500 DM", "employment": "1<=X<4", "installment_commitment": 3, "age": 35}
```

Tests (each a `unittest.TestCase` method; `RULES = load_rule_set()`):
- `test_rule_set_file_is_rb_1_1`: `RULES.version == "RB-1.1"`, `min_age == 18`, `long_term_months == 24`, `max_auto_term_months == 36`, `max_auto_amount == 10000`, `high_instalment_max_code == 1`, `negative_balance_levels == ["< 0 DM"]`, `low_savings_levels == ["< 100 DM"]`, `unstable_employment_levels == ["unemployed", "<1"]`, `young_applicant_age == 25`.
- `test_levels_exist_in_corrected_categories` (`@unittest.skipUnless(HAS_ML, ...)`, `HAS_ML` as in `tests/test_serving.py`): `RULES.field_levels[col] == ml.data.CATEGORIES[col]` for `checking_status`, `savings_status`, `employment`; each rule level list ⊆ its field's levels.
- `test_not_evaluated_lists_rules_without_their_fields`: `evaluate_rules({"duration": 12}, RULES) == RuleOutcome([], ["NEGATIVE_BALANCE_LONG_TERM", "HIGH_LOAN_AMOUNT", "HIGH_INSTALMENT_NO_BUFFER", "UNSTABLE_INCOME", "NO_LIQUIDITY", "YOUNG_APPLICANT_REVIEW"])`; `evaluate_rules(BASE, RULES).not_evaluated == []`.
- `test_policy_levels_outside_the_domain_are_refused`: `check_application({"checking_status": "little"}, RULES) == ["checking_status: 'little' is not one of ['no account', '< 0 DM', '0-200 DM', '>= 200 DM / salary']"]`.
- `test_bad_rule_files_are_refused`: a temp JSON with an extra key, and one missing `version` → `load_rule_set(path)` raises `pydantic.ValidationError`.
- `test_rule_set_path_env_overrides`: temp file with `"version": "RB-test"` (other keys copied from the real file), `patch.dict(os.environ, {"RULE_SET_PATH": ...})` → `load_rule_set().version == "RB-test"`.
- `test_base_applicant_fires_nothing`: `evaluate_rules(BASE, RULES).hits == []` and `check_application(BASE, RULES) == []`.
- `test_each_rule_at_its_threshold` (subTests; `evaluate_rules({**BASE, **change}, RULES).hits` → expected list):
  - `{"checking_status": "< 0 DM", "duration": 25}` → `["NEGATIVE_BALANCE_LONG_TERM"]`; with `"duration": 24` → `[]`
  - `{"credit_amount": 10001}` → `["HIGH_LOAN_AMOUNT"]`; `10000` → `[]`
  - `{"duration": 37}` → `["LONG_TERM_LOAN"]`; `36` → `[]`
  - `{"installment_commitment": 1, "savings_status": "< 100 DM"}` → `["HIGH_INSTALMENT_NO_BUFFER"]`; installment `2` → `[]`; installment `1` with `"unknown / none"` → `[]`
  - `{"employment": "unemployed"}` and `{"employment": "<1"}` → `["UNSTABLE_INCOME"]`
  - `{"checking_status": "< 0 DM", "savings_status": "< 100 DM"}` → `["NO_LIQUIDITY"]`; `"no account"` with `"< 100 DM"` → `[]`
- `test_codes_follow_rule_order`: `{**BASE, "checking_status": "< 0 DM", "duration": 40, "credit_amount": 12000, "savings_status": "< 100 DM", "installment_commitment": 1, "employment": "<1"}` → all six codes in order R1, R2, R3, R4, R5, R6.
- `test_wrong_types_do_not_fire_or_crash`: `evaluate_rules({"duration": "long", "credit_amount": True, "checking_status": "< 0 DM"}, RULES).hits == []` and its `not_evaluated` contains `"HIGH_LOAN_AMOUNT"` and `"LONG_TERM_LOAN"`; `check_application({"age": True, "installment_commitment": "two"}, RULES) == []`.
- `test_check_application`: `{"age": 17}` → `["age: must be at least 18"]`; installment `0`, `5`, `2.5` → `["installment_commitment: must be a whole number from 1 to 4"]`; installment `2.0` → `[]`; `{"credit_amount": 20000}` → `[]`; `{}` → `[]`.

- [ ] **Step 3: Run and see them fail**

Run: `python -m unittest tests.test_rules -v`
Expected: ERROR, `ModuleNotFoundError: No module named 'app.rules'`.

- [ ] **Step 4: Create `app/rules/rule_set.json` (values from the spec) and implement the interfaces above**

Numbers in a rule are numbers when `isinstance(v, (int, float)) and not isinstance(v, bool)`. R4 compares `installment_commitment <= high_instalment_max_code`. Add `tests/test_rules.py` to the `api` case of `.github/scripts/changed-areas.sh`.

- [ ] **Step 5: Run and see them pass**

Run: `python -m unittest tests.test_rules -v`
Expected: all OK (the categories test is skipped only without the ML packages).

- [ ] **Step 6: Commit**

```bash
git add app/rules tests/test_rules.py .github/scripts/changed-areas.sh
git commit -m "Add rule set RB-1.1: parameters, R0 checks and R1-R6 reason codes"
```

### Task 2: Decision table

**Files:**
- Modify: `app/rules/__init__.py`
- Test: `tests/test_rules.py`

**Interfaces:**
- Consumes: `RuleSet`, code constants (Task 1).
- Produces: `@dataclass(frozen=True) class PolicyDecision: decision: str; reason_codes: tuple[str, ...]` and
  `decide(probability: float, threshold: float, codes: list[str], age: Any, rule_set: RuleSet) -> PolicyDecision`.
  Table (spec): R1 code present → `reject`; `probability < threshold` → `approve`; codes present or numeric `age < young_applicant_age` → `refer` (append `YOUNG_APPLICANT_REVIEW` when young); else `reject`. `reason_codes` is `codes` (plus the young code) in every branch.

- [ ] **Step 1: Write the failing tests** (`T = 0.21`)
  - `test_r1_rejects_whatever_the_score`: `decide(0.01, T, ["NEGATIVE_BALANCE_LONG_TERM", "LONG_TERM_LOAN"], 35, RULES) == PolicyDecision("reject", ("NEGATIVE_BALANCE_LONG_TERM", "LONG_TERM_LOAN"))`
  - `test_low_score_approves_and_keeps_codes`: `decide(0.10, T, ["UNSTABLE_INCOME"], 35, RULES) == PolicyDecision("approve", ("UNSTABLE_INCOME",))`
  - `test_probability_at_threshold_is_not_approved`: `decide(0.21, T, [], 35, RULES).decision == "reject"`
  - `test_high_score_with_codes_is_referred`: `decide(0.70, T, ["UNSTABLE_INCOME"], 35, RULES) == PolicyDecision("refer", ("UNSTABLE_INCOME",))`
  - `test_young_applicant_review_boundary`: age `24` → `PolicyDecision("refer", ("YOUNG_APPLICANT_REVIEW",))`; age `25` → `"reject"`; age `None` → `"reject"`; age `True` → `"reject"`; codes `["NO_LIQUIDITY"]` with age `22` → `("NO_LIQUIDITY", "YOUNG_APPLICANT_REVIEW")`
- [ ] **Step 2: Run and see them fail**: `python -m unittest tests.test_rules -v` → ImportError on `decide`.
- [ ] **Step 3: Implement `PolicyDecision` and `decide` in `app/rules/__init__.py`**
- [ ] **Step 4: Run and see them pass**: same command, all OK.
- [ ] **Step 5: Commit**: `git commit -am "Add the RB-1.1 decision table"`

### Task 3: Serve the decision from `/predict`

**Files:**
- Modify: `app/service.py`, `app/schemas.py`, `app/main.py`, `README.md` (sections "API" table at lines 86-91 and "API documentation" at lines 116-119)
- Test: `tests/test_api.py`, `tests/test_serving.py`

**Interfaces:**
- Consumes: `load_rule_set`, `check_application`, `evaluate_rules`, `RuleOutcome`, `decide`, `RuleSet`, `INCOMPLETE_APPLICATION` (Tasks 1-2).
- Produces:
  - `app/service.py`: `@dataclass(frozen=True) class ModelScore: probability: float; model_version: str`. `ModelAdapter` protocol: `get_info()`, `threshold: float`, `predict(features) -> ModelScore`. `MockModel.threshold = 0.5`; `TrainedModel.threshold = metadata["decision"]["threshold"]`; `UnconfiguredModel.threshold = 0.5` (never used). `PredictionService(model, baseline=None, rule_set: RuleSet | None = None)` with public `rule_set` (defaults to `load_rule_set()`); `predict` raises `InvalidFeaturesError(check_application(...))` before scoring when R0 fails, then builds the response.
  - `app/schemas.py`: `PredictionResponse` adds required `decision: Literal["approve", "reject", "refer"]`, `reason_codes: list[str]`, `rules_not_evaluated: list[str]`, `rule_set_version: str`, each with a description (`YOUNG_APPLICANT_REVIEW` described as a review trigger, not an adverse reason). `TRAINED_MODEL_FEATURES_EXAMPLE` (Kaggle) gains the policy fields `checking_status: "0-200 DM"`, `savings_status: "unknown / none"`, `employment: "1<=X<4"`, `installment_commitment: 2`, `age: 35`; the `PredictionRequest.features` description says policy fields are read by the rules and ignored by the model.
  - `app/main.py`: module-level `RULE_SET = load_rule_set()` (a bad file stops the app at import) passed into `get_prediction_service`; `InvalidFeaturesError` → 422 with `detail = {"code": "INCOMPLETE_APPLICATION", "errors": exc.errors, "rule_set_version": service.rule_set.version}`.

- [ ] **Step 1: Update the tests first**
  - `tests/test_api.py`: `FakeModel(probability=0.25)` with `threshold = 0.5` returning `ModelScore(probability, "test")`.
  - `test_prediction_with_injected_model` (features `{"example": 1}`): body == `{"probability": 0.25, "model_version": "test", "decision": "approve", "reason_codes": [], "rules_not_evaluated": ALL_NOT_EVALUATED, "rule_set_version": "RB-1.1"}` where `ALL_NOT_EVALUATED` = the six R1..R6 codes in order plus `"YOUNG_APPLICANT_REVIEW"`.
  - `test_mock_model_is_identified_in_info_and_prediction` (features `{"credit_amount": 2500}`): same shape with `"model_version": "mock"` and `rules_not_evaluated` = `ALL_NOT_EVALUATED` without `"HIGH_LOAN_AMOUNT"`.
  - `test_decision_branches` (subTests, `FakeModel(p)`): `({"checking_status": "< 0 DM", "duration": 30}, 0.1)` → `reject`, `["NEGATIVE_BALANCE_LONG_TERM"]`; `({"employment": "<1", "age": 35}, 0.7)` → `refer`, `["UNSTABLE_INCOME"]`; `({"age": 22}, 0.7)` → `refer`, `["YOUNG_APPLICANT_REVIEW"]`; `({"age": 40}, 0.7)` → `reject`, `[]`; `({"employment": "<1"}, 0.1)` → `approve`, `["UNSTABLE_INCOME"]`.
  - `test_r0_returns_the_application`: `FakeModel`, `{"age": 17}` → 422 and `body["detail"] == {"code": "INCOMPLETE_APPLICATION", "errors": ["age: must be at least 18"], "rule_set_version": "RB-1.1"}`.
  - `test_wrong_types_in_mock_mode_are_scored`: `MockModel`, `{"age": True, "duration": "long"}` → 200, `decision == "approve"`.
  - `tests/test_serving.py` `test_unknown_levels_missing_and_invalid_fields_are_refused`: read `body["detail"]["errors"]` (same expected order) and assert `body["detail"]["code"] == "INCOMPLETE_APPLICATION"`.
  - New `test_trained_model_returns_a_policy_decision` (serving): `self.model.threshold == self.result["metadata"]["decision"]["threshold"]`; POST `APPLICANT` → 200, `rule_set_version == "RB-1.1"`, `"NO_LIQUIDITY" in reason_codes`, and `decision == ("approve" if probability < threshold else "refer")`.
- [ ] **Step 2: Run and see them fail**: `python -m unittest tests.test_api tests.test_serving -v` → failures on the missing fields and `ModelScore` import.
- [ ] **Step 3: Implement the interfaces above** (service, schemas, main). Keep the 503 path unchanged.
- [ ] **Step 4: Run the full suite**: `python -m unittest discover -s tests -v` → all OK.
- [ ] **Step 5: Update `README.md`**: the `MOCK_MODEL` table says `/predict` returns P(bad), a decision, reason codes and the rule set version; one paragraph after it lists the decision order (R0 422 with `INCOMPLETE_APPLICATION`, R1 reject, below threshold approve, reason codes or under 25 refer, else reject), points to `app/rules/rule_set.json` and `RULE_SET_PATH`, says a rule change needs no retraining, lists the policy fields the client sends beside the model inputs (with the Kaggle model they are extra fields) and explains `rules_not_evaluated`; the Swagger paragraph says the mock example returns `decision: "approve"`.
- [ ] **Step 6: Commit**: `git commit -am "Return the RB-1.1 policy decision from /predict"`

### Task 4: Policy metrics

**Files:**
- Modify: `app/prediction_metrics.py`, `README.md` (monitoring section, the metric list)
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `PredictionResponse.decision`, `.reason_codes`, `.rule_set_version` (Task 3).
- Produces: counters `credit_policy_decisions_total{rule_set_version, decision}` and `credit_rule_hits_total{rule_set_version, code}` on the service's registry, incremented in `PredictionMetrics.record` for every successful prediction, before the baseline check. `credit_approval_decisions_total` is unchanged.

- [ ] **Step 1: Write the failing test** `test_policy_decisions_and_rule_hits_are_counted`: `FakeModel(0.7)`; POST `{"employment": "<1", "age": 35}` and `{"age": 40}`; `scrape_metrics()` has `("credit_policy_decisions_total", frozenset({"rule_set_version": "RB-1.1", "decision": "refer"}.items())) == 1`, the same for `"reject"` == 1, and `("credit_rule_hits_total", frozenset({"rule_set_version": "RB-1.1", "code": "UNSTABLE_INCOME"}.items())) == 1`.
- [ ] **Step 2: Run and see it fail**: `python -m unittest tests.test_api -v` → KeyError / missing sample.
- [ ] **Step 3: Add the two counters**
- [ ] **Step 4: Run the full suite**: `python -m unittest discover -s tests -v` → all OK.
- [ ] **Step 5: Add both counters to the README metric list**, one line each.
- [ ] **Step 6: Commit**: `git commit -am "Count policy decisions and rule hits in Prometheus"`

### Task 5: Policy evaluation experiment

**Files:**
- Create: `experiments/rule_based_evaluation.py`, `experiments/rule_based_evaluation.md`

**Interfaces:**
- Consumes: `load_rule_set`, `evaluate_rules`, `decide` (Tasks 1-2); the OpenML rows carry every policy field, so nothing is "not evaluated" there; `ml.data.load_german_credit`, `add_sensitive_attributes`, `split`, `encode_target`; `ml.features.build_pipeline`; `ml.metrics.oof_predict_proba`, `best_threshold`, `business_cost`; `ml.config.Settings`.
- Produces: `python -X utf8 -m experiments.rule_based_evaluation` prints the tables and writes nothing else.

- [ ] **Step 1: Implement the script.** For seeds 42, 7, 1, 2024: `split(df, Settings(seed=seed))`; threshold = `best_threshold` on `oof_predict_proba` of the train part (default `cv_splits`, `cv_repeats`); fit, score the test part. Policies, each with cost per applicant (5·FN + 1·FP), recall on bad, approval rate, referral share, and the under-25 vs 25+ approval gap and ratio:
  - rules alone, strict (R1 reject, any R2–R6 refer = reject) and lenient (refer = approve);
  - model alone; R1 then model;
  - RB-1.1 via `decide`, strict and lenient.
  Report mean ± sample std over the seeds. Also print, on all 1,000 rows, each rule's hit rate, bad rate and share of all bad applicants caught.
- [ ] **Step 2: Run it**: `python -X utf8 -m experiments.rule_based_evaluation`
  Expected (from the comparison analysis): rules alone strict cost ≈ 0.921 ± 0.015 with ≈ 28% referred; R1 hit 8.0% / 55.0% bad; R5 23.4% / 39.7%; RB-1.1 referral ≈ 26%; model alone and R1 then model within 0.01 of each other.
- [ ] **Step 3: Write `experiments/rule_based_evaluation.md`** in the layout of `experiments/random_forest_tuning.md` (setup, result tables, conclusion, how to reproduce), in English, with the numbers the run printed.
- [ ] **Step 4: Run the full suite once more**: `python -m unittest discover -s tests -v` → all OK.
- [ ] **Step 5: Commit**: `git add experiments/rule_based_evaluation.* && git commit -m "Measure the RB-1.1 policy on German Credit"`
