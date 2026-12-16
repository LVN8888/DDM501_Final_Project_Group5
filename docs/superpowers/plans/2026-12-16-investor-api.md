# Investor API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** The API, its rules and the UI serve the investor champion named in `models/investor/manifest.json`; CI verifies that model and deploys it; the German model and tests are gone.

**Architecture:** The training bundle gains `levels` and `monitoring`. `pipeline.verify` can save or pull the champion bundle. `app/service.py` loads `models/investor/{manifest.json, investor_credit_risk.joblib}`, validates the 7 inputs, and scores. Rule set RB-2.0 refers four cases. CI's model job verifies the champion and hands it to the image build; deploy pulls it.

**Tech Stack:** FastAPI, scikit-learn bundle (joblib), Streamlit, GitHub Actions, unittest.

**Spec:** `docs/superpowers/specs/2026-12-16-investor-api-design.md`

## Global Constraints

- Inputs: `loan_issued_at` (ISO date), `issued_amount` > 0, `initial_loan_duration` integer 1–180, `initial_interest_rate` 0 < x < 1, `combined_income` > 0 or null, `country` and `customer_risk_rating` in the bundle's `levels` (case-insensitive, as `ml.data_cleaning.clean` upper-cases them).
- Decision threshold: bundle `cost_threshold`.
- RB-2.0: `HIGH_LOAN_AMOUNT` amount > 10000; `LONG_TERM_LOAN` duration > 120; `HIGH_RISK_RATING` rating in F, G, HR; `INCOME_UNKNOWN` income null or absent. Any code → refer; else p < threshold → approve, else reject.
- 422 body keeps its shape: `code=INCOMPLETE_APPLICATION`, `errors` (one per field), `rule_set_version`.
- `MOCK_MODEL=true` keeps working without ML packages.
- No synthetic data outside tests. No data committed. Commits carry no AI attribution.

## Review Focus

1. A bundle without `levels`/`monitoring` (older champion) still loads; levels then accept any non-empty string, and there is no drift baseline.
2. `combined_income: null` and an absent `combined_income` behave the same (imputed, `INCOME_UNKNOWN`).
3. `loan_issued_at` given as a datetime string with a time or timezone still parses; an unparsable string is a 422, not a 500.
4. The image built without a manifest or bundle reports `ready: false` (deploy health check fails, rollback), not a crash at import.
5. A merged promotion PR (only `models/investor/manifest.json` changed) rebuilds and redeploys the API.

---

### Task 1: Bundle levels and monitoring baseline

**Files:** Modify `ml/export.py`; Test `tests/test_investor.py`

- [ ] Test (`test_workflow`): `bundle["levels"] == {"country": ["Estonia", "Finland"], "customer_risk_rating": ["AA", "B", "C", "D"]}`; `set(bundle["monitoring"]["numeric_features"]) == {"issued_amount", "initial_loan_duration", "initial_interest_rate", "combined_income"}` with positive `stddev`; `0 <= bundle["monitoring"]["approval_rate"] <= 1` and equal to `mean(scores < bundle["cost_threshold"])`.
- [ ] Run → FAIL (KeyError `levels`).
- [ ] `export_results`: `levels` = sorted non-null distinct raw values of `X_train[country]`, `X_train[customer_risk_rating]`; `monitoring = {"numeric_features": {c: {"mean", "stddev"}}, "approval_rate": float(mean(probabilities < cost_threshold))}` (stddev of raw numeric columns, NaN skipped).
- [ ] Run → PASS. Commit.

### Task 2: `pipeline.verify --save / --pull`

**Files:** Modify `pipeline/verify.py`; Test `tests/test_pipeline_promote.py` (`VerifyTests`)

- [ ] Tests: `save_bundle(store, manifest, path)` writes the bytes when the sha256 matches and raises `ValueError` naming both digests otherwise; `main(["--manifest", m, "--save", p])` re-scores, then writes `p` only when there are no problems; `main(["--manifest", m, "--pull", p])` writes `p` after the sha256 check without reading the dataset.
- [ ] Run → FAIL. Implement (`--save` and `--pull` mutually exclusive with `--set-champion`). Run → PASS. Commit.

### Task 3: Rule set RB-2.0

**Files:** Rewrite `app/rules/__init__.py`, `app/rules/rule_set.json`; Rewrite `tests/test_rules.py`

- [ ] Tests: each reason code fires at its boundary (10000 no, 10000.01 yes; 120 no, 121 yes; F/G/HR yes, E no, lower-case `f` yes; income `None` or absent yes); a rule whose input is missing or of the wrong type is in `not_evaluated`; decision table (code → refer at any probability; no code → approve below threshold, reject at or above); `load_rule_set` refuses unknown keys and an empty `high_risk_ratings`.
- [ ] Run → FAIL. Implement `RuleSet(version, max_auto_amount, max_auto_term_months, high_risk_ratings)`, `evaluate_rules`, `decide(probability, threshold, codes)`. Drop `check_application`. Run → PASS. Commit.

### Task 4: Serve the investor bundle

**Files:** Modify `app/service.py`, `app/schemas.py`, `monitoring/mock_baseline.json`, `models/.gitignore`; Rewrite `tests/test_api.py` (model-dependent parts), new `tests/test_serving.py`

- [ ] Tests (fake bundle: a picklable constant-probability model in `tests/serving_fixtures.py`, written with a manifest to a temp `MODEL_DIR`): `/model/info` = name and manifest version; valid applicant → 200 with probability, decision, reason codes; each invalid field → 422 listing that field; unknown country → 422; null income → 200 with `INCOME_UNKNOWN`; bundle without `levels`/`monitoring` loads; missing manifest or bundle → `ready: false` and `/predict` 503; mock mode unchanged; drift baseline built from `monitoring` with the manifest version.
- [ ] `tests/test_serving.py` (ml-test job): a real bundle from `ml.run.run` on `tests.test_investor.loans()` served through `TrainedModel` returns the bundle model's probability for one applicant.
- [ ] Run → FAIL. Implement: `MODEL_DIR` default `models/investor`; `TrainedModel` reads manifest + bundle; `validate` per Global Constraints; `predict` builds a one-row frame (`loan_issued_at` → `pd.Timestamp`, null income → NaN); baseline from `monitoring`; `PredictionService` uses RB-2.0 `decide`. Examples in `schemas.py`. Run → PASS. Commit.

### Task 5: Streamlit UI for investor loans

**Files:** Rewrite form in `credit_risk_ui.py`; existing UI CI job renders it without an API.

- [ ] Inputs: date, amount (EUR), duration (months), interest rate (%), income (EUR, "không rõ" checkbox → null), country, risk rating; result card unchanged (probability, decision, reason codes in Vietnamese).
- [ ] Check: `python -c "import credit_risk_ui"` and the UI job's bare render pass. Commit.

### Task 6: Remove the German model path

**Files:** Delete `models/manifest.json`, `ml/registry.py`, `tests/test_ml.py`, `tests/test_registry.py`; Modify `Makefile`, `Dockerfile` comments, `ml/README.md`, `README.md`

- [ ] `grep -rn "ml.registry\|ml.features\|ml.train\b\|CATEGORIES" --include=*.py --include=*.yml --include=Makefile .` → nothing outside history docs. Full suite green except nothing. Commit.

### Task 7: CI and deploy

**Files:** `.github/workflows/ci-cd.yml`, `.github/workflows/deploy.yml`, `.github/scripts/changed-areas.sh`, `tests/test_changed_areas.sh`, `deploy/README.md`

- [ ] Change-filter tests first: `models/investor/manifest.json` → `investor_model=true image=true deploy=true`; `tests/test_serving.py` → `ml_tests=true`.
- [ ] Model job "Verify the investor champion": `python -m pipeline.verify --save models/investor/investor_credit_risk.joblib` when the manifest exists; artifact `evaluated-model` = manifest + bundle. Container job: investor smoke test (version, probability in (0, 1), 422). Deploy (full): `pipeline.verify --pull`, upload `models/investor/` bundle. ml-test runs `tests.test_serving tests.test_rules tests.test_tracking tests.test_investor`.
- [ ] actionlint, shellcheck, change-filter tests, full Python suite. Commit.
