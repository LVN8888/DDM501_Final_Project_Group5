# Responsible AI

This document covers the four Responsible AI questions for the credit risk system: whether its decisions are fair across groups of applicants, how a decision is explained, how personal data is protected, and the ethical limits of automating credit decisions. The analysis uses the model the main pipeline selects (Tuned Soft Voting) on the chronological test set: the newest 20% of loans issued from 1 October 2023. [`experiments/responsible_ai.py`](../experiments/responsible_ai.py) reproduces every number here and writes only aggregates.

## Summary

| Question | Finding | What the system does |
|---|---|---|
| Is it fair across countries? | Approval rates differ hugely (Netherlands 95%, Finland 72%, Estonia 57%, Latvia 1%, Denmark 0.3%). The gaps follow real default rates (Denmark 31%, Latvia 29%, others 5–8%) and the model is calibrated within each country. Removing `country` barely narrows the gap, costs 0.02 AP, mis-prices Denmark by 12 points and rejects more Estonians. | Keeps `country`, states the trade-off openly, and recommends per-country monitoring and review (section 1.5) |
| Can a decision be explained? | Rating, country, amount and income drive the score; the effects point the way credit officers expect. | Rules give reason codes; every `reject` from `/predict` returns its top three fields with exact SHAP values against a typical applicant |
| Is personal data protected? | 7 of 30 columns used, no identifiers; row-level data only on team machines and in a private bucket | Aggregates only in git, MLflow, bundles and reports; stateless API; scoped tokens (section 3) |
| What are the ethical limits? | Errors fall on rejected applicants; past rejections have no outcome; credit scoring is high-risk under the EU AI Act | Human review for hard cases, transparency in every response, reviewed promotion of every model (section 4) |

## 1. Fairness analysis and bias detection

### 1.1 Setup

- **Model:** Tuned Soft Voting (Logistic + Random Forest + tuned XGBoost, weights 1:1:2), Platt-calibrated, threshold **9.08%** (Maximum F2), exactly as `python -m ml.run` selects it on main.
- **Test set:** 62,953 loans issued from 24 June to 23 October 2025, never seen in training or threshold selection.
- **Attributes.** The data has no age, gender or ethnicity. The sensitive attribute present is **country** (5 markets), which the model uses directly and through the `country_rating` interaction. Rating is analysed as a control. Income was known for every test loan, so the "income unknown" group cannot be measured on this period.
- **Metrics per group,** at the model threshold (before the rules):

  | Metric | Meaning | Fairness criterion |
  |---|---|---|
  | Approval rate | share with probability below the threshold | demographic parity; **disparate impact** = lowest ÷ highest approval rate (the "four-fifths rule" asks for ≥ 0.8) |
  | Recall | share of defaulters rejected | equal opportunity (for the lender) |
  | False positive rate | share of good borrowers rejected | equalized odds (for applicants: the harm of a wrong rejection) |
  | Calibration gap | mean predicted PD − observed default rate | calibration within groups: the same score means the same risk everywhere |

- **Bias test:** the same configuration retrained **without country** (every loan gets one constant country, so neither `country` nor `country_rating` carries information). This is "fairness through unawareness".

### 1.2 Results by country

| Country | Loans | Default rate | Mean PD | Calibration gap | Approval | Recall | False positive rate | After RB-2.0: approve / refer / reject |
|---|---|---|---|---|---|---|---|---|
| Netherlands | 11,479 | 5.3% | 3.8% | −1.6 | **95.0%** | 12.3% | 4.7% | 87% / 12% / 1% |
| Finland | 36,965 | 7.2% | 6.9% | −0.3 | **72.1%** | 53.3% | 25.9% | 70% / 4% / 26% |
| Estonia | 11,019 | 8.0% | 9.3% | +1.3 | **56.8%** | 65.6% | 41.2% | 55% / 7% / 37% |
| Latvia | 1,889 | 29.0% | 32.5% | +3.5 | **1.2%** | 100% | 98.3% | 1% / 11% / 88% |
| Denmark | 1,601 | 31.4% | 36.9% | +5.5 | **0.3%** | 99.8% | 99.6% | 0% / 43% / 56% |

Calibration gaps are in percentage points. Disparate impact across countries is **0.003**, far below 0.8; the recall gap is 0.88 and the false positive gap 0.95.

**Why the gaps exist.** The approval rates track how often loans in each market actually default: 29–31% in Latvia and Denmark against 5–8% elsewhere. The model is reasonably calibrated inside each country (within 5.5 points, slightly cautious for Latvia and Denmark), so the same probability means roughly the same risk in every market. The gap is not explained by the rating alone: at the **same rating** loans default far more often in Latvia and Denmark.

| Rating | Denmark | Estonia | Finland | Latvia | Netherlands |
|---|---|---|---|---|---|
| A | 23.7% | 6.0% | 5.8% | 25.6% | 6.5% |
| B | 22.7% | 9.5% | 8.0% | 30.3% | 8.9% |
| C | 27.2% | 10.9% | 11.4% | 31.2% | 10.3% |
| D | 29.0% | 10.9% | 13.0% | 35.5% | 11.1% |

(Observed 12-month default rate, cells with at least 100 test loans.) The rating is not comparable across markets, and `country` carries risk information the rating misses.

**Unequal error rates are unavoidable here.** With one threshold and base rates of 5% versus 31%, a calibrated model cannot also equalize recall and false positive rates across countries; these fairness criteria are mutually incompatible when base rates differ. A Dutch defaulter is usually approved (recall 12%), and a Danish good borrower is almost always rejected (false positive rate 99.6%).

### 1.3 Bias test: the model without country

| | With country | Without country |
|---|---|---|
| Test AP | **0.221** | 0.201 (−0.020, −9%) |
| Test ROC-AUC | **0.726** | 0.717 |
| Recall / false positive rate | 60.0% / **27.7%** | 62.1% / 30.5% |
| Approval rate | **69.7%** | 66.9% |
| Disparate impact (country) | 0.003 | 0.043 |
| Largest calibration gap by country | **5.5 points** | 11.6 points (Denmark under-priced) |

| Country | Approval with → without | Calibration gap with → without |
|---|---|---|
| Netherlands | 95.0% → 88.9% | −1.6 → −1.6 |
| Finland | 72.1% → 70.0% | −0.3 → −0.2 |
| Estonia | 56.8% → **49.9%** | +1.3 → +3.5 |
| Latvia | 1.2% → 3.8% | +3.5 → −2.7 |
| Denmark | 0.3% → **26.7%** | +5.5 → **−11.6** |

Removing country does not make the system fair: the gap barely moves (disparate impact 0.003 → 0.043), because the interest rate, rating and income still carry most of the market's risk. What it does change:

- the model gets worse overall (AP −0.020) and rejects more good borrowers (false positive rate +2.8 points);
- Denmark is priced 11.6 points too low, so about a quarter of Danish applicants would be approved into a market where three in ten loans default;
- **Estonian applicants lose**: their risk is now over-estimated (+3.5 points) and their approval rate falls from 57% to 50%.

### 1.4 Rating

Approval falls steadily with the rating (AA 98.7%, A 87.2%, B 62.6%, C 40.4%, D 23.0%, E 13.8%), and calibration stays within 2.3 points for AA to E. F, G and HR are always referred by rule set RB-2.0. This is the intended use of a credit rating rather than a bias, but it means the model inherits whatever bias the rating itself contains.

### 1.5 Conclusion and recommendations

The large country gaps are a **real difference in observed risk** that the model reproduces faithfully, not an artefact of including `country`: removing it leaves the gap, mis-prices risk and shifts harm to Estonian applicants. We keep `country`, with these safeguards:

1. **Decide it as policy, not as a model detail.** Whether to lend in Latvia and Denmark at all, or at which price, belongs to the lender and its legal review (EU rules on non-discrimination by nationality or residence). The model should not silently turn a market into an automatic rejection.
2. **Route instead of reject.** A candidate rule for RB-2.x: applications from markets whose automatic approval rate is near zero go to a credit officer (`refer`), not to `reject`.
3. **Monitor by country.** Add approval rate and mean PD by country to the Grafana dashboard and alert on change, alongside the existing overall approval-rate alert.
4. **Investigate the cause.** Default rates of 29–31% at good ratings suggest something market-specific (collection, product terms, acquisition channel). That is a business question the data alone cannot answer.

## 2. Model explainability

The system explains decisions at three levels.

| Level | Where | What it says |
|---|---|---|
| Rules | every `/predict` response: `reason_codes`, `rule_limits` | which credit rule sent the application to an officer |
| Single decision | `/predict` → `explanation` on every `reject` ([`app/explain.py`](../app/explain.py)) | the three fields that raised the probability most, compared with a typical applicant |
| Whole model | this section, [`experiments/responsible_ai.py`](../experiments/responsible_ai.py) | which fields matter and in which direction, over 1,000 test loans |

### 2.1 Method

SHAP values split a prediction into contributions of the inputs that add up exactly to the prediction. The model reads six business fields (the issue date is accepted but not used), so the values are computed **exactly** over all 2⁶ combinations with `shap.ExactExplainer`, in probability points, on the raw fields a credit officer knows, not on encoded features.

- **Whole-model analysis:** background of 100 training loans; 1,000 random test loans explained.
- **API:** the background is a single **typical applicant** built from training aggregates: 1,036 EUR, 60 months, 18.05% interest, 2,342.89 EUR monthly income, Finland, rating B (medians, most common country, median rating). It contains no real loan, so it can travel inside the model bundle and the image. The explanation reads: "compared with a typical applicant, these fields raised your risk by …".

### 2.2 What drives the model

![Mean absolute SHAP value per field](responsible-ai/shap_importance.png)

| Field | Mean \|SHAP\| (points) | Direction (mean SHAP by band, points) |
|---|---|---|
| Rating | 3.4 | AA −4.3, A −2.3, B −0.3, C +2.0, D +5.8, E +8.2 |
| Country | 1.9 | Latvia +14.1, Finland −0.4, Netherlands −1.7, Estonia −2.1 |
| Amount | 1.7 | ≤ 208 EUR −1.9 … > 2,977 EUR +3.1 |
| Income | 1.5 | ≤ 1,500 EUR +3.1 … > 3,350 EUR −2.0 |
| Term | 1.3 | ≤ 24 months −2.0 … 84–120 months +1.4 |
| Interest rate | 0.4 | > 20% +1.6, otherwise about 0 |

Every direction is the one a credit officer expects: worse rating, larger amount, lower income and longer term raise the risk. The interest rate adds little on its own because it is largely set from the rating. Country is the second strongest field, almost entirely through Latvia (and Denmark, too small in the random sample to show), which is the effect section 1 examines. The full tables are in [`docs/responsible-ai/`](responsible-ai/).

### 2.3 Explaining one decision

For a rejected application `/predict` returns, for example (champion model, a made-up applicant: 6,000 EUR, 60 months, 32%, 900 EUR income, Spain, rating E):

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

A typical applicant scores 7.7%. This one scores 54.3%: the rating adds 17.1 points, the country 11.4, the amount 8.9 and the rest 9.4. The parts add up to the probability exactly. An explanation never changes the decision, and if it cannot be computed the response carries `null` and the decision stands.

### 2.4 Limits

- SHAP with an independent background treats fields as if they could vary separately. Rate and rating are correlated, so credit between them is split somewhat arbitrarily.
- A contribution explains the model, not the world: it says what the model reacts to, not what causes default.
- Explanations are given for `reject` only. `refer` already names its rule, and `approve` needs no justification to the applicant.

## 3. Data privacy

The workbook describes real loans of individual borrowers, so every stage is built to keep row-level data inside a small, controlled set of places.

| Principle | How the system applies it |
|---|---|
| **Data minimization** | The workbook has 30 columns; the model reads 7 known at issue (`LOAN_INPUTS`) plus the target. The other 22 are dropped right after loading (`ml/data.py`). There are no names, addresses, national IDs, ages or genders in the data, and the system never asks for them. |
| **Where row-level data may live** | The workbook stays on team members' machines (`data/` is git-ignored) and in the private R2 bucket as data versions (`pipeline/investor/datasets/`), each reduced to those 9 columns plus `excel_row`. Nothing row-level is committed to git or logged to MLflow: MLflow records parameters, metrics, aggregate CSVs, figures and the workbook's sha256 only (`ml/tracking.py`). |
| **Model bundles** | A bundle holds the fitted pipeline, thresholds, the accepted category levels and aggregates: the drift baseline (mean and standard deviation per numeric input) and the typical applicant used for explanations (medians and most common values). It contains no training rows, so it can sit in R2, MLflow and the API image. |
| **Serving** | The API is stateless. It does not store applications; request bodies are not logged. Prometheus receives counters and histograms; the drift metric keeps only the last 100 values per numeric input, in memory, as a running mean. |
| **Access control** | R2 tokens are scoped to one bucket: read-only for CI and laptops, read-write only for the server's trainer. MLflow and Grafana sit behind a login; Prometheus and Alertmanager are reachable only through an SSH tunnel; all public traffic is HTTPS (Caddy). Secrets live in GitHub Secrets and the server's `shared/.env` (mode 600), never in git. |
| **Exports and reports** | Analyses, notebooks and this document export aggregates only. The explanation example below uses a made-up applicant, not a real loan. |
| **Retention** | Prometheus keeps 15 days; container logs are capped at 3 × 10 MB per service. Data versions in R2 are kept for reproducibility and audit of each model. |

**GDPR.** If the system were used on real applicants in the EU, the points that matter most are: a lawful basis and a stated purpose (credit assessment) for each field; the right not to be subject to a decision based solely on automated processing (Article 22), which the `refer` path and a human-reviewed appeal would address; the right to an explanation of the logic involved, which the reason codes and the SHAP explanation support; and a data protection impact assessment, because credit scoring is high-risk processing.

## 4. Ethical implications

**Who bears the errors.** A missed default (false negative) costs the lender or investor money; a wrong rejection (false positive) costs an applicant access to credit, often someone who needed it. The active threshold (Maximum F2) deliberately weights recall over precision: at about 60% recall roughly one flagged loan in six actually defaults, so most rejected applicants would have repaid. That is a business choice with a human cost, and it should be stated openly rather than hidden in a threshold.

**Humans stay in the loop.** The model alone never decides the hard cases. Large amounts, long terms, the worst ratings and unknown income go to a credit officer (`refer`), whatever the probability. Every response carries the reason codes, the threshold and, for a rejection, the fields that drove the probability, so an officer or an applicant can challenge it.

**Country is a sensitive input.** The model uses the applicant's country and its interaction with the rating. Section 1 measures what that does to approval rates and what removing it would cost. Using country can be defended as a proxy for legal and economic conditions that affect repayment (enforcement, interest rate levels), but it also means two applicants with the same finances can get different answers because of where they live. That trade-off is a policy decision for the lender, not something the model should settle silently.

**Selection bias.** The model learns only from loans that were granted. Applicants rejected in the past have no outcome, so the model knows least about exactly the people it is most likely to reject. Retraining on the system's own approvals can reinforce this over time (a feedback loop). Mitigations: monitor approval rates by group, keep a small, controlled share of borderline applications for manual review, and treat performance on rejected segments as unknown rather than good.

**Drift and accountability.** Applicant populations and economic conditions change. The system watches input drift, median predicted risk and approval rate, and retrains only through a reviewed promotion pull request that records the metrics of the old and new model. Every model in production can be traced to its data version, code commit and MLflow run.

**Regulation.** Under the EU AI Act, AI systems that evaluate the creditworthiness of natural persons are high-risk (Annex III). That brings obligations this project addresses in part (logging and traceability, human oversight, transparency to users, accuracy and robustness monitoring) and some it does not (a formal risk management system, conformity assessment, registration).

**Limits of this analysis.** The data has no age, gender or ethnicity, so fairness can only be measured for the attributes present: country, rating and missing income. Absence of a protected attribute does not prove absence of bias, because other inputs can act as proxies. The results describe one test period (June to October 2025) and the model selected by the main pipeline; the model in production is whatever `models/investor/manifest.json` names.
