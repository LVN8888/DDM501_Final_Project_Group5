# Problem statement

## The decision

A peer-to-peer lending platform in Finland, Estonia, Latvia, the Netherlands and a few other European
countries receives loan applications. For each one, before the money is paid out, the credit team
decides to:

- **approve** it automatically,
- **reject** it automatically, or
- **refer** it to a credit officer.

This project supports that decision. A model estimates the probability that the loan defaults within
its first 12 months, and the written credit rule set RB-2.0 turns that probability into one of the
three decisions (see [From probability to decision](#from-probability-to-decision)).

## Prediction target

`has_default_within_12_months` is 1 when a default was observed within the first 12 months on book
and 0 when none was. It is blank (NULL) when 12 months had not passed by the data snapshot, so those
loans have no outcome yet and are never used for training or testing.

This is a binary classification with a calibrated probability as output. Each row is one issued loan.
The data has no borrower ID, so a borrower with several loans appears several times.

## Data

The workbook `data/loan_dataset_investor.xlsx` is not in git and must never be committed or uploaded
(ask the team for it). Its sheet "Loan Dataset" holds the loans and "Dataset Dictionary" describes the
columns.

| | |
|---|---|
| Loans | 843,755, issued from 28 February 2009 to 30 September 2026 |
| Columns | 30 |
| Snapshot | last recorded loan actions on 22 October 2026 |
| With an outcome | 655,638, of which 90,655 defaults; 188,117 loans were issued too recently |

### Inputs: only what is known at decision time

The model reads 7 fields:

| Field | Meaning |
|---|---|
| `loan_issued_at` | date and time of the payout |
| `issued_amount` | amount lent, EUR |
| `initial_loan_duration` | term, months |
| `initial_interest_rate` | yearly rate as a fraction |
| `combined_income` | monthly income from bank statements and registry data, EUR |
| `country` | country of the loan |
| `customer_risk_rating` | the platform's rating at issue, `AA` (best) to `HR` |

The other 22 columns are excluded. 21 of them record what happened after the payout: status,
payments, balances, arrears and early repayment. They would leak the outcome. For example, among the
labeled loans issued since October 2023, 0.09% of loans whose status is now `Active` defaulted,
against 46% of those now `Defaulted`. A model that read the status would look excellent on history
and be useless at decision time, when every loan is new. The 22nd, `projected_npv_return`, is excluded
because the dictionary does not say when it is computed.

### Time window

Only loans issued from 1 October 2023 are used:

- income is missing for every loan before 2022, and the rating for most loans before October 2023;
- the 12-month default rate fell from 37% (2017) to about 8% (2024 and 2025), so older loans come
  from a different lending period.

The loans are split by issue date. The newest 20% are the holdout, used once for the final evaluation.
Cross-validation uses five expanding time folds inside the training part.

## How a model is judged

**Ranking: average precision (AP),** with ROC-AUC reported beside it. Only about 8% of recent loans
default. Approving everyone is 92% accurate and catches no default, so accuracy is not used. A
constant score has an AP equal to the default rate (0.08).

**Decision: business cost = 5 × missed defaults + 1 × false alarms.** A missed default is an approved
loan that defaults. A false alarm is a good loan that is rejected or referred. The 5 : 1 ratio is the
team's assumption, not a figure from the platform's losses. The bundle's `cost_threshold` is the
probability cutoff with the lowest cost on the last validation block.

**Selection** (`ml/tuning.py`): the simplest candidate within 0.01 AP of the best one, and at least
0.01 AP above the majority baseline.

**Release** (`pipeline/`): a retrained challenger replaces the champion when, on the same holdout, its
cost is at least 1% lower and its AP at most 0.01 lower. A person still approves the promotion pull
request.

### Current results

The champion in [`models/investor/manifest.json`](../models/investor/manifest.json) is version
`20261216T160528Z-ee735b0`, trained on data version 1 and tested on its newest 47,903 loans:

| | Champion | Approve everyone |
|---|---|---|
| AP | 0.206 | 0.076 |
| ROC-AUC | 0.729 | 0.5 |
| Defaults caught (recall) | 1,125 of 3,617 (31%) | 0 |
| Flagged loans that default (precision) | 23% | n/a |
| Cost | 16,306 | 18,085 |

The research run in [`eda/Credit_Risk_Assessment.ipynb`](../eda/Credit_Risk_Assessment.ipynb) uses all
labeled loans up to 23 October 2025 and a holdout of 62,953 loans. It reaches AP 0.215, against 0.148
for ranking by the rating alone and 0.083 for a constant score.

## From probability to decision

`/predict` applies the rule set RB-2.0 ([`app/rules/rule_set.json`](../app/rules/rule_set.json)) to every
application:

| Reason code | Fires when |
|---|---|
| `HIGH_LOAN_AMOUNT` | amount above 10,000 EUR |
| `LONG_TERM_LOAN` | term above 120 months |
| `HIGH_RISK_RATING` | rating `F`, `G` or `HR` |
| `INCOME_UNKNOWN` | income not given |

| Condition | Decision |
|---|---|
| any reason code fired | refer |
| no code, probability below `cost_threshold` | approve |
| no code, probability at or above `cost_threshold` | reject |

The response lists the reason codes. The rule file can change without retraining the model.

## Known limitations

1. **Only granted loans.** The data holds loans the platform issued, never the applications it
   turned down. The model has not seen applicants unlike past borrowers, and its probabilities for
   them are untested. No reject inference is done.
2. **Outcomes arrive 12 months late.** The holdout follows the training loans directly, but in
   operation the newest known outcome is about a year old, so live results may be weaker than the
   holdout. The retraining pipeline replays the held-back months June to October 2025 as monthly
   batches to demonstrate the loop.
3. **Drift.** The default rate and the loan mix change over time. The API monitors input drift, the
   approval rate and the median probability, and the pipeline retrains when a new month arrives.
4. **Thin groups.** The training loans of the research run include 1 from Lithuania, 15 from Spain,
   692 from Denmark and 12 rated `HR`. The API accepts these values, but their estimates rest on very
   little data. `HR` is referred by a rule; the countries are not.
5. **Missing income.** Since October 2023 income is almost never missing (2 of the research run's
   251,812 training loans), so the model has hardly seen it missing. `INCOME_UNKNOWN` refers such
   applications to a person.
6. **Interest rate follows the rating.** The platform prices loans from its own rating, so the rate
   adds almost nothing to the model beyond the rating.
7. **No fairness gate.** The workbook has no age, sex or other personal attribute, so the fairness
   checks of the earlier German Credit model do not apply.

## What the project delivers

Beyond the model, the project runs it as a service and keeps it current: the FastAPI service and the
Streamlit interface, monitoring with Prometheus, Grafana and alerts, CI/CD to the server, and
continuous training with data versions in R2, MLflow tracking and promotion by pull request. See the
[README](../README.md) for each part.

## History

Until mid-December 2026 the project used the German Credit data (OpenML 31, 1,000 applicants). These
files still describe that data and are kept only as history: the specs dated 2026-12-12 and
2026-12-13 in `docs/superpowers/`, `experiments/random_forest_tuning.md`,
`experiments/rule_based_evaluation.md`, `eda/figures/` and `eda/outputs/`.
