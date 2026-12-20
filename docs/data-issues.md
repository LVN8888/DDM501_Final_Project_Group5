# Data issues in the investor loan workbook

Each issue of `data/loan_dataset_investor.xlsx` with an example, its effect on the model and its status.
The figures come from [`eda/eda_loan_distribution.ipynb`](../eda/eda_loan_distribution.ipynb) and from
checks run on the workbook in December 2026. Examples use aggregates or typical product combinations, never
the row of a real borrower.

The workbook is a snapshot of the platform's loan system on 22 October 2026: 843,755 loans issued from
February 2009 to September 2026, 30 columns. Most issues follow from that: it mixes what was known when a
loan was granted with everything that happened afterwards, across 17 years of changing products.

**Status:** ✅ handled in code · ⚠️ partly handled · ❌ open · 📝 can only be documented

| # | Issue | Severity | Status |
|---|---|---|---|
| 1 | [Columns that record the outcome](#1-columns-that-record-the-outcome) | high | ✅ |
| 2 | [Loans without an outcome yet](#2-loans-without-an-outcome-yet) | high | ✅ |
| 3 | [A narrow and undefined target](#3-a-narrow-and-undefined-target) | medium | 📝 |
| 4 | [Older loans come from another lending period](#4-older-loans-come-from-another-lending-period) | high | ✅ |
| 5 | [Finland changed its product](#5-finland-changed-its-product) | high | ⚠️ |
| 6 | [Recent loans outside the training range](#6-recent-loans-outside-the-training-range) | high | ⚠️ |
| 7 | [The riskiest countries are growing](#7-the-riskiest-countries-are-growing) | medium | ❌ |
| 8 | [Inputs are menus, not measurements](#8-inputs-are-menus-not-measurements) | medium | 📝 |
| 9 | [The interest rate is a price, not a risk signal](#9-the-interest-rate-is-a-price-not-a-risk-signal) | medium | ⚠️ |
| 10 | [A rating means different risk in each country](#10-a-rating-means-different-risk-in-each-country) | medium | ❌ |
| 11 | [Groups with almost no loans](#11-groups-with-almost-no-loans) | medium | ⚠️ |
| 12 | [Implausible values](#12-implausible-values) | low | ⚠️ |
| 13 | [Export and dictionary errors](#13-export-and-dictionary-errors) | low | ❌ |
| 14 | [Only granted loans, no borrower ID](#14-only-granted-loans-no-borrower-id) | medium | 📝 |
| 15 | [Defaults are rare](#15-defaults-are-rare) | medium | ✅ |
| 16 | [Little information to predict from](#16-little-information-to-predict-from) | medium | 📝 |

## Decisions

### Agreed

| Date | Decision | Evidence | Issues | Applied |
|---|---|---|---|---|
| 2026-12-19 | Loans without a 12-month outcome stay out of training and testing | [`survival_backtest.md`](../experiments/survival_backtest.md) | 2 | ✅ current pipeline |
| 2026-12-19 | Drop the interest rate and add term bands (C + D) | [`interest_rate_ablation.md`](../experiments/interest_rate_ablation.md), [`feature_variants.md`](../experiments/feature_variants.md), [`eda_train_test_trial.ipynb`](../eda/eda_train_test_trial.ipynb) | 5, 8, 9 | not yet |
| 2026-12-20 | An income below 1 EUR counts as missing: the application gets `INCOME_UNKNOWN` and is referred, instead of an API error | `eda_train_test_trial.ipynb`; `experiments/walk_forward.py` (the 80 zero incomes of late 2023 distort a model trained on few months) | 12 | not yet |
| 2026-12-20 | New rule `THIN_COUNTRY`: refer applications from a country with fewer than 200 training loans | `eda_train_test_trial.ipynb`: changes no decision today, a safeguard | 11 | not yet |
| 2026-12-20 | Loans issued before 1 October 2023, the 2016–2020 cohorts included, stay out of training: they have no rating (100% missing until September 2023) and, before 2022, no income, and they default at 17–37% at rates of 28–47%, against 8% at 18% now. The closed 2016–2020 cohorts are used only to value decisions: their repaid / issued multiple by rate band gives the profit of a good loan and the loss of a default. The open training-window loans cannot give these values yet: their good loans have paid a median of 18 of 60 months | `experiments/older_loans.py`: adding 2009–2022 lowers holdout AP by 0.017 (0.009 with a missing-rating flag), adding 2021–2023 by 0.0035; `experiments/training_window.py`: dropping 2023 Q4 lowers walk-forward AP by 0.006; `experiments/cost_ratio.py`: profit ≈ 400 EUR and loss ≈ 1,150 EUR, below the bounds from loans still paying (≤ 490 and ≤ 1,469). See issue 4 | 2, 4 | ✅ training window; valuation in experiments only |
| 2026-12-20 | Drop `issue_month` from the model: a numeric month extrapolates when the training data covers only part of the year | `experiments/walk_forward.py`: same AP without it under the 12-month gap (0.2081 against 0.2082, 2025 Q2–Q4 pooled); in 2025 Q1 the model with the month predicts 25.3% for 7.8% observed, without it 7.8%; cost thresholds without it (0.20–0.36) sit near the theoretical 0.25 of a 3:1 ratio, with it at 0.09–0.14 | 5 | not yet |
| 2026-12-20 | Report a walk-forward evaluation with a 12-month gap next to the holdout: a live model's newest outcome is a year old, the holdout trains on outcomes unknown when its test loans were issued | `experiments/walk_forward.py`: the holdout is optimistic by 0.011–0.014 AP, and the proposed model's lead over today's is +0.010 with the gap against +0.0035 without; `survival_backtest.py --features current`: 0.011 | 2, 4 | not yet |
| 2026-12-20 | The threshold minimizes 3 × missed defaults + false alarms instead of 5 ×, and reports the EUR result per loan next to it (profit ≈ 400 EUR per good loan approved, loss ≈ 1,150 EUR per default approved) | [`cost_ratio.md`](../experiments/cost_ratio.md): cash flows of the closed 2016–2020 cohorts give 408 EUR per good loan approved and 1,152 EUR per default approved, a ratio of 2.8 (3.2 on 2019–2020 alone, 4.4 with a 3% yearly funding cost); 5:1 comes from the German Credit cost matrix. `experiments/threshold_rules.py`, 2025 Q2–Q4 with the gap: 5:1 rejects 9.2% and earns 21.27M EUR, 3:1 rejects 0.2% and earns 24.94M, the same as the EUR-optimal threshold; with the funding cost 3:1 still earns the most (11.25M against 11.23M) | 15 | not yet |
| 2026-12-20 | Survival training is tested as a challenger after the changes above are applied, not merged with them | `survival_backtest.py --features current`: +0.0070 AP (+0.0046 to +0.0095) over the 12-month-gap model, better in five of six months; it needs event dates from outcome columns and one row per loan-month | 2 | not yet |

### Next

| # | Step | Evidence | Status |
|---|---|---|---|
| 1 | Apply the agreed changes to `ml/` and `app/`: C + D, income below 1 EUR missing, `THIN_COUNTRY`, no `issue_month`, walk-forward report, 3:1 threshold with the EUR result; retrain and let the promotion gate decide | none | not started |
| 2 | Survival model as a challenger to the model of step 1 | `experiments/survival_backtest.py --features current` (+0.0070 AP) | after step 1 |

### Tested and set aside

| Change | Result | Where |
|---|---|---|
| Rating slope per country (E) | +0.0020 holdout AP, all in Latvia; nothing on top of term bands | [`feature_variants.md`](../experiments/feature_variants.md), issue 10 |
| Recency weights (F), income relative to the country (H) | at most +0.0001 | [`feature_variants.md`](../experiments/feature_variants.md) |
| One-hot rating instead of 0–8 | +0.0013 on the whole holdout, 0.0000 on the loans the model decides (the gain is in F, G, HR, which RB-2.0 refers) | `experiments/rating_onehot.py` |
| One-class SVM as the model | CV AP 0.108 against 0.193 | `ml/balancing.py`, [`anomaly-detection-methods.md`](anomaly-detection-methods.md) |
| Contrastive learning | few inputs, labels not scarce, hard to explain | [`anomaly-detection-methods.md`](anomaly-detection-methods.md) |
| `projected_npv_return`, raw or as rate − value (implied loss) | set at payout, no leak; holdout 0.0000 / −0.0011, walk-forward −0.0102 (−0.0125 to −0.0078) / −0.0134. The platform recalibrated it in 2025 Q1–Q2: Finnish AA 60-month loans fell from 0.157 to 0.074 while their default rate stayed flat, so a model trained on the old scale over-predicts (mean 9.6% against 8.0%). The rate put back as a control: +0.0007 (−0.0009 to 0.0022) | `experiments/npv_feature.py`, issue 1 |
| Random 20% of every month as the test set | lets the model learn outcomes not yet known at decision time; walk-forward covers every period instead | Decisions, walk-forward report |

Smaller follow-ups: a missing rating is imputed as AA, the best rating (harmless while the API requires a
rating); arrears in the first months as an early-warning signal for monitoring, which needs monthly snapshots
of the workbook rather than one.

## 1. Columns that record the outcome

21 of the 30 columns describe the loan on the snapshot date: status, payments, balances, arrears, early
repayment. They record what happened after the payout.

**Example.** Among labeled loans issued since October 2023, 0.09% of loans whose `loan_status` is now
`Active` defaulted within 12 months, against 46% of those now `Defaulted`. On their own,
`debt_occured_date_local` separates defaults with ROC-AUC 0.97 and `loan_status_risk` with 0.95. The
11 strongest columns of the workbook are all of this kind; the strongest usable one, the rating, ranks
12th (0.67). For a new application every one of them is empty or zero.

**Effect.** A model using them looks excellent on history and is useless at decision time.

**Status.** ✅ The model reads only the 7 fields known at the payout (`docs/problem.md`).
`projected_npv_return` is left out. The dictionary does not say when it is computed, but the workbook
shows it is set at payout and never updated (`experiments/npv_feature.py`): it exists only from mid-2022,
never filled in for older loans; loans issued in the last week before the snapshot all have it; its spread
among loans of the same month, country, rating, term and rate does not grow with loan age (0.010–0.019 from
2023 Q4 to 2026 Q2); among loans issued November 2025 to June 2026, those now more than 30 days late differ
by only −0.001 from their cell (within-cell AUC 0.53) and early repayments by +0.001 (0.48); within a cell it
ranks 12-month defaults with AUC 0.51–0.57, far from the near 1 of a column that saw the outcome. 93% of its
variance lies between such cells, so it adds little to the fields the model already reads, and the platform
changed its scale in 2025: as a feature it lowers walk-forward AP by 0.010 (Decisions, set aside).

## 2. Loans without an outcome yet

188,117 loans (22%) have a blank target: they were issued from 24 October 2025, less than 12 months
before the snapshot.

**Example.** Loans issued in July 2026 show 0% defaults, not because they are good but because they are
three months old. Loans issued in November 2025, eleven months old, already show 7.2%.

| Issue month | Age | Defaulted so far | Repaid so far |
|---|---|---|---|
| 2025-11 | 11 months | 7.2% | 25.5% |
| 2026-02 | 8 months | 4.8% | 20.2% |
| 2026-05 | 5 months | 1.4% | 17.3% |
| 2026-07 | 3 months | 0% | 12.9% |

**Effect.** Counting them as non-defaults would teach the model that recent loans are safe. Keeping only
those already resolved would keep the fastest defaulters and the fastest repayers, which represent no one.

**Experiment.** [`experiments/survival_backtest.md`](../experiments/survival_backtest.md) follows young
loans month by month, with default and repayment as competing exits. Over six test months it beats the
labeled-only model a live system can train by +0.019 AP (95% interval +0.016 to +0.022). The same backtest
shows that the current holdout, which trains on outcomes not yet known when the test loans were issued, is
optimistic by about 0.02 AP.

**Status.** ✅ Excluded from training and testing today; survival training and a 12-month gap in the
evaluation are tested, not yet applied. They remain useful as the closest picture of what the API receives
(issues 6 and 7) and as real traffic to replay through the API.

## 3. A narrow and undefined target

`has_default_within_12_months` counts only defaults in the first 12 months on book, and the dictionary does
not define a default.

**Example.** 23,654 loans issued since October 2023 are `Defaulted` today yet carry the label 0: they
defaulted after month 12. A 60-month loan is judged on its first fifth. No loan defaults before its fourth
month (loans issued in July 2026: 0%; June 2026: 0.45%), which fits a definition of about 90 days past due.
This is a hypothesis to check with `days_past_due_principal`.

**Effect.** The model predicts early default only, not lifetime default or loss in EUR.

**Why early default is the case that matters.** A default in the first 12 months is the costliest one: the
borrower has paid only a few instalments. In the closed 2016–2020 cohorts:

| Outcome | Loans | Repaid / issued |
|---|---|---|
| Default within 12 months (label 1) | 38,561 | 0.46: about 54% of the money lost |
| Label 0, default first missed in months 13–24 | 4,881 | 0.65 (median) |
| Label 0, months 25–36 | 2,640 | 0.95 (median) |
| Label 0, months 37–48 | 1,869 | 1.19 (median) |
| Label 0, after month 48 | 3,110 | 1.44 (median): 91% of them still earned money |
| Label 0, all later defaults | 14,546 | 0.94 overall; 42% earned money |
| Label 0, repaid | 77,625 | 1.33 |

The first 12 months hold 73% of all defaults (38,561 of 53,107) and the heaviest losses. Month 12 is not a
break-even point: a 2,000 EUR loan at 18% gets the amount lent back after about 11 payments over 12 months,
28 over 36 months, 39 over 60 months and 48 over 84 months, before recoveries. A late default can still earn
money, because by then the borrower has paid back most of the loan with its interest.

Also, 1,945 loans of these cohorts first missed a payment within 12 months but were declared in default
later, so they carry the label 0 although they lost like label 1 (repaid / issued 0.46): the label follows
the declaration date, not the first missed payment.

**Status.** 📝 Stated in `docs/problem.md`; the 90-day reading is to be checked.

## 4. Older loans come from another lending period

**Example.**

| Before October 2023 | Evidence |
|---|---|
| Default rates far higher | 37% for loans issued in 2017, 8% in 2024 and 2025 |
| Income not recorded | missing for every loan before 2022 |
| Rating not recorded | missing for most loans before October 2023 |
| Other products | 2,890 loans priced above 100% a year (2016–2018, median 150%); 644 one-month loans (2009–2015) |

**Effect.** Mixing periods would teach the model rules that no longer hold. Leaving them out drops 52% of
the labeled loans (340,873 of 655,638).

**Experiment.** `experiments/older_loans.py` trains the proposed model (no rate, term bands, income below
1 EUR missing, no `issue_month`) on wider windows and scores the same loans: the `ml/` holdout (24 June to
23 October 2025) and a walk-forward over 2025 Q2 to Q4 with a 12-month gap. Difference in AP against the
window from 1 October 2023, with a 95% paired bootstrap interval:

| Training loans | Loans | Holdout | Walk-forward, pooled |
|---|---|---|---|
| From October 2023 (current) | 251,812 | 0.2187 | 0.2081 |
| All years from 2009, a missing rating imputed as AA | 592,685 | −0.0166 (−0.0202 to −0.0132) | −0.0143 (−0.0189 to −0.0097) |
| All years, with a missing-rating flag | 592,685 | −0.0089 (−0.0116 to −0.0063) | −0.0117 (−0.0159 to −0.0075) |
| From 2021, with a missing-rating flag | 426,109 | −0.0035 (−0.0046 to −0.0025) | +0.0026 (+0.0001 to +0.0051) |

Older loans help only while the current window is short. From 2021 with the flag gains +0.009 when the gap
model has 6 months of current loans (2025 Q2), +0.003 with 9 months, and loses 0.004 with 12 months and
0.0035 with the 21 months of the holdout, the length the live model trains on. All years lose everywhere.

The reverse test, `experiments/training_window.py`, starts the window on 1 January 2024 instead. Dropping
those three months (22,595 loans with a rating, an income and an 8.7% default rate) costs 0.0006 holdout AP
(−0.0009 to −0.0003) and 0.0058 in the walk-forward (−0.0076 to −0.0041), most of it in 2025 Q2, where the
gap model loses half its training loans. Dropping the 84 loans without an income of at least 1 EUR or a
rating, instead of imputing them, changes nothing (0.0000 holdout, −0.0002 walk-forward).

**Status.** ✅ Training uses loans issued from 1 October 2023 (`ml/config.py`, `START`): neither an earlier
nor a later start does better. Older loans could matter only for a retraining with a few months of current
data, for instance after a product change.

## 5. Finland changed its product

Finland holds two thirds of the loans. Its loan terms and prices changed while the model's training data
was being collected.

**Example.** A typical Finnish loan in 2024 ran 60 months at 18.77%. A typical one in 2026 runs 78 months
or more at 17.48%.

| Quarter | 60-month term | Term of 78+ months | Rate 18.77% | Rate 17.48% |
|---|---|---|---|---|
| 2024 Q3 | 71% | 2% | 78% | 0% |
| 2025 Q2 | 3% | 57% | 0% | 0% |
| 2026 Q2 | 3% | 56% | 0% | 99.7% |

**Effect.** The duration and the rate partly identify the period a loan was issued in. The higher default
rate of 60-month loans (10.2% against 4–7% for other terms) may belong to Finland in 2024 rather than to the
term. Population stability between training and recent loans is very low for duration (PSI 1.09) and rate
(PSI 3.12).

**Experiments.** Three experiments address it. Dropping the rate removes the price points that changed
([`interest_rate_ablation.md`](../experiments/interest_rate_ablation.md)). Term bands let the model treat
60 months apart, +0.0024 holdout AP ([`feature_variants.md`](../experiments/feature_variants.md)). A
survival model learns from loans younger than 12 months; its gain is largest from April to July 2025,
during the change ([`survival_backtest.md`](../experiments/survival_backtest.md)).

**Status.** ⚠️ Rate removal and term bands agreed, not yet applied; survival training open. The band
coefficients still describe the menu of the training period, so daily retraining remains needed.

## 6. Recent loans outside the training range

**Example.** 19.5% of recent loans (6.5% of holdout loans) have at least one input outside the range of
the training loans (1 October 2023 to 24 June 2025). A closer look shows that most of them are handled or
harmless:

| Input | Training range | Recent loans outside | What it is | Handled by |
|---|---|---|---|---|
| Duration | 3–120 months | 13,923 (7.4%): 121–180 months, sold since April 2026 | new long-term product | ✅ `LONG_TERM_LOAN` refers them |
| Amount, high | up to 15,000 EUR | 1,651 (0.9%), up to 30,000 EUR | higher loan limit | ✅ `HIGH_LOAN_AMOUNT` (above 10,000) refers them |
| Amount, low | from 102 EUR | 14,864 (7.9%), almost all exactly 100 EUR in Finland | a new product | no rule needed, see below |
| Interest rate | 4.5%–33.65% | 8,270 (4.4%), up to 48% | price rises in Estonia and Latvia | ✅ no longer an input once the rate is dropped (issue 9) |

The 100 EUR loans started in the holdout period, about 1,300 a month. 3,952 of them have an outcome:
5.2% defaulted, against 8.3% for all holdout loans. Recent ones behave like other Finnish loans of the
same age: 1.77% against 1.76% defaulted at 4–8 months, 4.2% against 5.1% at 8–12 months. A model
retrained on all labeled loans, holdout included, has seen them. Their terms vary from 12 to 180 months,
which suggests a credit line with a first draw of 100 EUR; to be confirmed with the data provider.

**Effect.** Without the rules, about one recent score in five would be an extrapolation. With them, the
model scores only applications it has seen the like of, except the thin groups of issue 11.

**Status.** ⚠️ Handled once the rate leaves the model (agreed, not yet applied); no range rule is
needed. A one-class guard against unusual
combinations of in-range fields stays an option, not a need; see
[`anomaly-detection-methods.md`](anomaly-detection-methods.md).

## 7. The riskiest countries are growing

**Example.** Denmark, where 38% of training loans defaulted, grows from 0.27% of training loans to 2.5% of
the holdout and 5.0% of recent loans. Latvia (30% default) grows from 2.1% to 3.4%.

**Effect.** The live default rate may be above the 8% the model was calibrated on, and the model knows
Denmark from 692 loans.

**Status.** ❌ Candidate: a country mix panel and alert in Grafana, its expected range forecast rather
than fixed (see [`anomaly-detection-methods.md`](anomaly-detection-methods.md)); retraining as new months
mature.

## 8. Inputs are menus, not measurements

**Example.** Five terms cover 81% of training loans (60 months alone 49%), five rates cover 68% (18.77%
alone 24%) and five amounts cover 33%. The popular amounts sit about 3.5% above round figures: 500 → 518,
1,000 → 1,036, 200 → 207. This suggests a fee added to the requested amount, to be confirmed with the data
provider. Income is the only continuous input (120,809 distinct values).

**Effect.** Amount and duration relate to default in steps, not smoothly: default peaks at 3,420–4,249 EUR
(11.0%) and drops above it (7.8%). A rule such as "refer above 10,000 EUR" is not supported by risk: those
loans default at 7.3%, below the 8.1% average.

**Experiment.** [`experiments/feature_variants.md`](../experiments/feature_variants.md) encodes the term in
bands, with exactly 60 months as its own band. Logistic holdout AP rises from 0.2158 to 0.2182 (difference
+0.0024, 95% interval +0.0010 to +0.0038) and CV AP rises in all five folds.

**Status.** 📝 Documented. Term bands tested, not yet applied.

## 9. The interest rate is a price, not a risk signal

**Example.** A Finnish AA loan and a Finnish F loan are both priced at about 18%. The rate depends on the
country and the period: about 10.5% in the Netherlands, 18% in Finland, 30.9% in Latvia, whatever the
rating. Only Estonia prices by rating (20.0% for AA up to 31.5% for G).

**Effect.** The rate adds almost nothing to the model (permutation importance near 0), and it ties the model
to price points that no longer exist (issue 5).

**Experiment.** [`experiments/interest_rate_ablation.md`](../experiments/interest_rate_ablation.md) trains
the model without the rate on the same split. Holdout AP of the Logistic champion goes from 0.2154 to
0.2158 (difference +0.0004, 95% interval −0.0002 to +0.0011); XGBoost goes from 0.2176 to 0.2203. No
country loses.

**Status.** ⚠️ Tested, not yet applied: drop the rate from the model features and compute the payment as
amount / term, keeping the field in the API request. `docs/problem.md` still says the rate follows the
rating; that sentence is wrong.

## 10. A rating means different risk in each country

**Example.** Default rate of training loans:

| | AA | C | F |
|---|---|---|---|
| Finland | 2.6% | 9.7% | 19.5% |
| Netherlands | 2.6% | 4.9% | 9.2% |
| Latvia | 21.9% | 26.1% | 30.7% |

A Latvian AA loan is riskier than a Finnish F loan.

**Effect.** The selected logistic regression adds the effects of country and rating; it cannot express
that a rating is worth less in Latvia.

**Experiment.** [`experiments/feature_variants.md`](../experiments/feature_variants.md) adds a rating slope
per country. Holdout AP rises by +0.0020 (95% interval +0.0001 to +0.0041), all of it in Latvia, while
Denmark and the Netherlands lose; on top of term bands it adds nothing. XGBoost, which can combine country
and rating, does not gain from it either.

**Status.** ❌ Open. The interaction is weak evidence with today's data; re-test as Latvian and Danish loans
grow (issue 7).

## 11. Groups with almost no loans

**Example.** Training loans: Lithuania 1, Spain 15, rating `HR` 12 (no default; 95% interval 0–24%),
unknown rating 3. Among recent applications, Lithuania sends 37 and Spain none. Denmark, with 683 training
loans, sends 9,406 and is no longer thin.

**Effect.** The API accepts these values, but their estimates rest on almost nothing: the model's view of
Lithuania comes from one loan.

**Status.** ⚠️ `HR` is referred by `HIGH_RISK_RATING`. Decided on 2026-12-20, not yet applied: a new rule
`THIN_COUNTRY` refers applications from a country with fewer than 200 training loans, counted from the
model's training data and stored in its bundle. With 200 loans and a default rate near 8%, the 95%
interval of a country's rate is about ±4 points. Today it would refer Lithuania and Spain, about 37
applications a year (0.02%).

## 12. Implausible values

**Example.** Training-window loans: 82 with an income of 0, 156 with an income above 20,000 EUR a month
(maximum 177,872), 3 below 50 EUR. Outside the training window, 23 loans issued in August 2026 (20 in Latvia,
3 in Lithuania) have a `projected_npv_return` below −0.5, most near −1, a total loss, at ordinary rates.

Among recent applications, 269 (0.14%) have an income of 0, although the platform granted them, and 32
an income above 20,000 EUR.

**Effect.** An income of 0 is accepted in training but rejected by the API (`MIN_INCOME = 1` in
`app/service.py`): those 269 applications would get an HTTP 422 error instead of a decision. In training,
the 80 loans with an income of 0 defaulted at 11.3%, against 8.1%: a 0 means "not declared" rather than
no income. No training-window loan lacks an income, so the model has never learnt the missing case.
Extreme incomes stretch every income chart.

**Status.** ⚠️ Logs soften the extremes. Decided on 2026-12-20, not yet applied: an income below 1 counts
as missing, both in `clean()` of `ml/` and in the API's input check. Such an application gets
`INCOME_UNKNOWN` and is referred to a person, as one without an income already is.

## 13. Export and dictionary errors

**Example.** Four date columns mix dates with Excel serial numbers: `early_repaid_at` holds 16,340 values
such as `46301.75`, which stands for 6 October 2026 18:00. The same holds for
`loan_last_recorded_action_date_local`, `next_payment_date_local` and `debt_occured_date_local`. The
dictionary spells `principal_debt` as `principal_dept`.

**Effect.** None on the model, which uses neither. Any analysis of these columns must convert the serial
numbers first, and the mixed column cannot be saved to Parquet as is.

**Status.** ❌ To be converted in the EDA loader; to be reported to the data provider.

## 14. Only granted loans, no borrower ID

**Example.** An application the platform turned down never appears in the workbook. A borrower with three
loans appears as three unrelated rows.

**Effect.** The model has not seen applicants unlike past borrowers, so its probabilities for them are
untested (selection bias). Loans of one borrower cannot be kept on the same side of a split.

**Status.** 📝 Documented in `docs/problem.md`; no reject inference is done.

## 15. Defaults are rare

**Example.** 8.1% of training loans and 8.3% of holdout loans default. Approving everyone is 92% accurate
and catches no default.

**Effect.** Accuracy cannot rank models.

**Status.** ✅ Models are ranked by average precision; the threshold minimizes 5 × missed defaults + false
alarms. Decided on 2026-12-20, applied by #35 (open): 3 × instead of 5 ×, as measured from cash flows, with the EUR
result per loan reported next to it. The calculation is in [`cost_ratio.md`](../experiments/cost_ratio.md).

## 16. Little information to predict from

**Example.** No input correlates with default above 0.10. The best single input, the rating, reaches
ROC-AUC 0.67; the model reaches 0.71–0.73 and AP 0.21, against 0.08 for a constant score.

**Effect.** The ceiling comes from the data more than from the model. More gain will come from using the 7
fields better (issues 5, 9, 10) than from a more complex algorithm.

**Status.** 📝 Documented.
