# Can loans without an outcome yet improve the investor model?

**Answer: yes.** A survival model that also learns from loans younger than 12 months beats the model a live
system can actually train, labeled loans only, by +0.019 average precision (95% interval +0.016 to
+0.022) over six test months. It recovers most of the advantage that the current holdout enjoys without
having it in reality.

The backtest also shows that **the current holdout is optimistic by about 0.02 AP**: it trains on loans
whose outcome was not yet known on the day the test loans were issued.

This is issue 2 of [`docs/data-issues.md`](../docs/data-issues.md). Features are C + D of
[`feature_variants.md`](feature_variants.md): no interest rate, term bands.

## What the blank target hides

The 188,117 loans without a target (22%) were all issued from 24 October 2025 and are at most 11.9 months
old at the snapshot. A blank target means "12 months not yet passed", not "nothing known".

| Finding | Evidence |
|---|---|
| A default before month 12 is a known positive | Among labeled loans, a default before month 12 carries target 1 in 19,131 of 19,134 cases. 5,220 unlabeled loans have already defaulted, on average in month 6.9 |
| A repayment within 12 months is a known negative | Labeled loans repaid within 12 months carry target 1 in 0.01% of 76,044 cases. 33,021 unlabeled loans are repaid, 32,001 with a repayment date |
| Being late is not defaulting | 14,022 unlabeled loans are active and past due. Default is declared about 90 days after the first missed payment (median lag 106 days among defaulted loans) |
| The loan status changes over time | 5,058 loans with target 1 are now repaid. A past situation must be rebuilt from event dates, not from today's `loan_status` |
| Keeping only resolved young loans is biased | Among loans issued in the 12 months before a test month, those already resolved defaulted at 13.7–15.7%, against about 8% for all loans. A default shows within months, while most good loans are still running |

So repayment is a competing exit: a repaid loan can no longer default. Treating it as censored would
assume it still could, and overstate risk.

## Approaches

For each test month M from April to September 2025, every approach trains only on what was known on the
first day of M and scores the loans issued during M against their real 12-month outcome.

| Approach | Training loans | What it represents |
|---|---|---|
| 1 labeled, 12-month gap | loans issued at least 12 months before M, with their outcome | what a live model has: the newest outcome is a year old |
| 2 labeled, no gap | all loans issued before M, with their final outcome | the current holdout split; uses outcomes that were not known at M |
| 3 survival | all loans issued before M, followed month by month up to M | the proposal |
| 4 shortcut | approach 1 plus the younger loans already resolved at M (defaulted → 1, repaid → 0) | the biased short cut |

**Example.** For M = July 2025, a loan issued in March 2025 enters approach 3 as follows:

| What happened by 1 July 2025 | Rows in approach 3 |
|---|---|
| defaulted in its 3rd month | months 1–2 running, month 3 default |
| repaid in its 2nd month | month 1 running, month 2 repaid |
| still running | months 1–3 running; nothing is assumed after |

In approach 1 that loan does not exist; in approach 2 it carries its final outcome, known only in 2026.

**Survival model.** One row per loan and month of age up to 12, with three outcomes: still running,
default or repaid. A multinomial logistic regression uses the C + D features plus the month of age. The
12-month default probability adds, over the 12 months, the chance of still running at the start of the
month times the chance of defaulting in it.

**Event dates.**

- Default date: first missed payment (`debt_occured_date_local`) plus 90 days. This covers 23,459 of the
  24,668 defaults of the period; the others get the median default month.
- Repayment date: `early_repaid_at`, or the last recorded action of a repaid loan without one.
- These columns only build the outcome; they are never features.

The backtest only uses loans issued from 1 October 2023 to 30 September 2025, all of which have a target.
The young unlabeled loans of the snapshot are imitated, month by month, by loans that were young at M.

All approaches use a plain logistic regression without calibration. Results are pooled over 90,685 test
loans (7.98% default). Differences come from a paired bootstrap of 1,000 resamples.

## Results

| Approach | AP | ROC-AUC | Brier | Mean prediction (actual 7.98%) |
|---|---|---|---|---|
| 1 labeled, 12-month gap | 0.1969 | 0.6857 | 0.0699 | 6.02% |
| 2 labeled, no gap | 0.2194 | 0.7274 | 0.0685 | 7.45% |
| 3 survival | 0.2158 | 0.7261 | 0.0688 | 6.92% |
| 4 shortcut | 0.2068 | 0.7187 | 0.0695 | 8.17% |

| Comparison | AP difference (95% interval) |
|---|---|
| 3 survival vs 1 labeled, 12-month gap | +0.0189 (+0.0156 to +0.0223) |
| 3 survival vs 2 labeled, no gap | −0.0036 (−0.0055 to −0.0017) |
| 2 labeled, no gap vs 1 labeled, 12-month gap | +0.0225 (+0.0187 to +0.0267) |
| 4 shortcut vs 1 labeled, 12-month gap | +0.0098 (+0.0066 to +0.0130) |

AP by test month:

| Month | Loans | Default rate | 1 gap | 2 no gap | 3 survival | 4 shortcut |
|---|---|---|---|---|---|---|
| 2025-04 | 11,011 | 6.0% | 0.1355 | 0.1632 | 0.1548 | 0.1386 |
| 2025-05 | 15,406 | 8.3% | 0.1986 | 0.2359 | 0.2345 | 0.2258 |
| 2025-06 | 15,394 | 8.2% | 0.2085 | 0.2470 | 0.2440 | 0.2354 |
| 2025-07 | 17,109 | 8.3% | 0.1960 | 0.2234 | 0.2208 | 0.2081 |
| 2025-08 | 16,130 | 8.1% | 0.2089 | 0.2160 | 0.2145 | 0.2149 |
| 2025-09 | 15,635 | 8.5% | 0.2144 | 0.2153 | 0.2144 | 0.2130 |

Training data per test month:

| Month | Labeled loans (approach 1) | Their defaults | Loans of the last 12 months | Defaults seen among them | Repaid among them | Still running | Loan-months in approach 3 |
|---|---|---|---|---|---|---|---|
| 2025-04 | 44,699 | 3,785 | 168,396 | 4,519 | 26,053 | 137,824 | 1,224,935 |
| 2025-05 | 53,140 | 4,499 | 170,966 | 4,934 | 27,237 | 138,795 | 1,362,477 |
| 2025-06 | 64,119 | 5,401 | 175,393 | 5,255 | 28,153 | 141,985 | 1,506,528 |
| 2025-07 | 78,365 | 6,659 | 176,541 | 5,214 | 27,978 | 143,349 | 1,648,513 |
| 2025-08 | 97,227 | 8,225 | 174,788 | 4,810 | 26,526 | 143,452 | 1,797,123 |
| 2025-09 | 112,906 | 9,688 | 175,239 | 4,270 | 26,865 | 144,104 | 1,945,676 |

## Reading

1. **Survival is clearly better than what a live model can train.** +0.019 AP over approach 1, interval
   well above zero, and better in five of six months. It closes 84% of the gap between approach 1 and
   approach 2 (0.0189 of 0.0225) without using any outcome unknown at M.
2. **The current holdout is optimistic.** Approach 2 is how `ml/` splits today: it trains on loans whose
   outcome only becomes known after the test loans were issued. It scores 0.0225 AP above what a model
   built at that time could reach. A model in production always has this 12-month gap, so the holdout AP
   of 0.215–0.22 overstates live performance; about 0.197 is the realistic figure for these months.
   Comparisons between variants in the other experiments stay valid, because every variant had the same
   advantage.
3. **The gain depends on how much changed in the last year.** It is large from April to July 2025 (+0.019
   to +0.036) and small in August and September (+0.006 and 0.000). Learning from young loans helps most
   when the newest labeled loans are least like the applicants, as during Finland's product change
   (issue 5).
4. **The short cut helps half as much and leans upward.** Adding only the resolved young loans gains
   +0.010 AP, but those loans default at about 15%; its mean prediction, 8.2%, is the highest of the four
   and rises above approach 1's by 2.2 points. Survival keeps the running loans and needs no such
   correction.
5. **Levels are not calibrated.** All four approaches skip the sigmoid calibration of `ml/`, so the mean
   predictions only show direction. Approach 1 predicts 6.0% for 8.0% observed: the year-old labeled loans
   understate today's risk. Survival is closer (6.9%) but still low, possibly because default dates are
   approximate.

**Limits.**

- Default dates are approximate: first missed payment plus 90 days, and the median default month for 5%
  of defaults.
- Months of age count 30.44 days.
- To keep the data small, the survival fit keeps 25% of the "still running" loan-months, each weighted 4.
- The model assumes each feature affects the monthly risk equally at every age.
- Six test months, one model family (logistic regression), no calibration and no threshold. Cost is not
  compared.
- The RB-2.0 rules are not applied.

## Rerun with the current features

Features: C + D with an income below 1 EUR counted as missing and without `issue_month`, the set
[`docs/data-issues.md`](../docs/data-issues.md) settles before step 5. Same test months, loans and method.

| Approach | AP | ROC-AUC | Brier | Mean prediction (actual 7.98%) | AP with earlier features |
|---|---|---|---|---|---|
| 1 labeled, 12-month gap | 0.2087 | 0.7150 | 0.0690 | 6.87% | 0.1969 |
| 2 labeled, no gap | 0.2198 | 0.7287 | 0.0685 | 7.47% | 0.2194 |
| 3 survival | 0.2157 | 0.7237 | 0.0687 | 7.09% | 0.2158 |
| 4 shortcut | 0.2093 | 0.7230 | 0.0692 | 8.07% | 0.2068 |

| Comparison | AP difference (95% interval) | With earlier features |
|---|---|---|
| 3 survival vs 1 labeled, 12-month gap | +0.0070 (+0.0046 to +0.0095) | +0.0189 |
| 3 survival vs 2 labeled, no gap | −0.0041 (−0.0063 to −0.0020) | −0.0036 |
| 2 labeled, no gap vs 1 labeled, 12-month gap | +0.0111 (+0.0075 to +0.0147) | +0.0225 |
| 4 shortcut vs 1 labeled, 12-month gap | +0.0005 (−0.0027 to +0.0037) | +0.0098 |

AP by test month, survival minus approach 1: April −0.0009, May +0.0100, June +0.0187, July +0.0079,
August +0.0039, September +0.0026.

**Reading.**

1. Dropping `issue_month` lifts the 12-month-gap model by 0.012 AP; survival and the no-gap model do not
   move. Two thirds of the earlier survival gain made up for the month's extrapolation: a model trained on
   loans at least a year old has seen fewer months of the calendar near the test month.
2. Survival still beats the model a live system can train: +0.007 AP, interval above zero, better in five of
   six months, most during Finland's product change (May to July). It closes 63% of the gap to the
   no-gap model (0.0070 of 0.0111), against 84% before.
3. The holdout optimism is now 0.011 AP, as `experiments/walk_forward.py` measured.
4. The short cut no longer helps.
5. Survival predicts 7.1% for 8.0% observed, against 6.9% for approach 1, and has the lower Brier score.

## Decision

Proposed, not yet applied to `ml/`:

- **Evaluate with a 12-month gap.** Train on loans whose outcome was known at the start of the test
  period. This changes the reported figures of every model, and the champion must be re-scored the same
  way before the promotion gate compares it with a challenger.
- **Train the survival model** on all loans issued from the start of the window, unlabeled ones included,
  with default and repayment as competing exits. The API keeps returning a 12-month default probability,
  so its contract does not change.
- Never use the outcome columns (`debt_occured_date_local`, `months_in_default`, `early_repaid_at`,
  `loan_status`) as features. Add a test for it.
- Keep the short cut out.

## Reproduce

From the repository root, with the workbook at `data/loan_dataset_investor.xlsx`:

```powershell
python -X utf8 -m experiments.survival_backtest                     # earlier features
python -X utf8 -m experiments.survival_backtest --features current  # reports/experiments/survival_current/
```

Tables go to `reports/experiments/survival/` (`pooled.csv`, `monthly_ap.csv`, `bootstrap.csv`,
`sizes.csv`, `timing.csv`). The run takes about 10 minutes, on the versions listed in
[`interest_rate_ablation.md`](interest_rate_ablation.md#reproduce).
