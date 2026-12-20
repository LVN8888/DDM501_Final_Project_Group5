# What does a missed default cost against a wrongly rejected good loan?

**Answer: about 3 to 1, not 5 to 1.** On the cash flows of closed investor loans, approving a loan that
defaults within 12 months loses about 1,150 EUR, and approving a good loan earns about 410 EUR: a ratio of
2.8. The cost threshold of `ml/` therefore minimizes 3 × missed defaults + false alarms (`COST_RATIO = 3` in
`ml/config.py`).

It is the evidence for the threshold decision in [`docs/data-issues.md`](../docs/data-issues.md) (Decisions, issue 15).

## Where 5:1 came from

The project started on the German Credit data (UCI Statlog, 1994), whose cost matrix states that accepting a
bad customer costs 5 and rejecting a good one costs 1. The ratio stayed when the project moved to the
investor loans, without being measured on them.

## Method

### 1. Cash multiple of closed loans

Loans issued from 2016 to 2020 are almost all closed at the snapshot (2026-10-22). For each, the cash
multiple is

> multiple = `repaid_amount_total` / `issued_amount`

so 1.20 means the investor got back 120 EUR for 100 lent, and 0.45 means 45 EUR. The multiple is averaged
(sum repaid / sum issued) by interest-rate band and by 12-month outcome, over 138,123 loans:

| Rate band | Good loans | Their multiple | Defaults | Their multiple |
|---|---|---|---|---|
| ≤ 10% | 5,154 | 1.10 | 566 | 0.42 |
| 10–14% | 10,182 | 1.20 | 1,373 | 0.48 |
| 14–18% | 11,493 | 1.24 | 1,768 | 0.45 |
| 18–22% | 18,049 | 1.20 | 4,624 | 0.41 |
| 22–26% | 9,586 | 1.32 | 2,186 | 0.44 |
| 26–30% | 8,858 | 1.36 | 2,645 | 0.45 |
| 30–40% | 22,149 | 1.42 | 7,896 | 0.49 |
| 40–60% | 11,916 | 1.40 | 12,873 | 0.47 |
| > 60% | 2,175 | 1.52 | 4,630 | 0.37 |

A defaulted loan is not a total loss: the borrower repaid 37–49% of the amount before defaulting, through
instalments and recoveries. A "good" loan is good on the 12-month target; its multiple already includes the
loans that defaulted after month 12.

### 2. Value of each decision on today's loans

The 2016–2020 rates (28–47% on average) are higher than today's (18%), so the multiples are not averaged
directly: each training loan (251,812 loans from October 2023) takes the multiple of its own rate band.

> profit of approving a good loan = amount × (good multiple of its band − 1)
>
> loss of approving a default = amount × (1 − default multiple of its band)

Averaged over the training loans:

| | Value |
|---|---|
| Profit per good loan approved | **408 EUR** (231,438 loans) |
| Loss per default approved | **1,152 EUR** (20,374 loans) |
| Ratio loss / profit | **2.8** |

### 3. How stable the ratio is

| Variant | Profit | Loss | Ratio |
|---|---|---|---|
| Closed cohorts 2016–2020 (above) | 408 | 1,152 | 2.8 |
| Only 2019–2020, the cohorts closest to today | 365 | 1,172 | 3.2 |
| With a funding cost of 3% a year (below) | 266 | 1,183 | 4.4 |
| Finland | 378 | 1,225 | 3.2 |
| Netherlands | 393 | 1,303 | 3.3 |
| Estonia | 550 | 1,142 | 2.1 |
| Latvia | 333 | 504 | 1.5 |

The funding cost charges 3% a year on the money lent: on a good loan, half the amount on average over its
term (amount × term / 24 × 3%); on a default, the amount for about half a year (1.5% of it). No variant reaches 5.
3:1 sits in the middle of the plain estimates; the funding cost would push it towards 4, and the team has not
agreed on one.

## From the ratio to the threshold

Approving a loan whose default probability is p is worth, on average,

> (1 − p) × profit − p × loss

which is positive while p < profit / (profit + loss) = 1 / (1 + ratio).

| Ratio | Reject from a probability of |
|---|---|
| 5:1 | 1/6 ≈ 17% |
| 3:1 | 1/4 = 25% |
| measured (408 and 1,152) | 408 / 1,560 ≈ 26% |

**Example.** A loan with a 20% default probability is worth 0.8 × 408 − 0.2 × 1,152 = 326 − 230 = **+96 EUR**
on average. 5:1 rejects it; 3:1 approves it.

The calibrated threshold chosen on validation is lower than these figures (0.21 in the real-data run of
#35), because the calibrated probabilities near the cut are not exact; the rule "minimize 3 × FN + FP on the
last validation fold" finds it.

## Result of each rule

`experiments/threshold_rules.py`, model C + D without `issue_month`, 2025 Q2 to Q4 with a 12-month gap
(101,670 loans), rules RB-2.0 applied first (8.6% referred):

| Threshold rule | Model rejects | EUR result | With funding cost |
|---|---|---|---|
| 5:1 | 9.2% | 21.27M | 10.35M |
| **3:1** | 0.2% | **24.94M** | **11.25M** |
| Highest EUR result | 0.1% | 24.94M | 11.24M |
| Highest EUR result with funding cost | 2.9% | 24.36M | 11.23M |

5:1 rejects many loans that would have paid and earns 3.7M EUR (15%) less. 3:1 matches the threshold that
maximizes the EUR result directly, with and without the funding cost. At that threshold the model rejects
few loans: the rules already refer the riskiest ones, and the model's value is in ranking.

In the real-data run of `ml.run` (#35), the 3:1 threshold is 0.21: the model flags 5.3% of the holdout,
31.6% of which default, and the holdout earns 17.40M EUR against 17.10M by approving everyone.

## What the code uses

- `ml/config.py`: `COST_RATIO = 3`, `PROFIT_PER_GOOD_EUR = 400`, `LOSS_PER_DEFAULT_EUR = 1150`.
- The cost `3 × FN + FP` picks `cost_threshold` (`ml/tuning.py`), which the API serves; the promotion gate
  compares champion and challenger on it (`pipeline/compare.py`).
- The EUR result, 400 × good loans approved − 1,150 × defaults approved, is reported next to the cost in
  `evaluation.csv`, MLflow (`holdout_eur`) and the promotion PR.

## Limits

- The multiples come from 2016–2020 loans at another rate level; matching by rate band assumes a loan at a
  given rate pays back the same today. The 2019–2020 variant (3.2) suggests this holds roughly.
- 10–12% of the good loans in the bands under 18%, and 7–8% from 18% to 30%, were still active at the
  snapshot, so their final multiple is slightly higher: the profit, and so the ratio, is slightly understated.
- Recoveries after a default count up to the snapshot only.
- One profit and one loss for every loan: the ratio differs by country (1.5 in Latvia, 3.3 in the
  Netherlands) and by amount. A threshold per country or a loan-level EUR value is possible later.
- Taxes, platform fees and the investor's other uses of the money are not modelled.

## Reproduce

From the repository root, with the workbook at `data/loan_dataset_investor.xlsx`:

```powershell
python -X utf8 -m experiments.cost_ratio       # reports/experiments/cost_ratio/
python -X utf8 -m experiments.threshold_rules  # reports/experiments/threshold_rules/
```

`cash_multiples.csv` holds the multiples by rate band, `ratios.csv` the profit, loss and ratio by country,
`threshold_rules/pooled.csv` the rules compared above.
