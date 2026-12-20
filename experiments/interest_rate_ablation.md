# Does the investor model need the interest rate?

**Answer: no.** Dropping the rate leaves average precision unchanged for Logistic and slightly higher for
XGBoost. It also removes the input that drifts most and that new prices push outside the training range.
This is issue 9 of [`docs/data-issues.md`](../docs/data-issues.md).

## Why test it

- The rate is a price, set by country and period, not a measure of the borrower. Finnish AA and F loans
  are both priced at about 18%. The Netherlands is about 10.5% and Latvia 30.9%, whatever the rating. Only
  Estonia prices by rating.
- It has the largest drift between training and holdout loans of the seven inputs (PSI 3.1), because
  Finland moved from 18.77% to 17.48% (issue 5).
- 8,270 recent loans (4.4%) have a rate above the training maximum of 33.65%: 5,409 in Estonia, 2,860 in
  Latvia, from 2026 Q1. Most are just above it (median 34.3%, maximum 48.0%). Keeping the rate would need
  a rule for them.

## Setup

The rate enters the model twice: as the `initial_interest_rate` column and inside `payment_to_income`, the
annuity payment divided by income. Three feature sets:

| Variant | Rate column | `payment_to_income` |
|---|---|---|
| A current | yes | annuity at the loan's rate |
| B no rate column | no | annuity at the loan's rate |
| C no rate at all | no | amount / term |

Everything else is the `ml/` pipeline:

- Loans issued from 1 October 2023 with an outcome, split by issue date. Train 251,812 loans
  (8.09% default), holdout 62,953 loans (24 June to 23 October 2025, 8.28% default).
- Five `TimeSeriesSplit` folds on the training loans.
- Sigmoid calibration on folds 1–4 and the cost threshold (5 × missed defaults + false alarms) on fold 5.
- Logistic regression (the champion) and XGBoost with the settings of `ml/model_build.py`.
- Holdout differences against A come from a paired bootstrap: 1,000 resamples of the holdout loans, the
  same resamples for every variant.

The figures compare variants with each other. They are not comparable with `models/investor/manifest.json`,
whose champion was trained on data v1 with a holdout of 47,903 loans.

The model decides every holdout loan here; the RB-2.0 rules that refer some loans to a person before the
model decides are not applied. AP and ROC-AUC compare the variants' ranking; cost, recall and precision
are not those of the live system.

## Results

| Model | Variant | CV AP (SD) | Holdout AP | Holdout ROC-AUC | Threshold | Recall | Precision | Cost |
|---|---|---|---|---|---|---|---|---|
| Logistic | A current | 0.1933 (0.0135) | 0.2154 | 0.7130 | 0.20 | 23.1% | 29.8% | 22,876 |
| Logistic | B no rate column | 0.1934 (0.0132) | 0.2159 | 0.7135 | 0.19 | 25.8% | 28.8% | 22,667 |
| Logistic | C no rate at all | 0.1935 (0.0132) | 0.2158 | 0.7135 | 0.19 | 25.7% | 28.6% | 22,702 |
| XGBoost | A current | 0.1977 (0.0151) | 0.2176 | 0.7273 | 0.17 | 31.9% | 25.5% | 22,604 |
| XGBoost | B no rate column | 0.1970 (0.0155) | 0.2196 | 0.7268 | 0.18 | 27.9% | 26.4% | 22,843 |
| XGBoost | C no rate at all | 0.1974 (0.0158) | 0.2203 | 0.7270 | 0.17 | 31.3% | 25.6% | 22,654 |

Difference against A of the same model on the holdout, with a 95% bootstrap interval:

| Model | Variant | AP difference | Cost difference |
|---|---|---|---|
| Logistic | B no rate column | +0.0005 (−0.0002 to +0.0011) | −208 (−324 to −85) |
| Logistic | C no rate at all | +0.0004 (−0.0002 to +0.0011) | −174 (−291 to −53) |
| XGBoost | B no rate column | +0.0019 (−0.0005 to +0.0042) | +237 (+86 to +394) |
| XGBoost | C no rate at all | +0.0026 (+0.0002 to +0.0049) | +50 (−65 to +170) |

Holdout AP by country, countries with at least 1,000 holdout loans:

| Country | Loans | Default rate | Logistic A | Logistic C | XGBoost A | XGBoost C |
|---|---|---|---|---|---|---|
| Finland | 36,965 | 7.2% | 0.1496 | 0.1497 | 0.1528 | 0.1522 |
| Netherlands | 11,479 | 5.3% | 0.0959 | 0.0962 | 0.1002 | 0.1032 |
| Estonia | 11,019 | 8.0% | 0.1506 | 0.1514 | 0.1497 | 0.1485 |
| Latvia | 1,889 | 29.0% | 0.3453 | 0.3447 | 0.3671 | 0.3604 |
| Denmark | 1,601 | 31.4% | 0.4306 | 0.4310 | 0.4084 | 0.4295 |

## Reading

1. **The rate adds no ranking information.** For Logistic the AP interval contains zero. For XGBoost, C
   ranks slightly better than A. The rate mostly repeats the country and the period, which the model
   already has.
2. **The cost changes come from the threshold, not the model.** Logistic B and C choose 0.19 instead of
   0.20 on fold 5, on a grid of 0.01; that step explains their lower cost. XGBoost B picks 0.18 and pays
   237 more. None of these is a gain to claim.
3. **No country loses.** For Logistic, AP by country moves by at most 0.001.
4. **The holdout cannot show the main benefit.** It ends in October 2025, before Estonia and Latvia priced
   above 33.65% in 2026. Without the rate, those loans are scored like any other, and a price change
   cannot move a score.

C is preferred to B: B still passes the rate into the model through `payment_to_income`, so an unseen rate
still changes the score. For Logistic the two perform the same.

## Decision

Proposed, not yet applied to `ml/`:

- Use variant C: drop `initial_interest_rate` from the model features and compute the payment as
  amount / term.
- Keep `initial_interest_rate` in the API request so the contract does not change; the model ignores it.
- No rate rule is needed in the rule set (issue 6).
- The retraining pipeline's promotion gate decides whether the new model replaces the champion.

## Reproduce

Install `requirements-ml.txt`, place the workbook at `data/loan_dataset_investor.xlsx` and run from the
repository root:

```powershell
python -X utf8 -m experiments.interest_rate_ablation
```

Tables are written to `reports/experiments/interest_rate/` (`results.csv`, `bootstrap.csv`,
`by_country.csv`). `--workbook` also accepts a `.parquet` file from the retraining pipeline or a pickled
DataFrame of the sheet. Run on Python 3.12.0, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3 and xgboost
3.4.1; the whole run takes about 3 minutes.
