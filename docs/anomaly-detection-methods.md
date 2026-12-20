# Anomaly detection methods: where they fit

Three anomaly detection approaches were reviewed for the investor loan problem: one-class models,
contrastive learning and forecasting-based detection on time series. None of them suits predicting
defaults. Two of them suit other parts of the system: one-class models as a guard against unfamiliar
applications, forecasting as the basis of monitoring alerts.

| Method | To predict default | Elsewhere |
|---|---|---|
| One-class | ❌ tested: ROC-AUC 0.50 | ✅ guard against applications unlike the training loans (issue 6) |
| Contrastive learning | ❌ not worth it | ❌ considered and rejected |
| Forecasting on time series | ❌ does not apply | ✅ monitoring alerts in place of fixed thresholds (issues 5, 6, 7) |

Issues refer to [`data-issues.md`](data-issues.md).

## One-class models

**What it is.** The model learns only from non-defaulted loans and scores how unusual a new loan is; the
most unusual loans are treated as risky.

**Already tested.** [`ml/balancing.py`](../ml/balancing.py) runs a One-Class SVM (RBF kernel via Nystroem,
`nu = 0.05`) in every training run as a benchmark. In each of the five time folds it learns from the
earlier non-defaults and ranks the later loans. Results of
[`eda/investor_results/model_comparison.csv`](../eda/investor_results/model_comparison.csv):

| Model | CV AP | CV ROC-AUC |
|---|---|---|
| Logistic regression (champion) | 0.193 | 0.713 |
| One-Class SVM | 0.108 | 0.504 |
| Constant score (majority baseline) | 0.080 | 0.500 |

ROC-AUC 0.50 is no better than chance. The pipeline already reports it for comparison only and never
selects it.

**Why it fails here.**

- **A defaulter is not an outlier.** On the seven application fields, defaulted and repaid loans look
  alike. What is unusual is not what is risky: loans above 10,000 EUR are rare and default at 7.3%, below
  the 8.1% average (issue 8).
- **Labels exist.** One-class methods are for problems with few or no labeled positives. The training
  window holds 25,586 known defaults, and a supervised model uses them directly.
- **It reacts to drift instead.** With `nu = 0.05` the detector should flag about 5% of loans. It flagged
  7.2%, 7.3%, 14.6%, 19.1% and 9.4% in the five folds: the later loans differ from the earlier ones,
  which is a change in the population, not in risk.

**Where it fits.** That last point makes it a candidate guard for issue 6: refer an application to a
person when it is unlike every training loan. It complements range rules (amount below 102 EUR, term above
120 months), because it also catches combinations that are unusual although each field is in range, such
as a term never sold in that country. To be tested against the range rules on the 2026 applications.

## Contrastive learning

**What it is.** Self-supervised learning of a representation in which two altered views of the same row
are close and different rows are far apart (SCARF for tabular data), followed by a classifier or an
anomaly score on top.

Not tested; rejected for these reasons:

- **Too few dimensions.** Seven fields, most of them menu choices (issue 8). There is little structure for
  a learned representation to find.
- **The limit is information, not representation** (issue 16). The best single field reaches ROC-AUC
  0.67. No representation adds information the seven fields do not hold.
- **Labels are not scarce.** Contrastive pre-training helps when unlabeled rows are many and labels few.
  More than 300,000 loans are labeled, and the unlabeled young loans are already put to use by the
  survival model ([`experiments/survival_backtest.md`](../experiments/survival_backtest.md), +0.019 AP).
- **Cost and explanation.** It needs a deep learning stack and a larger image. Above all, a credit
  decision must be explainable: assessing the creditworthiness of people is high-risk under the EU AI Act.
  Today RB-2.0 gives reason codes and the logistic regression has readable coefficients; an embedding has
  neither.

## Forecasting-based detection on time series

**What it is.** Forecast a time series, such as daily volume, and flag the points where the observed value
falls outside the forecast's interval.

**Not for predicting default.** Each loan is one row. At application time there is no time series of the
borrower: the payment history exists only after the loan is granted and would leak the outcome (issue 1).
The time dimension of the outcome itself, how a loan evolves month by month, is what the survival model
covers.

**For monitoring, a good fit.** [`monitoring/alert_rules.yml`](../monitoring/alert_rules.yml) alerts on
fixed thresholds: `CreditFeatureDrift` when a drift z-score exceeds 1, `CreditApprovalRateDeviation`,
`CreditMedianPDHigh`. A forecast with weekly and monthly seasonality gives each metric its expected range
instead, so a seasonal dip does not page anyone and a real change does. Series to forecast:

| Series | Why |
|---|---|
| Applications per day | volume shocks, outages upstream |
| Approve, refer and reject rates | policy or population change |
| Median predicted default probability | risk level of incoming applications |
| Share of applications outside the training range | issue 6 |
| Share of each country | issue 7: Denmark grew from 0.27% of training loans to 5.0% of recent ones |
| Mean term and amount by country | issue 5: Finland's move from 60-month to 78-month and longer terms |

## Next steps

Not started:

1. Test a one-class guard against the range rules on the 2026 applications: how many it refers, and how
   many of those the range rules miss.
2. Forecast the monthly series above on the workbook (`eda/outputs/dist_monthly_volume.csv`,
   `eda/outputs/dist_country_mix.csv`) and check whether the Finnish product change and the growth of
   Denmark would have raised an alert.
