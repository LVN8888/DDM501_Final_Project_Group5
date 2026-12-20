# Which feature changes help the investor model?

**Answer: term bands, and nothing else clearly.** Encoding the loan term in bands, with exactly 60 months
as its own band, raises the Logistic model's average precision in all five folds and on the holdout. A
rating slope per country helps only in Latvia and adds nothing once term bands are in. Recency weights,
relative income and dropping `issue_month` change nothing. XGBoost gains from none of them.

This follows [`interest_rate_ablation.md`](interest_rate_ablation.md): every variant starts from C, the
model without the interest rate. Issues refer to [`docs/data-issues.md`](../docs/data-issues.md).

**Decided:** keep D, term bands. The other variants are not taken further for now.

**Scope: the model alone, not the rule set.** In the API, the RB-2.0 rules run first and refer any loan
with a reason code to a person (amount above 10,000 EUR, term above 120 months, rating F, G or HR, unknown
income). The model only decides the loans left. In this experiment the model decides every holdout loan.
AP and ROC-AUC therefore measure how well each variant ranks all loans, which is what choosing features
needs. Cost, recall and precision are not those of the live system: there, about 4.5% of loans (rating
F, G or HR, 18.9% default in training) never reach the model.

## Variants

| Variant | Change against C | Issue |
|---|---|---|
| C no rate | none: the reference | 9 |
| D term bands | add one-hot term bands ≤12, 13–36, 37–59, exactly 60, 61–84 and >84 months | 5, 8 |
| E rating slope per country | add rating × country for Finland, Estonia, the Netherlands, Latvia and Denmark | 10 |
| F recency weights | weight training loans by age, half-life 12 months from the newest loan | 5 |
| G no issue month | drop `issue_month` | |
| H relative income | add log income minus the country's median log income, medians learnt on the training part | |
| I all of D–H | all of the above | |
| J D + E | the two changes kept by the rule, defined after the first run | |
| K D + E, no issue month | J without `issue_month` | |

### What each variant tests

Each variant tests one idea against C.

**D. Term bands.** Default does not change smoothly with the term; see the table below. One-hot bands let
a linear model give each band its own level.

**E. A rating slope per country.** The linear model adds a country effect and a rating effect, so moving
from AA to F adds the same risk in every country. Training loans say otherwise:

| | AA | F | Risk from AA to F |
|---|---|---|---|
| Finland | 2.6% | 19.5% | steep (× 7.5) |
| Netherlands | 2.6% | 9.2% | moderate (× 3.5) |
| Latvia | 21.9% | 30.7% | flat (× 1.4), from a high base |

E adds one column per large country: the rating's position (AA = 0 … HR = 8) where the loan is from that
country, 0 elsewhere. A Finnish C loan has `rating_x_finland = 3` and 0 in the other four columns. The
model can then learn a separate rating slope for each country.

**F. Recency weights.** Products change: Finland moved from 60-month to 78-month and longer terms (issue
5), so a 2023 loan may resemble today's applications less than a 2025 loan. F halves a loan's weight in
training for every 12 months of age:

| Issued | Weight |
|---|---|
| June 2025, the newest training loans | 1 |
| June 2024 | 0.5 |
| June 2023 | 0.25 |

**G. No issue month.** `issue_month` (1 to 12) was added to catch seasonality, for example December loans
taken for year-end spending. G drops it.

**H. Income relative to the country.** The same 2,000 EUR a month is a high income in Latvia (median
1,174 EUR in training) and a low one in the Netherlands (median 3,319 EUR). H adds log income minus the
median log income of the loan's country. The medians are learnt on the training part of each fold only,
so no holdout information enters.

**I, J and K. Combinations.** I combines D to H. J combines D and E, the two variants that passed the rule
in the first run, to see whether keeping both beats keeping D alone. K is J without `issue_month`.

### Why term bands

Default does not rise or fall smoothly with the term. Exactly 60 months stands apart.

| Term (months) | ≤12 | 13–24 | 25–36 | 37–48 | 49–59 | 60 | 61–72 | 73–84 | 85–120 |
|---|---|---|---|---|---|---|---|---|---|
| Share of training loans | 10.4% | 7.9% | 5.1% | 4.4% | 2.7% | 49.1% | 0.5% | 15.7% | 4.3% |
| Default rate, training | 4.0% | 6.2% | 5.8% | 5.6% | 8.7% | 10.2% | 8.9% | 6.7% | 6.8% |
| Default rate, holdout | 5.0% | 6.0% | 6.5% | 5.5% | 9.9% | 17.8% | 7.6% | 9.9% | 6.6% |

A single coefficient on the term cannot express that step; a tree can.

**Rule, set before the first run:** a change is kept if it raises mean CV AP and the 95% bootstrap interval
of its holdout AP difference against C is above zero.

The setup is that of the first experiment: same split (251,812 training and 62,953 holdout loans), five
`TimeSeriesSplit` folds, sigmoid calibration on folds 1–4, cost threshold on fold 5 and a paired bootstrap
of 1,000 holdout resamples. Countries are one-hot encoded directly; for Logistic this reproduces the
`ml/` encoding exactly (C reaches the same holdout AP, 0.2158).

## Results

| Model | Variant | CV AP (SD) | Holdout AP | Holdout ROC-AUC | Threshold | Recall | Precision | Cost |
|---|---|---|---|---|---|---|---|---|
| Logistic | C no rate | 0.1935 (0.0132) | 0.2158 | 0.7135 | 0.19 | 25.7% | 28.6% | 22,702 |
| Logistic | D term bands | 0.1971 (0.0140) | 0.2182 | 0.7171 | 0.16 | 29.7% | 26.6% | 22,585 |
| Logistic | E rating slope per country | 0.1943 (0.0152) | 0.2178 | 0.7170 | 0.21 | 25.7% | 29.1% | 22,631 |
| Logistic | F recency weights | 0.1941 (0.0134) | 0.2159 | 0.7158 | 0.20 | 22.9% | 29.8% | 22,904 |
| Logistic | G no issue month | 0.1936 (0.0131) | 0.2160 | 0.7135 | 0.20 | 23.2% | 29.5% | 22,905 |
| Logistic | H relative income | 0.1933 (0.0128) | 0.2159 | 0.7135 | 0.19 | 25.8% | 28.6% | 22,695 |
| Logistic | I all of D–H | 0.1972 (0.0151) | 0.2188 | 0.7212 | 0.18 | 28.4% | 27.6% | 22,540 |
| Logistic | J D + E | 0.1964 (0.0147) | 0.2185 | 0.7194 | 0.18 | 27.7% | 28.3% | 22,509 |
| Logistic | K D + E, no issue month | 0.1964 (0.0147) | 0.2183 | 0.7197 | 0.18 | 27.8% | 28.2% | 22,504 |
| XGBoost | C no rate | 0.1972 (0.0163) | 0.2186 | 0.7266 | 0.17 | 31.1% | 25.3% | 22,736 |
| XGBoost | D term bands | 0.1979 (0.0165) | 0.2197 | 0.7268 | 0.17 | 30.4% | 26.2% | 22,607 |
| XGBoost | E rating slope per country | 0.1959 (0.0163) | 0.2182 | 0.7264 | 0.16 | 32.8% | 24.9% | 22,682 |
| XGBoost | F recency weights | 0.1982 (0.0161) | 0.2200 | 0.7267 | 0.17 | 30.9% | 25.3% | 22,751 |
| XGBoost | G no issue month | 0.1966 (0.0158) | 0.2210 | 0.7274 | 0.17 | 29.8% | 25.9% | 22,727 |
| XGBoost | H relative income | 0.1963 (0.0148) | 0.2196 | 0.7284 | 0.18 | 28.6% | 26.1% | 22,827 |
| XGBoost | I all of D–H | 0.1961 (0.0153) | 0.2203 | 0.7283 | 0.18 | 27.4% | 26.7% | 22,854 |
| XGBoost | J D + E | 0.1962 (0.0168) | 0.2187 | 0.7265 | 0.17 | 30.5% | 25.8% | 22,702 |
| XGBoost | K D + E, no issue month | 0.1965 (0.0167) | 0.2196 | 0.7269 | 0.16 | 32.4% | 25.3% | 22,604 |

Difference against C of the same model, 95% bootstrap interval on the holdout:

| Model | Variant | CV AP difference | Folds better | Holdout AP difference | Cost difference | Kept |
|---|---|---|---|---|---|---|
| Logistic | D term bands | +0.0036 | 5 of 5 | +0.0024 (+0.0010 to +0.0038) | −113 (−295 to +69) | yes |
| Logistic | E rating slope per country | +0.0007 | 4 of 5 | +0.0020 (+0.0001 to +0.0041) | −69 (−249 to +105) | yes |
| Logistic | F recency weights | +0.0006 | 4 of 5 | +0.0001 (−0.0004 to +0.0007) | +203 (+87 to +326) | no |
| Logistic | G no issue month | +0.0000 | 3 of 5 | +0.0002 (−0.0000 to +0.0003) | +203 (+92 to +318) | no |
| Logistic | H relative income | −0.0003 | 2 of 5 | +0.0001 (+0.0000 to +0.0002) | −6 (−44 to +29) | no |
| Logistic | I all of D–H | +0.0037 | 4 of 5 | +0.0029 (+0.0005 to +0.0055) | −157 (−334 to +21) | yes |
| Logistic | J D + E | +0.0028 | 4 of 5 | +0.0027 (+0.0003 to +0.0051) | −190 (−367 to −17) | yes |
| Logistic | K D + E, no issue month | +0.0029 | 4 of 5 | +0.0025 (+0.0000 to +0.0051) | −195 (−371 to −25) | yes |
| XGBoost | D term bands | +0.0007 | 3 of 5 | +0.0011 (−0.0012 to +0.0034) | −131 (−239 to −18) | no |
| XGBoost | E rating slope per country | −0.0013 | 0 of 5 | −0.0004 (−0.0020 to +0.0013) | −58 (−186 to +57) | no |
| XGBoost | F recency weights | +0.0010 | 5 of 5 | +0.0015 (−0.0000 to +0.0031) | +14 (−89 to +124) | no |
| XGBoost | G no issue month | −0.0006 | 3 of 5 | +0.0024 (+0.0007 to +0.0043) | −7 (−111 to +107) | no |
| XGBoost | H relative income | −0.0009 | 1 of 5 | +0.0011 (−0.0006 to +0.0029) | +91 (−37 to +232) | no |
| XGBoost | I all of D–H | −0.0011 | 2 of 5 | +0.0017 (+0.0001 to +0.0034) | +115 (−39 to +287) | no |
| XGBoost | J D + E | −0.0010 | 2 of 5 | +0.0002 (−0.0015 to +0.0019) | −35 (−141 to +73) | no |
| XGBoost | K D + E, no issue month | −0.0007 | 2 of 5 | +0.0010 (−0.0011 to +0.0029) | −135 (−256 to −23) | no |

Logistic holdout AP by country, countries with at least 1,000 holdout loans:

| Country | Loans | Default rate | C | D | E | J |
|---|---|---|---|---|---|---|
| Finland | 36,965 | 7.2% | 0.1497 | 0.1516 | 0.1503 | 0.1509 |
| Netherlands | 11,479 | 5.3% | 0.0962 | 0.0981 | 0.0953 | 0.0976 |
| Estonia | 11,019 | 8.0% | 0.1514 | 0.1492 | 0.1517 | 0.1488 |
| Latvia | 1,889 | 29.0% | 0.3447 | 0.3545 | 0.3735 | 0.3749 |
| Denmark | 1,601 | 31.4% | 0.4310 | 0.4289 | 0.4248 | 0.4207 |

## Reading

In short, by variant:

| Variant | Result | Decision |
|---|---|---|
| D term bands | better in all five folds and on the holdout | kept |
| E rating slope per country | gains only in Latvia; Denmark and the Netherlands lose | set aside, re-test with more Latvian and Danish loans |
| F recency weights | holdout AP +0.0001; training covers only October 2023 to June 2025, too short for old loans to hurt | dropped |
| G no issue month | no difference: the feature carries nothing | either way; dropping it is simpler |
| H relative income | no gain: income already ranks as well, and the country column sets the level | dropped |
| J D + E | no better than D: CV AP 0.1964 against 0.1971, same holdout AP; E repeats what D already captures | not used |
| I, K | no better than D alone | not used |

In detail:

1. **Term bands are the one robust change.** D is better in all five folds (+0.0036 CV AP) and on the
   holdout (+0.0024, interval +0.0010 to +0.0038). It gains in Finland and the Netherlands, the two
   largest countries, and loses 0.002 in Estonia.
2. **The rating slope per country is weak evidence.** E passes the rule only just: the holdout interval
   starts at +0.0001 and the CV gain is +0.0007. Its gain comes from Latvia (1,889 holdout loans, +0.029 AP)
   while Denmark and the Netherlands lose. Added to term bands (J), it lowers CV AP from 0.1971 to 0.1964
   and leaves holdout AP where D alone puts it. With six variants per model, one interval that barely
   clears zero is what chance alone can produce.
3. **Recency weights, relative income and `issue_month` do nothing.** Their AP differences are below
   0.001. Income relative to the country median ranks loans no better than income itself. The cost
   differences of F and G (+203) come from a threshold one grid step higher, not from the ranking.
4. **Term bands close most of the gap to XGBoost.** Logistic with bands reaches 0.2182 holdout AP against
   0.2186 for XGBoost without them; the remaining gap is in ROC-AUC (0.717 against 0.727). Trees already
   split on the term and combine country and rating, which is why no change helps XGBoost.
5. **XGBoost differences of ±0.002 are noise.** Changing only the column order (one-hot countries here
   against the ordinal-then-one-hot encoding of the first experiment) moves XGBoost C from 0.2203 to
   0.2186, because its column subsampling draws other columns. G's holdout gain for XGBoost (+0.0024,
   with a lower CV AP) is of that size.
6. **Cost differences stay within the threshold grid.** No Logistic variant has a cost interval clearly
   below zero except J and K, whose gain comes with a threshold of 0.18 against 0.19. They are not claimed.

**A caveat on term bands.** The bands describe the product menu, and the menu moves (issue 5). 60-month
loans defaulted at 10.2% in training and 17.8% in the holdout, as Finland moved its customers to longer
terms. The band lets the model learn that 60 months is different; it cannot know by how much in a future
period. Daily retraining keeps the band coefficients current. Terms above 120 months fall in the >84 band
and are referred by `LONG_TERM_LOAN` before the model decides.

## Decision

D is kept. Not yet applied to `ml/`:

- Use C + D: no interest rate, plus term bands as one-hot columns next to the continuous term.
- Leave the rating slope per country out for now. Re-test it when the holdout holds more Latvian and
  Danish loans; both countries are growing (issue 7).
- Keep `issue_month` or drop it: it makes no difference. Dropping it removes one input to explain.
- Keep Logistic as the champion. The selection rule picks the simplest model within 0.01 AP of the best,
  and with term bands Logistic is within 0.001 of XGBoost.

## Reproduce

From the repository root, with the workbook at `data/loan_dataset_investor.xlsx`:

```powershell
python -X utf8 -m experiments.feature_variants
```

Tables go to `reports/experiments/feature_variants/` (`results.csv`, `bootstrap.csv`, `by_country.csv`).
The run takes about 10 minutes, on the versions listed in
[`interest_rate_ablation.md`](interest_rate_ablation.md#reproduce).
