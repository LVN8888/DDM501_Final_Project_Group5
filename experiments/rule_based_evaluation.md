# RB-1.1 credit policy on German Credit

The served policy (`app/rules`, rule set RB-1.1) is compared with the rules on their own and with the model on its own. Each of four seeds (42, 7, 1, 2024) uses the repository's stratified 800/200 split (`ml.data.split`). The decision threshold is chosen on out-of-fold probabilities of the train part (5-fold CV repeated 3 times) to minimise the cost (5 × FN + 1 × FP) / applicants. The forest (300 trees, `max_depth=8`) is then fitted on the train part and scores the 200 test rows.

A referral is a decision a credit officer still has to make. It is counted two ways: as a reject (strict) and as an approval (lenient). The real cost of a referral lies between the two.

Policies:

- **Rules alone:** R1 (`NEGATIVE_BALANCE_LONG_TERM`) rejects, any of R2–R6 refers, the rest is approved.
- **Model alone:** reject when P(bad) ≥ threshold.
- **R1 then model:** R1 rejects, the model decides the rest.
- **RB-1.1:** the decision table served by `/predict`. R1 rejects; P(bad) below the threshold approves; reason codes, or an applicant under 25, refer; the rest is rejected.

## Results on the test part (mean ± sample standard deviation over 4 seeds)

| Policy | Cost/applicant | Recall bad | Approval | Referred | Age gap (25+ − <25) | Age ratio (<25 / 25+) |
|---|---:|---:|---:|---:|---:|---:|
| Rules alone, strict | 0.960 ± 0.113 | 0.496 ± 0.074 | 0.648 ± 0.024 | 0.276 ± 0.011 | 0.182 ± 0.108 | 0.731 ± 0.154 |
| Rules alone, lenient | 1.306 ± 0.090 | 0.150 ± 0.059 | 0.924 ± 0.021 | 0.276 ± 0.011 | -0.008 ± 0.086 | 1.010 ± 0.093 |
| Model alone | 0.568 ± 0.010 | 0.863 ± 0.034 | 0.380 ± 0.060 | 0.000 ± 0.000 | 0.273 ± 0.104 | 0.361 ± 0.224 |
| R1 then model | 0.561 ± 0.017 | 0.867 ± 0.027 | 0.379 ± 0.057 | 0.000 ± 0.000 | 0.282 ± 0.113 | 0.345 ± 0.229 |
| RB-1.1, strict | 0.561 ± 0.017 | 0.867 ± 0.027 | 0.379 ± 0.057 | 0.271 ± 0.025 | 0.282 ± 0.113 | 0.345 ± 0.229 |
| RB-1.1, lenient | 1.010 ± 0.029 | 0.467 ± 0.030 | 0.650 ± 0.049 | 0.271 ± 0.025 | -0.335 ± 0.136 | 1.586 ± 0.279 |

The thresholds chosen on OOF were 0.21, 0.24, 0.20 and 0.21. For comparison, approving everyone costs 1.50 per applicant and rejecting everyone 0.70.

## Each rule on all 1,000 rows (bad rate 30.0%)

| Rule | Hit rate | Bad rate among hits | Share of all bad caught |
|---|---:|---:|---:|
| R1 `NEGATIVE_BALANCE_LONG_TERM` | 8.0% | 55.0% | 14.7% |
| R2 `HIGH_LOAN_AMOUNT` | 4.0% | 60.0% | 8.0% |
| R3 `LONG_TERM_LOAN` | 8.7% | 51.7% | 15.0% |
| R4 `HIGH_INSTALMENT_NO_BUFFER` | 1.4% | 35.7% | 1.7% |
| R5 `UNSTABLE_INCOME` | 23.4% | 39.7% | 31.0% |
| R6 `NO_LIQUIDITY` | 4.7% | 51.1% | 8.0% |

## Conclusion

The rules on their own cost far more than the model, 0.96 against 0.57 per applicant, even when every referral is rejected. They also refer about 28% of applicants. They are not a replacement for the model.

Adding R1 in front of the model changes almost nothing (0.561 against 0.568, inside the spread across seeds), because the model already rejects most R1 applicants. Counted strictly, RB-1.1 has exactly the cost of "R1 then model". The two policies reject the same applicants; RB-1.1 only marks 27% of them for review instead of rejecting them outright. What RB-1.1 adds is the reason codes and a review step, not accuracy.

The referral share sets the review workload: about 27 of every 100 applicants, all of them applicants the model would reject. If officers approved every referral, the cost would rise to 1.01, worse than rejecting everyone. Referrals therefore have to be real reviews, not a soft approval.

Age: the model approves applicants under 25 at about a third of the rate of older applicants (ratio 0.36). R1 does not change this. Under strict counting, RB-1.1 keeps the same gap, but every model reject of an applicant under 25 that R1 has not already rejected is referred (`YOUNG_APPLICANT_REVIEW`), so a person looks at those cases before a final decision. The age figures rest on about 30 test applicants under 25 per seed, so the spread is wide.

The rules alone, strict, cost 0.921 ± 0.015 in the earlier comparison analysis but 0.960 ± 0.113 here. The rules are the same. The earlier analysis stratified the split on 0/1 labels, while `ml.data.split` stratifies on the "good"/"bad" strings. That class order changes which rows are drawn for the same seed: per seed, 0.865 / 0.865 / 1.020 / 1.090 here against 0.920 / 0.935 / 0.930 / 0.900 there. These results describe German Credit and these four splits only.

## Reproduce

Install `requirements.txt` and `requirements-ml.txt`, then run from the repository root:

```powershell
python -X utf8 -m experiments.rule_based_evaluation
```

- Data: OpenML 31 (German Credit), labels corrected (Groemping 2019), cached at `data/raw/german_credit.csv`.
- The script prints the tables above and writes no files.
- Run on Python 3.12.0, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, joblib 1.6.0.
