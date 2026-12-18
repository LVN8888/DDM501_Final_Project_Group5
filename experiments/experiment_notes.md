# Investor pipeline experiment note

## Set CatBoost 300 trees as the primary model

### Why this change was made

The group needed a runnable Investor pipeline that compares the existing Logistic Regression with the CatBoost model developed in the Bondora experiments. The request was to make that CatBoost model the pipeline's primary output while keeping Logistic as a direct comparator. This change therefore fixes the primary model to CatBoost 300 trees and keeps both models on the same Investor inputs, temporal split, and newest-20% holdout.

The choice also follows the earlier matched-holdout comparison of the original CatBoost and Logistic pipeline. On that comparison, CatBoost ranked loans better and had lower probability error and review cost. The current pipeline comparison reproduced that direction:

| Holdout metric | CatBoost 300 trees, raw PD | Logistic, sigmoid PD |
|---|---:|---:|
| ROC-AUC | 0.72566 | 0.71297 |
| Average precision | 0.22152 | 0.21541 |
| Brier score | 0.07076 | 0.07134 |
| Validation threshold for review cost 5:1 | 0.17 | 0.20 |
| Holdout review cost | 22,805 | 22,876 |

Each threshold was chosen on the final temporal validation fold using `5 × FN + FP`. The test set was used only for the reported comparison, not for threshold selection.

### Validation and interpretation

The temporal validation comparison did not rank CatBoost first. XGBoost had mean AP 0.19743 and CatBoost had 0.19722. CatBoost is the configured primary because the project asked to carry the previously compared 300-tree model into the runnable pipeline, and the earlier same-holdout comparison favored it over Logistic. The validation table remains available so the group can see that model choice and top validation score are different decisions.

The same holdout has already been examined in prior experiments. These metrics are a consistent comparison on the existing cohort, not a new independent final estimate. Keep that limitation with any presentation of the numbers.

### Rating G check

For rating G, CatBoost's mean PD was 24.52% against an observed default rate of 25.13%. Logistic's mean PD was 31.36%. CatBoost's G Brier score was 0.16535 versus 0.17074 for Logistic, while G review cost was 913 versus 904. This cohort does not show the underprediction for G that appeared in the separate Bondora cohort, so the two datasets should be discussed separately.

### Reproduction

Run `python -m ml.investor.run` with the Investor workbook. The pipeline writes the paired holdout table to `reports/investor_results/catboost_vs_logistic.csv`, validation scores to `reports/investor_results/model_comparison.csv`, the ROC and precision–recall chart to `reports/investor_results/figures/catboost_vs_logistic.png`, and the selected model bundle to `reports/investor_results/investor_credit_risk.joblib`.
