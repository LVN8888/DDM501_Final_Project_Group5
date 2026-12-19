# Exploration and model study: investor loans

[`Credit_Risk_Assessment.ipynb`](Credit_Risk_Assessment.ipynb) explores the loan workbook and builds
the default model step by step. Each step explains what it does, why, and how it decides. The problem
itself (decision, target, data, metrics, limitations) is defined in
[`docs/problem.md`](../docs/problem.md).

| Step | Work |
|---|---|
| 1 | Define the target: default within 12 months, at the time of the credit decision |
| 2 | Load the workbook, inspect types, ranges and missing values, keep the 7 inputs and the target |
| 3 | Drop loans without an outcome, keep issues from October 2023, hold out the newest 20% |
| 4 | Explore the training loans: outcomes, distributions, default rate by rating and country, leakage check |
| 5 | Clean inputs and audit missing values |
| 6 | Derive features (log amounts, affordability ratios, issue month) and build the preprocessing |
| 7 | Majority baseline on five expanding time folds |
| 8 | Compare logistic regression, gradient boosting, random forest and XGBoost |
| 9 | Compare class weights and SMOTENC; benchmark a One-Class SVM |
| 10 | Tune boosting, select the model, calibrate it and choose the thresholds |
| 11 | Evaluate the holdout: precision, recall, cost, calibration, deciles, worst errors |
| 12 | Permutation importance and export |

The notebook is the study. The same steps run as modules in [`ml/`](../ml/README.md)
(`python -m ml.run`), which is the code that trains the models the API serves and the retraining
pipeline compares. Change both when a step changes.

## How to run

1. Put the workbook at `data/loan_dataset_investor.xlsx`. It is git-ignored and must never be
   committed; ask the team for it.
2. Use an environment with `requirements-ml.txt`, open the notebook in VS Code or Jupyter from the
   repository root or from `eda/`, and run all cells.

The notebook writes its model and tables to `investor_results/` in the folder it runs from. Those
files include incomes and outcomes of individual loans: keep them private and out of git. The model
it saves can be loaded only after running the notebook's definition cells; the API serves the bundle
written by `ml.run` instead.

`figures/` and `outputs/` belong to the retired German Credit notebook and are kept as history.
