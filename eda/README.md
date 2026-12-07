# Exploratory Data Analysis: German Credit

Everything is in one notebook: [`eda_german_credit.ipynb`](eda_german_credit.ipynb). It looks at the data before any model is trained and turns what it finds into recommendations for the training pipeline (`ml/`) and the API: corrected level names, feature list, encoding, split and threshold method, fairness setup.

| § | Section |
|---|---|
| 0 | Setup: data contract (corrected labels, ranges, coded numeric columns), settings, helpers, load |
| 1 | Data context and target (source, oversampling, business cost) |
| 2 | Data quality, incl. the wrong public code table (§2.4, Grömping 2019) |
| 3 | Univariate distributions |
| 4 | Features vs target: distributions for good and bad clients, one test per feature |
| 5 | Feature strength (IV, AUC, default rate by group) and redundancy |
| 6 | Defaulter profiles (single traits, pairs, depth-3 tree; train split only) |
| 7 | Sensitive attributes and proxies |
| 8 | Reliability of numbers from 1,000 rows |
| 9 | Summary, recommendations, open decisions |

**Important:** the category labels published with OpenML `credit-g` are wrong for 8 columns. The notebook translates them to the correct meaning (§0, §2.4) and recommends using the corrected names everywhere.

## How to run

1. `pip install pandas numpy matplotlib scipy scikit-learn ipykernel` (the EDA's dependencies are kept out of the API's `requirements.txt`).
2. Open the notebook in VS Code or Jupyter, pick that Python environment, then **Run All** (about 20 seconds).
3. On the first run the data is downloaded from OpenML into `data/raw/german_credit.csv`. `data/` is git-ignored: never commit data.

Figures go to `eda/figures/`, result tables to `eda/outputs/`. Both hold aggregates only (counts, rates, charts), never raw applicant rows.
