# Investor loan default assessment

Each module follows one numbered step in [Credit_Risk_Assessment.ipynb](../eda/Credit_Risk_Assessment.ipynb).
[run.py](run.py) passes the results between steps in memory.

| Step | Module | Work |
| --- | --- | --- |
| 1 | [config.py](config.py) | Define the 12-month target, inputs and settings |
| 2 | [data.py](data.py) | Inspect the workbook, validate fields and remove exact duplicates |
| 3 | [split.py](split.py) | Filter labeled loans and reserve the newest 20% |
| 4 | [eda.py](eda.py) | Explore training distributions and default rates |
| 5 | [data_cleaning.py](data_cleaning.py) | Clean inputs, audit missing values and define fold-specific imputation |
| 6 | [feature_engineering.py](feature_engineering.py) | Derive features, check signals and build preprocessing pipelines |
| 7 | [baseline.py](baseline.py) | Score the majority baseline over five chronological folds |
| 8 | [model_build.py](model_build.py) | Compare four classifier families |
| 9 | [balancing.py](balancing.py) | Compare class weights and SMOTENC |
| 10 | [tuning.py](tuning.py) | Tune boosting, select a model, calibrate and choose thresholds |
| 11 | [evaluate.py](evaluate.py) | Compare precision, recall, F1, F2, review volume and errors on the holdout |
| 12 | [export.py](export.py) | Measure importance, profile inputs, export results and provide monthly monitoring |
| 13 | [tracking.py](tracking.py) | Optional: record the run in MLflow and register the model |

From the repository root, use an environment with the packages in `requirements-ml.txt` and run

```powershell
python -m ml.run
```

The default run reads the `Loan Dataset` sheet of `data/loan_dataset_investor.xlsx` and samples 25 tuning configurations.
Use `--trials 1` for a shorter search. All model comparisons still run.
Use `--workbook` and `--output` to change the input file and output directory.

The model, CSVs and figures go to `reports/investor_results/`. The adjacent ZIP contains the model,
its supporting Python modules, package versions and CSVs. Add `--export-predictions` to include
the notebook's row-level assessments and worst errors in both locations.
Use a fresh output directory to avoid retaining files from previous runs.

## Features

The model reads five numbers and four categories derived from the loan fields
([feature_engineering.py](feature_engineering.py)): log amount, log income, term in months,
amount / income, payment / income with the payment taken as amount / term, whether the income is
missing, the rating (0 to 8), the term band (`<=12`, `13-36`, `37-59`, `60`, `61-84`, `>84`) and the
country. The interest rate is required by the API but not read: it is a price set by country and
period, not a risk signal. An income below 1 EUR counts as missing (not declared). The issue month
is not used: a numeric month extrapolates when the training data covers part of the year. The
evidence for each choice is in [docs/data-issues.md](../docs/data-issues.md).

## Model selection and screening

The five expanding time folds measure average precision (AP) on later loans.
The selection rule favors the first supervised candidate within 0.01 AP of the
leader and at least 0.01 above the majority baseline.

The first four validation blocks fit the sigmoid calibrator. The fifth sets
the cutoffs below. The selected classifier is then refitted on all training loans.
Flag a loan when its calibrated probability is at least the saved cutoff.

| Evaluation rule | Joblib key | How the cutoff is chosen |
| --- | --- | --- |
| Screening | `threshold` | Highest cutoff reaching `TARGET_RECALL = 0.60` on validation |
| Previous screening | `previous_threshold` | Highest precision with at least 55% validation recall |
| Maximum F2 | `f2_threshold` | Highest validation F2, giving recall more weight than precision |
| Calibrated F1 | `f1_threshold` | Highest validation F1 |
| Calibrated cost | `cost_threshold` | Lowest value of `COST_RATIO` (3) times missed defaults plus false alarms on a 0.01 grid |

Set the screening target in [config.py](config.py). It must exceed `RECALL_FLOOR`
(0.50) and be at most 1. Actual recall can differ on later loans. The screening
rule drives the confusion matrix, `predicted_risk` and the worst-error report.
The API, approval monitoring and retraining comparison use `cost_threshold`.
In older bundles, `threshold` held the F1 cutoff. New bundles store F1 separately.

Use `figures/thresholds.png` and `validation_costs.csv` to inspect the validation
tradeoff. The screening, F1 and F2 rules search all distinct validation scores,
so their exact cutoffs can fall between grid points. Read `evaluation.csv` for
the frozen rules on the newest 20% of loans. F2 equals
`5 × TP / (5 × TP + 4 × FN + FP)`, where TP counts defaults caught, FN counts
missed defaults and FP counts false alarms.

A missed default costs about three false alarms: in the cash flows of the closed 2016-2020 loans a default
approved loses about 1,150 EUR and a good loan approved earns about 400 EUR, a ratio of 2.8. The 5:1 used
before came from the German Credit cost matrix. A loan is worth approving while its default probability is
below 1 / (1 + ratio), 25% at 3:1 against 17% at 5:1. The calculation, its variants and the rules compared
are in [experiments/cost_ratio.md](../experiments/cost_ratio.md). `evaluation.csv` reports the cost
(`3 × FN + FP`) and that EUR result (`eur`) for every rule.

The holdout trains on loans up to the day before its first loan, while a live model's newest outcome is a
year old. `gap_evaluation.csv` refits the selected pipeline on the loans issued at least 12 months before the
holdout and reports its holdout AP and ROC-AUC (`gap_ap`, `gap_auc` in MLflow as `holdout_gap_ap`); on the
investor loans it is 0.011 to 0.014 AP below the holdout figure.

With `--export-predictions`, compare `predicted_risk`, `previous_prediction`,
`f1_prediction`, `f2_prediction` and `cost_prediction` in `credit_risk_assessment.csv`.

## Credit policy

The notebook and Step 11 share [policy.py](policy.py). Each run loads
[rule_set.json](../app/rules/rule_set.json) once, respecting `RULE_SET_PATH`.
Any rule hit sends the loan to review (`refer`). Otherwise the assessment uses
`approve` below the screening cutoff and `reject` at or above it. The API uses
the cost cutoff, so automatic decisions can differ.

`policy_summary.csv` counts loans, model flags and observed defaults by decision.
With `--export-predictions`, both row-level tables include `decision`, `reason_codes`,
`rules_not_evaluated` and `rule_set_version`. Multiple codes are separated by `|`.
The ZIP includes the rule snapshot as `rule_set.json`. To replay a saved bundle,
pass the raw loans, calibrated probabilities, `bundle["threshold"]`,
`RuleSet.model_validate(bundle["rule_set"])` and `bundle["country_loans"]` to `apply_policy`.

## Survival challenger (`survival.py`)

```powershell
python -m ml.survival            # --register also registers the model in MLflow
```

The model above learns only from loans whose 12 months have passed. [survival.py](survival.py) follows every
loan month by month up to the day it is trained, with two exits, default (first missed payment + 90 days)
and full repayment, so loans younger than a year also count for the months they have run. It reads the same
seven inputs through the same features; six outcome columns of the workbook only date each loan's exit and
are dropped before the model sees it. `predict_proba` returns the 12-month default probability, so the
bundle has the keys of `ml.export` and the API serves it unchanged.

It is evaluated on the same holdout as of its first day (2025-06-24), against the logistic model refitted on
the loans a live model would have (12-month gap) and on all earlier labeled loans (no gap, outcomes known only
after that day). Each cost threshold comes from the last validation block. Investor loans, workbook of
2026-10-22:

| Model, as of 2025-06-24 | Loans | AP | ROC-AUC | Brier | Cost (3 × FN + FP) | EUR result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Survival | 251,812 | 0.2166 | 0.7156 | 0.0711 | 14,696 | 17.43M |
| Logistic, 12-month gap | 75,169 | 0.2084 | 0.7084 | 0.0714 | 14,849 | 17.37M |
| Logistic, no gap (reference) | 251,812 | 0.2187 | 0.7188 | 0.0712 | 14,775 | 17.41M |

Survival is 0.0081 AP above the gap model (bootstrap 95%: 0.0056 to 0.0107) and above it in each of the five
holdout months; it recovers about 80% of the gap. As of that day it saw 12,148 defaults and 48,820
repayments, 5,772 defaults among the 176,643 loans younger than 12 months. Its mean prediction is 7.9% against
8.3% observed. Evidence and earlier variants: [experiments/survival_backtest.md](../experiments/survival_backtest.md).

The bundle (`reports/survival_results/`) is refitted on every loan up to the snapshot, labeled or not, so it
has seen the holdout: it is not compared by the retraining gate. Promoting it means uploading it and changing
`models/investor/manifest.json` by hand. The tables are aggregates; the workbook never leaves the machine.

## Record runs in MLflow

Set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` in `.env`
(see `.env.example`; `python -m ml.run` reads it). Each run then appears in the `investor-credit-risk`
experiment on the MLflow server:

- one parent run with the training and holdout windows, the workbook's sha256, the git commit,
  the cost, screening and maximum F2 metrics, all five cutoffs, aggregate CSV tables and figures;
- one child run per candidate in the model comparison (`cv_ap`, `cv_ap_sd`, `cv_roc_auc`; the
  selected model is tagged `selected=true`). Select them in the MLflow UI and choose **Compare**;
- the calibrated model, registered as a new version of `investor-credit-risk`.

The run checks the connection before training, so a wrong URI or password fails in seconds.
Behind a proxy that re-signs HTTPS (Cloudflare WARP, many company networks), MLflow rejects the
certificate (`self-signed certificate in certificate chain`). On Windows, build a bundle from
certifi and the system roots, then set `MLFLOW_TRACKING_SERVER_CERT_PATH` to it in `.env`:

```powershell
python -c "import ssl,certifi,pathlib; p=pathlib.Path.home()/'.certs'/'python-ca-bundle.pem'; p.parent.mkdir(exist_ok=True); p.write_text(pathlib.Path(certifi.where()).read_text()+''.join(ssl.DER_cert_to_PEM_cert(c) for s in ('ROOT','CA') for c,e,_ in ssl.enum_certificates(s) if e=='x509_asn')); print(p)"
```

The workbook and row-level predictions are never uploaded. Without `MLFLOW_TRACKING_URI` the run
is unchanged and nothing is sent.

## Retraining pipeline (`pipeline/`)

The same 12 steps run unattended on the server when a new month of matured loans arrives
(`.github/workflows/retrain.yml`, see the main README). Data lives in R2 under
`pipeline/investor/`, never in git:

| Key | Content |
|---|---|
| `datasets/v<N>/loans.parquet`, `dataset.json` | canonical rows (`select_fields` output with `excel_row`), never overwritten; parent, row counts, issue dates, batches, sha256 |
| `source/<YYYY-MM>.parquet` | labeled months held back at bootstrap, released one at a time |
| `landing/`, `processed/`, `rejected/<month>/` | a batch waiting, ingested, or refused with `reason.json` |
| `models/<version>/investor_credit_risk.joblib` | each winning bundle |

**Bootstrap, once**, on a machine with the workbook and an R2 token with write access in `.env`:

```bash
python -m pipeline.bootstrap --workbook data/loan_dataset_investor.xlsx
```

It writes v1 (every loan issued before 2025-06-01) and the labeled months June to October 2025 to
`source/`, drops later (unlabeled) loans, and refuses to run twice.

**One run** (`python -m pipeline.retrain [--release-next]`): release the next month if asked,
check the oldest batch in `landing/` (columns, one calendar month newer than the data, outcome 0 or
1 with both present, at least 100 rows, `excel_row` new and unique), write the next data version,
train with `ml.run` (tags `data_version`, `batch`, `trigger`), score the new model and
`@champion` with `pipeline.compare.score` on the same holdout, and promote when the cost is at
least 1% lower and AP at most 0.01 lower. It writes `result.json` and pushes metrics to the
Pushgateway even when it fails. `--scan-only` only reports whether there is work.
