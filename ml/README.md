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
| 11 | [evaluate.py](evaluate.py) | Evaluate holdout predictions, risk groups and errors |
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

## Record runs in MLflow

Set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` in `.env`
(see `.env.example`; `python -m ml.run` reads it). Each run then appears in the `investor-credit-risk`
experiment on the MLflow server:

- one parent run with the training and holdout windows, the workbook's sha256, the git commit,
  the holdout metrics at the cost threshold, both thresholds, the CSV tables and the figures;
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
