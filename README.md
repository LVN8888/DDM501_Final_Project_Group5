# DDM501_Final_Project_Group5

## Run Prometheus locally

From the repository root, start FastAPI in PowerShell with the mock model.

```powershell
python -m pip install -r requirements.txt
$env:MOCK_MODEL = "true"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

With `prometheus` and `promtool` on your PATH, open another terminal in the repository root.

```powershell
promtool check config monitoring/prometheus.yml
promtool test rules monitoring/alert_rules.test.yml
prometheus --config.file=monitoring/prometheus.yml --web.listen-address=127.0.0.1:9090
```

Check the `credit-api` job on the [Prometheus Targets page](http://127.0.0.1:9090/targets)
and see the seven rules on the [Alerts page](http://127.0.0.1:9090/alerts).
Scrapes and rule evaluations run every 15 seconds. The 5xx rate and p95
latency use five-minute windows and need traffic to `/predict` or other measured routes.
Set `MOCK_MODEL` to `false` and restart FastAPI to test `CreditModelNotReady`.
Stop FastAPI for at least one minute after the first failed scrape to test `CreditAPIDown`.

### Model and approval monitoring

- `CreditFeatureDrift` checks whether the absolute z-score of a numeric feature stays above 1 for five minutes. FastAPI compares the mean of the latest 100 valid observations per feature within five minutes against its training mean and standard deviation. It publishes a score once it has at least 20 observations.
- `CreditMedianPDHigh` checks the histogram estimate of median probability of default over the last ten minutes against `0.6`. It uses successful predictions for the active model and requires an estimated 20 or more predictions in that window.
- `CreditApprovalRateDeviation` compares the ten-minute approval rate against the active model's training approval rate (D8). It requires an estimated 20 or more decisions and fires for a deviation greater than 15 percentage points. Here, an approval means the prediction's probability of default is below the model's decision threshold.

Set `MONITORING_BASELINE_PATH` before starting FastAPI to enable drift and approval metrics. Use the [mock baseline](monitoring/mock_baseline.json) for the mock model. For a trained model, supply a JSON file in the same format with its exact model version, decision threshold, D8 approval rate computed with that threshold, and training mean and positive standard deviation for each numeric request feature to monitor.

```powershell
$env:MOCK_MODEL = "true"
$env:MONITORING_BASELINE_PATH = "monitoring/mock_baseline.json"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

To exercise drift and approval alerts, wait for an initial scrape, then send ten predictions every 15 seconds for six minutes. The example duration below is six standard deviations above the mock training mean. The mock model's PD of 0.25 produces a 100% approval rate with the mock threshold of 0.5.

```powershell
$body = '{"features":{"duration":30}}'
for ($batch = 0; $batch -lt 24; $batch++) {
    for ($i = 0; $i -lt 10; $i++) {
        Invoke-RestMethod 'http://127.0.0.1:8000/predict' -Method Post -ContentType 'application/json' -Body $body | Out-Null
    }
    Start-Sleep -Seconds 15
}
```

`promtool test rules monitoring/alert_rules.test.yml` exercises high and normal PD values with simulated data.
