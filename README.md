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
and see the four rules on the [Alerts page](http://127.0.0.1:9090/alerts).
Scrapes and rule evaluations run every 15 seconds. The 5xx rate and p95
latency use five-minute windows and need traffic to `/predict` or other measured routes.
Set `MOCK_MODEL` to `false` and restart FastAPI to test `CreditModelNotReady`.
Stop FastAPI for at least one minute after the first failed scrape to test `CreditAPIDown`.
