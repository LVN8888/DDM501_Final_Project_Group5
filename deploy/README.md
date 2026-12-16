# Single-server deployment

One Linux VM with Docker runs the API, its monitoring stack and the training pipeline with `docker compose`:

| Service | Listens on | Purpose |
|---|---|---|
| `caddy` | `:80`, `:443` (public) | HTTPS for `API_HOST` (API at `/`, UI at `/ui/`), `GRAFANA_HOST` and `MLFLOW_HOST`; plain HTTP to the API on the bare IP; never serves `/metrics` |
| `api` | `127.0.0.1:8000` | FastAPI with the trained model baked into the image, or the mock with `MOCK_MODEL=true` in `shared/.env` |
| `ui` | `127.0.0.1:8501` | Streamlit interface, available at `https://<API_HOST>/ui/` and connected to the local API |
| `prometheus` | `127.0.0.1:9090` | scrapes the API and the Pushgateway every 15 s, evaluates `monitoring/alert_rules.yml` |
| `alertmanager` | `127.0.0.1:9093` | routes alerts to the receiver |
| `alert-receiver` | `127.0.0.1:9095` | `monitoring/webhook.py`, logs each notification and can send API down and recovery alerts via Zalo |
| `grafana` | `127.0.0.1:3000` | provisioned data source and the Credit Risk API Monitoring dashboard |
| `postgres` | `127.0.0.1:5432` | MLflow tracking and registry data (database `mlflow`); data in the `postgres-data` volume |
| `mlflow` | `127.0.0.1:5000` | experiment tracking and model registry, at `https://<MLFLOW_HOST>` behind a Caddy login; artifacts in the `mlflow-artifacts` volume, or on R2 once `MLFLOW_ARTIFACTS_DESTINATION` is set |
| `pushgateway` | `127.0.0.1:9091` | holds the metrics each retraining run pushes (`job="investor_retrain"`); kept in the `pushgateway-data` volume across restarts |
| `trainer` | none | one-off retraining job (`python -m pipeline.retrain`), profile `jobs`: `up` never starts it. The retrain workflow runs it over SSH; limited to 1 CPU and 4 GB so the API keeps the other core |

Every service uses the host network, so the files in `monitoring/` work unchanged: they address the other services on `127.0.0.1`. Only ports 80 and 443 are reachable from outside. Allow them in the cloud firewall as well (on Oracle Cloud, the subnet's Security List or NSG).

The trainer image (`Dockerfile.trainer`) carries `ml/`, `pipeline/` and the exact versions of `requirements-ml.txt`. `remote-deploy.sh` builds it on every deployment and records the release commit in it (`TRAIN_COMMIT`). How a run works is described in `ml/README.md` and `docs/superpowers/specs/2026-12-16-investor-retraining-design.md`.

`API_HOST`, `GRAFANA_HOST` and `MLFLOW_HOST` must be DNS names that point to the server. Without a domain, use [sslip.io](https://sslip.io), which resolves a name to the IP address written inside it: `grafana.140-245-112-169.sslip.io` resolves to `140.245.112.169`. Caddy obtains and renews the Let's Encrypt certificates itself.

## Layout on the server

```text
~/credit-risk/
  releases/<commit>/   one directory per deployed commit (git archive); the newest 5 are kept
  current              symlink to the release whose API and UI are live
  pipeline             symlink to the release whose retraining stack is live (the retrain workflow runs its trainer)
  shared/.env          host names, passwords and keys from deploy/.env.example (mode 600, never in git)
```

`deploy/remote-deploy.sh <release>` starts the serving stack of a release (everything except Postgres, MLflow, the Pushgateway and the trainer) with `docker compose up -d --build`. It waits until the API health and model readiness checks pass and the UI responds at its internal health endpoint, then points `current` at the release. If a check fails within 60 seconds, it starts the previous release's serving stack again (never its Airflow containers, and the training pipeline keeps running) and exits 1. Only after the release is live does it start the training pipeline services, build the trainer image and wait for MLflow and the Pushgateway, then points `pipeline` at the release; if they fail, the deployment prints a warning but stays live, because serving does not depend on them.

`deploy/remote-deploy.sh <release> --pipeline-only` deploys the retraining stack alone: Postgres, MLflow, the Pushgateway and the monitoring services (Prometheus, Alertmanager, Grafana), with `--remove-orphans` so containers the release no longer defines (Airflow) are removed, then builds the trainer image and points `pipeline` at the release. The API, the UI, the alert receiver, Caddy and `current` are left as they are. It exits 1 if MLflow or the Pushgateway does not get ready. Prometheus, Alertmanager, Grafana, Postgres, MLflow and the Pushgateway keep their data in named volumes, so the data survives every deployment.

### Training pipeline secrets

Generate them once on the server and append them to `~/credit-risk/shared/.env` (the values are never printed):

```bash
cd ~/credit-risk/shared
mlflow_password=$(openssl rand -hex 16)
mlflow_hash=$(docker run --rm caddy:2.11.9 caddy hash-password --plaintext "$mlflow_password")
cat >> .env <<EOF
MLFLOW_HOST=mlflow.<ip-with-dashes>.sslip.io
POSTGRES_PASSWORD=$(openssl rand -hex 24)
MLFLOW_BASIC_AUTH_USER=mlflow
MLFLOW_BASIC_AUTH_PASSWORD=$mlflow_password
MLFLOW_BASIC_AUTH_HASH='$mlflow_hash'
EOF
chmod 600 .env
```

Read a password back with, for example, `grep ^MLFLOW_BASIC_AUTH_PASSWORD ~/credit-risk/shared/.env`. `POSTGRES_PASSWORD` only takes effect when the `postgres-data` volume is first created; changing it later needs `ALTER ROLE credit PASSWORD ...` in Postgres as well.

## Continuous deployment (GitHub Actions)

`.github/workflows/deploy.yml` is called by two jobs of the "Credit Risk API CI/CD" workflow: "Deploy" (scope `full`, described here) and "Deploy the retraining stack" (scope `pipeline`, below). "Deploy" is the last job. It runs on a push to `main` that changes something the server runs (the API, the model, the images, the UI, `monitoring/` or `deploy/`), once the checks that change needs have passed. A push that only changes documentation, `experiments/` or the EDA notebook is not deployed. The workflow can also be started by hand from the Actions tab ("Deploy to the server", Run workflow) with any commit, which is how to roll back. It:

1. pulls the investor `@champion` named in `models/investor/manifest.json` from R2 and checks its sha256 (repository secrets `R2_*`; the API never reads R2);
2. loads the deploy key and the pinned host keys from secrets (the connection fails if the server's host key is different);
3. uploads `git archive` of the commit and the bundle (`models/investor/investor_credit_risk.joblib`) to `~/credit-risk/releases/<commit>`;
4. runs `remote-deploy.sh`, which builds the image with the model inside, then checks the health and that `/model/info` is `ready` (automatic rollback), and checks the public health URL;
5. deletes the key from the runner.

The API serves the trained model unless `MOCK_MODEL=true` is set in `shared/.env`. A commit without `models/investor/manifest.json` is not deployed: the workflow fails before it touches the server, so the running release keeps serving. A model that fails to load is not ready with `MOCK_MODEL=false`, so the deployment rolls back. Rolling back to an older commit also brings back that commit's model.

Only one deployment runs at a time; a second one waits for the first to finish.

"Deploy the retraining stack" runs on a push to `main` that changes the trainer (`pipeline/`, `ml/`, `requirements-ml.txt`, `Dockerfile.trainer`), `monitoring/` or `deploy/`, once lint, the API and monitoring checks, the trainer image job and the retraining pipeline tests have passed. It does not wait for the API's model checks, so a champion the API cannot serve does not hold back retraining. It uploads the commit without model files and runs `remote-deploy.sh <release> --pipeline-only`; the public health check is skipped. To run it by hand: "Deploy to the server", Run workflow, scope `pipeline`.

### One-time setup

1. On your machine, create a key used only by GitHub Actions:

   ```bash
   ssh-keygen -t ed25519 -N "" -C "github-actions-deploy" -f ~/.ssh/ddm501_github_deploy
   ```

2. Authorize it on the server, without port or agent forwarding:

   ```bash
   echo "no-port-forwarding,no-agent-forwarding,no-X11-forwarding $(cat ~/.ssh/ddm501_github_deploy.pub)" \
     | ssh -i <admin-key> ubuntu@<server> 'cat >> ~/.ssh/authorized_keys'
   ```

3. Record the server's host keys. Compare the fingerprints with `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` run on the server:

   ```bash
   ssh-keyscan <server> > known_hosts.txt && ssh-keygen -lf known_hosts.txt
   ```

4. In GitHub, open Settings > Environments > New environment, and name it `production`. Optionally add required reviewers to approve each deployment. Then add:

   | Kind | Name | Value |
   |---|---|---|
   | Secret | `DEPLOY_SSH_KEY` | the whole private key file `~/.ssh/ddm501_github_deploy` |
   | Secret | `DEPLOY_KNOWN_HOSTS` | the content of `known_hosts.txt` |
   | Secret | `DEPLOY_HOST` | the server's IP address |
   | Secret | `DEPLOY_USER` | `ubuntu` |
   | Variable | `PUBLIC_HEALTH_URL` | `https://<API_HOST>/health` |

5. On the server, create `~/credit-risk/shared/.env` from `deploy/.env.example` with `chmod 600`.

To revoke the key, delete its line (comment `github-actions-deploy`) from `~/.ssh/authorized_keys` on the server.

### Deploy by hand

```bash
release=$(git rev-parse --short=12 HEAD)
git archive --format=tar HEAD | ssh <server> "mkdir -p ~/credit-risk/releases/$release && tar -xf - -C ~/credit-risk/releases/$release"
ssh <server> "bash ~/credit-risk/releases/$release/deploy/remote-deploy.sh $release"
```

## Open Grafana, Prometheus and Alertmanager

Grafana is public at `https://<GRAFANA_HOST>`. Sign in as `admin` with the password from `~/credit-risk/shared/.env` on the server; sign-up is disabled.

Prometheus and Alertmanager have no login, so they stay on the server's loopback interface. Forward them over SSH:

```bash
ssh -i <key> -N -L 9090:127.0.0.1:9090 -L 9093:127.0.0.1:9093 ubuntu@<server>
```

Then open http://127.0.0.1:9090/targets and http://127.0.0.1:9093.

### Retraining job (R2 token)

The trainer reads and writes `pipeline/investor/` in the R2 bucket. Create an R2 API token with **Object Read & Write** on the bucket only, then add its values to `~/credit-risk/shared/.env` (never printed, never in git):

```text
R2_ACCOUNT_ID=...
R2_ACCESS_KEY_ID=...
R2_SECRET_ACCESS_KEY=...
R2_BUCKET=...
```

Without them every retraining run ends with `status=failed`. The retrain workflow (`.github/workflows/retrain.yml`) runs the job at 05:00 Vietnam time; to run it by hand on the server:

```bash
cd ~/credit-risk/pipeline/deploy
install -d -m 0777 /tmp/credit-risk-retrain
docker compose --project-name credit-risk --env-file ~/credit-risk/shared/.env --profile jobs run --rm trainer
cat /tmp/credit-risk-retrain/result.json
```

Add `nice -n 10 python -m pipeline.retrain --result /out/result.json --release-next` after `trainer` to release the next held-back month first. The Airflow containers of the earlier setup are removed by the first deployment of this version, full or pipeline-only (`--remove-orphans`); their database `airflow` stays in Postgres, unused.

## Open MLflow

- MLflow: `https://<MLFLOW_HOST>`, user and password `MLFLOW_BASIC_AUTH_USER` / `MLFLOW_BASIC_AUTH_PASSWORD` from `shared/.env` (checked by Caddy). Python clients outside the server set `MLFLOW_TRACKING_URI=https://<MLFLOW_HOST>`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`.

## Check the alerting path

```bash
cd ~/credit-risk/current/deploy
alias dc='docker compose --project-name credit-risk --env-file ~/credit-risk/shared/.env'
dc stop api                    # about 75 s later CreditAPIDown fires
dc logs alert-receiver         # {"status": "firing", "alertname": "CreditAPIDown", ...}
dc start api                   # a "resolved" notification follows
```

## Send alerts through Zalo Bot

Create a bot using the [Zalo guide](https://docs.zaloplatforms.com/docs/BOT/create_bot).
Message the bot directly or mention it in a group that has added the bot. Read the destination's
`chat.id` from the incoming event using [getUpdates](https://docs.zaloplatforms.com/docs/BOT/apis/getUpdates)
or the bot's webhook if it already uses one.

Set `ZALO_BOT_TOKEN` and `ZALO_CHAT_ID` in `~/credit-risk/shared/.env` on the server.
After deploying the code, recreate the receiver to pick up the configuration.

```bash
cd ~/credit-risk/current/deploy
docker compose --project-name credit-risk --env-file ~/credit-risk/shared/.env up -d alert-receiver
```

Use the alerting check above in the demo environment. The Zalo chat should receive a message
when `CreditAPIDown` fires and another when Prometheus can scrape the API again. The rule requires
one minute of failed scrapes. Allow for the alert evaluation and Alertmanager's grouping delay
when testing. A prolonged outage can trigger a reminder every four hours.

The receiver also sends Zalo messages when `CreditAPIHighLatency` (p95 above 500 ms) or `CreditAPIHighErrorRate` (5xx above 5%) fires or clears. Both rules use a five-minute measurement window. `CreditRetrainStale` sends one when no retraining run has succeeded for two days (or none ever reported success), and another when a run succeeds again.

Leaving both settings empty enables log-only delivery. If Zalo rejects a message or is unreachable,
the receiver returns an error so Alertmanager can retry.

## Detect outages from another host

Deploy the stack below on a separate always-on host. It runs Blackbox Exporter, Prometheus, Alertmanager
and the Zalo receiver on that host so the alert can still reach Zalo while the API VM is unreachable.
The external probe expects HTTP 200 and the API's healthy JSON response. It fires `CreditServerUnreachable`
after one minute without a successful check and clears when the probe succeeds again. The alert tells
you the public API is unreachable or the probe could not run. Check the VM, network and proxy to identify the cause.

From the repository root **on the monitoring host**, prepare the local settings.

```bash
mkdir -p "$HOME/credit-risk-monitor"
cp -n monitoring/external/targets.example.yml "$HOME/credit-risk-monitor/targets.yml"
cp -n monitoring/external/.env.example "$HOME/credit-risk-monitor/.env"
chmod 600 "$HOME/credit-risk-monitor/.env"
```

Edit `targets.yml` and replace the sample URL with `https://<API_HOST>/health` for the API VM.
In the monitor's `.env`, set `CREDIT_API_TARGETS_FILE` to the absolute path of `targets.yml`.
Set `ZALO_BOT_TOKEN` and `ZALO_CHAT_ID` for the Zalo group, then start the monitor.

```bash
docker compose --env-file "$HOME/credit-risk-monitor/.env" \
  -f monitoring/external/docker-compose.yml up -d --build
curl -fsS http://127.0.0.1:9190/-/ready
```

Open Prometheus on `127.0.0.1:9190` from the monitoring host and check that `probe_success` is 1.
On a demo target, take the endpoint offline for longer than one minute, check the outage message,
then restore it and check the recovery message. Use the external monitor's receiver logs to diagnose delivery.

Once the external probe is working, set `ZALO_API_DOWN_ENABLED=false` in
`~/credit-risk/shared/.env` on the **API VM** and recreate its `alert-receiver`.
The external monitor then handles Zalo outage and recovery messages, and the API VM sends the latency and 5xx messages.


## Operations

- Logs: `dc logs -f <service>` (alias above). Each container keeps at most 3 x 10 MB.
- Data: Prometheus keeps 15 days. `dc down -v` deletes all volumes, including the Grafana, Prometheus, Pushgateway, Postgres (MLflow history) and MLflow artifact data.
- Containers restart automatically, also after a reboot (`restart: unless-stopped`).
