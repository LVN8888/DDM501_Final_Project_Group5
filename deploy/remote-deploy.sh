#!/usr/bin/env bash
# Runs ON the server:  bash ~/credit-risk/releases/<release>/deploy/remote-deploy.sh <release> [--pipeline-only]
#
# Layout on the server:
#   ~/credit-risk/releases/<release>/   one directory per deployed commit (git archive)
#   ~/credit-risk/current               symlink to the release whose API and UI are live
#   ~/credit-risk/pipeline              symlink to the release whose retraining stack is live
#                                       (the retrain workflow runs the trainer from it)
#   ~/credit-risk/shared/.env           secrets and host names (see deploy/.env.example), never in git
#
# Full deploy: starts the release's serving stack and monitoring, waits until the API is ready and
# the UI health endpoint responds, then points `current` at it and starts the training pipeline:
# Postgres, MLflow and the Pushgateway, and builds the trainer image (a pipeline failure only warns).
# If the serving check fails it restarts the previous release's serving stack and exits 1.
#
# --pipeline-only: starts the training pipeline and monitoring of the release and builds the trainer,
# leaving the API, the UI, Caddy and `current` as they are. Exits 1 if the pipeline is not healthy.
set -euo pipefail

release=${1:?usage: remote-deploy.sh <release> [--pipeline-only]}
case "${2:-}" in
  "") mode=full ;;
  --pipeline-only) mode=pipeline ;;
  *) echo "usage: remote-deploy.sh <release> [--pipeline-only]" >&2; exit 2 ;;
esac
base=${CREDIT_RISK_HOME:-$HOME/credit-risk}
new=$base/releases/$release
env_file=$base/shared/.env
keep=${KEEP_RELEASES:-5}

[ -f "$new/deploy/docker-compose.yml" ] || { echo "error: $new/deploy/docker-compose.yml not found" >&2; exit 1; }
[ -f "$env_file" ] || { echo "error: $env_file missing: copy deploy/.env.example there and fill it in" >&2; exit 1; }
previous=$(readlink -f "$base/current" 2>/dev/null || true)

compose() {
  local dir=$1
  shift
  docker compose --project-name credit-risk --env-file "$env_file" -f "$dir/deploy/docker-compose.yml" "$@"
}

healthy() {
  local check_ui=$1
  for _ in $(seq 1 30); do
    if curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1 &&
      grep -q '"ready":true' <<<"$(curl -fsS --max-time 3 http://127.0.0.1:8000/model/info 2>/dev/null || true)" &&
      { [ "$check_ui" != true ] || curl -fsS --max-time 3 http://127.0.0.1:8501/ui/_stcore/health >/dev/null 2>&1; }; then
      return 0
    fi
    sleep 2
  done
  return 1
}

# Service groups. The training pipeline never decides a full deployment: serving does not depend on
# it. Monitoring does not need the model, so a pipeline-only deploy updates it too (Prometheus
# scrapes the Pushgateway, Grafana shows the retraining runs). The trainer is in the compose profile
# "jobs", so `config --services` without the profile never lists it. airflow-* services exist only
# in releases from before the trainer replaced Airflow; they are never started again.
PIPELINE='^(postgres|mlflow|pushgateway)$'
MONITORING='^(prometheus|alertmanager|grafana)$'
pipeline_services() { compose "$1" config --services | grep -E "$PIPELINE" || true; }
monitoring_services() { compose "$1" config --services | grep -E "$MONITORING" || true; }
serving_services() { compose "$1" config --services | grep -vE "$PIPELINE|^airflow-" || true; }

# start_pipeline <dir> <strict>: strict (pipeline-only) also starts monitoring, removes containers
# the release no longer defines (Airflow), and fails instead of warning.
start_pipeline() {
  local dir=$1 strict=$2 services orphans=()
  mapfile -t services < <(pipeline_services "$dir")
  if [ "$strict" = true ]; then
    mapfile -t -O "${#services[@]}" services < <(monitoring_services "$dir")
    orphans=(--remove-orphans)
  fi
  [ "${#services[@]}" -gt 0 ] || return 0
  problem() {
    if [ "$strict" = true ]; then echo "error: $1" >&2; return 1; fi
    echo "::warning::$1; serving is not affected"
  }
  echo "starting the training pipeline: ${services[*]}"
  if ! compose "$dir" up -d --build "${orphans[@]}" "${services[@]}"; then
    compose "$dir" logs --tail 50 mlflow pushgateway >&2 || true
    problem "the training pipeline did not start"
    return
  fi
  # The release name is the commit; the trainer image records it (MLflow tag, model version name).
  if ! TRAIN_COMMIT=$(basename "$dir") compose "$dir" --profile jobs build trainer; then
    problem "the trainer image did not build, retraining runs will fail"
    return
  fi
  for _ in $(seq 1 40); do
    if curl -fsS --max-time 3 http://127.0.0.1:5000/health >/dev/null 2>&1 &&
      curl -fsS --max-time 3 http://127.0.0.1:9091/-/ready >/dev/null 2>&1; then
      ln -sfn "$dir" "$base/pipeline"
      echo "training pipeline is up: MLflow $(curl -fsS http://127.0.0.1:5000/version 2>/dev/null), Pushgateway ready"
      return 0
    fi
    sleep 3
  done
  compose "$dir" logs --tail 50 mlflow pushgateway >&2 || true
  problem "MLflow or the Pushgateway is not healthy yet"
}

# Keep the newest $keep releases, and never the ones `current` or `pipeline` points at.
prune() {
  local live pipeline
  live=$(readlink -f "$base/current" 2>/dev/null || true)
  pipeline=$(readlink -f "$base/pipeline" 2>/dev/null || true)
  # shellcheck disable=SC2012  # release names are commit hashes
  ls -1dt "$base"/releases/*/ | tail -n +"$((keep + 1))" | while read -r old; do
    old=$(readlink -f "$old")
    [ "$old" = "$live" ] || [ "$old" = "$pipeline" ] || rm -rf "$old"
  done
  docker image prune -f >/dev/null
}

if [ "$mode" = pipeline ]; then
  echo "deploying the training pipeline of release $release (the API stays on $(basename "${previous:-none}"))"
  start_pipeline "$new" true
  prune
  exit 0
fi

echo "deploying release $release"
mapfile -t serving < <(serving_services "$new")
compose "$new" up -d --build --remove-orphans "${serving[@]}"

if healthy true; then
  ln -sfn "$new" "$base/current"
  echo "release $release is live: $(curl -fsS http://127.0.0.1:8000/model/info)"
  start_pipeline "$new" false
  prune
  exit 0
fi

echo "error: release $release failed its health check" >&2
compose "$new" logs --tail 50 api >&2 || true
compose "$new" logs --tail 50 ui >&2 || true
if [ -n "$previous" ] && [ "$previous" != "$(readlink -f "$new")" ]; then
  # Serving only: the training pipeline keeps running from the release `pipeline` points at.
  echo "rolling back to $(basename "$previous")" >&2
  mapfile -t serving < <(serving_services "$previous")
  compose "$previous" up -d --build "${serving[@]}"
  if healthy false; then echo "rollback done, $(basename "$previous") is live" >&2; else echo "error: rollback is unhealthy too" >&2; fi
fi
exit 1
