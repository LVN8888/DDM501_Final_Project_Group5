#!/usr/bin/env bash
# Runs ON the server:  bash ~/credit-risk/releases/<release>/deploy/remote-deploy.sh <release>
#
# Layout on the server:
#   ~/credit-risk/releases/<release>/   one directory per deployed commit (git archive)
#   ~/credit-risk/current               symlink to the release that is live
#   ~/credit-risk/shared/.env           secrets and host names (see deploy/.env.example), never in git
#
# Starts the release's serving stack, waits until the API is ready and the UI health endpoint
# responds, then points `current` at it and starts the training pipeline: Postgres, MLflow and the
# Pushgateway, and builds the trainer image for the retrain workflow (a pipeline failure only warns).
# If the serving check fails it starts the previous release again and exits 1.
set -euo pipefail

release=${1:?usage: remote-deploy.sh <release>}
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

# The training pipeline (Postgres, MLflow, Pushgateway, trainer image) is started after the serving
# stack is live and never decides the deployment: serving does not depend on it. The trainer is in
# the compose profile "jobs", so `config --services` without the profile never lists it.
pipeline_services() { compose "$1" config --services | grep -E '^(postgres|mlflow|pushgateway)$' || true; }
serving_services() { compose "$1" config --services | grep -vE '^(postgres|mlflow|pushgateway)$'; }

start_pipeline() {
  local dir=$1
  mapfile -t services < <(pipeline_services "$dir")
  [ "${#services[@]}" -gt 0 ] || return 0
  echo "starting the training pipeline: ${services[*]}"
  if ! compose "$dir" up -d --build "${services[@]}"; then
    echo "::warning::the training pipeline did not start; serving is not affected"
    compose "$dir" logs --tail 50 mlflow pushgateway >&2 || true
    return 0
  fi
  # The release name is the commit; the trainer image records it (MLflow tag, model version name).
  if ! TRAIN_COMMIT=$(basename "$dir") compose "$dir" --profile jobs build trainer; then
    echo "::warning::the trainer image did not build; retraining runs will fail"
  fi
  for _ in $(seq 1 40); do
    if curl -fsS --max-time 3 http://127.0.0.1:5000/health >/dev/null 2>&1 &&
      curl -fsS --max-time 3 http://127.0.0.1:9091/-/ready >/dev/null 2>&1; then
      echo "training pipeline is up: MLflow $(curl -fsS http://127.0.0.1:5000/version 2>/dev/null), Pushgateway ready"
      return 0
    fi
    sleep 3
  done
  echo "::warning::MLflow or the Pushgateway is not healthy yet; serving is not affected"
}

echo "deploying release $release"
mapfile -t serving < <(serving_services "$new")
compose "$new" up -d --build --remove-orphans "${serving[@]}"

if healthy true; then
  ln -sfn "$new" "$base/current"
  echo "release $release is live: $(curl -fsS http://127.0.0.1:8000/model/info)"
  start_pipeline "$new"
  # Keep the newest $keep releases (never the live one); drop dangling images.
  # shellcheck disable=SC2012  # release names are commit hashes
  ls -1dt "$base"/releases/*/ | tail -n +"$((keep + 1))" | while read -r old; do
    [ "$(readlink -f "$old")" = "$(readlink -f "$base/current")" ] || rm -rf "$old"
  done
  docker image prune -f >/dev/null
  exit 0
fi

echo "error: release $release failed its health check" >&2
compose "$new" logs --tail 50 api >&2 || true
compose "$new" logs --tail 50 ui >&2 || true
if [ -n "$previous" ] && [ "$previous" != "$(readlink -f "$new")" ]; then
  echo "rolling back to $(basename "$previous")" >&2
  compose "$previous" up -d --build --remove-orphans
  if healthy false; then echo "rollback done, $(basename "$previous") is live" >&2; else echo "error: rollback is unhealthy too" >&2; fi
fi
exit 1
