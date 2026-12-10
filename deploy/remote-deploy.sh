#!/usr/bin/env bash
# Runs ON the server:  bash ~/credit-risk/releases/<release>/deploy/remote-deploy.sh <release>
#
# Layout on the server:
#   ~/credit-risk/releases/<release>/   one directory per deployed commit (git archive)
#   ~/credit-risk/current               symlink to the release that is live
#   ~/credit-risk/shared/.env           secrets and host names (see deploy/.env.example), never in git
#
# Starts the release, waits until the API is ready and the UI health endpoint responds, then
# points `current` at it. If the check fails it starts the previous release again and exits 1.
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

echo "deploying release $release"
compose "$new" up -d --build --remove-orphans

if healthy true; then
  ln -sfn "$new" "$base/current"
  echo "release $release is live: $(curl -fsS http://127.0.0.1:8000/model/info)"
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
