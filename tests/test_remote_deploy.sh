#!/usr/bin/env bash
# Cases for deploy/remote-deploy.sh with docker, curl and sleep stubbed:  bash tests/test_remote_deploy.sh
# Each case builds a fake ~/credit-risk with two releases: "old" (live, still has Airflow) and "new".
set -euo pipefail
script="$(cd "$(dirname "$0")/.." && pwd)/deploy/remote-deploy.sh"
failures=0
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

fail() {
  echo "FAIL: $*"
  failures=$((failures + 1))
}

setup() {
  home="$work/$1"
  mkdir -p "$home/shared" "$home/bin" "$home/releases/old/deploy" "$home/releases/new/deploy"
  : > "$home/shared/.env"
  : > "$home/log"
  for release in old new; do : > "$home/releases/$release/deploy/docker-compose.yml"; done
  printf '%s\n' api ui alert-receiver prometheus alertmanager grafana caddy postgres mlflow pushgateway \
    > "$home/releases/new/deploy/services.txt"
  printf '%s\n' api ui alert-receiver prometheus alertmanager grafana caddy postgres mlflow \
    airflow-api-server airflow-scheduler > "$home/releases/old/deploy/services.txt"
  ln -sfn "$home/releases/old" "$home/current"

  # docker: log the call; `config --services` lists the services.txt next to the -f compose file.
  cat > "$home/bin/docker" <<'EOF'
#!/usr/bin/env bash
echo "docker $*" >> "$LOG"
file="" prev=""
for arg in "$@"; do
  [ "$prev" = -f ] && file=$arg
  prev=$arg
done
case " $* " in *" config --services "*) cat "$(dirname "$file")/services.txt" ;; esac
exit 0
EOF
  # curl: every port answers unless it is listed in $DOWN.
  cat > "$home/bin/curl" <<'EOF'
#!/usr/bin/env bash
url="${*: -1}"
for port in ${DOWN:-}; do
  case "$url" in *":$port/"*) exit 7 ;; esac
done
case "$url" in */model/info) echo '{"ready":true}' ;; */version) echo 3.18.1 ;; esac
exit 0
EOF
  printf '#!/usr/bin/env bash\nexit 0\n' > "$home/bin/sleep"
  chmod +x "$home/bin/docker" "$home/bin/curl" "$home/bin/sleep"
}

deploy() {  # deploy <args...>; sets $code
  set +e
  PATH="$home/bin:$PATH" LOG="$home/log" CREDIT_RISK_HOME="$home" bash "$script" "$@" > "$home/out" 2>&1
  code=$?
  set -e
}

target() { if [ -L "$home/$1" ]; then readlink -f "$home/$1"; else echo none; fi; }

up_line() {  # the `up` call made with this release's compose file
  grep -- "-f $home/releases/$1/deploy/docker-compose.yml up " "$home/log" || true
}

# --pipeline-only: retraining stack and monitoring from the new release; serving stays on the old one.
setup pipeline-only
deploy new --pipeline-only
[ "$code" = 0 ] || fail "pipeline-only exited $code: $(tail -5 "$home/out")"
grep -q -- "up -d --build --remove-orphans postgres mlflow pushgateway prometheus alertmanager grafana$" <<<"$(up_line new)" ||
  fail "pipeline-only must start postgres mlflow pushgateway and monitoring, got: $(up_line new)"
if grep -qE " (api|ui|caddy|alert-receiver)( |$)" <<<"$(up_line new)"; then fail "pipeline-only touched serving: $(up_line new)"; fi
grep -q -- "--profile jobs build trainer" "$home/log" || fail "pipeline-only must build the trainer"
[ "$(target current)" = "$(readlink -f "$home/releases/old")" ] || fail "pipeline-only moved current to $(target current)"
[ "$(target pipeline)" = "$(readlink -f "$home/releases/new")" ] || fail "pipeline-only must point pipeline at new"

# --pipeline-only fails when the Pushgateway never gets ready, and leaves the pipeline link alone.
setup pipeline-down
DOWN=9091 deploy new --pipeline-only
[ "$code" = 1 ] || fail "pipeline-only with the Pushgateway down exited $code, expected 1"
[ "$(target pipeline)" = none ] || fail "a failed pipeline-only deploy must not set the pipeline link"

# Full deploy: serving and monitoring with --remove-orphans, then the pipeline; both links move.
setup full
deploy new
[ "$code" = 0 ] || fail "full exited $code: $(tail -5 "$home/out")"
grep -q -- "up -d --build --remove-orphans api ui alert-receiver prometheus alertmanager grafana caddy$" <<<"$(up_line new)" ||
  fail "full must start serving and monitoring first, got: $(up_line new)"
grep -q " postgres mlflow pushgateway$" <<<"$(up_line new)" || fail "full must start the pipeline after serving"
[ "$(target current)" = "$(readlink -f "$home/releases/new")" ] || fail "full must point current at new"
[ "$(target pipeline)" = "$(readlink -f "$home/releases/new")" ] || fail "full must point pipeline at new"

# Full deploy whose API never gets ready: roll back serving only; no Airflow, the pipeline is left running.
setup rollback
DOWN=8000 deploy new
[ "$code" = 1 ] || fail "full with the API down exited $code, expected 1"
grep -q -- "up -d --build api ui alert-receiver prometheus alertmanager grafana caddy$" <<<"$(up_line old)" ||
  fail "rollback must restart only the old serving services, got: $(up_line old)"
if grep -q " postgres mlflow pushgateway" <<<"$(up_line new)"; then fail "a failed full deploy must not start the pipeline"; fi
[ "$(target current)" = "$(readlink -f "$home/releases/old")" ] || fail "rollback must keep current on old"

# Old releases are pruned, but never the one current or pipeline points at.
setup prune
mkdir -p "$home/releases/stale/deploy"
KEEP_RELEASES=0 deploy new --pipeline-only
[ "$code" = 0 ] || fail "prune case exited $code"
[ ! -d "$home/releases/stale" ] || fail "an unused release must be pruned"
[ -d "$home/releases/old" ] || fail "the release current points at must be kept"
[ -d "$home/releases/new" ] || fail "the release pipeline points at must be kept"

# An unknown option is refused before anything starts.
setup usage
deploy new --bogus
[ "$code" = 2 ] || fail "an unknown option exited $code, expected 2"
[ ! -s "$home/log" ] || fail "an unknown option must not call docker"

if [ "$failures" -gt 0 ]; then
  echo "$failures failure(s)"
  exit 1
fi
echo "remote-deploy: all cases pass"
