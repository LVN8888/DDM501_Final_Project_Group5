#!/usr/bin/env bash
# Cases for .github/scripts/changed-areas.sh:  bash tests/test_changed_areas.sh
set -euo pipefail
script="$(dirname "$0")/../.github/scripts/changed-areas.sh"
failures=0

expect() {  # expect "<changed paths>" "<job>=<value>" ...
  local paths=$1
  shift
  local out
  out="$(printf '%s\n' "$paths" | bash "$script")"
  for want in "$@"; do
    if ! grep -qx "$want" <<<"$out"; then
      echo "FAIL: [$paths] expected $want, got: $(grep "^${want%%=*}=" <<<"$out" || echo missing)"
      failures=$((failures + 1))
    fi
  done
}

expect "models/investor/manifest.json" investor_model=true ml_tests=false pipeline=false deploy=false image=false
expect "pipeline/retrain.py" pipeline=true pipeline_tests=true ml_tests=false investor_model=false deploy=true
expect "Dockerfile.trainer" pipeline=true pipeline_tests=true deploy=true
expect "tests/test_pipeline_retrain.py" pipeline_tests=true deploy=false
expect "ml/run.py" ml_tests=true pipeline=true pipeline_tests=true investor_model=false
expect "models/manifest.json" ml_tests=true investor_model=false image=true
expect "README.md" api_tests=false ml_tests=false pipeline=false pipeline_tests=false investor_model=false deploy=false
expect ".github/workflows/retrain.yml" pipeline=true pipeline_tests=true deploy=false
expect ".github/scripts/changed-areas.sh" investor_model=true pipeline_tests=true

out="$(bash "$script" --all)"
grep -qx "investor_model=true" <<<"$out" || { echo "FAIL: --all must run investor_model"; failures=$((failures + 1)); }

if [ "$failures" -gt 0 ]; then
  echo "$failures failure(s)"
  exit 1
fi
echo "changed-areas: all cases pass"
