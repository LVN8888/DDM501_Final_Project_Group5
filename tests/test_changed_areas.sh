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

# The manifest names the @champion the API serves: re-score it, rebuild the image with it and deploy it.
expect "models/investor/manifest.json" investor_model=true image=true deploy=true ml_tests=false pipeline=false
expect "pipeline/retrain.py" pipeline=true pipeline_tests=true ml_tests=false investor_model=false deploy=true
expect "Dockerfile.trainer" pipeline=true pipeline_tests=true deploy=true
expect "app/rules/rule_set.json" api_tests=true pipeline=true pipeline_tests=true deploy_pipeline=true
expect "tests/test_pipeline_retrain.py" pipeline_tests=true deploy=false
expect "ml/run.py" ml_tests=true pipeline=true pipeline_tests=true investor_model=false
expect "tests/test_serving.py" ml_tests=true image=true
expect "tests/serving_fixtures.py" ml_tests=true
expect "models/manifest.json" ml_tests=false image=false deploy=false
expect "docs/openapi.json" api_tests=true image=true deploy=true pipeline=false
expect "README.md" api_tests=false ml_tests=false pipeline=false pipeline_tests=false investor_model=false deploy=false
expect ".github/workflows/retrain.yml" pipeline=true pipeline_tests=true deploy=false
expect ".github/scripts/changed-areas.sh" investor_model=true pipeline_tests=true
# deploy_pipeline: what the retraining stack on the server runs (trainer, MLflow, Pushgateway, monitoring)
expect "pipeline/retrain.py" deploy_pipeline=true
expect "ml/run.py" deploy_pipeline=true
expect "monitoring/alert_rules.yml" deploy_pipeline=true
expect "deploy/remote-deploy.sh" deploy_pipeline=true
expect "app/main.py" deploy_pipeline=false deploy=true
expect "credit_risk_ui.py" deploy_pipeline=false
expect ".github/workflows/retrain.yml" deploy_pipeline=false
expect "models/investor/manifest.json" deploy_pipeline=false
expect "README.md" deploy_pipeline=false
# The pipeline job runs tests/test_remote_deploy.sh, so the deploy script and its test trigger it.
expect "deploy/remote-deploy.sh" pipeline=true deploy=true pipeline_tests=false
expect "tests/test_remote_deploy.sh" pipeline=true deploy=false deploy_pipeline=false

out="$(bash "$script" --all)"
grep -qx "investor_model=true" <<<"$out" || { echo "FAIL: --all must run investor_model"; failures=$((failures + 1)); }

if [ "$failures" -gt 0 ]; then
  echo "$failures failure(s)"
  exit 1
fi
echo "changed-areas: all cases pass"
