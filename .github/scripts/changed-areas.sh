#!/usr/bin/env bash
# Which CI jobs a change needs. Reads changed paths (one per line) on stdin and prints
# `<job>=true|false` lines for $GITHUB_OUTPUT. `--all` runs every job (manual runs, or when the
# changed files cannot be listed).
#
#   git diff --name-only origin/main...HEAD | bash .github/scripts/changed-areas.sh
set -euo pipefail

api=false ml=false image=false ui=false monitoring=false eda=false deploy=false ci=false
trainer=false retrain_workflow=false pipeline_tests=false investor_model=false deploy_script=false champion=false

if [ "${1:-}" = "--all" ]; then
  ci=true
else
  while IFS= read -r path; do
    case "$path" in
      app/rules/*) api=true trainer=true ;;
      # tests/test_api.py compares docs/openapi.json with the spec app/ generates.
      app/* | requirements.txt | tests/test_api.py | tests/test_rules.py | docs/openapi.json) api=true ;;
      ml/* | requirements-ml.txt | tests/test_serving.py | tests/serving_fixtures.py) ml=true ;;
      tests/test_tracking.py | tests/test_investor.py) ml=true ;;
      # The @champion the API serves: re-score it, then build and deploy the image with it.
      models/investor/manifest.json) investor_model=true champion=true ;;
      Dockerfile) image=true ;;
      .dockerignore) image=true ui=true trainer=true ;;
      credit_risk_ui.py | Dockerfile.ui | requirements-ui.txt | .streamlit/*) ui=true ;;
      monitoring/*) monitoring=true ;;
      eda/* | requirements-dev.txt) eda=true ;;
      pipeline/* | Dockerfile.trainer) trainer=true ;;  # the code in the trainer image on the server
      tests/test_pipeline_* | tests/pipeline_fixtures.py) pipeline_tests=true ;;
      .github/workflows/retrain.yml) retrain_workflow=true ;;
      deploy/docker-compose.yml | deploy/Caddyfile | deploy/mlflow/* | deploy/postgres/*) deploy=true trainer=true ;;
      deploy/remote-deploy.sh) deploy=true deploy_script=true ;;
      tests/test_remote_deploy.sh) deploy_script=true ;;
      deploy/* | .github/workflows/deploy.yml) deploy=true ;;
      .github/workflows/ci-cd.yml | .github/scripts/*) ci=true ;;
    esac
  done
fi

any() {
  for flag in "$@"; do
    if [ "$flag" = true ]; then echo true; return; fi
  done
  echo false
}

# A change to the pipeline itself runs everything.
echo "api_tests=$(any "$api" "$monitoring" "$ci")"
echo "ml_tests=$(any "$ml" "$api" "$ci")"
# The image contains app/ and the @champion, so it is rebuilt (with the champion verified first) for either.
echo "image=$(any "$api" "$ml" "$image" "$champion" "$ci")"
echo "ui=$(any "$ui" "$api" "$ci")"  # the UI imports app.schemas
echo "eda=$(any "$eda" "$ci")"
# The trainer image contains ml/, pipeline/ and requirements-ml.txt; the retrain workflow runs it.
# The job also tests deploy/remote-deploy.sh.
echo "pipeline=$(any "$trainer" "$ml" "$retrain_workflow" "$deploy_script" "$ci")"
echo "pipeline_tests=$(any "$trainer" "$pipeline_tests" "$ml" "$retrain_workflow" "$ci")"
# models/investor/manifest.json: re-score the proposed model (PR), set @champion (push to main).
echo "investor_model=$(any "$investor_model" "$ci")"
echo "deploy=$(any "$api" "$ml" "$image" "$champion" "$ui" "$monitoring" "$deploy" "$trainer" "$ci")"
# The retraining stack on the server (trainer image, MLflow, Pushgateway, monitoring), deployed
# without the API so that a model the API cannot serve does not hold it back.
echo "deploy_pipeline=$(any "$trainer" "$ml" "$monitoring" "$deploy" "$ci")"
