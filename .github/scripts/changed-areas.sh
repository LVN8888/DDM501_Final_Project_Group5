#!/usr/bin/env bash
# Which CI jobs a change needs. Reads changed paths (one per line) on stdin and prints
# `<job>=true|false` lines for $GITHUB_OUTPUT. `--all` runs every job (manual runs, or when the
# changed files cannot be listed).
#
#   git diff --name-only origin/main...HEAD | bash .github/scripts/changed-areas.sh
set -euo pipefail

api=false ml=false image=false ui=false monitoring=false eda=false deploy=false pipeline=false ci=false

if [ "${1:-}" = "--all" ]; then
  ci=true
else
  while IFS= read -r path; do
    case "$path" in
      app/* | requirements.txt | tests/test_api.py | tests/test_rules.py) api=true ;;
      ml/* | requirements-ml.txt | models/manifest.json | tests/test_ml.py | tests/test_registry.py | tests/test_serving.py) ml=true ;;
      Dockerfile) image=true ;;
      .dockerignore) image=true ui=true pipeline=true ;;
      credit_risk_ui.py | Dockerfile.ui | requirements-ui.txt | .streamlit/*) ui=true ;;
      monitoring/*) monitoring=true ;;
      eda/* | requirements-dev.txt) eda=true ;;
      pipeline/* | Dockerfile.airflow | requirements-pipeline.txt) pipeline=true ;;
      deploy/docker-compose.yml | deploy/Caddyfile | deploy/mlflow/* | deploy/postgres/*) deploy=true pipeline=true ;;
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
# The image contains app/ and the model, so it is rebuilt (with the model evaluated first) for either.
echo "image=$(any "$api" "$ml" "$image" "$ci")"
echo "ui=$(any "$ui" "$api" "$ci")"  # the UI imports app.schemas
echo "eda=$(any "$eda" "$ci")"
# The Airflow image contains ml/ and requirements-ml.txt (the training virtualenv).
echo "pipeline=$(any "$pipeline" "$ml" "$ci")"
echo "deploy=$(any "$api" "$ml" "$image" "$ui" "$monitoring" "$deploy" "$pipeline" "$ci")"
