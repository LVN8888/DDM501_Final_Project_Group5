"""infra_check: proves the pipeline infrastructure works, end to end. Trigger it by hand.

1. mlflow_server_up   the MLflow server answers on 127.0.0.1:5000.
2. ml_environment     the training virtualenv (/opt/ml-venv) has Python 3.12 and exactly the
                      versions pinned in requirements-ml.txt (the ones ml.registry check compares).
3. mlflow_roundtrip   from that virtualenv: log a run with a parameter, a metric and an artifact
                      to the experiment "infra-check", then read it back. This exercises the
                      Postgres backend store and the artifact store behind the server.
"""

from __future__ import annotations

import os

from airflow.sdk import dag, task

ML_PYTHON = os.environ.get("ML_PYTHON", "/opt/ml-venv/bin/python")
MLFLOW_URL = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


@dag(
    dag_id="infra_check",
    schedule=None,
    catchup=False,
    is_paused_upon_creation=False,
    tags=["infra"],
    doc_md=__doc__,
)
def infra_check():
    @task
    def mlflow_server_up() -> str:
        import urllib.request

        with urllib.request.urlopen(f"{MLFLOW_URL}/health", timeout=10) as response:
            body = response.read().decode().strip()
        if body != "OK":
            raise RuntimeError(f"MLflow /health answered {body!r}")
        return body

    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def ml_environment() -> dict:
        import importlib.metadata
        import platform
        import re

        from ml.registry import REQUIREMENTS

        pins = {}
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            match = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
            if match:
                pins[match.group(1)] = match.group(2)
        installed = {name: importlib.metadata.version(name) for name in pins}
        wrong = {name: (installed[name], pin) for name, pin in pins.items() if installed[name] != pin}
        python = ".".join(platform.python_version_tuple()[:2])
        if python != "3.12" or wrong:
            raise RuntimeError(f"training env mismatch: python {python}, (installed, pinned) {wrong}")
        print(f"python {python}; pinned packages match: {installed}")
        return {"python": python, "packages": installed}

    @task.external_python(python=ML_PYTHON, expect_airflow=False)
    def mlflow_roundtrip(environment: dict) -> str:
        import os

        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
        mlflow.set_experiment("infra-check")
        with mlflow.start_run(run_name="infra-check") as run:
            mlflow.log_param("python", environment["python"])
            mlflow.log_metric("ok", 1.0)
            mlflow.log_dict(environment, "environment.json")
        stored = mlflow.get_run(run.info.run_id)
        artifacts = [a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)]
        if stored.data.metrics.get("ok") != 1.0 or "environment.json" not in artifacts:
            raise RuntimeError(f"run {run.info.run_id} was not stored correctly: {artifacts}")
        print(f"MLflow run {run.info.run_id} stored with artifacts {artifacts}")
        return run.info.run_id

    mlflow_server_up() >> mlflow_roundtrip(ml_environment())


infra_check()
