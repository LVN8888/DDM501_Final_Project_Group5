"""Propose a winning investor model through a pull request that changes only models/investor/manifest.json.

python -m pipeline.promote --result result.json
Environment: PIPELINE_PR_TOKEN (the user's PAT), GITHUB_REPOSITORY, GITHUB_SERVER_URL, GITHUB_RUN_ID,
MLFLOW_PUBLIC_URL.
"""

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from ml.config import COST_RATIO
from ml.tracking import REGISTERED_MODEL
from pipeline.datasets import DATASETS

MANIFEST_PATH = "models/investor/manifest.json"
BRANCH_PREFIX = "pipeline/promote-"
BASE = "main"
ROWS = (
    ("AP", "ap", 4),
    ("ROC-AUC", "auc", 4),
    ("Recall", "recall", 4),
    ("Precision", "precision", 4),
    ("False negatives", "false_negatives", 0),
    ("False positives", "false_positives", 0),
    ("Cost", "cost", 0),
    ("EUR result", "eur", 0),
)


def build_manifest(result: dict) -> dict:
    if result.get("status") != "promote":
        raise ValueError(f"only a promoted result has a manifest, got status={result.get('status')}")
    return {
        "model_version": result["version"],
        "model_key": result["model_key"],
        "sha256": result["model_sha256"],
        "data_version": result["data_version"],
        "data_key": f"{DATASETS}v{result['data_version']}/loans.parquet",
        "batch": result["batch"],
        "trigger": result["trigger"],
        "mlflow_run_id": result["mlflow_run_id"],
        "mlflow_model_version": result["mlflow_model_version"],
        "registered_model": REGISTERED_MODEL,
        "train_commit": result["train_commit"],
        "metrics": result["metrics"],
        "decision": result["decision"],
        "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _cell(value, digits, sign=False):
    if value is None:
        return "—"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


def pr_body(result: dict, run_url: str, mlflow_url: str) -> str:
    challenger, champion = result["metrics"]["challenger"], result["metrics"]["champion"]
    lines = [
        f"Retraining proposes investor model `{result['version']}`.",
        "",
        f"- Data version: v{result['data_version']}"
        + (f" (batch {result['batch']})" if result["batch"] else " (no champion yet: first model)"),
        f"- Trigger: {result['trigger']}, training commit `{result['train_commit'][:7]}`",
        f"- MLflow model version {result['mlflow_model_version']} (alias `@challenger`)",
        "",
        "Both models are scored on the same holdout, the newest 20% of the data version "
        f"({challenger['rows']} loans). Cost = {COST_RATIO} × false negatives + false positives.",
        "",
        "| Metric | Champion | Challenger | Delta |",
        "|---|---|---|---|",
    ]
    for label, key, digits in ROWS:
        old = champion.get(key) if champion else None
        new = challenger.get(key)  # results written before a metric existed lack it
        delta = None if old is None or new is None else new - old
        cells = (_cell(old, digits), _cell(new, digits), _cell(delta, digits, sign=True))
        lines.append(f"| {label} | {' | '.join(cells)} |")
    if champion is None:
        lines += ["", "There is no champion yet, so this model is proposed without a comparison."]
    links = [f"[Actions run]({run_url})" if run_url else "", f"[MLflow model]({mlflow_url})" if mlflow_url else ""]
    lines += [
        "",
        " · ".join(link for link in links if link),
        "",
        "CI re-scores the model from R2, checks the manifest and tests the API image with it."
        " Merging sets `@champion` to this version and deploys the API with it.",
    ]
    return "\n".join(lines).strip() + "\n"


class GitHub:
    """The few REST calls the promotion needs, with urllib and a token."""

    def __init__(self, token: str, repo: str, api: str = "https://api.github.com") -> None:
        self.token, self.repo, self.api = token, repo, api.rstrip("/")

    def _call(self, method: str, path: str, body: dict | None = None):
        request = urllib.request.Request(
            f"{self.api}/repos/{self.repo}{path}",
            data=None if body is None else json.dumps(body).encode(),
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read()
        return json.loads(data) if data else None

    def _get_or_none(self, path: str):
        try:
            return self._call("GET", path)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def get_ref(self, branch: str) -> str | None:
        ref = self._get_or_none(f"/git/ref/heads/{urllib.parse.quote(branch)}")
        return ref["object"]["sha"] if ref else None

    def create_or_update_branch(self, branch: str, sha: str) -> None:
        if self.get_ref(branch):
            self._call("PATCH", f"/git/refs/heads/{urllib.parse.quote(branch)}", {"sha": sha, "force": True})
        else:
            self._call("POST", "/git/refs", {"ref": f"refs/heads/{branch}", "sha": sha})

    def put_file(self, branch: str, path: str, content: bytes, message: str) -> None:
        existing = self._get_or_none(f"/contents/{path}?ref={urllib.parse.quote(branch)}")
        body = {"message": message, "content": base64.b64encode(content).decode(), "branch": branch}
        if existing:
            body["sha"] = existing["sha"]
        self._call("PUT", f"/contents/{path}", body)

    def find_open_prs(self, prefix: str) -> list[dict]:
        pulls = self._call("GET", f"/pulls?state=open&base={BASE}&per_page=100")
        return [
            {"number": pr["number"], "head": pr["head"]["ref"]} for pr in pulls if pr["head"]["ref"].startswith(prefix)
        ]

    def create_pr(self, branch: str, title: str, body: str) -> int:
        return self._call("POST", "/pulls", {"title": title, "head": branch, "base": BASE, "body": body})["number"]

    def update_pr(self, number: int, title: str, body: str) -> None:
        self._call("PATCH", f"/pulls/{number}", {"title": title, "body": body})

    def comment(self, number: int, body: str) -> None:
        self._call("POST", f"/issues/{number}/comments", {"body": body})

    def close_pr(self, number: int) -> None:
        self._call("PATCH", f"/pulls/{number}", {"state": "closed"})


def open_pr(api, result: dict, manifest: dict, *, run_url: str = "", mlflow_url: str = "") -> int:
    """Branch from main, commit the manifest, open (or refresh) the PR, close older promotion PRs."""
    branch = f"{BRANCH_PREFIX}{result['version']}"
    title = f"Promote investor model {result['version']}"
    body = pr_body(result, run_url, mlflow_url)
    if api.get_ref(branch) is None:  # resetting an open PR's head to main would make GitHub close it
        api.create_or_update_branch(branch, api.get_ref(BASE))
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    api.put_file(branch, MANIFEST_PATH, content, title)
    open_prs = api.find_open_prs(BRANCH_PREFIX)
    same = [pr["number"] for pr in open_prs if pr["head"] == branch]
    if same:
        number = same[0]
        api.update_pr(number, title, body)
    else:
        number = api.create_pr(branch, title, body)
    for pr in open_prs:
        if pr["head"] != branch:
            api.comment(pr["number"], f"Superseded by #{number}.")
            api.close_pr(pr["number"])
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    result = json.loads(args.result.read_text(encoding="utf-8"))
    if result.get("status") != "promote":
        print(f"Nothing to promote (status={result.get('status')})")
        return 0
    env = os.environ
    for name in ("PIPELINE_PR_TOKEN", "GITHUB_REPOSITORY"):
        if not env.get(name):
            print(f"{name} is not set", file=sys.stderr)
            return 1
    server = env.get("GITHUB_SERVER_URL", "https://github.com")
    run_id = env.get("GITHUB_RUN_ID")
    run_url = f"{server}/{env['GITHUB_REPOSITORY']}/actions/runs/{run_id}" if run_id else ""
    mlflow = env.get("MLFLOW_PUBLIC_URL", "").rstrip("/")
    mlflow_url = f"{mlflow}/#/models/{REGISTERED_MODEL}/versions/{result['mlflow_model_version']}" if mlflow else ""
    api = GitHub(env["PIPELINE_PR_TOKEN"], env["GITHUB_REPOSITORY"])
    number = open_pr(api, result, build_manifest(result), run_url=run_url, mlflow_url=mlflow_url)
    print(f"Pull request #{number}: {server}/{env['GITHUB_REPOSITORY']}/pull/{number}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
