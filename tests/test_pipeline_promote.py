"""Promotion PR content, the GitHub calls behind it, and the CI check of the investor manifest."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import base64
import hashlib
import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

from pipeline.compare import score
from pipeline.datasets import write_version
from pipeline.promote import BRANCH_PREFIX, MANIFEST_PATH, build_manifest, open_pr, pr_body
from pipeline.storage import MemoryStore
from pipeline.verify import main as verify_main
from pipeline.verify import save_bundle, verify
from tests.pipeline_fixtures import canonical_loans

CHAMPION = dict(rows=100, ap=0.2, auc=0.7, precision=0.3, recall=0.25, false_negatives=40, false_positives=30, cost=230)
CHALLENGER = dict(
    rows=100, ap=0.21, auc=0.72, precision=0.32, recall=0.3, false_negatives=35, false_positives=33, cost=208
)


def result(**changes):
    return {
        "status": "promote",
        "version": "20261216T220000Z-abcdef1",
        "mlflow_run_id": "run123",
        "mlflow_model_version": 4,
        "data_version": 2,
        "batch": "2025-06",
        "trigger": "batch",
        "dataset_rows": 1000,
        "metrics": {"challenger": CHALLENGER, "champion": CHAMPION},
        "decision": {"decision": "promote", "cost_delta": -22, "ap_delta": 0.01},
        "model_key": "pipeline/investor/models/20261216T220000Z-abcdef1/investor_credit_risk.joblib",
        "model_sha256": "ab" * 32,
        "train_commit": "abcdef1234567",
        "error": None,
        **changes,
    }


class FakeGitHub:
    def __init__(self, branches=(), prs=()):
        self.refs = {"main": "mainsha", **{name: "oldsha" for name in branches}}
        self.prs = [dict(pr) for pr in prs]
        self.calls = []

    def get_ref(self, branch):
        return self.refs.get(branch)

    def create_or_update_branch(self, branch, sha):
        self.calls.append(("branch", branch, sha))
        self.refs[branch] = sha

    def put_file(self, branch, path, content, message):
        self.calls.append(("file", branch, path, content, message))

    def find_open_prs(self, prefix):
        return [pr for pr in self.prs if pr["state"] == "open" and pr["head"].startswith(prefix)]

    def create_pr(self, branch, title, body):
        number = 100 + len(self.prs)
        self.prs.append({"number": number, "head": branch, "state": "open", "title": title, "body": body})
        self.calls.append(("create_pr", branch, title))
        return number

    def update_pr(self, number, title, body):
        self.calls.append(("update_pr", number, title))

    def comment(self, number, body):
        self.calls.append(("comment", number, body))

    def close_pr(self, number):
        self.calls.append(("close", number))
        next(pr for pr in self.prs if pr["number"] == number)["state"] = "closed"


class ConstantModel:
    def predict_proba(self, frame):
        p = np.full(len(frame), 0.3)
        p[: len(frame) // 3] = 0.6
        return np.column_stack([1 - p, p])


class ManifestTests(unittest.TestCase):
    def test_manifest_fields(self):
        manifest = build_manifest(result())
        expected = {
            "model_version",
            "model_key",
            "sha256",
            "data_version",
            "mlflow_run_id",
            "mlflow_model_version",
            "train_commit",
            "metrics",
            "decision",
            "promoted_at",
        }
        self.assertLessEqual(expected, set(manifest))
        self.assertEqual(manifest["model_version"], "20261216T220000Z-abcdef1")
        self.assertEqual(manifest["sha256"], "ab" * 32)
        self.assertEqual(manifest["data_key"], "pipeline/investor/datasets/v2/loans.parquet")
        self.assertEqual(manifest["metrics"]["champion"]["cost"], 230)

    def test_manifest_refuses_non_promote(self):
        with self.assertRaises(ValueError):
            build_manifest(result(status="keep_champion"))

    def test_pr_body_table(self):
        body = pr_body(
            result(), "https://github.com/o/r/actions/runs/1", "https://mlflow.example/#/models/x/versions/4"
        )
        self.assertIn("| Metric | Champion | Challenger | Delta |", body)
        self.assertIn("| Cost | 230 | 208 | -22 |", body)
        self.assertIn("| AP | 0.2000 | 0.2100 | +0.0100 |", body)
        for row in ("ROC-AUC", "Recall", "Precision", "False negatives", "False positives"):
            self.assertIn(f"| {row} |", body)
        self.assertIn("https://github.com/o/r/actions/runs/1", body)
        self.assertIn("https://mlflow.example/#/models/x/versions/4", body)
        self.assertIn("@champion", body)

    def test_pr_body_without_champion(self):
        body = pr_body(result(metrics={"challenger": CHALLENGER, "champion": None}, trigger="bootstrap"), "", "")
        self.assertIn("| Cost | — | 208 | — |", body)
        self.assertIn("no champion", body)


class OpenPrTests(unittest.TestCase):
    def test_open_pr_creates_branch_file_and_pr(self):
        api, res = FakeGitHub(), result()
        number = open_pr(api, res, build_manifest(res))
        branch = f"{BRANCH_PREFIX}{res['version']}"
        self.assertEqual(api.calls[0], ("branch", branch, "mainsha"))
        kind, on, path, content, _ = api.calls[1]
        self.assertEqual((kind, on, path), ("file", branch, MANIFEST_PATH))
        self.assertIn(b'"model_version": "20261216T220000Z-abcdef1"', content)
        self.assertEqual(api.calls[2], ("create_pr", branch, f"Promote investor model {res['version']}"))
        self.assertEqual(number, 100)

    def test_open_pr_reuses_existing_branch(self):
        res = result()
        branch = f"{BRANCH_PREFIX}{res['version']}"
        api = FakeGitHub(branches=[branch], prs=[{"number": 7, "head": branch, "state": "open"}])
        number = open_pr(api, res, build_manifest(res))
        self.assertEqual(number, 7)
        self.assertNotIn("create_pr", [call[0] for call in api.calls])
        self.assertIn(("update_pr", 7, f"Promote investor model {res['version']}"), api.calls)
        self.assertNotIn(("close", 7), api.calls)
        # resetting the head to main's commit would make GitHub close the PR: only add a commit
        self.assertNotIn("branch", [call[0] for call in api.calls])
        self.assertEqual(api.refs[branch], "oldsha")
        self.assertIn("file", [call[0] for call in api.calls])

    def test_open_pr_closes_older_promotions(self):
        older = [
            {"number": 5, "head": f"{BRANCH_PREFIX}20261201T000000Z-1111111", "state": "open"},
            {"number": 6, "head": "feature/other", "state": "open"},
        ]
        api = FakeGitHub(prs=older)
        number = open_pr(api, result(), build_manifest(result()))
        self.assertIn(("comment", 5, f"Superseded by #{number}."), api.calls)
        self.assertIn(("close", 5), api.calls)
        self.assertNotIn(("close", 6), api.calls)


class GitHubClientTests(unittest.TestCase):
    def test_open_pr_through_rest_calls(self):
        from pipeline.promote import GitHub

        calls = []
        replies = {
            ("GET", "/git/ref/heads/main"): {"object": {"sha": "mainsha"}},
            ("POST", "/git/refs"): {},
            ("PUT", "/contents/models/investor/manifest.json"): {},
            ("GET", "/pulls?state=open&base=main&per_page=100"): [
                {"number": 3, "head": {"ref": "pipeline/promote-old"}},
                {"number": 4, "head": {"ref": "feature/x"}},
            ],
            ("POST", "/pulls"): {"number": 9},
            ("POST", "/issues/3/comments"): {},
            ("PATCH", "/pulls/3"): {},
        }

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def urlopen(request, timeout):
            path = request.full_url.removeprefix("https://api.github.com/repos/o/r")
            body = json.loads(request.data) if request.data else None
            calls.append((request.get_method(), path, body))
            key = (request.get_method(), path)
            if key not in replies:
                raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
            self.assertEqual(request.get_header("Authorization"), "Bearer t0ken")
            return Response(json.dumps(replies[key]).encode())

        res = result()
        with patch("urllib.request.urlopen", urlopen):
            number = open_pr(GitHub("t0ken", "o/r"), res, build_manifest(res))
        self.assertEqual(number, 9)
        branch = f"{BRANCH_PREFIX}{res['version']}"
        made = [c for c in calls if c[:2] == ("POST", "/git/refs")]
        self.assertEqual(made[0][2], {"ref": f"refs/heads/{branch}", "sha": "mainsha"})
        put = next(c for c in calls if c[0] == "PUT")
        self.assertEqual(put[2]["branch"], branch)
        self.assertNotIn("sha", put[2])
        self.assertIn(b"20261216T220000Z-abcdef1", base64.b64decode(put[2]["content"]))
        pr = next(c for c in calls if c[:2] == ("POST", "/pulls"))
        self.assertEqual((pr[2]["head"], pr[2]["base"]), (branch, "main"))
        self.assertIn(("PATCH", "/pulls/3", {"state": "closed"}), calls)
        self.assertNotIn("/pulls/4", [c[1] for c in calls])


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        write_version(self.store, 2, canonical_loans(end="2024-12-31"), parent=None, batch=None)
        buffer = io.BytesIO()
        joblib.dump({"model": ConstantModel(), "cost_threshold": 0.5}, buffer)
        self.bundle = buffer.getvalue()
        self.store.put_bytes(result()["model_key"], self.bundle)

    def manifest(self, **changes):
        from ml.split import prepare_loans, split_loans
        from pipeline.datasets import read_version

        frame, _ = read_version(self.store, 2)
        _, holdout = split_loans(prepare_loans(frame))
        metrics = {"challenger": score(ConstantModel(), 0.5, holdout), "champion": None}
        res = result(model_sha256=hashlib.sha256(self.bundle).hexdigest(), metrics=metrics)
        return {**build_manifest(res), **changes}

    def test_verify_accepts_matching_manifest(self):
        self.assertEqual(verify(self.store, self.manifest()), [])

    def test_verify_detects_sha_mismatch(self):
        problems = verify(self.store, self.manifest(sha256="00" * 32))
        self.assertTrue(any("sha256" in p for p in problems), problems)

    def test_verify_detects_metric_mismatch(self):
        manifest = self.manifest()
        manifest["metrics"]["challenger"]["false_negatives"] += 1
        problems = verify(self.store, manifest)
        self.assertTrue(any("false_negatives" in p for p in problems), problems)

    def test_verify_ignores_a_cost_written_with_another_ratio(self):
        """A manifest from the 5:1 era re-scores cleanly: the same errors give another cost at 3:1."""
        manifest = self.manifest()
        challenger = manifest["metrics"]["challenger"]
        challenger["cost"] = 5 * challenger["false_negatives"] + challenger["false_positives"]
        self.assertEqual(verify(self.store, manifest), [])

    def test_save_bundle_writes_the_checked_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "investor" / "investor_credit_risk.joblib"
            save_bundle(self.store, self.manifest(), path)
            self.assertEqual(path.read_bytes(), self.bundle)

    def test_save_bundle_refuses_a_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bundle.joblib"
            with self.assertRaisesRegex(ValueError, "0000"):
                save_bundle(self.store, self.manifest(sha256="00" * 32), path)
            self.assertFalse(path.exists())

    def cli(self, manifest, *args, store=None):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            bundle_path = Path(directory) / "out" / "investor_credit_risk.joblib"
            with patch("pipeline.verify.R2Store", return_value=store or self.store):
                code = verify_main(["--manifest", str(manifest_path), *args, str(bundle_path)])
            return code, bundle_path.read_bytes() if bundle_path.exists() else None

    def test_cli_save_writes_the_bundle_after_rescoring(self):
        self.assertEqual(self.cli(self.manifest(), "--save"), (0, self.bundle))

    def test_cli_save_writes_nothing_when_the_rescore_differs(self):
        manifest = self.manifest()
        manifest["metrics"]["challenger"]["false_positives"] += 1
        self.assertEqual(self.cli(manifest, "--save"), (1, None))

    def test_cli_pull_checks_the_hash_without_reading_the_dataset(self):
        models_only = MemoryStore()
        models_only.put_bytes(result()["model_key"], self.bundle)
        self.assertEqual(self.cli(self.manifest(), "--pull", store=models_only), (0, self.bundle))
        self.assertEqual(self.cli(self.manifest(sha256="00" * 32), "--pull", store=models_only), (1, None))

    def test_cli_reads_r2_settings_from_the_dotenv_file(self):  # make pull-model on a laptop
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, clear=False) as env:
            env.pop("R2_BUCKET", None)
            (Path(root) / ".env").write_text("R2_BUCKET=from-dotenv\n", encoding="utf-8")
            with patch("pipeline.verify.ROOT", Path(root)), patch("pipeline.verify.R2Store") as store:
                store.return_value = self.store
                manifest_path = Path(root) / "manifest.json"
                manifest_path.write_text(json.dumps(self.manifest()), encoding="utf-8")
                verify_main(["--manifest", str(manifest_path), "--pull", str(Path(root) / "bundle.joblib")])
            self.assertEqual(store.call_args.args[0]["R2_BUCKET"], "from-dotenv")


if __name__ == "__main__":
    unittest.main()
