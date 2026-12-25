"""One retraining run end to end: fake R2 (MemoryStore), a temporary MLflow file store, synthetic loans."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from threadpoolctl import threadpool_limits

from ml import tracking
from ml.config import LOAN_TARGET
from pipeline import config
from pipeline.bootstrap import bootstrap
from pipeline.datasets import latest_version, read_version
from pipeline.storage import MemoryStore
from tests.pipeline_fixtures import canonical_loans

HAS_MLFLOW = importlib.util.find_spec("mlflow") is not None
P = config.PREFIX


def parquet(frame):
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


@unittest.skipUnless(HAS_MLFLOW, "mlflow is not installed")
class RetrainTests(unittest.TestCase):
    def setUp(self):
        import mlflow

        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        env = {
            "MLFLOW_TRACKING_URI": (root / "mlruns").as_uri(),
            "MLFLOW_ALLOW_FILE_STORE": "true",
            "TRAIN_COMMIT": "abcdef1234567",
            "PUSHGATEWAY_URL": "",
        }
        for context in (
            patch.dict(os.environ, env),
            patch("pipeline.contract.MIN_BATCH_ROWS", 20),  # one loan a day keeps training fast
            patch("pipeline.config.RETRAIN_TRIALS", 1),  # the server default (25) is too slow here
            threadpool_limits(1),
        ):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)
        self.store = MemoryStore()
        self.loans = canonical_loans(end="2025-10-31", per_day=1)
        bootstrap(self.store, self.loans)
        self.client = mlflow.MlflowClient()
        self.workdir = root / "work"

    def retrain(self, **kwargs):
        from pipeline.retrain import retrain

        return retrain(self.store, workdir=self.workdir, **kwargs)

    def land(self, month, frame=None):
        frame = self.store.get_bytes(f"{P}source/{month}.parquet") if frame is None else parquet(frame)
        self.store.put_bytes(f"{P}landing/{month}.parquet", frame)

    def fake_champion(self, source="file:///nowhere/model"):
        """A registered version with no loadable model behind it."""
        name = tracking.REGISTERED_MODEL
        try:
            self.client.create_registered_model(name)
        except Exception:
            pass
        version = self.client.create_model_version(name, source)
        self.client.set_registered_model_alias(name, "champion", version.version)

    def test_no_batch_with_champion(self):
        self.fake_champion()
        result = self.retrain()
        self.assertEqual(result["status"], "no_batch")
        self.assertIsNone(result["mlflow_run_id"])
        self.assertEqual(latest_version(self.store), 1)

    def test_bootstrap_without_champion_promotes_and_sets_challenger_alias(self):
        result = self.retrain()
        self.assertEqual(result["status"], "promote")
        self.assertEqual((result["trigger"], result["data_version"], result["batch"]), ("bootstrap", 1, None))
        self.assertTrue(result["version"].endswith("-abcdef1"))
        self.assertIsNone(result["metrics"]["champion"])
        bundle = self.store.get_bytes(result["model_key"])
        self.assertEqual(result["model_key"], f"{P}models/{result['version']}/investor_credit_risk.joblib")
        self.assertEqual(result["model_sha256"], hashlib.sha256(bundle).hexdigest())
        alias = self.client.get_model_version_by_alias(tracking.REGISTERED_MODEL, "challenger")
        self.assertEqual(str(alias.version), str(result["mlflow_model_version"]))
        self.assertEqual(alias.run_id, result["mlflow_run_id"])
        run = self.client.get_run(result["mlflow_run_id"])
        self.assertEqual(run.data.tags["trigger"], "bootstrap")
        self.assertEqual(run.data.tags["data_version"], "1")
        self.assertEqual(run.data.tags["decision"], "promote")
        self.assertEqual(result["dataset_rows"], read_version(self.store, 1)[1]["rows"])

    def test_release_next_moves_oldest_unreleased_month(self):
        from pipeline.retrain import release_next

        self.assertEqual(release_next(self.store), "2025-06")
        self.assertEqual(self.store.list(f"{P}landing/"), [f"{P}landing/2025-06.parquet"])
        self.assertTrue(self.store.exists(f"{P}source/2025-06.parquet"))
        self.store.move(f"{P}landing/2025-06.parquet", f"{P}processed/2025-06.parquet")
        self.assertEqual(release_next(self.store), "2025-07")
        self.assertEqual(release_next(self.store), "2025-08")  # 2025-07 still waits in landing
        for month in ("2025-09", "2025-10"):
            self.assertEqual(release_next(self.store), month)
        self.assertIsNone(release_next(self.store))

    def test_rejected_batch_goes_to_rejected_with_reason(self):
        import mlflow

        broken = self.loans.loc[self.loans["loan_issued_at"].dt.strftime("%Y-%m") == "2025-06"].copy()
        broken[LOAN_TARGET] = 0.0
        self.land("2025-06", broken)
        result = self.retrain()
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(self.store.list(f"{P}landing/"), [])
        reason = json.loads(self.store.get_bytes(f"{P}rejected/2025-06/reason.json"))
        self.assertTrue(any("both outcomes" in p for p in reason["problems"]))
        self.assertTrue(self.store.exists(f"{P}rejected/2025-06/2025-06.parquet"))
        self.assertEqual(latest_version(self.store), 1)
        runs = mlflow.search_runs(experiment_names=["investor-ingest"])
        self.assertEqual(runs["tags.status"].tolist(), ["rejected"])
        self.assertEqual(runs["tags.batch"].tolist(), ["2025-06"])

    def test_accepted_batch_creates_next_version_and_moves_to_processed(self):
        first = self.retrain()
        self.client.set_registered_model_alias(tracking.REGISTERED_MODEL, "champion", first["mlflow_model_version"])
        result = self.retrain(release_next=True)
        self.assertIn(result["status"], {"promote", "keep_champion"})
        self.assertEqual((result["data_version"], result["batch"], result["trigger"]), (2, "2025-06", "batch"))
        frame, info = read_version(self.store, 2)
        self.assertEqual((info["parent"], info["batches"]), (1, ["2025-06"]))
        june = (self.loans["loan_issued_at"].dt.strftime("%Y-%m") == "2025-06").sum()
        self.assertEqual(len(frame), read_version(self.store, 1)[1]["rows"] + june)
        self.assertEqual(self.store.list(f"{P}landing/"), [])
        self.assertTrue(self.store.exists(f"{P}processed/2025-06.parquet"))
        champion, challenger = result["metrics"]["champion"], result["metrics"]["challenger"]
        self.assertEqual(champion["rows"], challenger["rows"])
        run = self.client.get_run(result["mlflow_run_id"])
        self.assertEqual(run.data.metrics["champion_holdout_cost"], champion["cost"])
        self.assertEqual(run.data.metrics["cost_delta"], challenger["cost"] - champion["cost"])
        self.assertEqual(run.data.tags["decision"], result["status"])
        self.assertEqual(run.data.tags["batch"], "2025-06")

    def test_keep_champion_uploads_nothing(self):
        self.land("2025-06")
        keep = {"decision": "keep_champion", "cost_delta": 5, "ap_delta": -0.02}
        with patch("pipeline.compare.decide", return_value=keep):
            result = self.retrain()
        self.assertEqual(result["status"], "keep_champion")
        self.assertIsNone(result["model_key"])
        self.assertEqual(self.store.list(f"{P}models/"), [])
        self.assertNotIn("challenger", self.client.get_registered_model(tracking.REGISTERED_MODEL).aliases)
        self.assertEqual(latest_version(self.store), 2)

    def test_rerun_after_crash_trains_the_ingested_version(self):
        from pipeline.datasets import write_version

        june = self.store.get_bytes(f"{P}source/2025-06.parquet")
        v1, _ = read_version(self.store, 1)
        write_version(self.store, 2, pd.concat([v1, pd.read_parquet(io.BytesIO(june))]), parent=1, batch="2025-06")
        self.land("2025-06")  # crashed after writing v2, before moving the batch
        result = self.retrain()
        self.assertEqual(result["status"], "promote")  # no champion: the crash must not skip training v2
        self.assertEqual((result["data_version"], result["batch"], result["trigger"]), (2, "2025-06", "batch"))
        self.assertEqual(latest_version(self.store), 2)  # no v3 with the same rows
        self.assertEqual(self.store.list(f"{P}landing/"), [])
        self.assertTrue(self.store.exists(f"{P}processed/2025-06.parquet"))
        self.assertEqual(self.store.list(f"{P}rejected/"), [])

    def test_unloadable_champion_fails(self):
        self.fake_champion()
        self.land("2025-06")
        result = self.retrain()
        self.assertEqual(result["status"], "failed")
        self.assertIn("champion", result["error"])
        self.assertEqual(latest_version(self.store), 1)
        self.assertTrue(self.store.exists(f"{P}landing/2025-06.parquet"))

    def test_scan_reports_whether_there_is_work(self):
        from pipeline.retrain import scan

        self.assertTrue(scan(self.store)["work"])  # no champion yet: bootstrap training
        self.fake_champion()
        self.assertEqual(scan(self.store)["work"], False)
        self.assertTrue(scan(self.store, release_next=True)["work"])
        self.land("2025-06")
        found = scan(self.store)
        self.assertTrue(found["work"])
        self.assertEqual(found["landing"], ["2025-06"])
        self.assertEqual(found["unreleased"], ["2025-07", "2025-08", "2025-09", "2025-10"])
        self.assertTrue(found["champion"])

    def test_scan_only_cli_writes_github_output(self):
        from pipeline import retrain as module

        self.fake_champion()
        output = Path(self.folder.name) / "github_output"
        with (
            patch.object(module, "R2Store", return_value=self.store),
            patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}),
        ):
            self.assertEqual(module.main(["--scan-only"]), 0)
        self.assertEqual(output.read_text(), "work=false\n")
        self.assertEqual(self.store.list(f"{P}landing/"), [])  # scanning never releases or trains

    def test_cli_exit_code_and_result_file(self):
        from pipeline import retrain as module

        path = Path(self.folder.name) / "result.json"
        with patch.object(module, "R2Store", return_value=self.store):
            self.fake_champion()
            self.land("2025-06")
            self.assertEqual(module.main(["--result", str(path)]), 2)
        self.assertEqual(json.loads(path.read_text())["status"], "failed")


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_writes_v1_and_months_and_refuses_twice(self):
        store, loans = MemoryStore(), canonical_loans(per_day=1)
        bootstrap(store, loans)
        _, info = read_version(store, 1)
        self.assertLess(info["issued_to"], "2025-06-01")
        sources = [key.rsplit("/", 1)[1] for key in store.list(f"{P}source/")]
        self.assertEqual(sources, [f"2025-{m:02d}.parquet" for m in range(6, 11)])
        with self.assertRaises(FileExistsError):
            bootstrap(store, loans)


if __name__ == "__main__":
    unittest.main()
