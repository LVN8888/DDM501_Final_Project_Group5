"""MLflow tracking of the investor workflow, on synthetic data and a temporary local store."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml import tracking
from ml.config import LOAN_INPUTS
from ml.run import run
from ml.split import prepare_loans, split_loans
from tests.test_investor import loans

HAS_MLFLOW = importlib.util.find_spec("mlflow") is not None


class EnvironmentTests(unittest.TestCase):
    def test_disabled_without_tracking_uri(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(tracking.enabled())
        with patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "https://mlflow.example"}, clear=True):
            self.assertTrue(tracking.enabled())

    def test_env_file_fills_only_missing_variables(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("# comment\nA=from-file\nB='quoted value'\n\nC=from-file\n", encoding="utf-8")
            with patch.dict(os.environ, {"C": "already set"}, clear=True):
                tracking.load_env_file(path)
                self.assertEqual(os.environ["A"], "from-file")
                self.assertEqual(os.environ["B"], "quoted value")
                self.assertEqual(os.environ["C"], "already set")
            tracking.load_env_file(Path(directory) / "missing.env")  # no error


@unittest.skipUnless(HAS_MLFLOW, "mlflow is not installed")
class TrackingTests(unittest.TestCase):
    def test_run_without_tracking_uri_logs_nothing(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {}, clear=True),
            patch("ml.run.load_loans", return_value=loans()),
            patch("ml.tracking.log_training") as log_training,
            threadpool_limits(1),
        ):
            report = run(output=Path(directory), trials=1)
        log_training.assert_not_called()
        self.assertNotIn("mlflow_run_id", report)

    def test_unreachable_server_stops_before_training(self):
        with (
            patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "https://mlflow.example"}),
            patch("ml.tracking.check_connection", side_effect=RuntimeError("unreachable")),
            patch("ml.run.load_loans") as load_loans,
        ):
            with self.assertRaisesRegex(RuntimeError, "unreachable"):
                run(output=Path(tempfile.gettempdir()) / "unused", trials=1)
        load_loans.assert_not_called()

    def test_workflow_logs_parent_children_artifacts_and_model(self):
        import mlflow

        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "mlruns"
            env = {"MLFLOW_TRACKING_URI": store.as_uri(), "MLFLOW_ALLOW_FILE_STORE": "true"}
            with (
                patch.dict(os.environ, env),
                patch("ml.run.load_loans", return_value=loans()),
                threadpool_limits(1),
            ):
                report = run(output=Path(directory) / "out", trials=1)

                parent_id = report["mlflow_run_id"]
                client = mlflow.MlflowClient()
                parent = client.get_run(parent_id)
                cost = report["stages"]["Calibrated cost"]

                self.assertEqual(parent.data.tags["selected_model"], report["selected_model"])
                self.assertEqual(parent.data.tags["trigger"], "manual")
                self.assertEqual(parent.data.metrics["holdout_cost"], cost["cost"])
                self.assertAlmostEqual(parent.data.metrics["holdout_ap"], cost["ap"])
                self.assertAlmostEqual(parent.data.metrics["cost_threshold"], report["cost_threshold"])
                self.assertEqual(int(parent.data.params["holdout_rows"]), cost["rows"])
                self.assertEqual(parent.data.params["trials"], "1")

                children = mlflow.search_runs(
                    experiment_ids=[parent.info.experiment_id],
                    filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
                )
                comparison = pd.read_csv(Path(directory) / "out" / "model_comparison.csv")
                self.assertEqual(len(children), len(comparison))
                self.assertEqual(set(children["tags.mlflow.runName"]), set(comparison["Model"]))
                selected = children.loc[children["tags.selected"] == "true", "tags.mlflow.runName"].tolist()
                self.assertEqual(selected, [report["selected_model"]])

                artifacts = {item.path for item in client.list_artifacts(parent_id)}
                self.assertIn("evaluation.csv", artifacts)
                self.assertIn("figures", artifacts)
                self.assertNotIn("credit_risk_assessment.csv", artifacts)

                versions = client.search_model_versions(f"name = '{tracking.REGISTERED_MODEL}'")
                self.assertEqual([v.run_id for v in versions], [parent_id])

                registered = mlflow.sklearn.load_model(f"models:/{tracking.REGISTERED_MODEL}/1")
                bundle = joblib.load(Path(directory) / "out" / "investor_credit_risk.joblib")
                _, test = split_loans(prepare_loans(loans()))
                np.testing.assert_allclose(
                    registered.predict_proba(test[LOAN_INPUTS])[:, 1],
                    bundle["model"].predict_proba(test[LOAN_INPUTS])[:, 1],
                )


if __name__ == "__main__":
    unittest.main()
