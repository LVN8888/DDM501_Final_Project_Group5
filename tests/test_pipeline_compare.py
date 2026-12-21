"""Champion vs challenger: one scoring function, one decision rule."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from threadpoolctl import threadpool_limits

from ml.data_cleaning import prepare_loans
from ml.run import run
from ml.split import split_loans
from pipeline.compare import decide, score
from tests.test_investor import loans


def metrics(cost, ap):
    return {"cost": cost, "ap": ap}


class ScoreTests(unittest.TestCase):
    def test_score_matches_evaluate_stage(self):
        raw = loans()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ml.run.load_loans", return_value=raw),
            threadpool_limits(1),
        ):
            report = run(output=Path(directory), trials=1)
            bundle = joblib.load(Path(directory) / "investor_credit_risk.joblib")
        _, holdout = split_loans(prepare_loans(raw))
        result = score(bundle["model"], report["cost_threshold"], holdout)
        stage = report["stages"]["Calibrated cost"]
        for key in ("rows", "false_negatives", "false_positives", "cost", "eur"):
            self.assertEqual(result[key], stage[key], key)
        for key in ("ap", "auc", "precision", "recall"):
            self.assertAlmostEqual(result[key], stage[key], places=12, msg=key)


class DecideTests(unittest.TestCase):
    def test_decide_without_champion_promotes(self):
        self.assertEqual(decide(metrics(100, 0.2), None)["decision"], "promote")

    def test_decide_needs_one_percent_cost(self):
        champion = metrics(1000, 0.2)
        result = decide(metrics(990, 0.2), champion)
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["cost_delta"], -10)
        self.assertEqual(decide(metrics(995, 0.2), champion)["decision"], "keep_champion")

    def test_decide_ap_tolerance(self):
        champion = metrics(1000, 0.2)
        result = decide(metrics(900, 0.19), champion)
        self.assertEqual(result["decision"], "promote")
        self.assertAlmostEqual(result["ap_delta"], -0.01)
        self.assertEqual(decide(metrics(900, 0.1899), champion)["decision"], "keep_champion")


if __name__ == "__main__":
    unittest.main()
