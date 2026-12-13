"""The API serving a model trained by ml.train (synthetic rows, so no download and no R2)."""

import asyncio
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_ML = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "sklearn", "joblib"))

if HAS_ML:
    from prometheus_client.parser import text_string_to_metric_families

    from app.main import app, get_prediction_service
    from app.service import PredictionService, TrainedModel, baseline_path, create_model, load_baseline
    from ml.train import save, train
    from tests.test_api import request
    from tests.test_ml import FAST, synthetic

APPLICANT = {
    "checking_status": "< 0 DM",
    "duration": 24,
    "credit_history": "existing paid back so far",
    "purpose": "radio/television",
    "credit_amount": 2500,
    "savings_status": "< 100 DM",
    "employment": "1<=X<4",
    "installment_commitment": 2,
    "other_parties": "none",
    "property_magnitude": "car or other",
    "age": 35,
    "other_payment_plans": "none",
    "housing": "own",
}


@unittest.skipUnless(HAS_ML, "requirements-ml.txt not installed")
class TrainedModelServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.model_dir = Path(cls._tmp.name)
        cls.result = train(synthetic(), FAST, "20260101T000000Z-abcdef0")
        save(cls.result, cls.model_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        env = patch.dict(os.environ, {"MOCK_MODEL": "false", "MODEL_DIR": str(self.model_dir)})
        env.start()
        self.addCleanup(env.stop)
        self.model = create_model()
        service = PredictionService(self.model, load_baseline(baseline_path()))
        app.dependency_overrides[get_prediction_service] = lambda: service
        self.addCleanup(app.dependency_overrides.clear)

    def test_the_trained_model_is_selected_and_reported(self):
        self.assertIsInstance(self.model, TrainedModel)
        status, info = asyncio.run(request("GET", "/model/info"))
        self.assertEqual(status, 200)
        self.assertEqual(info, {"ready": True, "name": "random_forest", "version": "20260101T000000Z-abcdef0"})

    def test_prediction_matches_the_pipeline(self):
        import pandas as pd

        status, body = asyncio.run(request("POST", "/predict", {"features": {**APPLICANT, "job": "skilled"}}))
        self.assertEqual(status, 200)
        expected = self.result["model"].predict_proba(pd.DataFrame([APPLICANT]))[0, 1]
        self.assertAlmostEqual(body["probability"], expected)
        self.assertEqual(body["model_version"], "20260101T000000Z-abcdef0")

    def test_unknown_levels_missing_and_invalid_fields_are_refused(self):
        features = {**APPLICANT, "checking_status": "<0", "duration": "long", "age": True}
        del features["housing"]
        status, body = asyncio.run(request("POST", "/predict", {"features": features}))
        self.assertEqual(status, 422)
        self.assertEqual(body["detail"]["code"], "INCOMPLETE_APPLICATION")
        refused = [error.split(":")[0] for error in body["detail"]["errors"]]
        self.assertEqual(refused, ["duration", "age", "checking_status", "housing"])

    def test_trained_model_returns_a_policy_decision(self):
        threshold = self.result["metadata"]["decision"]["threshold"]
        self.assertEqual(self.model.threshold, threshold)
        status, body = asyncio.run(request("POST", "/predict", {"features": APPLICANT}))
        self.assertEqual(status, 200)
        self.assertEqual(body["rule_set_version"], "RB-1.1")
        self.assertIn("NO_LIQUIDITY", body["reason_codes"])
        self.assertEqual(body["decision"], "approve" if body["probability"] < threshold else "refer")

    def test_the_model_baseline_is_used_for_monitoring(self):
        self.assertEqual(baseline_path(), self.model_dir / "monitoring_baseline.json")
        asyncio.run(request("POST", "/predict", {"features": APPLICANT}))
        status, metrics = asyncio.run(request("GET", "/metrics"))
        self.assertEqual(status, 200)
        samples = [s for family in text_string_to_metric_families(metrics) for s in family.samples]
        version = {"model_version": "20260101T000000Z-abcdef0"}
        decisions = [
            s.value
            for s in samples
            if s.name == "credit_approval_decisions_total" and version.items() <= s.labels.items()
        ]
        self.assertEqual(sum(decisions), 1)
        rate = [s.value for s in samples if s.name == "credit_training_approval_rate" and s.labels == version]
        self.assertEqual(rate, [self.result["baseline"]["approval_rate"]])


if __name__ == "__main__":
    unittest.main()
