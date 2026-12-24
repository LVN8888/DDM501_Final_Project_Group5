"""Exercise the packaged Bondora model through the API."""

import asyncio
import importlib.util
import unittest
from unittest.mock import patch

HAS_ML = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "scipy", "catboost", "xgboost"))


@unittest.skipUnless(HAS_ML, "Bondora ML dependencies are not installed")
class BondoraServingTests(unittest.TestCase):
    def setUp(self):
        from app.main import get_bondora_four_feature_service, get_bondora_service

        self.get_service = get_bondora_service
        self.get_service.cache_clear()
        self.addCleanup(self.get_service.cache_clear)
        get_bondora_four_feature_service.cache_clear()
        self.addCleanup(get_bondora_four_feature_service.cache_clear)
        self.features = {
            "issued_amount": 1000,
            "initial_loan_duration": 36,
            "initial_interest_rate": 0.15,
            "country": "Estonia",
            "customer_risk_rating": "G",
        }

    def test_real_model_and_input_validation(self):
        from tests.test_api import request

        status, body = asyncio.run(request("POST", "/bondora/predict", {"features": self.features}))
        self.assertEqual(status, 200)
        self.assertEqual(body["calibration_method"], "sigmoid")
        self.assertGreater(body["calibrated_pd12"], body["raw_pd12"])
        self.assertAlmostEqual(body["calibrated_pd12"], 0.12446472217322067, places=6)
        self.features["issued_amount"] = -1
        status, body = asyncio.run(request("POST", "/bondora/predict", {"features": self.features}))
        self.assertEqual(status, 422)
        self.assertIn("issued_amount: must be a positive finite number", body["detail"])

    def test_missing_model_can_be_retried(self):
        from tests.test_api import request

        with patch.dict("os.environ", {"BONDORA_MODEL_PATH": "missing-model.cbm"}):
            with self.assertLogs("app.main", level="ERROR"):
                status, _ = asyncio.run(request("POST", "/bondora/predict", {"features": self.features}))
        self.assertEqual(status, 503)
        status, _ = asyncio.run(request("POST", "/bondora/predict", {"features": self.features}))
        self.assertEqual(status, 200)

    def test_four_feature_prediction_and_validation(self):
        from tests.test_api import request

        features = {**self.features, "country": "Estonia", "initial_interest_rate": 0.15}
        del features["customer_risk_rating"]
        status, result = asyncio.run(request("POST", "/bondora/predict-without-rating", {"features": features}))
        self.assertEqual(status, 200)
        self.assertEqual(result["model_version"], "bondora-xgboost-4-v1")
        self.assertGreater(result["probability"], 0)
        self.assertLess(result["probability"], 1)
        self.assertAlmostEqual(result["probability"], 0.11682118475437164, places=6)
        features["issued_amount"] = -1
        status, result = asyncio.run(request("POST", "/bondora/predict-without-rating", {"features": features}))
        self.assertEqual(status, 422)
        self.assertIn("issued_amount: must be a positive finite number", result["detail"])
