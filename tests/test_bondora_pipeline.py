"""Tests for the standalone Bondora prediction and calibration pipeline."""

import importlib.util
import unittest

HAS_BONDORA_DEPS = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "scipy"))

if HAS_BONDORA_DEPS:
    import numpy as np
    import pandas as pd

    from ml.bondora_pipeline import BondoraPredictionPipeline, build_calibration_specs


class FakeModel:
    def predict_proba(self, features):
        positive = np.array([0.10, 0.20, 0.30])[: len(features)]
        return np.column_stack((1 - positive, positive))


@unittest.skipUnless(HAS_BONDORA_DEPS, "Bondora ML dependencies are not installed")
class BondoraPredictionPipelineTests(unittest.TestCase):
    def setUp(self):
        calibration = {
            "features": [
                "issued_amount", "initial_loan_duration", "initial_interest_rate", "country",
                "customer_risk_rating",
            ],
            "rating_column": "customer_risk_rating",
            "ratings": {
                "G": {"method": "sigmoid", "coefficient": 1.0, "intercept": 0.5},
                "A": {"method": "raw"},
            },
        }
        self.pipeline = BondoraPredictionPipeline(FakeModel(), calibration)
        self.features = pd.DataFrame(
            {
                "issued_amount": [1000, 2000, 3000],
                "initial_loan_duration": [12, 24, 36],
                "initial_interest_rate": [10.0, 12.0, 14.0],
                "country": ["EE", "FI", "ES"],
                "customer_risk_rating": ["G", "A", "Unknown"],
                "ignored_column": ["x", "y", "z"],
            },
            index=[10, 20, 30],
        )

    def test_prediction_returns_raw_calibrated_and_method_with_original_index(self):
        result = self.pipeline.predict_probabilities(self.features)

        self.assertEqual(result.index.tolist(), [10, 20, 30])
        np.testing.assert_allclose(result["raw_pd12"], [0.1, 0.2, 0.3])
        self.assertGreater(result.loc[10, "calibrated_pd12"], result.loc[10, "raw_pd12"])
        self.assertEqual(result.loc[20, "calibrated_pd12"], result.loc[20, "raw_pd12"])
        self.assertEqual(result.loc[30, "calibrated_pd12"], result.loc[30, "raw_pd12"])
        self.assertEqual(result["calibration_method"].tolist(), ["sigmoid", "raw", "raw"])

    def test_predict_proba_uses_calibrated_probability(self):
        probabilities = self.pipeline.predict_proba(self.features)

        self.assertEqual(probabilities.shape, (3, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_allclose(
            probabilities[:, 1], self.pipeline.predict_probabilities(self.features)["calibrated_pd12"]
        )

    def test_missing_model_feature_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Missing Bondora model inputs: country"):
            self.pipeline.predict_probabilities(self.features.drop(columns="country"))

    def test_calibration_specs_store_sigmoid_coefficients_without_pickle(self):
        class Calibrator:
            coef_ = np.array([[1.25]])
            intercept_ = np.array([-0.4])

        specs = build_calibration_specs({"G": ("Sigmoid", Calibrator()), "A": ("Raw CatBoost", None)})

        self.assertEqual(specs["G"]["method"], "sigmoid")
        self.assertEqual(specs["G"]["coefficient"], 1.25)
        self.assertEqual(specs["G"]["intercept"], -0.4)
        self.assertEqual(specs["A"], {"method": "raw"})


if __name__ == "__main__":
    unittest.main()
