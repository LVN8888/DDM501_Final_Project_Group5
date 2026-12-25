"""SHAP explanations of rejected applications, against the typical applicant."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import asyncio
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np

if importlib.util.find_spec("shap") is None:
    raise unittest.SkipTest("shap (requirements-ml.txt) not installed")

from app.explain import FIELDS, REFERENCE_FILE, ReferenceExplainer, load_reference
from app.main import app, get_prediction_service
from app.service import PredictionService, TrainedModel, baseline_for
from tests.serving_fixtures import APPLICANT, write_model_dir
from tests.test_api import provide, request

REFERENCE = {
    "issued_amount": 1000.0,
    "initial_loan_duration": 60.0,
    "initial_interest_rate": 0.18,
    "combined_income": 2500.0,
    "country": "Finland",
    "customer_risk_rating": "B",
}
RISK = {"AA": -0.02, "A": -0.01, "B": 0.0, "C": 0.02, "D": 0.05, "E": 0.08, "F": 0.1, "G": 0.12, "HR": 0.15}


class AdditiveModel:
    """Probability = 0.08 + one term per field, so each exact SHAP value is that field's own term change."""

    @staticmethod
    def terms(frame):
        return {
            "issued_amount": 0.00001 * (frame.issued_amount.to_numpy(float) - 1000),
            "initial_loan_duration": 0.0,
            "initial_interest_rate": 0.5 * (frame.initial_interest_rate.to_numpy(float) - 0.18),
            "combined_income": -0.00002 * (frame.combined_income.to_numpy(float) - 2500),
            "country": np.where(frame.country == "Estonia", 0.03, 0.0),
            "customer_risk_rating": frame.customer_risk_rating.map(RISK).to_numpy(float),
        }

    def predict_proba(self, frame):
        p = 0.08 + sum(self.terms(frame).values())
        return np.column_stack([1 - p, p])


RISKY = {
    **APPLICANT,
    "issued_amount": 6000,
    "initial_interest_rate": 0.3,
    "combined_income": 1500.0,
    "country": "Estonia",
    "customer_risk_rating": "E",
}


class ExplainerTests(unittest.TestCase):
    def test_contributions_are_exact_and_add_up(self):
        explainer = ReferenceExplainer(AdditiveModel(), REFERENCE)
        row = {**RISKY, "loan_issued_at": None}
        explanation = explainer.explain(row, "2025-06-01")
        self.assertAlmostEqual(explanation.reference_probability, 0.08)
        expected = {
            "customer_risk_rating": 0.08,
            "initial_interest_rate": 0.06,
            "issued_amount": 0.05,
            "country": 0.03,
            "combined_income": 0.02,
        }
        self.assertEqual([f.field for f in explanation.top_factors], list(expected)[:3])
        for factor in explanation.top_factors:
            self.assertAlmostEqual(factor.contribution, expected[factor.field], places=12)
            self.assertEqual(factor.reference_value, REFERENCE[factor.field])
        self.assertAlmostEqual(explanation.other_contribution, 0.05, places=12)
        self.assertEqual(explanation.top_factors[0].value, "E")

    def test_only_fields_that_raise_the_probability_are_listed(self):
        safer = {**REFERENCE, "customer_risk_rating": "AA", "issued_amount": 1500.0}
        explanation = ReferenceExplainer(AdditiveModel(), REFERENCE).explain(safer, "2025-06-01")
        self.assertEqual([f.field for f in explanation.top_factors], ["issued_amount"])
        self.assertAlmostEqual(explanation.other_contribution, -0.02, places=12)

    def test_bundle_reference_wins_and_old_bundles_use_the_committed_one(self):
        self.assertEqual(load_reference({"explain_reference": {**REFERENCE, "extra": 1}}), REFERENCE)
        committed = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))["reference"]
        self.assertEqual(load_reference({}), {field: committed[field] for field in FIELDS})
        with self.assertRaises(ValueError):
            load_reference({"explain_reference": {"country": "Finland"}})


class PredictExplanationTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(app.dependency_overrides.clear)
        write_model_dir(self.directory)
        bundle = joblib.load(self.directory / "investor_credit_risk.joblib")
        bundle.update(model=AdditiveModel(), threshold=0.2, explain_reference=REFERENCE)
        joblib.dump(bundle, self.directory / "investor_credit_risk.joblib")
        self.model = TrainedModel(self.directory)
        app.dependency_overrides[get_prediction_service] = provide(
            PredictionService(self.model, baseline_for(self.model))
        )

    def predict(self, features):
        return asyncio.run(request("POST", "/predict", {"features": features}))

    def test_a_rejection_carries_its_explanation(self):
        status, body = self.predict(RISKY)
        self.assertEqual((status, body["decision"]), (200, "reject"))
        explanation = body["explanation"]
        self.assertEqual(
            [f["field"] for f in explanation["top_factors"]],
            ["customer_risk_rating", "initial_interest_rate", "issued_amount"],
        )
        total = explanation["reference_probability"] + explanation["other_contribution"]
        total += sum(f["contribution"] for f in explanation["top_factors"])
        self.assertAlmostEqual(total, body["probability"], places=12)

    def test_approvals_and_referrals_have_none(self):
        status, body = self.predict(APPLICANT)
        self.assertEqual((status, body["decision"], body["explanation"]), (200, "approve", None))
        status, body = self.predict({**RISKY, "customer_risk_rating": "HR"})
        self.assertEqual((status, body["decision"], body["explanation"]), (200, "refer", None))

    def test_an_explainer_failure_keeps_the_decision(self):
        with (
            patch.object(self.model.explainer, "explain", side_effect=RuntimeError("boom")),
            self.assertLogs("app.service", "ERROR"),
        ):
            status, body = self.predict(RISKY)
        self.assertEqual((status, body["decision"], body["explanation"]), (200, "reject", None))

    def test_a_model_without_explainer_serves_without_explanations(self):
        self.model.explainer = None
        status, body = self.predict(RISKY)
        self.assertEqual((status, body["decision"], body["explanation"]), (200, "reject", None))


if __name__ == "__main__":
    unittest.main()
