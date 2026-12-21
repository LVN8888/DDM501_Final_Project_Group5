"""The API serving the investor champion: model directory, input checks, decisions, drift baseline."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from app.main import app, get_prediction_service
from app.service import PredictionService, TrainedModel, UnconfiguredModel, baseline_for, create_model
from ml.config import LOAN_INPUTS
from ml.run import run
from tests.serving_fixtures import APPLICANT, VERSION, ConstantProbability, write_model_dir
from tests.test_api import provide, request
from tests.test_investor import loans


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(app.dependency_overrides.clear)

    def serve(self, **bundle):
        model = TrainedModel(write_model_dir(self.directory / "investor", **bundle))
        app.dependency_overrides[get_prediction_service] = provide(PredictionService(model, baseline_for(model)))
        return model

    def predict(self, **changes):
        features = {key: value for key, value in {**APPLICANT, **changes}.items() if value is not ...}
        return asyncio.run(request("POST", "/predict", {"features": features}))

    def test_model_info_names_the_bundle_and_the_manifest_version(self):
        self.serve()
        status, info = asyncio.run(request("GET", "/model/info"))
        self.assertEqual((status, info), (200, {"ready": True, "name": "Logistic SMOTENC", "version": VERSION}))

    def test_applicant_is_scored_with_the_cost_threshold(self):
        self.serve(probability=0.1)
        status, body = self.predict()
        self.assertEqual(status, 200)
        self.assertEqual(
            body,
            {
                "probability": 0.1,
                "model_version": VERSION,
                "decision": "approve",
                "reason_codes": [],
                "rules_not_evaluated": [],
                "rule_set_version": "RB-2.1",
            },
        )
        self.serve(probability=0.2)  # cost_threshold is 0.2: at the threshold the loan is rejected
        self.assertEqual(self.predict()[1]["decision"], "reject")

    def test_the_model_gets_one_typed_row(self):
        self.serve()
        self.predict(loan_issued_at="2025-06-01T10:30:00+02:00", country=" finland ", combined_income=None)
        frame = ConstantProbability.last_frame
        self.assertEqual(list(frame.columns), LOAN_INPUTS)
        self.assertEqual(frame.loan_issued_at.iloc[0], pd.Timestamp("2025-06-01 08:30:00"))
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(frame.loan_issued_at))
        self.assertEqual(frame.country.iloc[0], "Finland")
        self.assertTrue(np.isnan(frame.combined_income.iloc[0]))

    def test_unknown_income_is_imputed_and_referred(self):
        self.serve(probability=0.1)
        # Below 1 EUR means "not declared": imputed and referred like a missing income, not refused.
        for changes in (
            {"combined_income": None},
            {"combined_income": ...},
            {"combined_income": 0},
            {"combined_income": 0.5},
            {"combined_income": 1e-320},
        ):
            with self.subTest(changes=changes):
                status, body = self.predict(**changes)
                self.assertEqual(status, 200)
                self.assertEqual((body["decision"], body["reason_codes"]), ("refer", ["INCOME_UNKNOWN"]))
                self.assertTrue(np.isnan(ConstantProbability.last_frame.combined_income.iloc[0]))

    def test_a_country_with_few_training_loans_is_referred(self):
        self.serve(probability=0.1)
        status, body = self.predict(country="Estonia")
        self.assertEqual(status, 200)
        self.assertEqual((body["decision"], body["reason_codes"]), ("refer", ["THIN_COUNTRY"]))

    def test_a_bundle_without_country_counts_does_not_evaluate_thin_country(self):
        self.serve(probability=0.1, country_loans=False)
        status, body = self.predict(country="Estonia")
        self.assertEqual(status, 200)
        self.assertEqual(body["decision"], "approve")
        self.assertEqual(body["rules_not_evaluated"], ["THIN_COUNTRY"])

    def test_rule_hits_refer_whatever_the_score(self):
        self.serve(probability=0.9)
        status, body = self.predict(issued_amount=15000, customer_risk_rating="G")
        self.assertEqual(status, 200)
        self.assertEqual(body["decision"], "refer")
        self.assertEqual(body["reason_codes"], ["HIGH_LOAN_AMOUNT", "HIGH_RISK_RATING"])

    def test_each_invalid_field_is_listed(self):
        self.serve()
        cases = {
            "loan_issued_at": [
                ...,
                "",
                "next week",
                20250601,
                None,
                "0001-01-01T00:00:00+01:00",  # out of range once converted to UTC
                "9999-12-31T23:59:59-01:00",
                "1989-12-31",
                "2101-01-01",
            ],
            "issued_amount": [..., 0, -5, "2500", True, float("nan"), 1e308, 1_000_001],
            "initial_loan_duration": [..., 0, 181, 36.5, "36"],
            "initial_interest_rate": [..., 0, 1, 1.5, -0.1],
            "combined_income": [-1, "high", float("inf")],
            "country": [..., "", "Germany", 3],
            "customer_risk_rating": [..., "Z", None],
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    status, body = self.predict(**{field: value})
                    self.assertEqual(status, 422)
                    self.assertEqual(body["detail"]["code"], "INCOMPLETE_APPLICATION")
                    self.assertEqual(body["detail"]["rule_set_version"], "RB-2.1")
                    errors = body["detail"]["errors"]
                    self.assertEqual(len(errors), 1, errors)
                    self.assertTrue(errors[0].startswith(f"{field}: "), errors)

    def test_whole_number_floats_are_accepted_as_durations(self):
        self.serve()
        self.assertEqual(self.predict(initial_loan_duration=36.0)[0], 200)

    def test_a_bundle_without_levels_or_monitoring_still_serves(self):
        with self.assertLogs("app.service", "WARNING"):
            model = self.serve(levels=False, monitoring=False)
        self.assertIsNone(baseline_for(model))
        status, _ = self.predict(country="Germany")
        self.assertEqual(status, 200)

    def test_drift_baseline_comes_from_the_bundle(self):
        model = self.serve()
        baseline = baseline_for(model)
        self.assertEqual(baseline.model_version, VERSION)
        self.assertEqual(baseline.decision_threshold, 0.2)
        self.assertEqual(baseline.approval_rate, 0.7)
        self.assertEqual(baseline.numeric_features["issued_amount"].stddev, 1000.0)

    def test_missing_files_are_not_ready(self):
        write_model_dir(self.directory / "investor")
        for missing in ("manifest.json", "investor_credit_risk.joblib"):
            with self.subTest(missing=missing):
                directory = self.directory / missing
                write_model_dir(directory)
                (directory / missing).unlink()
                with patch.dict(os.environ, {"MOCK_MODEL": "false", "MODEL_DIR": str(directory)}):
                    with self.assertLogs("app.service", "ERROR"):
                        self.assertIsInstance(create_model(), UnconfiguredModel)

    def test_model_dir_defaults_to_the_investor_champion(self):
        write_model_dir(self.directory / "models" / "investor")
        cwd = os.getcwd()
        os.chdir(self.directory)
        self.addCleanup(os.chdir, cwd)
        with patch.dict(os.environ, {"MOCK_MODEL": "false"}):
            os.environ.pop("MODEL_DIR", None)
            self.assertIsInstance(create_model(), TrainedModel)


class RealBundleTests(unittest.TestCase):
    def test_a_trained_bundle_serves_the_same_probability(self):
        raw = loans()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ml.run.load_loans", return_value=raw),
            threadpool_limits(1),
        ):
            output = Path(directory) / "run"
            run(output=output, trials=1)
            served = Path(directory) / "investor"
            served.mkdir()
            (output / "investor_credit_risk.joblib").rename(served / "investor_credit_risk.joblib")
            (served / "manifest.json").write_text('{"model_version": "real"}', encoding="utf-8")
            model = TrainedModel(served)
            bundle = joblib.load(served / "investor_credit_risk.joblib")
            row = raw.iloc[-1]
            features = {
                "loan_issued_at": row.loan_issued_at.isoformat(),
                "issued_amount": int(row.issued_amount),
                "initial_loan_duration": int(row.initial_loan_duration),
                "initial_interest_rate": float(row.initial_interest_rate),
                "combined_income": 2000.0,
                "country": str(row.country),
                "customer_risk_rating": str(row.customer_risk_rating),
            }
            expected = bundle["model"].predict_proba(pd.DataFrame([features], columns=LOAN_INPUTS))[0, 1]
            self.assertAlmostEqual(model.predict(features).probability, expected)
            self.assertEqual(model.levels["country"], ["Estonia", "Finland"])
            self.assertEqual(set(model.country_loans), {"ESTONIA", "FINLAND"})


if __name__ == "__main__":
    unittest.main()
