"""The API serving the investor champion: model directory, input checks, decisions, drift baseline."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import asyncio
import json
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
from app.service import (
    PredictionService,
    TrainedModel,
    UnconfiguredModel,
    baseline_for,
    create_model,
    load_operating_threshold,
)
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

    def test_applicant_is_scored_with_the_screening_threshold(self):
        self.serve(probability=0.2)  # below threshold (0.25) even though at cost_threshold (0.2)
        status, body = self.predict()
        self.assertEqual(status, 200)
        self.assertEqual(
            body,
            {
                "probability": 0.2,
                "model_version": VERSION,
                "decision": "approve",
                "reason_codes": [],
                "rules_not_evaluated": [],
                "rule_set_version": "RB-2.0",
                "threshold": 0.25,
                "rule_limits": {
                    "max_auto_amount": 10000,
                    "max_auto_term_months": 120,
                    "high_risk_ratings": ["F", "G", "HR"],
                },
                "explanation": None,
            },
        )
        self.serve(probability=0.25)  # threshold is 0.25: at the threshold the loan is rejected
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
        for changes in ({"combined_income": None}, {"combined_income": ...}):
            with self.subTest(changes=changes):
                status, body = self.predict(**changes)
                self.assertEqual(status, 200)
                self.assertEqual((body["decision"], body["reason_codes"]), ("refer", ["INCOME_UNKNOWN"]))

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
            "combined_income": [0, -1, "high", float("inf"), 0.5, 1e-320],
            "country": [..., "", "Germany", 3],
            "customer_risk_rating": [..., "Z", None],
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    status, body = self.predict(**{field: value})
                    self.assertEqual(status, 422)
                    self.assertEqual(body["detail"]["code"], "INCOMPLETE_APPLICATION")
                    self.assertEqual(body["detail"]["rule_set_version"], "RB-2.0")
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
        self.assertEqual(baseline.decision_threshold, 0.25)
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

    def test_the_operating_threshold_replaces_the_bundle_threshold(self):
        model = TrainedModel(write_model_dir(self.directory / "investor", probability=0.2), operating_threshold=0.15)
        app.dependency_overrides[get_prediction_service] = provide(PredictionService(model, baseline_for(model)))
        status, body = self.predict()  # 0.2 is below the bundle's 0.25 but at or above the operating 0.15
        self.assertEqual((status, body["decision"], body["threshold"]), (200, "reject", 0.15))
        self.assertEqual(model.bundle_threshold, 0.25)
        self.assertEqual(baseline_for(model).decision_threshold, 0.15)

    def test_the_operating_threshold_file(self):
        path = self.directory / "operating_threshold.json"
        self.assertIsNone(load_operating_threshold(path))  # absent
        for value in (None, 0.0908):
            with self.subTest(value=value):
                path.write_text(json.dumps({"threshold": value}), encoding="utf-8")
                self.assertEqual(load_operating_threshold(path), value)
        for bad in (0, 1, 1.5, "0.1", True):
            with self.subTest(bad=bad):
                path.write_text(json.dumps({"threshold": bad}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_operating_threshold(path)

    def test_the_committed_operating_threshold_is_valid(self):
        threshold = load_operating_threshold()
        self.assertTrue(threshold is None or 0 < threshold < 1)

    def test_create_model_applies_the_operating_threshold(self):
        directory = write_model_dir(self.directory / "investor")
        path = self.directory / "operating_threshold.json"
        with (
            patch.dict(os.environ, {"MOCK_MODEL": "false", "MODEL_DIR": str(directory)}),
            patch("app.service.OPERATING_THRESHOLD_FILE", path),
        ):
            path.write_text('{"threshold": 0.3}', encoding="utf-8")
            self.assertEqual(create_model().threshold, 0.3)
            path.write_text('{"threshold": null}', encoding="utf-8")
            self.assertEqual(create_model().threshold, 0.25)
            path.write_text('{"threshold": 2}', encoding="utf-8")
            with self.assertLogs("app.service", "ERROR"):
                self.assertIsInstance(create_model(), UnconfiguredModel)  # not ready: a deployment rolls back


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


if __name__ == "__main__":
    unittest.main()
