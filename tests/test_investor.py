"""Investor workflow checks using synthetic data only."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ml.config import LOAN_INPUTS, LOAN_TARGET
from ml.data_cleaning import prepare_loans
from ml.evaluate import load_model
from ml.run import run
from ml.split import split_loans


def loans():
    rng = np.random.default_rng(42)
    n = 720
    grade = rng.integers(0, 4, n)
    return pd.DataFrame(
        {
            "loan_issued_at": pd.date_range("2023-10-01", periods=n),
            "issued_amount": rng.integers(500, 5000, n),
            "initial_loan_duration": rng.choice([12, 24, 36], n),
            "initial_interest_rate": rng.uniform(0.05, 0.2, n),
            "combined_income": rng.choice([1000.0, 2000.0, 3000.0, np.nan], n),
            "country": rng.choice(["Finland", "Estonia"], n),
            "customer_risk_rating": np.array(["AA", "B", "C", "D"])[grade],
            LOAN_TARGET: (rng.random(n) < 0.04 + 0.12 * grade).astype(float),
            "loan_status": "excluded",
        }
    )


class LoanTests(unittest.TestCase):
    def test_cohort(self):
        raw = loans()
        raw.loc[0, "loan_issued_at"] = pd.Timestamp("2023-09-30")
        raw.loc[1, LOAN_TARGET] = np.nan
        eligible = prepare_loans(pd.concat([raw, raw.tail(1)]))
        self.assertEqual(len(eligible), 718)
        self.assertEqual(eligible.iloc[0].excel_row, 4)
        self.assertNotIn("loan_status", eligible)
        train, test = split_loans(eligible)
        self.assertLess(train.loan_issued_at.max(), test.loan_issued_at.min())

    def test_workflow(self):
        raw = loans()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ml.run.load_loans", return_value=raw),
            threadpool_limits(1),
        ):
            output = Path(directory) / "results"
            output.mkdir()
            report = run(output=output, trials=1)
            bundle = joblib.load(output / "investor_credit_risk.joblib")
            self.assertEqual(bundle["threshold"], report["threshold"])
            self.assertFalse((output / "credit_risk_assessment.csv").exists())
            _, test = split_loans(prepare_loans(raw))
            scores = bundle["model"].predict_proba(test[LOAN_INPUTS])[:, 1]
            loaded, metadata = load_model(output)
            self.assertEqual(metadata["model"]["file"], "investor_credit_risk.joblib")
            np.testing.assert_allclose(scores, loaded.predict_proba(test[LOAN_INPUTS])[:, 1])
            self.assertAlmostEqual(scores.mean(), report["predicted"])
            # What the API needs from the bundle: the accepted levels and its drift baseline.
            self.assertEqual(
                bundle["levels"],
                {"country": ["Estonia", "Finland"], "customer_risk_rating": ["AA", "B", "C", "D"]},
            )
            # The typical applicant for explanations: one value per business field, categories the API accepts.
            reference = bundle["explain_reference"]
            self.assertEqual(len(reference), 6)
            self.assertIn(reference["country"], bundle["levels"]["country"])
            self.assertIn(reference["customer_risk_rating"], bundle["levels"]["customer_risk_rating"])
            train, _ = split_loans(prepare_loans(raw))
            self.assertEqual(reference["issued_amount"], float(train["issued_amount"].median()))
            baseline = bundle["monitoring"]["numeric_features"]
            self.assertEqual(
                set(baseline), {"issued_amount", "initial_loan_duration", "initial_interest_rate", "combined_income"}
            )
            self.assertTrue(all(stats["stddev"] > 0 for stats in baseline.values()))
            self.assertAlmostEqual(bundle["monitoring"]["approval_rate"], float(np.mean(scores < bundle["threshold"])))
            self.assertEqual(report["stages"]["F1"]["rows"], len(test))
            comparison = pd.read_csv(output / "model_comparison.csv")
            self.assertEqual(len(comparison), 15)
            self.assertIn(report["selected_model"], comparison["Model"].values)
            self.assertNotIn("One-Class SVM", comparison["Model"].values)
            self.assertFalse((output / "one_class_folds.csv").exists())
            with ZipFile(output.with_suffix(".zip")) as archive:
                self.assertNotIn("one_class_folds.csv", archive.namelist())
                self.assertNotIn("credit_risk_assessment.csv", archive.namelist())
                self.assertNotIn("rule_set.json", archive.namelist())
                self.assertNotIn("policy_summary.csv", archive.namelist())
                self.assertNotIn("rule_set", bundle)
            self.assertEqual(bundle["target_recall"], 0.60)
            for rule, key in [
                ("Screening", "recall60_threshold"),
                ("Maximum F2", "threshold"),
                ("F1", "f1_threshold"),
            ]:
                stage = report["stages"][rule]
                flags = scores >= bundle[key]
                caught = (flags & (test["risk"].to_numpy() == 1)).sum()
                self.assertEqual(stage["flagged"], flags.sum())
                self.assertAlmostEqual(stage["f2"], 5 * caught / (4 * test["risk"].sum() + flags.sum()))
