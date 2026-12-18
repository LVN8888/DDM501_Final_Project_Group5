"""Regression checks for the fixed CatBoost comparison in the Investor runner."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from threadpoolctl import threadpool_limits

from ml.investor.config import LOAN_INPUTS, LOAN_TARGET
from ml.investor.model_build import CATBOOST, catboost_candidate
from ml.investor.run import run
from ml.investor.split import prepare_loans, split_loans
from ml.investor.tuning import calibrate


def loans():
    rng = np.random.default_rng(42)
    size = 720
    grade = rng.integers(0, 4, size)
    return pd.DataFrame(
        {
            "loan_issued_at": pd.date_range("2023-10-01", periods=size),
            "issued_amount": rng.integers(500, 5000, size),
            "initial_loan_duration": rng.choice([12, 24, 36], size),
            "initial_interest_rate": rng.uniform(0.05, 0.2, size),
            "combined_income": rng.choice([1000.0, 2000.0, 3000.0, np.nan], size),
            "country": rng.choice(["Finland", "Estonia"], size),
            "customer_risk_rating": np.array(["AA", "B", "C", "G"])[grade],
            LOAN_TARGET: (rng.random(size) < 0.04 + 0.12 * grade).astype(float),
        }
    )


class InvestorTests(unittest.TestCase):
    def test_run_exports_fixed_catboost_and_logistic_on_same_holdout(self):
        raw = loans()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("ml.investor.run.load_loans", return_value=raw),
            threadpool_limits(1),
        ):
            output = Path(directory) / "out"
            report = run(output=output, trials=1)
            self.assertEqual(report["selected_model"], CATBOOST)
            self.assertEqual(report["selection_policy"], "configured_primary_model")
            _, holdout = split_loans(prepare_loans(raw))
            table = pd.read_csv(output / "catboost_vs_logistic.csv")
            overall = table[table.scope == "all"].set_index("model")
            self.assertEqual(overall.loc[CATBOOST, "probability_method"], "raw")
            self.assertEqual(overall.loc["Logistic", "probability_method"], "sigmoid")
            self.assertTrue(overall.rows.eq(len(holdout)).all())
            self.assertTrue(overall.defaults.eq(holdout.risk.sum()).all())
            grade_g = table[table.scope == "G"]
            self.assertEqual(len(grade_g), 2)
            self.assertTrue(grade_g.rows.eq(holdout.customer_risk_rating.eq("G").sum()).all())
            np.testing.assert_array_equal(table.review_cost, 5 * table.false_negatives + table.false_positives)
            self.assertTrue((output / "figures" / "catboost_vs_logistic.png").is_file())
            cross_validation = pd.read_csv(output / "model_comparison.csv")
            self.assertEqual(cross_validation.Model.str.startswith(CATBOOST).sum(), 1)
            self.assertTrue(cross_validation.loc[cross_validation.Model.eq(CATBOOST), "selected"].item())
            self.assertEqual(cross_validation.selected.sum(), 1)
            self.assertTrue(cross_validation.selection_policy.eq("configured_primary_model").all())
            bundle = joblib.load(output / "investor_credit_risk.joblib")
            self.assertEqual(bundle["name"], CATBOOST)
            self.assertEqual(bundle["selection_policy"], "configured_primary_model")
            scores = bundle["model"].predict_proba(holdout[LOAN_INPUTS])[:, 1]
            self.assertAlmostEqual(scores.mean(), report["predicted"])
            self.assertEqual(report["probability_method"], bundle["probability_method"])
            with ZipFile(output.with_suffix(".zip")) as archive:
                self.assertIn("catboost_vs_logistic.csv", archive.namelist())
                self.assertIn("ml/investor/feature_engineering.py", archive.namelist())

    def test_catboost_candidate_uses_native_categories_and_raw_pd(self):
        train, holdout = split_loans(prepare_loans(loans()))
        X, y = train[LOAN_INPUTS], train["risk"].to_numpy()
        folds = list(TimeSeriesSplit(n_splits=5).split(X))
        with threadpool_limits(1):
            original, scoring, _, threshold, costs = calibrate(catboost_candidate(), X, y, folds, use_sigmoid=False)
        self.assertIs(scoring, original)
        model = original.steps[-1][1]
        self.assertEqual(model.tree_count_, 300)
        self.assertEqual(model.get_cat_feature_indices(), [8, 9])
        self.assertEqual(threshold, costs.iloc[0].threshold)
        self.assertTrue(np.isfinite(scoring.predict_proba(holdout[LOAN_INPUTS])).all())


if __name__ == "__main__":
    unittest.main()
