"""The survival experiment must not look past the training date."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import unittest

import numpy as np
import pandas as pd

from experiments.survival_model import calibrate, predict_pd, train_at
from experiments.survival_xgboost import PRIOR, build_features, censored_training_set, encode, predict
from ml.feature_engineering import engineer


class SurvivalExperimentTests(unittest.TestCase):
    def test_young_loans_are_censored(self):
        #                matured defaults    good  young: defaulted, default still ahead, no date, too young
        age = np.array([20, 20, 20, 20, 20, 6, 6, 6, 1])
        risk = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1])
        default_age = np.array([3, 5, 8, 11, np.nan, 4, 9, np.nan, 0.5])
        rows, labels, margin = censored_training_set(age, risk, default_age)
        self.assertEqual(rows.tolist(), list(range(8)))
        self.assertEqual(labels.tolist(), [1, 1, 1, 1, 0, 1, 0, 0])
        np.testing.assert_allclose(margin[:5], PRIOR)
        np.testing.assert_allclose(margin[5:], PRIOR + np.log(0.5))  # 2 of 4 defaults show up by month 6

    def test_price_features_ignore_later_loans(self):
        rng = np.random.default_rng(0)
        loans = pd.DataFrame(
            {
                "loan_issued_at": pd.date_range("2024-01-01", periods=500, freq="h"),
                "issued_amount": rng.choice([500.0, 1000.0], 500),
                "initial_loan_duration": 12,
                "initial_interest_rate": rng.choice([0.1, 0.2], 500),
                "combined_income": 2000.0,
                "country": rng.choice(["Finland", "Estonia"], 500),
                "customer_risk_rating": "B",
            }
        )
        changed = loans.copy()
        changed.loc[450:, ["issued_amount", "initial_interest_rate"]] = [9000.0, 0.5]
        pd.testing.assert_frame_equal(build_features(loans)[1].iloc[:450], build_features(changed)[1].iloc[:450])

    def test_saved_model_learns_from_unlabeled_defaults_and_scores_one_loan(self):
        rng = np.random.default_rng(0)
        loans = pd.DataFrame(
            {
                "loan_issued_at": pd.date_range("2024-01-01", "2025-12-15", periods=3000),
                "issued_amount": rng.choice([500.0, 1000.0], 3000),
                "initial_loan_duration": 12,
                "initial_interest_rate": rng.choice([0.1, 0.4], 3000),
                "combined_income": 2000.0,
                "country": rng.choice(["Finland", "Estonia"], 3000),
                "customer_risk_rating": "B",
            }
        )
        snapshot = pd.Timestamp("2026-01-01")
        bad = rng.random(3000) < loans["initial_interest_rate"]
        age = (snapshot - loans["loan_issued_at"]).dt.days / 30.4375
        default_age = pd.Series(rng.uniform(1, 12, 3000)).where(bad)
        loans["default_age"] = default_age.where(default_age <= age)
        loans["risk"] = bad.astype(float).where(age >= 12)
        x = encode(engineer(loans))
        models, rows, labels = train_at(snapshot, loans, x)
        young = loans["risk"].iloc[rows].isna().to_numpy()
        self.assertEqual(labels[young].sum(), loans["default_age"].iloc[rows][young].notna().sum())
        self.assertGreater(labels[young].sum(), 0)

        scores = pd.DataFrame({"raw": predict(models, x), "risk": bad.astype(int)})
        bundle = {"models": models, "columns": list(x.columns), "calibrator": calibrate(scores)}
        prob = predict_pd(bundle, loans)
        self.assertAlmostEqual(prob.mean(), bad.mean(), places=2)
        # A single loan has only its own country column; the result must not depend on the batch.
        np.testing.assert_allclose(predict_pd(bundle, loans.iloc[[7]]), prob[[7]], rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
