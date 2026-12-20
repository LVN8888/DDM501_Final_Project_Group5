"""The survival experiment must not look past the training date."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import unittest

import numpy as np
import pandas as pd

from experiments.survival_benchmark import breslow_pd, concordance, keep, survival_times
from experiments.survival_model import blend, predict_pd, train_at, train_logistic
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

        logistic = train_logistic(snapshot, loans)
        survival, team = predict(models, x), logistic.predict_proba(loans)[:, 1]
        np.testing.assert_allclose(blend(survival, team, 1), survival, rtol=1e-5)
        np.testing.assert_allclose(blend(survival, team, 0), team)
        bundle = {"models": models, "logistic": logistic, "weight": 0.5, "columns": list(x.columns)}
        prob = predict_pd(bundle, loans)
        self.assertAlmostEqual(prob.mean(), bad.mean(), delta=0.02)
        # A single loan has only its own country column; the result must not depend on the batch.
        np.testing.assert_allclose(predict_pd(bundle, loans.iloc[[7]]), prob[[7]], rtol=1e-5)

    def test_cox_targets_and_metrics(self):
        #                good  month 4  no date  young good  young default, then one still ahead or unfinished
        age = np.array([20, 20, 20, 6.5, 6.5, 6.5, 6.5])
        risk = np.array([0, 1, 1, 0, 1, 1, 1])
        default_age = np.array([np.nan, 3.2, np.nan, np.nan, 5.5, 9.0, 6.2])
        rows, months, event = survival_times(age, risk, default_age)
        self.assertEqual(rows.tolist(), list(range(7)))
        self.assertEqual(months.tolist(), [12, 4, 4, 6, 6, 6, 6])
        self.assertEqual(event.tolist(), [False, True, True, False, True, False, False])

        x = pd.DataFrame({"rating": [0, np.nan, 1]})
        for rated, window, expected in ((False, 24, [1, 1, 0]), (True, 36, [1, 0, 1])):
            used = keep(np.arange(3), np.array([5, 20, 30]), x, {"rated": rated, "window": window})
            self.assertEqual(used.dtype, bool)
            self.assertEqual(used.astype(int).tolist(), expected)

        rng = np.random.default_rng(0)
        score = rng.normal(0, 1, 50_000)
        time = rng.exponential(1 / (0.01 * np.exp(score)))
        defaulted = time <= 12
        pd12 = breslow_pd(score, np.where(defaulted, np.ceil(time), 12).astype(int), defaulted, score)
        self.assertAlmostEqual(pd12.mean(), defaulted.mean(), places=2)
        ages = np.where(defaulted, time, np.nan)
        self.assertAlmostEqual(concordance(-time, defaulted.astype(int), ages), 1.0)
        self.assertAlmostEqual(concordance(rng.normal(size=50_000), defaulted.astype(int), ages), 0.5, places=1)


if __name__ == "__main__":
    unittest.main()
