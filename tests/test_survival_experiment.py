"""The survival experiment must not look past the training date."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from app.main import get_survival_service
from experiments.survival_benchmark import breslow_pd, concordance, keep, survival_times
from experiments.survival_catboost import CURRENT, mix, weight_grid
from experiments.survival_expected_loss import caught, loss_rate
from experiments.survival_forecast import cohorts, known_cohorts, recent_rate, shift_by_country, shift_to
from experiments.survival_horizon import default_within
from experiments.survival_model import train_at, train_logistic
from experiments.survival_xgboost import build_features, censored_training_set
from ml.config import LOAN_INPUTS
from ml.export import serving_levels
from ml.feature_engineering import engineer
from ml.survival import PRIOR, blend, encode, predict, predict_pd
from tests.test_api import request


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

    def test_longer_horizon_counts_later_defaults(self):
        #                in 12 months, no date, month 15, month 20, never
        risk = np.array([1, 1, 0, 0, 0])
        default_age = np.array([5, np.nan, 15, 20, np.nan])
        self.assertEqual(default_within(12, risk, default_age).tolist(), [1, 1, 0, 0, 0])
        self.assertEqual(default_within(18, risk, default_age).tolist(), [1, 1, 1, 0, 0])
        # On a date when these loans are 16 months old, the default of month 20 is still ahead.
        target = default_within(24, risk, default_age)
        age = np.r_[np.full(5, 16.0), np.full(5, 30.0)]
        rows, labels, _ = censored_training_set(age, np.tile(target, 2), np.tile(default_age, 2), 24)
        self.assertEqual(rows.tolist(), list(range(10)))
        self.assertEqual(labels.tolist(), [1, 0, 1, 0, 0, 1, 1, 1, 1, 0])

    def test_three_model_mix_keeps_the_current_blend(self):
        scores = pd.DataFrame({"logistic": [0.1, 0.4], "survival": [0.2, 0.05], "catboost": [0.9, 0.9]})
        np.testing.assert_allclose(mix(scores, CURRENT), blend(scores["survival"], scores["logistic"], 0.5))
        np.testing.assert_allclose(mix(scores, (0, 0, 1)), 0.9)
        grid = weight_grid()
        self.assertEqual(len(grid), 16)
        self.assertIn(CURRENT, grid)
        np.testing.assert_allclose(np.sum(grid, axis=1), 1)

    def test_loss_caught_by_loans_and_by_lending(self):
        amount = np.array([100.0, 100.0, 800.0, 1000.0])
        loss = np.array([100.0, 0.0, 300.0, 0.0])
        by_risk, by_loss = np.array([0.9, 0.5, 0.2, 0.1]), np.array([90, 50, 160, 100])
        self.assertAlmostEqual(caught(by_risk, loss, np.ones(4), 0.25), 0.25)
        self.assertAlmostEqual(caught(by_loss, loss, np.ones(4), 0.25), 0.75)
        self.assertAlmostEqual(caught(by_risk, loss, amount, 0.1), 0.25)  # 200 of 2,000 lent
        self.assertAlmostEqual(caught(by_loss, loss, amount, 0.1), 0.0)  # the first loan alone is over the limit

        rate = loss_rate(amount, np.array([12, 12, 36, 60]), loss, np.array([True, False, True, False]))
        np.testing.assert_allclose(rate.to_numpy(), [1, 400 / 900, 0.375, 400 / 900, 400 / 900])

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
        # Trained models expect these columns; predict_pd fills a missing one with 0 without an error.
        self.assertLessEqual({"income_missing", "issue_month"}, set(x.columns))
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
        bundle |= {
            "name": "test",
            "features": LOAN_INPUTS,
            "levels": serving_levels(loans),
            "cost_threshold": float(prob[7]) + 0.01,
            "report": {"saved_model": {"snapshot": "2026-01-01"}},
        }
        self.check_api(bundle, loans.iloc[7], prob[7])

    def check_api(self, bundle, loan, expected):
        """The API gives the same PD, and never scores a loan without a rating."""
        features = loan[LOAN_INPUTS].to_dict() | {"loan_issued_at": loan["loan_issued_at"].isoformat()}

        def post(**changes):
            return asyncio.run(request("POST", "/survival/predict", {"features": features | changes}))

        self.addCleanup(get_survival_service.cache_clear)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            with patch.dict("os.environ", {"SURVIVAL_MODEL_PATH": str(path)}):
                get_survival_service.cache_clear()
                with self.assertLogs("app.main", level="ERROR"):
                    self.assertEqual(post()[0], 503)
                joblib.dump(bundle, path)
                status, body = post()
                self.assertEqual(status, 200)
                self.assertAlmostEqual(body["probability"], expected, places=5)
                self.assertEqual((body["decision"], body["model_version"]), ("approve", "survival-blend-2026-01-01"))
                self.assertEqual(post(issued_amount=20_000)[1]["decision"], "refer")
                for changes in ({"customer_risk_rating": None}, {"country": "Sweden"}):
                    status, body = post(**changes)
                    self.assertEqual((status, body["detail"]["code"]), (422, "INCOMPLETE_APPLICATION"))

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

    def test_forecast_uses_complete_cohorts_only(self):
        issued = pd.date_range("2023-01-15", periods=24, freq="MS") + pd.Timedelta(days=30)  # one date per month
        df = pd.DataFrame({"loan_issued_at": issued.repeat(10), "risk": np.tile([1] + [0] * 9, 24)})
        df.loc[df["loan_issued_at"] >= "2024-02-01", "risk"] = 1  # not known yet on 1 February 2025
        known = known_cohorts(cohorts(df), "2025-02")
        self.assertEqual(str(known.index.max()), "2024-01")
        self.assertAlmostEqual(recent_rate(known), 0.1)

        prob = np.array([0.02, 0.1, 0.3, 0.2])
        shifted = shift_to(prob, 0.25)
        self.assertAlmostEqual(shifted.mean(), 0.25)
        self.assertEqual(np.argsort(shifted).tolist(), np.argsort(prob).tolist())
        country = pd.Series(["A", "A", "B", "B"])
        by_country = shift_by_country(prob, country, {"A": 0.5})
        self.assertAlmostEqual(by_country[:2].mean(), 0.5)
        np.testing.assert_array_equal(by_country[2:], prob[2:])


if __name__ == "__main__":
    unittest.main()
