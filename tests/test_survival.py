"""The survival challenger: loan exits, follow-up as of a date, the model and its bundle."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is not installed)

# isort: split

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

from app.service import TrainedModel
from ml.config import LOAN_INPUTS, LOAN_TARGET
from ml.survival import DEFAULT, MONTH, OUTCOME_COLUMNS, REPAID, RUNNING, follow_up, run, survival_loans
from tests.serving_fixtures import APPLICANT

SNAPSHOT = pd.Timestamp("2026-10-01")


def excel_serial(date):
    return float((pd.Timestamp(date) - pd.Timestamp("1899-12-30")).days)


def loan(issued, label, **outcome):
    row = {
        "loan_issued_at": pd.Timestamp(issued),
        "issued_amount": 2000,
        "initial_loan_duration": 36,
        "initial_interest_rate": 0.15,
        "combined_income": 2000.0,
        "country": "Finland",
        "customer_risk_rating": "B",
        LOAN_TARGET: label,
        "debt_occured_date_local": None,
        "months_in_default": None,
        "is_default": 0,
        "early_repaid_at": None,
        "loan_last_recorded_action_date_local": SNAPSHOT,
        "loan_status": "Current",
    }
    return {**row, **outcome}


def portfolio(n=2000, seed=7):
    """Loans from 2023-10 to 2026-09 whose default and repayment chances grow with the rating; labeled when 12
    months have passed by the snapshot, with the outcome columns the export carries."""
    rng = np.random.default_rng(seed)
    issued = pd.Timestamp("2023-10-01") + pd.to_timedelta(np.sort(rng.integers(0, 1100, n)), unit="D")
    grade = rng.integers(0, 4, n)
    default_day = np.where(rng.random(n) < 0.05 + 0.12 * grade, rng.integers(60, 700, n), np.nan)
    repaid_day = np.where(np.isnan(default_day) & (rng.random(n) < 0.2), rng.integers(10, 900, n), np.nan)
    debt = issued + pd.to_timedelta(default_day - 90, unit="D")
    repaid = issued + pd.to_timedelta(repaid_day, unit="D")
    age = (SNAPSHOT - issued).days.to_numpy()
    debt = debt.where(default_day - 90 < age)
    repaid = repaid.where(repaid_day < age)
    labeled = age >= 365
    label = np.where(labeled, (default_day <= 365).astype(float), np.nan)
    return pd.DataFrame(
        {
            "loan_issued_at": issued,
            "issued_amount": rng.integers(500, 5000, n),
            "initial_loan_duration": rng.choice([12, 24, 36, 60], n),
            "initial_interest_rate": rng.uniform(0.05, 0.3, n),
            "combined_income": rng.choice([1000.0, 2000.0, 3000.0, np.nan], n),
            "country": rng.choice(["Finland", "Estonia"], n),
            "customer_risk_rating": np.array(["AA", "B", "C", "D"])[grade],
            LOAN_TARGET: label,
            "debt_occured_date_local": debt,
            "months_in_default": np.where(debt.notna() & (default_day < age), (age - default_day) / MONTH, np.nan),
            "is_default": (debt.notna() & (default_day < age)).astype(int),
            "early_repaid_at": repaid,
            "loan_last_recorded_action_date_local": repaid.fillna(SNAPSHOT),
            "loan_status": np.where(repaid.notna(), "Repaid", "Current"),
        }
    )


class SurvivalTests(unittest.TestCase):
    def test_loan_exits(self):
        raw = pd.DataFrame(
            [
                loan("2024-01-01", 1, debt_occured_date_local=pd.Timestamp("2024-03-01")),  # default on day 150
                loan("2024-01-02", 1),  # a labeled default without dates takes the median day
                loan("2024-01-03", 0, early_repaid_at=excel_serial("2024-04-12")),  # repaid on day 100
                loan("2024-01-04", 0, debt_occured_date_local=pd.Timestamp("2025-01-01")),  # late default: none
                loan("2024-01-05", 0),  # running all year
                loan("2025-12-01", np.nan, is_default=1, months_in_default=2),  # unlabeled, in default now
                loan(
                    "2025-12-02",
                    np.nan,
                    loan_status="Repaid",
                    loan_last_recorded_action_date_local=excel_serial("2026-01-01"),
                ),  # unlabeled, repaid on day 30
                loan("2023-09-30", 1),  # before START
            ]
        )
        loans, snapshot = survival_loans(raw)
        self.assertEqual(snapshot, SNAPSHOT)
        self.assertEqual(len(loans), 7)
        self.assertEqual(list(loans.columns), ["excel_row", *LOAN_INPUTS, "risk", "event", "event_day"])
        self.assertTrue(set(OUTCOME_COLUMNS).isdisjoint(loans.columns))
        self.assertEqual(loans.event.tolist(), [DEFAULT, DEFAULT, REPAID, RUNNING, RUNNING, DEFAULT, REPAID])
        days = loans.event_day.tolist()
        self.assertEqual(days[:3], [150, 150, 100])
        self.assertTrue(np.isnan(days[3]) and np.isnan(days[4]))
        declared = SNAPSHOT - pd.Timedelta(days=2 * MONTH)
        self.assertEqual(days[5], (declared - pd.Timestamp("2025-12-01")).days)
        self.assertEqual(days[6], 30)

    def test_follow_up_sees_only_what_was_known(self):
        loans = pd.DataFrame(
            {
                "loan_issued_at": pd.to_datetime(
                    ["2024-01-01", "2024-01-01", "2024-06-01", "2023-01-01", "2024-08-01"]
                ),
                "event": [DEFAULT, REPAID, DEFAULT, RUNNING, DEFAULT],
                "event_day": [150, 60, 150, np.nan, 10],
            }
        )
        part, rows, exits = follow_up(loans, "2024-08-01")
        self.assertEqual(len(part), 4)  # the loan issued on the cutoff day is not known yet
        self.assertEqual(exits.tolist(), [DEFAULT, REPAID, RUNNING, RUNNING])
        self.assertEqual(rows.tolist(), [5, 2, 2, 12])  # default in month 5; 61 days followed = 2 months
        # Whatever happens after the cutoff changes nothing.
        later = loans.assign(event=[DEFAULT, REPAID, REPAID, DEFAULT, REPAID], event_day=[150, 60, 100, 600, 5])
        part2, rows2, exits2 = follow_up(later, "2024-08-01")
        np.testing.assert_array_equal(rows, rows2)
        self.assertEqual(exits2.tolist(), [DEFAULT, REPAID, RUNNING, RUNNING])

    def test_run_writes_a_bundle_the_api_serves(self):
        raw = portfolio()
        environment = {k: v for k, v in os.environ.items() if k != "MLFLOW_TRACKING_URI"}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, environment, clear=True),
            threadpool_limits(1),
        ):
            workbook = Path(directory) / "loans.pkl"
            raw.to_pickle(workbook)
            output = Path(directory) / "survival"
            result, bundle = run(workbook=workbook, output=output)
            self.assertNotIn("mlflow_run_id", bundle)
            evaluation = pd.read_csv(output / "survival_evaluation.csv").set_index("model")
            self.assertEqual(list(evaluation.index), ["survival", "logistic, 12-month gap", "logistic, no gap"])
            self.assertTrue(((evaluation.ap > 0) & (evaluation.ap <= 1)).all())
            self.assertTrue((evaluation.cost == 3 * evaluation.false_negatives + evaluation.false_positives).all())
            # Survival also learns from loans younger than 12 months; the gap model learns from fewer loans.
            sizes = pd.read_csv(output / "survival_follow_up.csv").iloc[0]
            self.assertGreater(sizes.younger_than_12_months, 0)
            # As of T it follows the same loans as the no-gap model, but sees only the outcomes known by then.
            train_loans = evaluation.train_loans
            self.assertEqual(train_loans["survival"], train_loans["logistic, no gap"])
            self.assertLess(train_loans["logistic, 12-month gap"], train_loans["survival"])
            self.assertTrue((output / "survival_bootstrap.csv").exists())

            holdout = result["holdout"][LOAN_INPUTS]
            probabilities = bundle["model"].predict_proba(holdout)
            self.assertEqual(probabilities.shape, (len(holdout), 2))
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)
            self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
            # Only the seven inputs, and not the rate, move the probability.
            np.testing.assert_allclose(
                probabilities, bundle["model"].predict_proba(holdout.assign(initial_interest_rate=0.3))
            )
            self.assertEqual(bundle["survival"]["loans"], len(result["loans"]))
            self.assertEqual(bundle["country_loans"], result["loans"].country.str.upper().value_counts().to_dict())
            self.assertEqual(bundle["cost_threshold"], evaluation.loc["survival", "cost_threshold"])

            # The API loads the bundle like ml.export's and gives the same probability.
            manifest = {"model_version": "survival-test", "model_key": "x", "sha256": "0" * 64}
            (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            served = TrainedModel(output)
            frame = pd.DataFrame([APPLICANT]).assign(loan_issued_at=pd.Timestamp(APPLICANT["loan_issued_at"]))
            self.assertAlmostEqual(
                served.predict(APPLICANT).probability,
                float(joblib.load(output / "investor_credit_risk.joblib")["model"].predict_proba(frame)[0, 1]),
            )


if __name__ == "__main__":
    unittest.main()
