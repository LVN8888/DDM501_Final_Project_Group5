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

from app.rules import RuleSet, load_rule_set
from ml.config import LOAN_INPUTS, LOAN_TARGET
from ml.data_cleaning import prepare_loans
from ml.evaluate import load_model
from ml.feature_engineering import engineer, engineer_v2
from ml.policy import apply_policy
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
    def test_policy(self):
        rules = RuleSet(
            version="test", max_auto_amount=500, max_auto_term_months=12, high_risk_ratings=["D"], min_country_loans=20
        )
        raw = pd.DataFrame(
            dict(
                issued_amount=[500, 500, 501, 500, 500],
                initial_loan_duration=[12, 12, 13, 12, 12],
                customer_risk_rating=["A", "A", " d ", None, "A"],
                combined_income=[100, 100, np.nan, 100, 0.5],
                country=["Finland", "Finland", "Latvia", "Finland", "Finland"],
            ),
            index=[4, 2, 1, 3, 5],
        )
        counts = {"FINLAND": 20, "LATVIA": 19}
        result = apply_policy(raw, [0.1, 0.2, 0.9, 0.1, 0.1], 0.2, rules, counts)
        self.assertEqual(result.decision.tolist(), ["approve", "reject", "refer", "approve", "refer"])
        self.assertEqual(
            result.loc[1, "reason_codes"],
            "HIGH_LOAN_AMOUNT|LONG_TERM_LOAN|HIGH_RISK_RATING|INCOME_UNKNOWN|THIN_COUNTRY",
        )
        self.assertEqual(result.loc[5, "reason_codes"], "INCOME_UNKNOWN")  # below 1 EUR: not declared
        self.assertEqual(result.loc[3, "rules_not_evaluated"], "HIGH_RISK_RATING")
        self.assertTrue(result.rule_set_version.eq("test").all())
        # Without training counts (or a country column) THIN_COUNTRY is not evaluated.
        without = apply_policy(raw.drop(columns="country"), [0.1] * 5, 0.2, rules)
        self.assertTrue(without.rules_not_evaluated.str.endswith("THIN_COUNTRY").all())

    def test_released_feature_functions_keep_their_output(self):
        # Saved pipelines call these by name: the champion trained before RB-2.1 needs engineer as it was.
        x = loans().head(3)[LOAN_INPUTS].assign(
            issued_amount=[1200, 1200, 1200], initial_loan_duration=[12, 12, 12], initial_interest_rate=[0.12, 0, 0.12]
        )
        x["combined_income"] = [1000.0, 1000.0, 0.5]
        old, new = engineer(x), engineer_v2(x)
        self.assertEqual(old.issue_month.tolist(), x.loan_issued_at.dt.month.tolist())
        annuity = 1200 * 0.01 / (1 - 1.01**-12)
        np.testing.assert_allclose(old.payment_to_income[:2], [annuity / 1000, 0.1])
        self.assertEqual(old.combined_income.iloc[2], 0.5)
        self.assertNotIn("issue_month", new)
        np.testing.assert_allclose(new.payment_to_income[:2], [0.1, 0.1])
        self.assertTrue(np.isnan(new.combined_income.iloc[2]))
        self.assertEqual(new.term_band.tolist(), ["<=12"] * 3)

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
            baseline = bundle["monitoring"]["numeric_features"]
            self.assertEqual(
                set(baseline), {"issued_amount", "initial_loan_duration", "initial_interest_rate", "combined_income"}
            )
            self.assertTrue(all(stats["stddev"] > 0 for stats in baseline.values()))
            train, _ = split_loans(prepare_loans(raw))
            self.assertEqual(bundle["country_loans"], train.country.str.upper().value_counts().to_dict())
            # The 12-month gap evaluation refits on the loans issued a year before the holdout.
            gap = pd.read_csv(output / "gap_evaluation.csv").iloc[0]
            cutoff = test.loan_issued_at.min() - pd.DateOffset(months=12)
            self.assertEqual(gap.train_rows, (train.loan_issued_at < cutoff).sum())
            self.assertAlmostEqual(gap.ap, report["gap_ap"])
            self.assertTrue(0 < report["gap_ap"] <= 1)
            # The model does not read the rate: changing it leaves every probability unchanged.
            np.testing.assert_allclose(
                scores, bundle["model"].predict_proba(test[LOAN_INPUTS].assign(initial_interest_rate=0.3))[:, 1]
            )
            self.assertAlmostEqual(
                bundle["monitoring"]["approval_rate"], float(np.mean(scores < bundle["cost_threshold"]))
            )
            self.assertEqual(report["stages"]["F1"]["rows"], len(test))
            comparison = pd.read_csv(output / "model_comparison.csv")
            self.assertEqual(len(comparison), 13)
            self.assertIn(report["selected_model"], comparison["Model"].values)
            self.assertNotIn("One-Class SVM", comparison["Model"].values)
            self.assertFalse((output / "one_class_folds.csv").exists())
            with ZipFile(output.with_suffix(".zip")) as archive:
                self.assertNotIn("one_class_folds.csv", archive.namelist())
                self.assertNotIn("credit_risk_assessment.csv", archive.namelist())
                self.assertEqual(RuleSet.model_validate_json(archive.read("rule_set.json")), load_rule_set())
                self.assertEqual(bundle["rule_set"], load_rule_set().model_dump())
                summary = pd.read_csv(archive.open("policy_summary.csv")).set_index("decision")
                self.assertEqual(summary.loans.sum(), len(test))
                self.assertEqual(summary.loc["refer", "loans"], test.combined_income.isna().sum())
                self.assertEqual(summary.model_flagged.sum(), (scores >= bundle["threshold"]).sum())
                self.assertIn("gap_evaluation.csv", archive.namelist())
            cost = report["stages"]["Calibrated cost"]
            self.assertEqual(cost["cost"], 3 * cost["false_negatives"] + cost["false_positives"])
            self.assertEqual(bundle["target_recall"], 0.60)
            for rule, key in [("Screening", "threshold"), ("Maximum F2", "f2_threshold"), ("F1", "f1_threshold")]:
                stage = report["stages"][rule]
                flags = scores >= bundle[key]
                caught = (flags & (test["risk"].to_numpy() == 1)).sum()
                self.assertEqual(stage["flagged"], flags.sum())
                self.assertAlmostEqual(stage["f2"], 5 * caught / (4 * test["risk"].sum() + flags.sum()))
