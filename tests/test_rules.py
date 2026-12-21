"""Rule set RB-2.1 for investor loans: parameters, reason codes and the decision table."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from app.rules import RULE_SET_FILE, PolicyDecision, RuleOutcome, decide, evaluate_rules, load_rule_set

RULES = load_rule_set()

# An applicant that fires no rule.
BASE = {
    "loan_issued_at": "2025-06-01",
    "issued_amount": 2500,
    "initial_loan_duration": 36,
    "initial_interest_rate": 0.18,
    "combined_income": 2500.0,
    "country": "Finland",
    "customer_risk_rating": "B",
}
AMOUNT, TERM, RATING, INCOME = "HIGH_LOAN_AMOUNT", "LONG_TERM_LOAN", "HIGH_RISK_RATING", "INCOME_UNKNOWN"
THIN = "THIN_COUNTRY"
# Training loans per country, as ml.data_cleaning.country_counts writes them into the bundle.
COUNTS = {"FINLAND": 1000, "ESTONIA": 200, "LATVIA": 199}


def write_rule_set(directory: str, **changes) -> Path:
    data = json.loads(RULE_SET_FILE.read_text(encoding="utf-8"))
    data.update(changes)
    data = {key: value for key, value in data.items() if value is not None}
    path = Path(directory) / "rule_set.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class RuleSetTests(unittest.TestCase):
    def test_rule_set_file_is_rb_2_1(self):
        self.assertEqual(RULES.version, "RB-2.1")
        self.assertEqual(RULES.min_country_loans, 200)
        self.assertEqual(RULES.max_auto_amount, 10000)
        self.assertEqual(RULES.max_auto_term_months, 120)
        self.assertEqual(RULES.high_risk_ratings, ["F", "G", "HR"])

    def test_bad_rule_files_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            for changes in (
                {"high_risk_ratings": []},
                {"max_auto_amount": None},
                {"min_age": 18},  # a German-era key
                {"max_auto_term_months": "120"},
                {"max_auto_amount": 0},
                {"min_country_loans": 0},
                {"min_country_loans": None},
            ):
                with self.subTest(changes=changes), self.assertRaises(ValidationError):
                    load_rule_set(write_rule_set(directory, **changes))

    def test_rule_set_path_env_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_rule_set(directory, version="RB-2.1-test")
            with patch.dict(os.environ, {"RULE_SET_PATH": str(path)}):
                self.assertEqual(load_rule_set().version, "RB-2.1-test")


class RuleTests(unittest.TestCase):
    def codes(self, **changes):
        return evaluate_rules({**BASE, **changes}, RULES, COUNTS)

    def test_base_applicant_fires_nothing(self):
        self.assertEqual(self.codes(), RuleOutcome(hits=[], not_evaluated=[]))

    def test_each_rule_at_its_threshold(self):
        cases = [
            (dict(issued_amount=10000), []),
            (dict(issued_amount=10000.01), [AMOUNT]),
            (dict(initial_loan_duration=120), []),
            (dict(initial_loan_duration=121), [TERM]),
            (dict(customer_risk_rating="E"), []),
            (dict(customer_risk_rating="F"), [RATING]),
            (dict(customer_risk_rating="G"), [RATING]),
            (dict(customer_risk_rating="HR"), [RATING]),
            (dict(customer_risk_rating=" f "), [RATING]),
            (dict(combined_income=None), [INCOME]),
            (dict(combined_income=0), [INCOME]),
            (dict(combined_income=0.99), [INCOME]),
            (dict(combined_income=1), []),
            (dict(country="Estonia"), []),
            (dict(country="Latvia"), [THIN]),
            (dict(country=" latvia "), [THIN]),
            (dict(country="Spain"), [THIN]),  # never seen in training
        ]
        for changes, hits in cases:
            with self.subTest(changes=changes):
                self.assertEqual(self.codes(**changes).hits, hits)

    def test_absent_income_is_unknown(self):
        features = {key: value for key, value in BASE.items() if key != "combined_income"}
        self.assertEqual(evaluate_rules(features, RULES, COUNTS).hits, [INCOME])

    def test_thin_country_needs_the_training_counts(self):
        """Mock mode and bundles before RB-2.1 carry no counts: the rule is listed as not evaluated."""
        self.assertEqual(evaluate_rules({**BASE, "country": "Latvia"}, RULES), RuleOutcome([], [THIN]))
        self.assertEqual(self.codes(country=None), RuleOutcome([], [THIN]))

    def test_codes_follow_rule_order(self):
        outcome = self.codes(
            issued_amount=20000,
            initial_loan_duration=180,
            customer_risk_rating="G",
            combined_income=None,
            country="Latvia",
        )
        self.assertEqual(outcome.hits, [AMOUNT, TERM, RATING, INCOME, THIN])

    def test_missing_or_wrongly_typed_inputs_are_not_evaluated(self):
        outcome = evaluate_rules({"combined_income": 1000}, RULES, COUNTS)
        self.assertEqual(outcome, RuleOutcome(hits=[], not_evaluated=[AMOUNT, TERM, RATING, THIN]))
        for changes in (
            dict(issued_amount="20000"),
            dict(issued_amount=True),
            dict(issued_amount=float("nan")),
            dict(initial_loan_duration=float("inf")),
            dict(customer_risk_rating=7),
        ):
            with self.subTest(changes=changes):
                outcome = self.codes(**changes)
                self.assertEqual(outcome.hits, [])
                self.assertEqual(len(outcome.not_evaluated), 1)

    def test_huge_integers_do_not_crash(self):
        self.assertEqual(self.codes(issued_amount=10**400).hits, [AMOUNT])


class DecisionTests(unittest.TestCase):
    def test_any_code_refers_whatever_the_score(self):
        for probability in (0.01, 0.5, 0.99):
            with self.subTest(probability=probability):
                self.assertEqual(decide(probability, 0.2, [TERM]), PolicyDecision("refer", (TERM,)))

    def test_no_code_approves_below_the_threshold(self):
        self.assertEqual(decide(0.19, 0.2, []), PolicyDecision("approve", ()))

    def test_probability_at_the_threshold_is_rejected(self):
        self.assertEqual(decide(0.2, 0.2, []), PolicyDecision("reject", ()))
        self.assertEqual(decide(0.9, 0.2, []), PolicyDecision("reject", ()))


if __name__ == "__main__":
    unittest.main()
