"""Rule set RB-1.1: parameters, R0 checks, R1-R6 reason codes and the decision table."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from app.rules import (
    RULE_SET_FILE,
    PolicyDecision,
    RuleOutcome,
    check_application,
    decide,
    evaluate_rules,
    load_rule_set,
)

HAS_ML = all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "sklearn", "joblib"))

RULES = load_rule_set()

# An applicant that fires no rule.
BASE = {
    "checking_status": ">= 200 DM / salary",
    "duration": 12,
    "credit_amount": 2500,
    "savings_status": "100-500 DM",
    "employment": "1<=X<4",
    "installment_commitment": 3,
    "age": 35,
}
R1, R2, R3 = "NEGATIVE_BALANCE_LONG_TERM", "HIGH_LOAN_AMOUNT", "LONG_TERM_LOAN"
R4, R5, R6 = "HIGH_INSTALMENT_NO_BUFFER", "UNSTABLE_INCOME", "NO_LIQUIDITY"


def write_rule_set(directory: str, **changes) -> Path:
    data = json.loads(RULE_SET_FILE.read_text(encoding="utf-8"))
    data.update(changes)
    data = {key: value for key, value in data.items() if value is not None}
    path = Path(directory) / "rule_set.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class RuleSetTests(unittest.TestCase):
    def test_rule_set_file_is_rb_1_1(self):
        self.assertEqual(RULES.version, "RB-1.1")
        self.assertEqual(RULES.min_age, 18)
        self.assertEqual(RULES.long_term_months, 24)
        self.assertEqual(RULES.max_auto_term_months, 36)
        self.assertEqual(RULES.max_auto_amount, 10000)
        self.assertEqual(RULES.high_instalment_max_code, 1)
        self.assertEqual(RULES.negative_balance_levels, ["< 0 DM"])
        self.assertEqual(RULES.low_savings_levels, ["< 100 DM"])
        self.assertEqual(RULES.unstable_employment_levels, ["unemployed", "<1"])
        self.assertEqual(RULES.young_applicant_age, 25)

    @unittest.skipUnless(HAS_ML, "requirements-ml.txt not installed")
    def test_levels_exist_in_corrected_categories(self):
        from ml.data import CATEGORIES

        for col in ("checking_status", "savings_status", "employment"):
            self.assertEqual(RULES.field_levels[col], CATEGORIES[col])
        self.assertLessEqual(set(RULES.negative_balance_levels), set(CATEGORIES["checking_status"]))
        self.assertLessEqual(set(RULES.low_savings_levels), set(CATEGORIES["savings_status"]))
        self.assertLessEqual(set(RULES.unstable_employment_levels), set(CATEGORIES["employment"]))

    def test_bad_rule_files_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValidationError):
                load_rule_set(write_rule_set(tmp, surprise=1))
            with self.assertRaises(ValidationError):
                load_rule_set(write_rule_set(tmp, version=None))

    def test_rule_files_with_typos_or_loose_types_are_refused(self):
        levels = json.loads(RULE_SET_FILE.read_text(encoding="utf-8"))["field_levels"]
        bad = {
            "rule level not in its field": {"negative_balance_levels": ["< 0DM"]},
            "misspelled field": {"field_levels": {**{k: v for k, v in levels.items() if k != "checking_status"},
                                                  "checking_statuss": levels["checking_status"]}},
            "boolean as a number": {"min_age": True},
            "string as a number": {"max_auto_amount": "10000"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, change in bad.items():
                with self.subTest(name), self.assertRaises(ValidationError):
                    load_rule_set(write_rule_set(tmp, **change))

    def test_rule_set_path_env_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_rule_set(tmp, version="RB-test")
            with patch.dict(os.environ, {"RULE_SET_PATH": str(path)}):
                self.assertEqual(load_rule_set().version, "RB-test")


class RuleTests(unittest.TestCase):
    def hits(self, **change):
        return evaluate_rules({**BASE, **change}, RULES).hits

    def test_base_applicant_fires_nothing(self):
        self.assertEqual(evaluate_rules(BASE, RULES), RuleOutcome([], []))
        self.assertEqual(check_application(BASE, RULES), [])

    def test_each_rule_at_its_threshold(self):
        cases = [
            ({"checking_status": "< 0 DM", "duration": 25}, [R1]),
            ({"checking_status": "< 0 DM", "duration": 24}, []),
            ({"credit_amount": 10001}, [R2]),
            ({"credit_amount": 10000}, []),
            ({"duration": 37}, [R3]),
            ({"duration": 36}, []),
            ({"installment_commitment": 1, "savings_status": "< 100 DM"}, [R4]),
            ({"installment_commitment": 2, "savings_status": "< 100 DM"}, []),
            ({"installment_commitment": 1, "savings_status": "unknown / none"}, []),
            ({"employment": "unemployed"}, [R5]),
            ({"employment": "<1"}, [R5]),
            ({"checking_status": "< 0 DM", "savings_status": "< 100 DM"}, [R6]),
            ({"checking_status": "no account", "savings_status": "< 100 DM"}, []),
        ]
        for change, expected in cases:
            with self.subTest(change=change):
                self.assertEqual(self.hits(**change), expected)

    def test_codes_follow_rule_order(self):
        hits = self.hits(
            checking_status="< 0 DM", duration=40, credit_amount=12000,
            savings_status="< 100 DM", installment_commitment=1, employment="<1",
        )
        self.assertEqual(hits, [R1, R2, R3, R4, R5, R6])

    def test_not_evaluated_lists_rules_without_their_fields(self):
        self.assertEqual(
            evaluate_rules({"duration": 12}, RULES),
            RuleOutcome([], [R1, R2, R4, R5, R6, "YOUNG_APPLICANT_REVIEW"]),
        )

    def test_wrong_types_do_not_fire_or_crash(self):
        outcome = evaluate_rules({"duration": "long", "credit_amount": True, "checking_status": "< 0 DM"}, RULES)
        self.assertEqual(outcome.hits, [])
        self.assertIn(R2, outcome.not_evaluated)
        self.assertIn(R3, outcome.not_evaluated)
        self.assertEqual(check_application({"age": True, "installment_commitment": "two"}, RULES), [])

    def test_huge_integers_do_not_crash(self):
        huge = 10**400
        self.assertEqual(
            check_application({"installment_commitment": huge}, RULES),
            ["installment_commitment: must be a whole number from 1 to 4"],
        )
        self.assertEqual(evaluate_rules({**BASE, "installment_commitment": huge, "credit_amount": huge}, RULES).hits,
                         [R2])

    def test_non_finite_numbers_are_refused_or_not_evaluated(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(check_application({"age": value}, RULES), ["age: must be a finite number"])
                self.assertEqual(
                    check_application({"installment_commitment": value}, RULES),
                    ["installment_commitment: must be a whole number from 1 to 4"],
                )
                outcome = evaluate_rules({**BASE, "age": value, "duration": value, "checking_status": "< 0 DM"}, RULES)
                self.assertEqual(outcome.hits, [])
                self.assertEqual(outcome.not_evaluated, [R1, R3, "YOUNG_APPLICANT_REVIEW"])

    def test_check_application(self):
        self.assertEqual(check_application({"age": 17}, RULES), ["age: must be at least 18"])
        for value in (0, 5, 2.5):
            with self.subTest(installment_commitment=value):
                self.assertEqual(
                    check_application({"installment_commitment": value}, RULES),
                    ["installment_commitment: must be a whole number from 1 to 4"],
                )
        self.assertEqual(check_application({"installment_commitment": 2.0}, RULES), [])
        self.assertEqual(check_application({"credit_amount": 20000}, RULES), [])
        self.assertEqual(check_application({}, RULES), [])

    def test_policy_levels_outside_the_domain_are_refused(self):
        self.assertEqual(
            check_application({"checking_status": "little"}, RULES),
            ["checking_status: 'little' is not one of ['no account', '< 0 DM', '0-200 DM', '>= 200 DM / salary']"],
        )


class DecisionTests(unittest.TestCase):
    T = 0.21

    def test_r1_rejects_whatever_the_score(self):
        self.assertEqual(decide(0.01, self.T, [R1, R3], 35, RULES), PolicyDecision("reject", (R1, R3)))

    def test_low_score_approves_and_keeps_codes(self):
        self.assertEqual(decide(0.10, self.T, [R5], 35, RULES), PolicyDecision("approve", (R5,)))

    def test_probability_at_threshold_is_not_approved(self):
        self.assertEqual(decide(0.21, self.T, [], 35, RULES).decision, "reject")

    def test_high_score_with_codes_is_referred(self):
        self.assertEqual(decide(0.70, self.T, [R5], 35, RULES), PolicyDecision("refer", (R5,)))

    def test_young_applicant_review_boundary(self):
        young = "YOUNG_APPLICANT_REVIEW"
        self.assertEqual(decide(0.70, self.T, [], 24, RULES), PolicyDecision("refer", (young,)))
        for age in (25, None, True):
            with self.subTest(age=age):
                self.assertEqual(decide(0.70, self.T, [], age, RULES), PolicyDecision("reject", ()))
        self.assertEqual(decide(0.70, self.T, [R6], 22, RULES), PolicyDecision("refer", (R6, young)))
        self.assertEqual(decide(0.10, self.T, [], 22, RULES), PolicyDecision("approve", ()))


if __name__ == "__main__":
    unittest.main()
