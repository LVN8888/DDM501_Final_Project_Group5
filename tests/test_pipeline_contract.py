"""The data contract a new loan batch must meet before it joins a dataset version."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import unittest

import numpy as np
import pandas as pd

from ml.config import LOAN_TARGET
from pipeline.contract import check_batch
from tests.pipeline_fixtures import canonical_loans, month


class ContractTests(unittest.TestCase):
    def setUp(self):
        frame = canonical_loans(end="2025-07-31", per_day=4)
        self.latest = frame.loc[frame["loan_issued_at"] < "2025-06-01"].reset_index(drop=True)
        self.batch = month(frame, "2025-06")

    def assertProblem(self, problems, keyword):
        self.assertTrue(any(keyword in p for p in problems), f"{keyword!r} not in {problems}")

    def test_valid_batch_has_no_problems(self):
        self.assertEqual(check_batch(self.batch, self.latest), [])

    def test_missing_column(self):
        self.assertProblem(check_batch(self.batch.drop(columns=["country"]), self.latest), "missing column")
        self.assertProblem(check_batch(self.batch.drop(columns=["excel_row"]), self.latest), "missing column")

    def test_non_numeric_amount(self):
        batch = self.batch.astype({"issued_amount": object})
        batch.loc[3, "issued_amount"] = "abc"
        self.assertProblem(check_batch(batch, self.latest), "not numeric")

    def test_numbers_and_dates_stored_as_text(self):
        batch = self.batch.astype({"issued_amount": str, "loan_issued_at": str})
        problems = check_batch(batch, self.latest)
        self.assertProblem(problems, "issued_amount is stored as")
        self.assertProblem(problems, "loan_issued_at is stored as")

    def test_valid_batch_concatenates_into_a_writable_version(self):
        from pipeline.datasets import write_version
        from pipeline.storage import MemoryStore

        combined = pd.concat([self.latest, self.batch[self.latest.columns]], ignore_index=True)
        write_version(MemoryStore(), 2, combined, parent=None, batch=None)

    def test_two_months(self):
        batch = self.batch.copy()
        batch.loc[0, "loan_issued_at"] = batch.loc[0, "loan_issued_at"] + np.timedelta64(40, "D")
        self.assertProblem(check_batch(batch, self.latest), "one calendar month")

    def test_not_newer_than_latest(self):
        batch = month(self.latest, "2025-05")
        batch["excel_row"] = batch["excel_row"] + 10**6
        self.assertProblem(check_batch(batch, self.latest), "not newer than")

    def test_target_not_binary(self):
        batch = self.batch.copy()
        batch.loc[0, LOAN_TARGET] = 2
        batch.loc[1, LOAN_TARGET] = np.nan
        self.assertProblem(check_batch(batch, self.latest), "0 or 1")

    def test_single_class(self):
        batch = self.batch.copy()
        batch[LOAN_TARGET] = 0.0
        self.assertProblem(check_batch(batch, self.latest), "both outcomes")

    def test_too_few_rows(self):
        self.assertProblem(check_batch(self.batch.head(50), self.latest), "at least 100 rows")

    def test_duplicate_excel_row(self):
        batch = self.batch.copy()
        batch.loc[1, "excel_row"] = batch.loc[0, "excel_row"]
        self.assertProblem(check_batch(batch, self.latest), "duplicate excel_row")

    def test_excel_row_already_ingested(self):
        batch = self.batch.copy()
        batch.loc[0, "excel_row"] = self.latest["excel_row"].iloc[0]
        self.assertProblem(check_batch(batch, self.latest), "excel_row already in")

    def test_reports_every_problem(self):
        batch = self.batch.head(50).copy()
        batch[LOAN_TARGET] = 0.0
        problems = check_batch(batch, self.latest)
        self.assertProblem(problems, "at least 100 rows")
        self.assertProblem(problems, "both outcomes")


if __name__ == "__main__":
    unittest.main()
