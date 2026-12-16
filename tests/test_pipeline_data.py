"""Canonical loan parquet: what the retraining pipeline stores in R2 and feeds to ml.run."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import LOAN_TARGET
from ml.data import load_loans, select_fields
from ml.split import prepare_loans
from tests.test_investor import loans


def canonical(rows=None):
    frame = loans() if rows is None else rows
    frame = frame.drop(columns="loan_status")
    frame.insert(0, "excel_row", np.arange(10, 10 + len(frame)))
    return frame


class CanonicalDataTests(unittest.TestCase):
    def test_load_loans_reads_parquet(self):
        frame = canonical()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loans.parquet"
            frame.to_parquet(path, index=False)
            pd.testing.assert_frame_equal(load_loans(path), frame)

    def test_select_fields_keeps_excel_row_and_drops_unlabeled_in_prepare(self):
        frame = canonical()
        frame.loc[5, LOAN_TARGET] = np.nan
        frame = pd.concat([frame, frame.tail(1)], ignore_index=True)  # repeated row, distinct position
        frame.loc[len(frame) - 1, "excel_row"] = 9999
        selected = select_fields(frame)
        self.assertEqual(selected["excel_row"].tolist(), frame["excel_row"].tolist())
        self.assertEqual(len(selected), len(frame))
        prepared = prepare_loans(frame)
        self.assertNotIn(15, prepared["excel_row"].tolist())
        self.assertEqual(len(prepared), len(frame) - 1)

    def test_select_fields_without_excel_row_unchanged(self):
        raw = loans()
        raw = pd.concat([raw, raw.tail(1)], ignore_index=True)
        selected = select_fields(raw)
        self.assertEqual(len(selected), len(raw) - 1)
        self.assertEqual(selected["excel_row"].tolist(), (selected.index + 2).tolist())


if __name__ == "__main__":
    unittest.main()
