"""Dataset versions in object storage: append-only, sha256, bootstrap split."""

import tests.requires_ml  # noqa: F401  (skips this module when requirements-ml.txt is missing)

# isort: split
import hashlib
import unittest

import pandas as pd

from ml.config import LOAN_TARGET
from pipeline import config
from pipeline.datasets import latest_version, read_version, split_for_bootstrap, write_version
from pipeline.storage import MemoryStore
from tests.pipeline_fixtures import canonical_loans


class StoreTests(unittest.TestCase):
    def test_put_refuses_existing_key_unless_overwrite(self):
        store = MemoryStore()
        store.put_bytes("a/b", b"1")
        with self.assertRaises(FileExistsError):
            store.put_bytes("a/b", b"2")
        store.put_bytes("a/b", b"3", overwrite=True)
        self.assertEqual(store.get_bytes("a/b"), b"3")

    def test_list_move_delete(self):
        store = MemoryStore()
        for key in ("p/landing/2025-07.parquet", "p/landing/2025-06.parquet", "p/other"):
            store.put_bytes(key, b"x")
        self.assertEqual(store.list("p/landing/"), ["p/landing/2025-06.parquet", "p/landing/2025-07.parquet"])
        store.move("p/landing/2025-06.parquet", "p/processed/2025-06.parquet")
        self.assertFalse(store.exists("p/landing/2025-06.parquet"))
        self.assertTrue(store.exists("p/processed/2025-06.parquet"))
        store.delete("p/other")
        self.assertFalse(store.exists("p/other"))


class VersionTests(unittest.TestCase):
    def test_write_and_read_version_roundtrip(self):
        store, frame = MemoryStore(), canonical_loans(end="2024-03-31")
        info = write_version(store, 1, frame, parent=None, batch=None)
        loaded, meta = read_version(store, 1)
        pd.testing.assert_frame_equal(loaded, frame)
        self.assertEqual(meta, info)
        parquet = store.get_bytes(f"{config.PREFIX}datasets/v1/loans.parquet")
        self.assertEqual(info["sha256"], hashlib.sha256(parquet).hexdigest())
        self.assertEqual(info["rows"], len(frame))
        self.assertEqual(info["labeled_rows"], int(frame[LOAN_TARGET].notna().sum()))
        self.assertEqual((info["version"], info["parent"], info["batches"]), (1, None, []))
        self.assertEqual(info["issued_to"], str(frame["loan_issued_at"].max()))

    def test_child_version_records_parent_and_batches(self):
        store, frame = MemoryStore(), canonical_loans(end="2024-03-31")
        write_version(store, 1, frame, parent=None, batch=None)
        info = write_version(store, 2, frame, parent=1, batch="2024-04")
        self.assertEqual((info["parent"], info["batches"]), (1, ["2024-04"]))
        info3 = write_version(store, 3, frame, parent=2, batch="2024-05")
        self.assertEqual(info3["batches"], ["2024-04", "2024-05"])

    def test_write_version_refuses_existing(self):
        store, frame = MemoryStore(), canonical_loans(end="2024-01-31")
        write_version(store, 1, frame, parent=None, batch=None)
        with self.assertRaises(FileExistsError):
            write_version(store, 1, frame, parent=None, batch=None)

    def test_latest_version_picks_highest(self):
        store, frame = MemoryStore(), canonical_loans(end="2023-11-30")
        self.assertIsNone(latest_version(store))
        for n in (1, 2, 10):
            write_version(store, n, frame, parent=None, batch=None)
        self.assertEqual(latest_version(store), 10)

    def test_split_for_bootstrap_months_labeled_only(self):
        frame = canonical_loans()
        first, months = split_for_bootstrap(frame, config.HOLD_FROM, config.HOLD_TO)
        self.assertEqual(list(months), ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10"])
        self.assertLess(first["loan_issued_at"].max(), pd.Timestamp("2025-06-01"))
        for batch in months.values():
            self.assertFalse(batch[LOAN_TARGET].isna().any())
        held = sum(len(b) for b in months.values())
        later = (frame["loan_issued_at"] >= pd.Timestamp("2025-11-01")).sum()
        self.assertEqual(len(first) + held + later, len(frame))


if __name__ == "__main__":
    unittest.main()
