"""One-off: split the investor workbook into dataset v1 and held-back months in R2.

python -m pipeline.bootstrap [--workbook PATH]
"""

import argparse
import io
import os
from pathlib import Path

import pandas as pd

from ml import tracking
from ml.config import ROOT, WORKBOOK
from ml.data import load_loans, select_fields
from pipeline.config import HOLD_FROM, HOLD_TO, PREFIX
from pipeline.datasets import latest_version, split_for_bootstrap, write_version
from pipeline.storage import R2Store, Store


def bootstrap(store: Store, canonical: pd.DataFrame) -> dict:
    """Write v1 (rows issued before HOLD_FROM) and source/<YYYY-MM>.parquet; refuse if any version exists."""
    if latest_version(store) is not None:
        raise FileExistsError("dataset versions already exist; bootstrap runs once")
    first, months = split_for_bootstrap(canonical, HOLD_FROM, HOLD_TO)
    for month, frame in months.items():
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        store.put_bytes(f"{PREFIX}source/{month}.parquet", buffer.getvalue(), overwrite=True)
    info = write_version(store, 1, first, parent=None, batch=None)
    return {"v1": info, "months": {month: len(frame) for month, frame in months.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workbook", type=Path, default=WORKBOOK)
    args = parser.parse_args(argv)
    tracking.load_env_file(ROOT / ".env")
    summary = bootstrap(R2Store(dict(os.environ)), select_fields(load_loans(args.workbook)))
    v1 = summary["v1"]
    print(f"v1: {v1['rows']} rows ({v1['labeled_rows']} labeled), {v1['issued_from']} to {v1['issued_to']}")
    for month, rows in summary["months"].items():
        print(f"source/{month}.parquet: {rows} labeled rows")


if __name__ == "__main__":
    main()
