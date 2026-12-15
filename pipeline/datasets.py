"""Append-only versions of the canonical investor loans: datasets/v<N>/{loans.parquet,dataset.json}."""

import hashlib
import io
import json
import re

import pandas as pd

from ml.config import LOAN_TARGET
from pipeline.config import PREFIX
from pipeline.storage import Store

DATASETS = f"{PREFIX}datasets/"


def _key(n: int, name: str) -> str:
    return f"{DATASETS}v{n}/{name}"


def latest_version(store: Store) -> int | None:
    found = {int(m.group(1)) for key in store.list(DATASETS) if (m := re.match(rf"{re.escape(DATASETS)}v(\d+)/", key))}
    return max(found) if found else None


def read_version(store: Store, n: int) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_parquet(io.BytesIO(store.get_bytes(_key(n, "loans.parquet"))))
    return frame, json.loads(store.get_bytes(_key(n, "dataset.json")))


def write_version(store: Store, n: int, frame: pd.DataFrame, *, parent: int | None, batch: str | None) -> dict:
    """Write a new version; an existing version is never replaced."""
    if store.exists(_key(n, "loans.parquet")) or store.exists(_key(n, "dataset.json")):
        raise FileExistsError(f"dataset v{n} already exists")
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    batches = [] if parent is None else list(read_version(store, parent)[1]["batches"])
    if batch is not None:
        batches.append(batch)
    issued = frame["loan_issued_at"]
    info = {
        "version": n,
        "parent": parent,
        "rows": int(len(frame)),
        "labeled_rows": int(frame[LOAN_TARGET].notna().sum()),
        "issued_from": str(issued.min()),
        "issued_to": str(issued.max()),
        "batches": batches,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    store.put_bytes(_key(n, "loans.parquet"), data)
    store.put_bytes(_key(n, "dataset.json"), json.dumps(info, indent=2).encode())
    return info


def split_for_bootstrap(
    canonical: pd.DataFrame, hold_from: str, hold_to: str
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """v1 = rows issued before hold_from; each held month's labeled rows = one batch; later rows are dropped."""
    period = canonical["loan_issued_at"].dt.strftime("%Y-%m")
    first = canonical.loc[period < hold_from].reset_index(drop=True)
    held = canonical.loc[(period >= hold_from) & (period <= hold_to) & canonical[LOAN_TARGET].notna()]
    months = {
        month: frame.reset_index(drop=True)
        for month, frame in held.groupby(held["loan_issued_at"].dt.strftime("%Y-%m"), sort=True)
    }
    return first, months
