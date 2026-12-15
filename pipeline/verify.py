"""CI checks of models/investor/manifest.json.

python -m pipeline.verify --manifest models/investor/manifest.json      # PR: re-score the model from R2
python -m pipeline.verify --manifest models/investor/manifest.json --set-champion   # after merge
"""

import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd

from ml import tracking
from ml.split import prepare_loans, split_loans
from pipeline.compare import score
from pipeline.datasets import DATASETS
from pipeline.storage import R2Store, Store

TOLERANCE = 1e-6


def verify(store: Store, manifest: dict) -> list[str]:
    """Problems found: the bundle and data hashes, and the challenger's cost and AP re-scored on the holdout."""
    bundle = store.get_bytes(manifest["model_key"])
    if (digest := hashlib.sha256(bundle).hexdigest()) != manifest["sha256"]:
        return [f"model sha256 {digest} does not match the manifest {manifest['sha256']}"]
    version = manifest["data_version"]
    data = store.get_bytes(f"{DATASETS}v{version}/loans.parquet")
    info = json.loads(store.get_bytes(f"{DATASETS}v{version}/dataset.json"))
    if (digest := hashlib.sha256(data).hexdigest()) != info["sha256"]:
        return [f"data v{version} sha256 {digest} does not match its dataset.json {info['sha256']}"]
    loaded = joblib.load(io.BytesIO(bundle))
    _, holdout = split_loans(prepare_loans(pd.read_parquet(io.BytesIO(data))))
    scored = score(loaded["model"], loaded["cost_threshold"], holdout)
    expected = manifest["metrics"]["challenger"]
    return [
        f"{key} re-scored {scored[key]} differs from the manifest {expected[key]}"
        for key in ("cost", "ap", "rows")
        if abs(scored[key] - expected[key]) > TOLERANCE
    ]


def set_champion(manifest: dict) -> None:
    from mlflow import MlflowClient

    version = str(manifest["mlflow_model_version"])
    MlflowClient().set_registered_model_alias(tracking.REGISTERED_MODEL, "champion", version)
    print(f"@champion -> {tracking.REGISTERED_MODEL} version {version} ({manifest['model_version']})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("models/investor/manifest.json"))
    parser.add_argument("--set-champion", action="store_true")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.set_champion:
        set_champion(manifest)
        return 0
    problems = verify(R2Store(dict(os.environ)), manifest)
    for problem in problems:
        print(f"::error::{problem}")
    if not problems:
        print(f"Manifest {manifest['model_version']} verified: cost {manifest['metrics']['challenger']['cost']}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
