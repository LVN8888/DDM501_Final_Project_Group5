"""CI checks of models/investor/manifest.json.

python -m pipeline.verify --manifest models/investor/manifest.json      # PR: re-score the model from R2
python -m pipeline.verify --manifest models/investor/manifest.json --set-champion   # after merge
python -m pipeline.verify --save models/investor/investor_credit_risk.joblib   # re-score, then keep the bundle
python -m pipeline.verify --pull models/investor/investor_credit_risk.joblib   # sha256 check only (deploy)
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
from ml.config import ROOT
from ml.split import prepare_loans, split_loans
from pipeline.compare import score
from pipeline.datasets import DATASETS
from pipeline.storage import R2Store, Store

TOLERANCE = 1e-6


def fetch_bundle(store: Store, manifest: dict) -> bytes:
    """The champion bundle from R2; ValueError if its sha256 is not the manifest's."""
    bundle = store.get_bytes(manifest["model_key"])
    if (digest := hashlib.sha256(bundle).hexdigest()) != manifest["sha256"]:
        raise ValueError(f"model sha256 {digest} does not match the manifest {manifest['sha256']}")
    return bundle


def save_bundle(store: Store, manifest: dict, path: Path) -> None:
    """Write the champion bundle to path (for the API image) after checking its sha256."""
    bundle = fetch_bundle(store, manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bundle)


def verify(store: Store, manifest: dict) -> list[str]:
    """Problems found: the bundle and data hashes, and the challenger's errors and AP re-scored on the holdout.

    The missed defaults and false alarms are compared, not the cost they add up to: the cost ratio can change
    (5:1 until RB-2.1, 3:1 since) without the model's predictions changing.
    """
    try:
        bundle = fetch_bundle(store, manifest)
    except ValueError as exc:
        return [str(exc)]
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
        for key in ("false_negatives", "false_positives", "ap", "rows")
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--set-champion", action="store_true")
    mode.add_argument("--save", type=Path, metavar="PATH", help="after a clean re-score, write the bundle here")
    mode.add_argument("--pull", type=Path, metavar="PATH", help="write the bundle here after its sha256 check only")
    args = parser.parse_args(argv)
    tracking.load_env_file(ROOT / ".env")  # R2 and MLflow settings on a laptop; CI sets them itself
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.set_champion:
        set_champion(manifest)
        return 0
    store = R2Store(dict(os.environ))
    if args.pull:
        try:
            save_bundle(store, manifest, args.pull)
        except ValueError as exc:
            print(f"::error::{exc}")
            return 1
        print(f"Pulled {manifest['model_version']} to {args.pull} (sha256 checked)")
        return 0
    problems = verify(store, manifest)
    for problem in problems:
        print(f"::error::{problem}")
    if problems:
        return 1
    print(f"Manifest {manifest['model_version']} verified: cost {manifest['metrics']['challenger']['cost']}")
    if args.save:
        save_bundle(store, manifest, args.save)
        print(f"Saved the verified bundle to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
