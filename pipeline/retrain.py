"""One retraining run: release, ingest, train, compare with the champion, propose the winner.

python -m pipeline.retrain [--release-next] [--result result.json]
python -m pipeline.retrain --scan-only [--release-next]    # is there work? prints work=true|false
Exit code 0, or 2 when the batch was rejected or the run failed. See the design in
docs/superpowers/specs/2026-12-16-investor-retraining-design.md, section 4.
"""

import argparse
import hashlib
import io
import json
import logging
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from ml import tracking
from ml.config import ROOT
from ml.data import load_loans
from ml.run import run
from ml.split import prepare_loans, split_loans
from pipeline import compare, config, metrics
from pipeline.contract import check_batch
from pipeline.datasets import DATASETS, latest_version, read_version, write_version
from pipeline.storage import R2Store, Store

log = logging.getLogger(__name__)

SOURCE = f"{config.PREFIX}source/"
LANDING = f"{config.PREFIX}landing/"
PROCESSED = f"{config.PREFIX}processed/"
REJECTED = f"{config.PREFIX}rejected/"
MODELS = f"{config.PREFIX}models/"
BUNDLE = "investor_credit_risk.joblib"
INGEST_EXPERIMENT = "investor-ingest"
FAILED = {"rejected", "failed"}


def _month(key: str) -> str:
    return Path(key).stem


def empty_result() -> dict:
    keys = ("version", "mlflow_run_id", "mlflow_model_version", "data_version", "batch", "trigger", "dataset_rows")
    return {
        "status": "failed",
        **dict.fromkeys(keys),
        "metrics": None,
        "decision": None,
        "model_key": None,
        "model_sha256": None,
        "train_commit": os.environ.get("TRAIN_COMMIT", "unknown"),
        "error": None,
    }


def release_next(store: Store) -> str | None:
    """Copy the oldest source month that is not yet processed or landing into landing/."""
    for key in store.list(SOURCE):
        if _month(key) in unreleased(store):
            store.put_bytes(f"{LANDING}{Path(key).name}", store.get_bytes(key), overwrite=True)
            return _month(key)
    return None


def unreleased(store: Store) -> list[str]:
    done = {_month(key) for prefix in (PROCESSED, LANDING) for key in store.list(prefix)}
    return [_month(key) for key in store.list(SOURCE) if _month(key) not in done]


def scan(store: Store, *, release_next: bool = False) -> dict:
    """Read-only: is there a batch waiting, a release asked for, or no champion yet (bootstrap training)?"""
    import mlflow

    landing = [_month(key) for key in store.list(LANDING) if key.endswith(".parquet")]
    champion = champion_version(mlflow.MlflowClient()) is not None
    work = bool(landing) or release_next or not champion
    return {"work": work, "landing": landing, "unreleased": unreleased(store), "champion": champion}


def champion_version(client):
    """The model version behind @champion, or None when there is no registered model or no alias."""
    from mlflow.exceptions import MlflowException

    try:
        registered = client.get_registered_model(tracking.REGISTERED_MODEL)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    if "champion" not in registered.aliases:
        return None
    return client.get_model_version(tracking.REGISTERED_MODEL, registered.aliases["champion"])


def load_champion(client, version):
    import mlflow.sklearn

    try:
        model = mlflow.sklearn.load_model(f"models:/{tracking.REGISTERED_MODEL}@champion")
        threshold = client.get_run(version.run_id).data.metrics["cost_threshold"]
    except Exception as exc:
        raise RuntimeError(f"could not load the champion (version {version.version}): {exc}") from exc
    return model, threshold


def reject(store: Store, key: str, problems: list[str]) -> None:
    import mlflow

    month = _month(key)
    store.put_bytes(f"{REJECTED}{month}/{Path(key).name}", store.get_bytes(key), overwrite=True)
    reason = {"batch": month, "rejected_at": datetime.now(UTC).isoformat(), "problems": problems}
    store.put_bytes(f"{REJECTED}{month}/reason.json", json.dumps(reason, indent=2).encode(), overwrite=True)
    store.delete(key)
    mlflow.set_experiment(INGEST_EXPERIMENT)
    with mlflow.start_run(run_name=f"ingest {month}"):
        mlflow.set_tags({"status": "rejected", "batch": month})
        mlflow.log_metric("problems", len(problems))
        mlflow.log_dict(reason, "reason.json")


def ingest(store: Store, key: str, latest: int) -> int | None:
    """Check the batch; on success write v<latest+1> and move the batch to processed/. None when rejected."""
    frame, _ = read_version(store, latest)
    try:
        batch = pd.read_parquet(io.BytesIO(store.get_bytes(key)))
        problems = check_batch(batch, frame)
    except Exception as exc:  # not a parquet file, unreadable columns
        problems = [f"could not read the batch: {exc}"]
    if problems:
        reject(store, key, problems)
        return None
    combined = pd.concat([frame, batch[frame.columns]], ignore_index=True)
    write_version(store, latest + 1, combined, parent=latest, batch=_month(key))
    store.move(key, f"{PROCESSED}{Path(key).name}")
    return latest + 1


def _work(store: Store, release: bool, workdir: Path, result: dict) -> None:
    import mlflow

    if not tracking.enabled():
        raise RuntimeError("MLFLOW_TRACKING_URI is not set")
    tracking.check_connection()
    client = mlflow.MlflowClient()
    latest = latest_version(store)
    if latest is None:
        raise RuntimeError("no dataset version in R2; run python -m pipeline.bootstrap first")
    if release:
        log.info("released %s", release_next(store))

    landing = [key for key in store.list(LANDING) if key.endswith(".parquet")]
    champion = champion_version(client)
    if not landing and champion is not None:
        result.update(status="no_batch", data_version=latest)
        return
    key = landing[0] if landing else None
    result.update(batch=_month(key) if key else None, trigger="batch" if key else "bootstrap")
    if key and result["batch"] in read_version(store, latest)[1]["batches"]:
        store.move(key, f"{PROCESSED}{Path(key).name}")  # a crash after the version was written
        result.update(status="already_ingested", data_version=latest)
        return

    champion_model = load_champion(client, champion) if champion is not None else None
    if key:
        latest = ingest(store, key, latest)
        if latest is None:
            result["status"] = "rejected"
            return

    result["version"] = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{result['train_commit'][:7]}"
    result["data_version"] = latest
    workdir.mkdir(parents=True, exist_ok=True)
    data = workdir / f"v{latest}.parquet"
    data.write_bytes(store.get_bytes(f"{DATASETS}v{latest}/loans.parquet"))
    result["dataset_rows"] = read_version(store, latest)[1]["rows"]
    output = workdir / "output"
    tags = {"data_version": str(latest), "batch": result["batch"] or "", "trigger": result["trigger"]}
    report = run(workbook=data, output=output, trials=config.RETRAIN_TRIALS, tags=tags)
    run_id = result["mlflow_run_id"] = report["mlflow_run_id"]
    versions = client.search_model_versions(f"run_id = '{run_id}'")
    model_version = max(int(v.version) for v in versions if v.name == tracking.REGISTERED_MODEL)
    result["mlflow_model_version"] = model_version

    _, holdout = split_loans(prepare_loans(load_loans(data)))
    challenger = compare.score(joblib.load(output / BUNDLE)["model"], report["cost_threshold"], holdout)
    champion_score = compare.score(*champion_model, holdout) if champion_model else None
    decision = compare.decide(challenger, champion_score)
    result.update(metrics={"challenger": challenger, "champion": champion_score}, decision=decision)
    client.set_tag(run_id, "decision", decision["decision"])
    if champion_score:
        client.set_tag(run_id, "champion_model_version", champion.version)
        for name in ("cost", "ap", "auc", "precision", "recall"):
            client.log_metric(run_id, f"champion_holdout_{name}", float(champion_score[name]))
        client.log_metric(run_id, "cost_delta", float(decision["cost_delta"]))
        client.log_metric(run_id, "ap_delta", float(decision["ap_delta"]))

    if decision["decision"] == "promote":
        bundle = (output / BUNDLE).read_bytes()
        result["model_key"] = f"{MODELS}{result['version']}/{BUNDLE}"
        store.put_bytes(result["model_key"], bundle)
        result["model_sha256"] = hashlib.sha256(bundle).hexdigest()
        client.set_registered_model_alias(tracking.REGISTERED_MODEL, "challenger", str(model_version))
    result["status"] = decision["decision"]


def retrain(store: Store, *, release_next: bool = False, workdir: Path) -> dict:
    """Never raises: a failure becomes status=failed with the error. Metrics are always pushed."""
    started, result = time.time(), empty_result()
    try:
        _work(store, release_next, Path(workdir), result)
    except Exception as exc:
        log.exception("retraining failed")
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        metrics.push(metrics.render(result, time.time() - started))
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release-next", action="store_true", help="release the next held-back month first")
    parser.add_argument("--result", type=Path, default=Path("result.json"))
    parser.add_argument("--scan-only", action="store_true", help="only report whether there is work (GitHub output)")
    args = parser.parse_args(argv)
    if args.scan_only:
        tracking.load_env_file(ROOT / ".env")
        found = scan(R2Store(dict(os.environ)), release_next=args.release_next)
        print(json.dumps(found))
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
                handle.write(f"work={str(found['work']).lower()}\n")
        return 0
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    tracking.load_env_file(ROOT / ".env")
    try:
        store = R2Store(dict(os.environ))
    except Exception as exc:
        result = {**empty_result(), "error": f"{type(exc).__name__}: {exc}"}
        metrics.push(metrics.render(result, 0))
    else:
        with TemporaryDirectory(prefix="retrain_") as folder:
            result = retrain(store, release_next=args.release_next, workdir=Path(folder))
    args.result.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "version", "data_version", "batch", "error")}))
    return 2 if result["status"] in FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
