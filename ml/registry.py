"""Model registry on Cloudflare R2: train locally, push the model, let CI pull and evaluate it.

Flow (see the Makefile):

1. ``preflight``  before training: the training code must be committed; remembers that commit.
2. ``ml.train``   writes the model files into ``models/`` (any files; ``manifest.json`` is ours).
3. ``push``       uploads every file of ``models/`` to R2 under a new version and writes
                  ``models/manifest.json`` (R2 keys, sha256, training commit, Python and
                  package versions). Commit and push that manifest.
4. ``check``      in CI: the training code has not changed since the training commit and the
                  Python / package versions match, otherwise the model is stale.
5. ``pull``       in CI: downloads the files listed in the manifest and verifies each sha256.

Credentials come from the environment (or a local ``.env``): ``R2_ACCOUNT_ID``,
``R2_ACCESS_KEY_ID``, ``R2_SECRET_ACCESS_KEY``, ``R2_BUCKET``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REQUIREMENTS = ROOT / "requirements-ml.txt"
# These paths affect the registered model. The sample has its own data and model bundle.
CODE_PATHS = ["ml", ":(exclude)ml/registry.py", ":(exclude)ml/sample", "requirements-ml.txt", "configs"]
SKIP_FILES = {"manifest.json", ".train_commit", ".gitkeep", ".gitignore"}
ENV_VARS = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")


class RegistryError(Exception):
    """A check failed; the message says what to do."""


class Storage(Protocol):
    def exists(self, key: str) -> bool: ...

    def upload(self, path: Path, key: str) -> None: ...

    def download(self, key: str, path: Path) -> None: ...


class R2Storage:
    """S3-compatible client for one R2 bucket (boto3 is imported only when needed)."""

    def __init__(self, env: dict[str, str]) -> None:
        missing = [name for name in ENV_VARS if not env.get(name)]
        if missing:
            raise RegistryError(f"missing R2 settings: {', '.join(missing)} (set them in .env or the environment)")
        import boto3

        self.bucket = env["R2_BUCKET"]
        self.client = boto3.client(
            "s3",
            endpoint_url=f"https://{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=env["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        return True

    def upload(self, path: Path, key: str) -> None:
        self.client.upload_file(str(path), self.bucket, key)

    def download(self, key: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(path))


# --------------------------------------------------------------------------- helpers
def git(*args: str, cwd: Path = ROOT) -> str:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RegistryError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.rstrip()  # keep leading spaces: `git status --porcelain` columns


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dotenv(path: Path = ROOT / ".env") -> dict[str, str]:
    """Environment variables, completed by KEY=value lines of a local .env (never committed)."""
    env = dict(os.environ)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env.setdefault(key.strip(), value.strip().strip("'\""))
    return env


def required_packages(path: Path = REQUIREMENTS) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.append(re.split(r"[<>=!~\[; ]", line, maxsplit=1)[0])
    return names


def environment_versions(packages: list[str]) -> dict:
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": ".".join(platform.python_version_tuple()[:2]), "packages": versions}


def code_changes(since: str, until: str = "HEAD", cwd: Path = ROOT) -> list[str]:
    """Training-code files that differ between two commits."""
    out = git("diff", "--name-only", since, until, "--", *CODE_PATHS, cwd=cwd)
    return out.splitlines() if out else []


def uncommitted_code(cwd: Path = ROOT) -> list[str]:
    out = git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS, cwd=cwd)
    return out.splitlines() if out else []


def read_manifest(root: Path = ROOT) -> dict:
    path = root / "models" / "manifest.json"
    if not path.exists():
        raise RegistryError("no models/manifest.json: train locally, then `make push-model` and commit the manifest")
    return json.loads(path.read_text(encoding="utf-8"))


def model_files(models_dir: Path = MODELS_DIR) -> list[Path]:
    if not models_dir.is_dir():
        return []
    return sorted(p for p in models_dir.rglob("*") if p.is_file() and p.name not in SKIP_FILES)


def trained_version(models_dir: Path, train_commit: str) -> str | None:
    """The version ml.train wrote into metadata.json (the API and monitoring report it), if any."""
    path = models_dir / "metadata.json"
    if not path.exists():
        return None
    version = json.loads(path.read_text(encoding="utf-8")).get("model_version")
    if version and not version.endswith(f"-{train_commit[:7]}"):
        raise RegistryError(f"metadata.json is for {version}, not for commit {train_commit[:7]}; retrain")
    return version


# --------------------------------------------------------------------------- commands
def preflight(root: Path = ROOT) -> str:
    """Before training: code committed; remember the commit the model is trained from."""
    dirty = uncommitted_code(root)
    if dirty:
        raise RegistryError("commit the training code before training:\n  " + "\n  ".join(dirty))
    commit = git("rev-parse", "HEAD", cwd=root)
    path = root / "models" / ".train_commit"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(commit + "\n", encoding="utf-8")
    return commit


def push(storage: Storage, root: Path = ROOT, now: datetime | None = None) -> dict:
    """Upload the trained files under a new, never-overwritten version and write the manifest."""
    models_dir = root / "models"
    marker = models_dir / ".train_commit"
    if not marker.exists():
        raise RegistryError("no training run found: run `make train` first")
    train_commit = marker.read_text(encoding="utf-8").strip()
    files = model_files(models_dir)
    if not files:
        raise RegistryError("models/ holds no model files: did ml.train save the model there?")
    stale = [p.name for p in files if p.stat().st_mtime < marker.stat().st_mtime]
    if stale:
        raise RegistryError(f"files older than the last `make train`: {', '.join(stale)}; retrain or delete them")
    changed = code_changes(train_commit, "HEAD", root) + uncommitted_code(root)
    if changed:
        raise RegistryError("the training code changed after training; retrain:\n  " + "\n  ".join(changed))

    now = now or datetime.now(UTC)
    version = trained_version(models_dir, train_commit) or f"{now:%Y%m%dT%H%M%SZ}-{train_commit[:7]}"
    prefix = f"models/{version}"
    entries = {}
    for path in files:
        rel = path.relative_to(models_dir).as_posix()
        key = f"{prefix}/{rel}"
        if storage.exists(key):
            raise RegistryError(f"{key} already exists in R2; versions are never overwritten")
        entries[rel] = {"key": key, "sha256": sha256(path), "bytes": path.stat().st_size}
    for rel, entry in entries.items():
        storage.upload(models_dir / rel, entry["key"])

    manifest = {
        "model_version": version,
        "train_commit": train_commit,
        "trained_at": datetime.fromtimestamp(marker.stat().st_mtime, UTC).isoformat(timespec="seconds"),
        "pushed_at": now.isoformat(timespec="seconds"),
        "environment": environment_versions(required_packages(root / "requirements-ml.txt")),
        "files": entries,
    }
    (models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check(root: Path = ROOT, manifest: dict | None = None) -> list[str]:
    """Problems that make the registered model unusable for this commit (empty list = fine)."""
    manifest = manifest or read_manifest(root)
    problems = []
    try:
        git("merge-base", "--is-ancestor", manifest["train_commit"], "HEAD", cwd=root)
    except RegistryError:
        return [f"training commit {manifest['train_commit'][:7]} is not in this branch's history"]
    changed = code_changes(manifest["train_commit"], "HEAD", root)
    if changed:
        problems.append("training code changed since the model was trained (retrain): " + ", ".join(changed))
    expected = manifest["environment"]
    actual = environment_versions(list(expected["packages"]))
    if actual["python"] != expected["python"]:
        problems.append(f"Python {actual['python']} here, model trained with {expected['python']}")
    for name, version in expected["packages"].items():
        if actual["packages"][name] != version:
            problems.append(f"{name} {actual['packages'][name]} here, model trained with {version}")
    return problems


def pull(storage: Storage, root: Path = ROOT) -> dict:
    """Download every file listed in the manifest and verify its sha256."""
    models_dir = root / "models"
    manifest = read_manifest(root)
    for rel, entry in manifest["files"].items():
        target = models_dir / rel
        storage.download(entry["key"], target)
        if sha256(target) != entry["sha256"]:
            target.unlink()
            raise RegistryError(f"{rel}: sha256 does not match the manifest (corrupted or replaced in R2)")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ml.registry", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "push", "check", "pull", "python-version"):
        sub.add_parser(name)
    args = parser.parse_args(argv)
    try:
        if args.command == "preflight":
            print(f"training from commit {preflight()[:7]}")
        elif args.command == "push":
            manifest = push(R2Storage(load_dotenv()))
            print(f"pushed model {manifest['model_version']} ({len(manifest['files'])} files) to R2")
            print("next: git add models/manifest.json && git commit -m \"Register model "
                  f"{manifest['model_version']}\" && git push")
        elif args.command == "check":
            problems = check()
            if problems:
                raise RegistryError("registered model is stale:\n  " + "\n  ".join(problems))
            print("registered model matches this commit")
        elif args.command == "pull":
            read_manifest()  # clear error before asking for R2 credentials
            manifest = pull(R2Storage(load_dotenv()))
            print(f"pulled model {manifest['model_version']} ({len(manifest['files'])} files, sha256 verified)")
        elif args.command == "python-version":
            print(read_manifest()["environment"]["python"])
    except RegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
