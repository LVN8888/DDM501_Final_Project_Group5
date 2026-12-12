import json
import os
import subprocess
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from ml import registry


class MemoryStorage:
    """In-memory stand-in for R2."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def exists(self, key):
        return key in self.objects

    def upload(self, path, key):
        self.objects[key] = Path(path).read_bytes()

    def download(self, key, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(self.objects[key])


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "test")
        (self.root / "ml").mkdir()
        (self.root / "ml" / "train.py").write_text("print('train')\n")
        (self.root / "requirements-ml.txt").write_text("pip\n")
        (self.root / "models").mkdir()
        (self.root / "models" / ".gitignore").write_text("*\n!.gitignore\n!manifest.json\n")
        self.commit("training code")
        self.storage = MemoryStorage()

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True, text=True).stdout

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)

    def train(self):
        registry.preflight(self.root)
        time.sleep(0.01)  # model files must be newer than the training marker
        (self.root / "models").mkdir(exist_ok=True)
        (self.root / "models" / "model.joblib").write_bytes(b"model-bytes")
        (self.root / "models" / "metadata.json").write_text('{"threshold": 0.22}')

    def push(self):
        return registry.push(self.storage, self.root, now=datetime(2026, 12, 7, 10, 0, tzinfo=UTC))

    def test_push_uploads_every_model_file_and_writes_the_manifest(self):
        self.train()
        manifest = self.push()
        head = self.git("rev-parse", "HEAD").strip()
        self.assertEqual(manifest["train_commit"], head)
        self.assertEqual(manifest["model_version"], f"20261207T100000Z-{head[:7]}")
        self.assertEqual(set(manifest["files"]), {"model.joblib", "metadata.json"})
        self.assertEqual(self.storage.objects[manifest["files"]["model.joblib"]["key"]], b"model-bytes")
        on_disk = json.loads((self.root / "models" / "manifest.json").read_text())
        self.assertEqual(on_disk, manifest)

    def test_push_uses_the_version_written_by_training(self):
        self.train()
        head = self.git("rev-parse", "HEAD").strip()
        metadata = self.root / "models" / "metadata.json"
        metadata.write_text(json.dumps({"model_version": f"20261207T093000Z-{head[:7]}"}))
        self.assertEqual(self.push()["model_version"], f"20261207T093000Z-{head[:7]}")

        metadata.write_text(json.dumps({"model_version": "20261207T093000Z-0000000"}))
        with self.assertRaisesRegex(registry.RegistryError, "retrain"):
            registry.push(self.storage, self.root, now=datetime(2026, 12, 7, 11, 0, tzinfo=UTC))

    def test_preflight_refuses_uncommitted_training_code(self):
        (self.root / "ml" / "train.py").write_text("print('changed')\n")
        with self.assertRaisesRegex(registry.RegistryError, "commit the training code"):
            registry.preflight(self.root)

    def test_push_refuses_when_code_changed_after_training(self):
        self.train()
        (self.root / "ml" / "train.py").write_text("print('changed')\n")
        self.commit("change training code")
        with self.assertRaisesRegex(registry.RegistryError, "changed after training"):
            self.push()

    def test_push_refuses_files_older_than_the_training_run(self):
        (self.root / "models" / "old.joblib").write_bytes(b"old")
        past = time.time() - 3600
        os.utime(self.root / "models" / "old.joblib", (past, past))
        self.train()
        with self.assertRaisesRegex(registry.RegistryError, "older than the last"):
            self.push()

    def test_push_never_overwrites_a_version(self):
        self.train()
        self.push()
        with self.assertRaisesRegex(registry.RegistryError, "never overwritten"):
            self.push()

    def test_pull_restores_files_and_verifies_sha256(self):
        self.train()
        manifest = self.push()
        (self.root / "models" / "model.joblib").unlink()
        registry.pull(self.storage, self.root)
        self.assertEqual((self.root / "models" / "model.joblib").read_bytes(), b"model-bytes")

        self.storage.objects[manifest["files"]["model.joblib"]["key"]] = b"tampered"
        with self.assertRaisesRegex(registry.RegistryError, "sha256"):
            registry.pull(self.storage, self.root)
        self.assertFalse((self.root / "models" / "model.joblib").exists())

    def test_check_passes_for_unrelated_commits(self):
        self.train()
        self.push()
        (self.root / "README.md").write_text("docs\n")
        self.commit("docs only")
        self.assertEqual(registry.check(self.root), [])

    def test_sample_changes_do_not_invalidate_registered_model(self):
        sample = self.root / "ml" / "sample"
        sample.mkdir()
        (sample / "run.py").write_text("print('sample')\n")
        self.assertEqual(registry.uncommitted_code(self.root), [])
        self.train()
        self.push()
        self.commit("add sample workflow")
        self.assertEqual(registry.check(self.root), [])

    def test_check_flags_training_code_changes(self):
        self.train()
        self.push()
        (self.root / "ml" / "train.py").write_text("print('changed')\n")
        self.commit("change training code")
        self.assertIn("training code changed", registry.check(self.root)[0])

    def test_check_flags_version_mismatch(self):
        self.train()
        manifest = self.push()
        manifest["environment"]["packages"]["pip"] = "0.0.1"
        manifest["environment"]["python"] = "2.7"
        problems = registry.check(self.root, manifest)
        self.assertTrue(any(p.startswith("Python") for p in problems))
        self.assertTrue(any(p.startswith("pip") for p in problems))

    def test_check_flags_a_commit_from_another_history(self):
        self.train()
        manifest = self.push()
        manifest["train_commit"] = "0" * 40
        self.assertIn("not in this branch", registry.check(self.root, manifest)[0])

    def test_dotenv_fills_missing_variables_only(self):
        env_file = self.root / ".env"
        env_file.write_text("# comment\nR2_BUCKET='models-bucket'\nPATH=ignored\n")
        env = registry.load_dotenv(env_file)
        self.assertEqual(env["R2_BUCKET"], "models-bucket")
        self.assertEqual(env["PATH"], os.environ["PATH"])

    def test_missing_r2_settings_are_reported(self):
        with self.assertRaisesRegex(registry.RegistryError, "R2_ACCOUNT_ID"):
            registry.R2Storage({})


if __name__ == "__main__":
    unittest.main()
