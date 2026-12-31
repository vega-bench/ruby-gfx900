"""Offline unit tests for the 2.2.4 console model installer."""

from contextlib import contextmanager
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ruby
from ruby_kit import console_install as installer
from plan224_test import model_file


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.registry = self.root / "ruby-models.json"
        router = SimpleNamespace(
            mdir=self.root,
            registry_path=self.registry,
            cond=threading.Condition(),
            cards=[{"index": 0, "vram": 32 << 30}],
            alias={},
            backends={},
        )
        self.server = SimpleNamespace(router=router, management_lock=threading.Lock(), source="router")
        self.payload = b"GGUF fake catalog bytes"
        self.file = self.root / "catalog-test.gguf"
        manifest = copy.deepcopy(ruby.load_manifest())
        item = manifest["models"]["qwen3-embedding"]
        self.quant = next(iter(item["quants"]))
        item["quants"][self.quant]["files"] = [
            {
                "path": self.file.name,
                "size": len(self.payload),
                "sha256": hashlib.sha256(self.payload).hexdigest(),
            }
        ]
        self.enterContext(patch.object(ruby, "load_manifest", return_value=manifest))
        self.plan = {
            "model": "qwen3-embedding",
            "quant": self.quant,
            "name": "embed-test",
            "vision": False,
            "mtp": False,
        }
        self.opener = Mock()
        self.opener.open.side_effect = lambda *args, **kwargs: io.BytesIO(self.payload)
        self.enterContext(patch.object(installer.request, "build_opener", return_value=self.opener))

    def call(self, action, **fields):
        return installer.handle(self.server, dict(action=action, **fields))

    def assert_error(self, result, status, code):
        self.assertEqual(result[0], status, result)
        self.assertEqual(result[1]["error"]["code"], code, result)
        self.assertNotIn(str(self.root), str(result))

    def test_demo_discovery_and_cli_registration(self):
        folder = self.root / "nested"
        folder.mkdir()
        model_file(folder / "local.gguf")
        (folder / "invalid.gguf").write_bytes(b"not a model")
        self.server.source = "simulation"
        self.assert_error(self.call("discover"), 403, "simulation_read_only")
        self.server.install_demo_dir = self.root
        status, found = self.call("discover")
        self.assertEqual(status, 200)
        self.assertEqual([row["file"] for row in found["files"]], ["nested/local.gguf"])
        token = found["files"][0]["id"]
        self.assert_error(
            self.call("register", id="../private.gguf", name="local", kind=None),
            400,
            "invalid_install_request",
        )
        status, result = self.call("register", id=token, name="local", kind=None)
        self.assertEqual((status, result), (201, {"model": "local", "restart_required": True}))
        entry = ruby.load_registry(self.registry)["models"]["local"]
        self.assertEqual(Path(entry["file"]), Path("nested/local.gguf"))
        self.assertEqual(self.server.router.backends, {})
        self.assertEqual(self.call("discover")[1]["files"], [])
        self.assert_error(self.call("register", id=token, name="LOCAL", kind=None), 409, "model_exists")
        self.assertIsNone(self.call("preview", **self.plan)[1]["ticket"])
        self.assert_error(self.call("download", ticket="anything", confirm=True), 403, "simulation_offline")
        self.opener.open.assert_not_called()

    def test_unsafe_links_and_split_shards(self):
        first = self.root / "split-00001-of-00002.gguf"
        model_file(first, shards=2)
        model_file(self.root / "source.gguf")
        os.link(self.root / "source.gguf", self.root / "split-00002-of-00002.gguf")
        status, listing = self.call("discover")
        self.assertEqual(status, 200)
        self.assertEqual([row["file"] for row in listing["files"]], [first.name])
        result = self.call("register", id=listing["files"][0]["id"], name="split", kind=None)
        self.assert_error(result, 409, "unsafe_file")
        self.assertFalse(self.registry.exists())

    def test_symlinks_are_skipped_and_rejected_for_catalog(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "external.gguf"
            model_file(target)
            link = self.root / self.file.name
            try:
                link.symlink_to(target)
                (self.root / "outside").symlink_to(folder, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"Symlinks unavailable: {error}")
            self.assertEqual(self.call("discover")[1]["files"], [])
            self.assert_error(self.call("preview", **self.plan), 409, "unsafe_file")
            self.opener.open.assert_not_called()

    @contextmanager
    def capture_jobs(self):
        workers = []
        real_thread = threading.Thread

        def create(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            workers.append(thread)
            return thread

        with patch.object(installer.threading, "Thread", side_effect=create):
            yield workers
            for thread in workers:
                thread.join(5)
                self.assertFalse(thread.is_alive())

    def test_preview_confirm_verify_persist_without_activation(self):
        status, result = self.call("preview", **self.plan)
        self.assertEqual(status, 200)
        self.assertEqual(result["download_bytes"], len(self.payload))
        self.assertFalse(self.registry.exists())
        self.opener.open.assert_not_called()
        self.assert_error(
            self.call("download", ticket=result["ticket"], confirm="yes"), 400, "invalid_install_request"
        )
        with self.capture_jobs():
            self.assertEqual(self.call("download", ticket=result["ticket"], confirm=True)[0], 202)
        job = self.call("status")[1]["job"]
        self.assertEqual(job["stage"], "complete", job)
        self.assertEqual(job["received_bytes"], len(self.payload))
        self.assertEqual(job["files_done"], 1)
        self.assertEqual(self.file.read_bytes(), self.payload)
        registry = json.loads(self.registry.read_text())
        self.assertEqual(registry["models"]["embed-test"]["file"], self.file.name)
        self.assertIn(self.file.name, registry["verified"])
        self.assertEqual(self.server.router.backends, {})
        self.assert_error(
            self.call("download", ticket=result["ticket"], confirm=True), 409, "expired_preview"
        )
        self.assertTrue(self.opener.open.call_args.args[0].startswith("https://huggingface.co/"))

    def test_bad_checksum_leaves_no_final_file_or_registration(self):
        ticket = self.call("preview", **self.plan)[1]["ticket"]
        self.opener.open.side_effect = lambda *args, **kwargs: io.BytesIO(b"x" * len(self.payload))
        with self.capture_jobs():
            self.assertEqual(self.call("download", ticket=ticket, confirm=True)[0], 202)
        job = self.call("status")[1]["job"]
        self.assertEqual(job["stage"], "failed")
        self.assertEqual(job["error"]["code"], "verification_failed")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_verified_bytes_and_no_overwrite(self):
        self.file.write_bytes(b"x" * len(self.payload))
        preview = self.call("preview", **self.plan)[1]
        self.assertEqual(preview["download_bytes"], 0)
        with self.capture_jobs():
            self.call("download", ticket=preview["ticket"], confirm=True)
        self.assertEqual(self.call("status")[1]["job"]["error"]["code"], "file_conflict")
        self.assertEqual(self.file.read_bytes(), b"x" * len(self.payload))
        self.assertFalse(self.registry.exists())
        self.file.write_bytes(self.payload)
        with self.capture_jobs():
            self.call("download", ticket=self.call("preview", **self.plan)[1]["ticket"], confirm=True)
        self.assertEqual(self.call("status")[1]["job"]["stage"], "complete")
        self.opener.open.assert_not_called()

    def test_new_file_during_download_is_preserved(self):
        def competing_write(*args, **kwargs):
            self.file.write_bytes(b"another process")
            return io.BytesIO(self.payload)

        self.opener.open.side_effect = competing_write
        with self.capture_jobs():
            self.call("download", ticket=self.call("preview", **self.plan)[1]["ticket"], confirm=True)
        self.assertEqual(self.call("status")[1]["job"]["error"]["code"], "file_changed")
        self.assertEqual(self.file.read_bytes(), b"another process")
        self.assertFalse(self.registry.exists())

    def test_download_status_and_single_job_admission(self):
        entered, release = threading.Event(), threading.Event()

        def block(*args, **kwargs):
            entered.set()
            if not release.wait(3):
                raise OSError("private host details")
            return io.BytesIO(self.payload)

        self.opener.open.side_effect = block
        ticket = self.call("preview", **self.plan)[1]["ticket"]
        other = self.call("preview", **dict(self.plan, name="another"))[1]["ticket"]
        with self.capture_jobs():
            self.call("download", ticket=ticket, confirm=True)
            try:
                self.assertTrue(entered.wait(3))
                self.assertEqual(self.call("status")[1]["job"]["stage"], "downloading")
                self.assert_error(self.call("download", ticket=other, confirm=True), 409, "busy")
            finally:
                release.set()
        self.assertEqual(self.call("status")[1]["job"]["stage"], "complete")

    def test_download_error_contains_only_public_message(self):
        ticket = self.call("preview", **self.plan)[1]["ticket"]
        self.opener.open.side_effect = OSError(str(self.root / "private-token"))
        with self.capture_jobs():
            self.call("download", ticket=ticket, confirm=True)
        job = self.call("status")[1]["job"]
        self.assertEqual(job["stage"], "failed")
        self.assertEqual(job["error"]["code"], "install_failed")
        self.assertNotIn("private-token", str(job))

    def test_only_catalog_source_and_fixed_redirect_hosts(self):
        self.assert_error(
            self.call("preview", **dict(self.plan, url="https://example.com/model.gguf")),
            400,
            "invalid_install_request",
        )
        installer.check_url("https://cas-bridge.xethub.hf.co/xet")
        for url in (
            "http://huggingface.co/file",
            "https://huggingface.co.example.com/file",
            "https://user@huggingface.co/file",
            "https://huggingface.co:8443/file",
        ):
            with self.subTest(url=url), self.assertRaises(installer.InstallError):
                installer.check_url(url)
        self.opener.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
