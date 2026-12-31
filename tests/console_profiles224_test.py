"""Persistent settings with temporary GGUFs, no cards or real registry."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console224_test as ui
from plan224_test import model_file


class Profiles(unittest.TestCase):
    request = ui.TestConsole.request

    def setUp(self):
        self.web = ui.fixture()
        self.srv, _ = self.web.__enter__()
        self.addCleanup(self.web.__exit__, None, None, None)
        self.url = "http://127.0.0.1:%s" % self.srv.server_port
        self.root = Path(self.srv.router.mdir)
        self.registry = Path(self.srv.router.registry_path)
        self.gguf = self.root / "27.gguf"
        model_file(self.gguf)
        self.old = self.registry.read_bytes()
        self.plan = dict(
            registered="qwen3.8-27b",
            cards=[32, 32],
            layout="single",
            kv="tq4",
            preset="coding",
            ctx=24576,
            slots=2,
            mtp=0,
        )
        self.payload = {"action": "preview", "plan": self.plan}

    def preview(self):
        status, raw = self.request("profiles", body=self.payload, admin=True)
        self.assertEqual(status, 200, raw)
        self.assertNotIn(str(self.root).encode(), raw)
        self.assertNotIn(b"27.gguf", raw)
        return json.loads(raw)

    def confirm(self):
        return dict(self.payload, action="save", revision=self.preview()["revision"])

    def test_persist_and_backup(self):
        body = self.confirm()
        self.assertEqual(self.registry.read_bytes(), self.old)
        status, raw = self.request("profiles", body=body, admin=True)
        self.assertEqual(status, 200, raw)
        self.assertTrue(json.loads(raw)["restart"])
        settings = self.preview()
        self.assertEqual(settings["active"]["ctx"], 32768)
        self.assertEqual(settings["saved"], settings["proposed"])
        self.assertEqual(settings["saved"]["ctx"], 24576)
        reg = json.loads(self.registry.read_bytes())
        original = json.loads(self.old)
        self.assertEqual(reg["models"]["qwen4-35b"], original["models"]["qwen4-35b"])
        self.assertEqual(reg["models"]["qwen3.8-27b"]["vram"]["fit"], 1)
        self.assertEqual(next(self.root.glob("*.ruby-backup-*")).read_bytes(), self.old)
        self.assertEqual(self.request("profiles", body=body, admin=True)[0], 409)

    def test_no_override(self):
        for change in (
            {"env": {}},
            {"args": ["--host"]},
            {"cards": [512]},
            {"layout": "tensor"},
            {"no_vision": True},
            {"file": "other.gguf"},
            {"slots": 9},
            {"mtp": 7},
        ):
            self.assertEqual(
                self.request("profiles", body=dict(self.payload, plan=dict(self.plan, **change)), admin=True)[
                    0
                ],
                422,
                change,
            )
        self.assertEqual(self.request("profiles", body=self.payload)[0], 403)
        self.assertEqual(
            self.request("profiles", body=self.confirm(), admin=True, origin="http://example.invalid")[0], 403
        )
        self.assertEqual(self.registry.read_bytes(), self.old)

    def test_stale(self):
        body = self.confirm()
        self.plan["slots"] = 1
        self.assertEqual(self.request("profiles", body=body, admin=True)[0], 409)
        self.plan["slots"] = 2
        with self.gguf.open("ab") as f:
            f.write(bytes(32))
        self.assertEqual(self.request("profiles", body=body, admin=True)[0], 409)
        body = self.confirm()
        self.registry.write_bytes(self.old + b" ")
        self.assertEqual(self.request("profiles", body=body, admin=True)[0], 409)
        self.assertEqual(self.registry.read_bytes(), self.old + b" ")

    def test_atomic_failure(self):
        body = self.confirm()
        with patch("os.replace", side_effect=OSError("fixture")):
            self.assertEqual(self.request("profiles", body=body, admin=True)[0], 422)
        self.assertEqual(self.registry.read_bytes(), self.old)


if __name__ == "__main__":
    unittest.main()
