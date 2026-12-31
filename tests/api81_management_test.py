#!/usr/bin/env python3
"""Loopback HTTP regression with stubbed launches and simulated capacity."""
import http.client
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ruby
import ruby_models_api as api
from ruby_router import Handler, Router, Server

AUTH = {"Authorization": "Bearer inference"}
ADMIN = {**AUTH, "X-Ruby-Model-Admin-Key": "management"}
ROOT = api.ROOT


class FakeProcess:
    def poll(self):
        return None


class Management(unittest.TestCase):
    def setUp(self):
        def entry(weight, **extra):
            return {"file": "/operator-only/model.gguf", "ctx": 1024,
                    "vram": {"weights_gb": weight, "buffers_gb": 0, "kv_kib": 0},
                    **extra}

        models = {"running": entry(8), "team/a+b": entry(2), "large": entry(9),
                  "custom": entry(1, args=["--ctx", "2048"])}
        card = {"index": 0, "label": "stub", "vram": 16 * ruby.GB}
        with patch.object(Router, "_free_port", side_effect=lambda port: port):
            self.router = Router({"models": models}, ".", [card], "stub", ".")
        self.router.backends["running"].state = "ready"
        self.router.backends["running"].cards = [0]
        self.router.backends["running"].need = 8.3
        self.router.backends["running"].inflight = 1

        class FixtureHandler(Handler):
            def log_message(self, *_):
                pass

        self.handler = FixtureHandler
        self.handler.router, self.handler.api_key = self.router, "inference"
        self.handler.models_admin_key, self.handler.models_admin_enabled = "management", True
        self.server = Server(("127.0.0.1", 0), self.handler)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, status, headers=AUTH, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            payload = response.read()
            self.assertEqual(response.status, status, payload)
            if api.model_route(path.partition("?")[0]):
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                self.assertNotIn(b"/operator-only", payload)
                self.assertNotIn(b"private backend log", payload)
            return json.loads(payload) if payload else None
        finally:
            conn.close()

    def test_inventory_auth_encoding_and_legacy(self):
        self.router.backends["team/a+b"].error = "private backend log"
        self.request("GET", ROOT, 401, {})
        self.handler.api_key = None
        self.request("GET", ROOT, 401, ADMIN)
        self.handler.api_key = "inference"
        doc = self.request("GET", ROOT, 200, {"x-api-key": "inference"})
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["lifecycle"], {"load": True, "unload": False})
        self.assertEqual([m["state"] for m in doc["data"]], ["ready", "unloaded", "unloaded", "unloaded"])
        detail = self.request("GET", ROOT + "/team%2Fa%2Bb", 200)
        self.assertEqual(detail["model"], doc["data"][1])
        self.request("HEAD", ROOT, 200)
        self.request("GET", ROOT + "/TEAM%2Fa%2Bb", 404)
        self.request("GET", ROOT + "/%FF", 400)
        self.request("GET", ROOT + "?model=ignored", 400)
        self.request("GET", "/ruby%2Fv1%2Fmodels", 404)
        legacy = self.request("GET", "/v1/models", 200)
        self.assertEqual(legacy["object"], "list")
        self.assertIn("ruby", legacy["data"][0])

    def test_admin_auth_and_validation(self):
        path = ROOT + "/team%2Fa%2Bb/load"
        self.assertFalse(api.admin_enabled("key", "key", True))
        self.assertFalse(api.admin_enabled("key", "admin", False))
        self.assertFalse(api.admin_enabled(None, "admin", True))
        self.assertFalse(api.admin_enabled("key", None, True))
        self.assertTrue(api.admin_enabled("key", "admin", True))
        self.request("POST", path, 401, {"X-Ruby-Model-Admin-Key": "management"})
        self.request("POST", path, 403)
        self.request("POST", path, 403, {**AUTH, "X-Ruby-Model-Admin-Key": "other"})
        self.request("POST", path, 400, ADMIN, b'{"file":"ignored"}')
        self.request("POST", ROOT + "/unknown/load", 404, ADMIN)
        self.request("POST", ROOT + "/team%2Fa%2Bb/unload", 501, ADMIN)
        self.request("DELETE", path, 405, ADMIN)
        self.handler.models_admin_enabled = False
        self.request("POST", path, 501, ADMIN)

    def test_load_admission_has_no_eviction_and_is_idempotent(self):
        path = ROOT + "/team%2Fa%2Bb/load"
        with patch.object(api, "local_files", return_value=True), \
                patch.object(self.router, "_spawn", side_effect=lambda b: setattr(b, "proc", FakeProcess())) as spawn:
            # The shared start code gets a loopback health response from this fixture.
            self.router.backends["team/a+b"].port = self.server.server_port
            self.request("POST", ROOT + "/large/load", 409, ADMIN)
            self.request("POST", ROOT + "/custom/load", 501, ADMIN)
            self.assertEqual(self.request("POST", path, 200, ADMIN)["model"]["state"], "ready")
            self.request("POST", path, 200, ADMIN)
            spawn.assert_called_once()
        self.assertEqual(self.router.backends["running"].inflight, 1)
        self.assertEqual(self.router.backends["running"].state, "ready")
        self.assertEqual(self.router.backends["large"].state, "unloaded")

    def test_failed_launch_releases_reservation(self):
        path = ROOT + "/team%2Fa%2Bb/load"
        with patch.object(api.os.path, "isfile", return_value=False):
            self.request("POST", path, 501, ADMIN)
        with patch.object(api, "local_files", return_value=True), \
                patch.object(self.router, "_spawn", side_effect=OSError("private backend log")) as spawn:
            self.request("POST", path, 503, ADMIN)
            self.request("POST", path, 503, ADMIN)
            spawn.assert_called_once()
        self.assertFalse(self.router.busy)
        self.assertEqual(self.router.backends["team/a+b"].cards, [])
        self.assertEqual(self.request("GET", ROOT + "/team%2Fa%2Bb", 200)["model"]["state"], "failed")

    def test_file_preflight_does_not_hold_inference_lock(self):
        started, finish = threading.Event(), threading.Event()
        result = []
        path = ROOT + "/team%2Fa%2Bb/load"

        def local_files(*_):
            started.set()
            finish.wait(5)
            return False

        with patch.object(api, "local_files", side_effect=local_files):
            worker = threading.Thread(target=lambda: result.append(self.request("POST", path, 501, ADMIN)))
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                acquired = self.router.cond.acquire(timeout=1)
                self.assertTrue(acquired)
                try:
                    backend = self.router.acquire("running")
                    self.assertEqual(backend.inflight, 2)
                    self.router.release(backend)
                finally:
                    self.router.cond.release()
            finally:
                finish.set()
                worker.join(5)
            self.assertEqual(len(result), 1)

    def test_concurrent_transition_fails_fast(self):
        path = ROOT + "/team%2Fa%2Bb/load"
        started, finish = threading.Event(), threading.Event()
        result = []

        def spawn(backend):
            started.set()
            if not finish.wait(5):
                raise OSError("fixture timed out")
            backend.proc = FakeProcess()

        self.router.backends["team/a+b"].port = self.server.server_port
        with patch.object(api, "local_files", return_value=True), patch.object(self.router, "_spawn", side_effect=spawn):
            worker = threading.Thread(target=lambda: result.append(self.request("POST", path, 200, ADMIN)))
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                self.request("POST", path, 409, ADMIN)
                self.assertEqual(self.request("GET", ROOT + "/team%2Fa%2Bb", 200)["model"]["state"], "loading")
            finally:
                finish.set()
                worker.join(5)
            self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()
