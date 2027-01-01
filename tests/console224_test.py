"""Offline integration fixture and tests. No GPU or real model files."""
import contextlib
import http.client
import json
import os
from pathlib import Path
import sys
import socket
import subprocess
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ruby_router as rr
import ruby_ops
from ruby_kit import console, monitor, top
from unittest.mock import Mock


@contextlib.contextmanager
def fixture():
    with tempfile.TemporaryDirectory() as td:
        registry = {"models": {
            "qwen4-35b": {"file": "35.gguf", "model": "qwen4", "title": "Qwen4 35B", "mtp": 4, "quant": "Q4_K_XL", "slots": 4, "ctx": 65536, "mmproj": "vision.gguf"},
            "qwen3.8-27b": {"file": "27.gguf", "model": "qwen38", "quant": "Q4_K_M", "slots": 2, "ctx": 32768},
            "glimmer-30b": {"file": "glimmer.gguf", "model": "glimmer", "quant": "Q4_K_M", "slots": 1, "ctx": 32768},
            "inkling-2": {"file": "ink.gguf", "model": "inkling", "quant": "IQ3_S", "slots": 1, "ctx": 8192}}}
        r = rr.Router(registry, td, [{"label": "AMD Instinct MI50", "vram": 32 << 30, "index": n} for n in range(2)], "unused", td)
        r.registry_path = str(Path(td) / "ruby-models.json")
        Path(r.registry_path).write_text(json.dumps(registry), encoding="utf-8")
        for n, b in enumerate(list(r.backends.values())[:2]):
            b.entry["vram"] = {"weights_gb": 20.7, "buffers_gb": 2.4, "kv_kib": 26}
            b.proc = Mock()
            b.proc.poll.return_value = None
            b.state, b.loaded_at, b.cards, b.need = "ready", 123 + n, [n], 23.8 - n * 3
            b.inflight = 2 - n
        calls = []
        def sample(port):
            i = port - r.backends["qwen4-35b"].port
            calls.append(i)
            n = len(calls) // 2
            return dict(read=28020+n*75, generated=8503+n*(127-i*40), reused=18300, running=2-i,
                        waiting=i, mtp=4-i, errors=0, finished=134 + n, sensors=[
                            dict(vram_used=int((22.4-i*4.7)*(1<<30)), vram_total=32<<30, busy_percent=87-i*24, edge_c=61-i*6)])
        class TestHandler(rr.Handler):
            api_key = "fixture-user"
            models_admin_key = "fixture-admin"
            models_admin_enabled = True
            router = r
            def do_POST(self):
                if self.path in ("/ruby/load", "/ruby/unload"):
                    return super().do_POST()
                if self.path != "/v1/chat/completions" or not self.authorized():
                    return self.error(403, "denied")
                if not self.accept_body():
                    return
                data = json.loads(self.read_body())
                assert data["model"] in r.backends
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                turns = sum(m["role"] == "user" for m in data.get("messages", []))
                for word in ("Simulated", " reply" if turns <= 1 else " reply (turn %s)" % turns):
                    self.wfile.write(("data: " + json.dumps({"choices":[{"delta":{"content":word}}]}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
        api = rr.Server(("127.0.0.1", 0), TestHandler)
        threading.Thread(target=api.serve_forever, daemon=True).start()
        srv = console.start(r, api, TestHandler, 0, read=sample, simulated=True)
        srv.install_demo_dir = td
        try:
            yield srv, calls
        finally:
            for s in (api, srv):
                s.shutdown()
                s.server_close()


class TestConsole(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = fixture()
        cls.srv, cls.calls = cls.fixture.__enter__()
        cls.url = "http://127.0.0.1:%s" % cls.srv.server_port

    @classmethod
    def tearDownClass(cls):
        cls.fixture.__exit__(None, None, None)

    def request(self, path="overview", token="fixture-user", body=None, origin=None, admin=False):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.server_port, timeout=4)
        headers = {"Authorization":"Bearer " + token, "Content-Type":"application/json", "Origin":origin or self.url}
        if admin:
            headers["X-Ruby-Model-Admin-Key"] = "fixture-admin"
        try:
            c.request("POST" if body is not None else "GET", "/ruby/v1/" + path, json.dumps(body) if body is not None else None, headers)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def test_command_line(self):
        cli = Path(__file__).resolve().parents[1] / "scripts" / "ruby.py"
        env = dict(os.environ, RUBY_API_KEY="fixture-user")
        def call(*args):
            return subprocess.check_output([sys.executable, "-IB", str(cli), *args, "--url", self.url],
                                           env=env, timeout=10)
        summary = call("top", "--once", "--model", "qwen3.8-27b")
        self.assertIn(b"qwen3.8-27b", summary)
        self.assertNotIn(b"qwen4-35b", summary)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.json"
            call("doctor", "--support", str(target))
            result = target.read_bytes()
            self.assertEqual(json.loads(result)["schema_version"], 1)
            for secret in (b"fixture", b"qwen", b"gguf"):
                self.assertNotIn(secret, result)

    def test_empty_registry(self):
        cli = Path(__file__).resolve().parents[1] / "scripts" / "ruby.py"
        with tempfile.TemporaryDirectory() as folder:
            env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME")}
            env.update(API_KEY="fixture-user", RUBY_LOG_DIR=folder, RUBY_MODELS=folder, RUBY_VRAM="16")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            args = [sys.executable, "-IB", str(cli), "serve", "--host", "127.0.0.1", "--port", "0"]
            off = subprocess.run(args, env=env, capture_output=True, timeout=8)
            self.assertIn(b"no models recorded", off.stderr)
            with subprocess.Popen(args+["--console-port", str(port)], env=env, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE) as proc:
                try:
                    deadline = time.monotonic() + 6
                    while True:
                        h = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                        try:
                            h.request("GET", "/ruby/v1/overview", headers={"Authorization":"Bearer fixture-user"})
                            with h.getresponse() as r:
                                self.assertEqual(r.status, 200)
                                self.assertEqual(json.loads(r.read())["models"], [])
                            break
                        except OSError:
                            if proc.poll() is not None:
                                self.fail(proc.stderr.read().decode())
                            if time.monotonic() >= deadline:
                                raise
                            time.sleep(.05)
                        finally:
                            h.close()
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait(5)

    def test_permission(self):
        self.assertEqual(self.request(token="invalid")[0], 401)
        self.assertEqual(self.request("action", body={"action":"cancel"})[0], 403)
        self.assertEqual(self.request("action", body={}, origin="http://other.invalid", admin=True)[0], 403)
        self.assertNotIn("ops", json.loads(self.request()[1]))
        self.assertEqual(self.request("../app.js")[0], 404)
        for route in ("profiles", "install", "doctor"):
            self.assertEqual(self.request(route, body={})[0], 403)
            self.assertEqual(self.request(route, body={}, admin=True, origin="http://other.invalid")[0], 403)
        for route in ("profiles", "install", "doctor", "turn", "stop"):
            self.assertTrue(rr.console_route("/ruby/v1/" + route))
            self.assertEqual(self.request(route, body={},token="wrong")[0],401)

    def test_diagnostics(self):
        from unittest.mock import patch
        with patch("ruby_kit.console_doctor.card_live",side_effect=AssertionError("real sensor in demo")):
            status,raw = self.request("doctor",body={},admin=True)
        self.assertEqual(status,200)
        self.assertIn(b"sample",raw)
        self.assertIn(b"failed",raw)
        self.assertNotIn(b"gguf",raw.lower())
        self.assertNotIn(b"fixture",raw)
        self.assertEqual(self.request("doctor",body={"fix":True},admin=True)[0],400)

    def test_admin_switch(self):
        overview = json.loads(self.request(admin=True)[1])
        body = dict(action="switch", model="qwen4-35b", target="qwen3.8-27b",
                    generation=overview["ops"]["generations"]["qwen4-35b"])
        self.assertEqual(self.request("action", body=body)[0], 403)
        status, data = self.request("action", body=body, admin=True)
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["outcome"], "switched")
        self.assertEqual(self.request("action", body=body, admin=True)[0], 409)

    def test_legacy_actions_require_admin(self):
        for verb in ("load", "unload"):
            c = http.client.HTTPConnection(*self.srv.endpoint, timeout=4)
            try:
                c.request("POST", "/ruby/"+verb, json.dumps({"model":"qwen4-35b"}),
                          {"Authorization":"Bearer fixture-user","Content-Type":"application/json"})
                self.assertEqual(c.getresponse().status, 403)
            finally:
                c.close()

    def test_inspect_registered_files(self):
        self.assertEqual(self.request("library", body={"model": "qwen4-35b"})[0], 403)
        self.assertEqual(self.request("library", body={"model": "../unknown"}, admin=True)[0], 400)
        code, data = self.request("library", body={"model": "qwen4-35b"}, admin=True)
        self.assertEqual(code, 200, data)
        self.assertEqual(json.loads(data), {"files": [], "storage_bytes": None, "problems": 1})
        self.assertNotIn(b"gguf", data)
        self.assertNotIn(b"fixture", data)

    def test_gguf_matches_cli(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from plan224_test import model_file
        filename = Path(self.srv.router.mdir) / "27.gguf"
        model_file(filename)
        cli = Path(__file__).resolve().parents[1] / "scripts" / "ruby.py"
        payload = dict(registered="qwen3.8-27b", cards=[16], layout="single",
                       preset="coding", mtp=0, kv="tq4", slots=2)
        self.assertEqual(self.request("plan", body=payload)[0], 403)
        bad = dict(payload, file=str(filename))
        self.assertEqual(self.request("plan", body=bad, admin=True)[0], 400)
        for cards, status in (([16] * 3, 200), ([16] * 8, 200), ([16] * 9, 400)):   # as many as the plan takes
            self.assertEqual(self.request("plan", body=dict(payload, cards=cards), admin=True)[0], status, cards)
        status, body = self.request("plan", body=payload, admin=True)
        self.assertEqual(status, 200, body)
        web = json.loads(body)
        self.assertNotIn(str(filename).encode(), body)
        out = subprocess.check_output([sys.executable, "-IB", str(cli), "configure", str(filename),
                                       "--vram", "16", "--layout", "single", "--preset", "coding", "--kv", "tq4",
                                       "--mtp", "0", "--slots", "2", "--json"], timeout=12)
        local = json.loads(out)
        for key in ("cards", "settings", "fits", "host_gib", "limiting_card"):
            self.assertEqual(local[key], web[key], key)

    def test_stream(self):
        req = ruby_ops.Request("id", "model", "gen", time.monotonic())
        obs = ruby_ops.StreamTimings()
        cond = threading.Condition()
        obs.feed(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\ndata: {"cho', req, cond)
        self.assertIsNone(req.first_token_ms)
        obs.feed(b'ices":[{"delta":{"content":"private"}}]}\r\n\r\n', req, cond)
        self.assertIsNotNone(req.first_token_ms)
        obs.feed(b'data: {"timings":{"predicted_n":3,"extra":"private"}}\n\n', req, cond)
        self.assertEqual(req.timings, {"predicted_n":3})
        self.assertNotIn("private", str(ruby_ops.request_row(req, time.monotonic())))
        obs.feed(b'data: '+b'a'*70000, req, cond)
        self.assertFalse(obs.partial)

    def test_play(self):
        self.assertEqual(self.request("play", body={"model":"qwen4-35b","stream":True})[0], 200)
        self.assertEqual(self.request("play", body={"model":"qwen4-35b","url":"file:///somewhere"})[0], 400)

    def test_redaction(self):
        m = {"state":"ready", "name":"secret", "inflight":"secret", "cards":["secret"], "error":"secret"}
        out = monitor.report({"models":[m], "cards":[{"label":"secret", "vram":"secret"}]})
        self.assertNotIn("secret", json.dumps(out))
        self.assertEqual(out["models"][0]["card_count"], 1)
        data = self.request("support")[1]
        for value in (b"qwen", b"fixture", b"gguf"):
            self.assertNotIn(value, data)

    def test_backend_identity(self):
        clock = [100]
        m = monitor.Monitor(self.srv.router, self.srv.monitor.read, lambda: clock[0])
        a = m.snapshot()
        self.assertIs(m.snapshot(), a)
        self.assertEqual(len(a["cards"]), 2)
        self.assertIsNone(a["models"][0]["decode_tps"])
        clock[0] += 2
        b = m.snapshot()
        self.assertEqual(b["models"][0]["decode_tps"], 63.5)
        self.assertEqual(b["models"][1]["decode_tps"], 43.5)
        self.assertNotIn("qwen4", str(top.summary(b, "qwen3.8-27b")))
        self.srv.router.backends["qwen4-35b"].loaded_at += 1
        clock[0] += 1
        c = m.snapshot()
        self.assertIsNone(c["models"][0]["decode_tps"])
        self.assertEqual(len(c["models"][0]["history"]), 1)
        self.assertIsNotNone(c["models"][1]["decode_tps"])
        self.assertNotIn(2, self.calls)


if __name__ == "__main__":
    unittest.main()
