"""CPU-only Ruby 2.2.4 router checks using loopback fixture servers."""
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ruby
import ruby_ops
from ruby_router import Handler, Router, Server


class Process:
    returncode = None

    def poll(self):
        return self.returncode


class Upstream(Handler):
    model = None
    prefix = None
    entered, release = None, None
    fail_health = False
    requests = None

    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_json(503 if self.fail_health else 200, {})
        else:
            self.send_json(200, {"data": [{"n_ctx": 100}]})

    do_HEAD = do_GET

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body, self.headers.get("Authorization")))
        prompt = body.get("prompt")
        if prompt == "crash":
            self.on_crash()
            self.close_connection = True
            return
        if prompt in ("hold", "hold_stream"):
            if prompt == "hold_stream":
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"b\r\ndata: one\n\n\r\n")
                self.wfile.flush()
            self.entered.set()
            if prompt == "hold_stream" and os.name == "nt":
                # The Linux case deliberately leaves the peer open. On Windows,
                # mimic g9-server observing the disconnect and closing its end.
                self.connection.settimeout(5)
                self.connection.recv(1)
            else:
                self.release.wait(5)
            if prompt == "hold_stream":
                self.close_connection = True
                return
        if self.path == "/v1/completions":
            if self.model == "unsupported":
                self.send_json(400, {"error": {"code": "unsupported_fim", "param": "suffix"}})
                return
            choice = {"text": "X" if "X" not in body.get("stop", []) else "",
                      "finish_reason": "stop"}
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                frames = [{"choices": [dict(choice, finish_reason=None)]},
                          {"choices": [dict(choice, text="")]}, {"choices": []}]
                pieces = [b":\n\n", *(b"data: " + json.dumps(f).encode() + b"\n\n" for f in frames),
                          b"data: [DONE]\n\n"]
                for part in pieces:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
                self.wfile.write(b"0\r\n\r\n")
            else:
                self.send_json(200, {"choices": [choice]})
            return
        try:
            self.send_json(200, {"model": self.model, "private_prompt": "planted-fixture-secret",
                             "timings": {"prompt_n": 18, "prompt_ms": 31.5, "cache_n": 12,
                                         "predicted_n": 4, "predicted_ms": 20, "secret": "fixture",
                                         "draft": {"max_depth": 3, "gap": 5,
                                                   "mtp": {"drafted": 16, "accepted": 10, "cycles": 5}}}})
        except (BrokenPipeError, ConnectionError):
            self.close_connection = True


class RouterOps(unittest.TestCase):
    def setUp(self):
        directory = os.environ.get("RUBY_OPS_TEST_ROOT")
        if directory is None:
            directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"RUBY_ADMISSION_QUEUE": "1",
                                                "RUBY_ADMISSION_QUEUE_LIMIT": "2"}))
        os.environ.pop("RUBY_AUTO_RESTART", None)
        self.entered, self.resume = threading.Event(), threading.Event()
        self.launches = []
        self.failed_launches = set()
        self.upstream = {}
        self.incoming = []

        def model_entry(size):
            return {"file": "fixture-secret.gguf", "ctx": 1024,
                    "vram": {"weights_gb": size, "buffers_gb": 0, "kv_kib": 0}}

        models = {"old": model_entry(8), "new": model_entry(9), "side": model_entry(2),
                  "unsupported": model_entry(1)}
        cards = [{"index": 0, "label": "fixture", "vram": 16 * ruby.GB}]
        self.router = Router({"models": models}, directory, cards, "fixture", directory)
        for name, b in self.router.backends.items():
            backend_handler = type("FixtureUpstream", (Upstream,),
                                   {"model": name, "entered": self.entered, "release": self.resume,
                                    "requests": self.incoming})
            self.upstream[name] = backend_handler
            b.port = self.server(backend_handler).server_port

        def spawn(backend):
            self.launches.append(backend.name)
            if backend.name in self.failed_launches:
                raise OSError("planted-fixture-secret")
            backend.proc = Process()

        def kill(backend):
            if backend.proc:
                backend.proc.returncode = 0

        self.enterContext(patch.object(self.router, "_spawn", side_effect=spawn))
        self.enterContext(patch.object(self.router, "_kill", side_effect=kill))
        front = type("FixtureFront", (Handler,), {"router": self.router, "api_key": "fixture-key",
                                                "request_timeout": 3})
        self.front = self.server(front)
        self.addCleanup(self.resume.set)
        self.router.load_timeout = 0.15
        self.router.queue_timeout = 1
        self.router.ops.switch_timeout = 0.15
        self.router.ops.collect_timings = True

    def server(self, handler):
        srv = Server(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv

    def connection(self, path, body, key=True, **extra):
        conn = http.client.HTTPConnection("127.0.0.1", self.front.server_port, timeout=4)
        self.addCleanup(conn.close)
        headers = {"Content-Type": "application/json", **extra}
        if key:
            headers["Authorization"] = "Bearer fixture-key"
        conn.request("POST", path, json.dumps(body), headers)
        return conn

    def post(self, path, body, key=True, **extra):
        with self.connection(path, body, key=key, **extra).getresponse() as resp:
            return resp.status, dict(resp.getheaders()), resp.read()

    def chat(self, model=None, prompt="ok", **extra):
        body = {"prompt": prompt}
        if model is not None:
            body["model"] = model
        return self.post("/v1/chat/completions", body, **extra)

    def snapshot(self):
        return ruby_ops.snapshot(self.router)

    def wait(self, predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            result = predicate()
            if result:
                return result
            time.sleep(0.005)
        self.fail("fixture condition did not occur")

    def row(self, model, state):
        return self.wait(lambda: next((r for r in self.snapshot()["requests"]
                                       if r["model"] == model and r["state"] == state), None))

    def switch(self, model, target, generation=None):
        return ruby_ops.action(self.router, {"action": "switch", "model": model, "target": target,
                                            "generation": generation or self.snapshot()["generations"][model]})

    def test_prefill_cancellation_and_request_id_isolation(self):
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold"})
        self.assertTrue(self.entered.wait(3))
        active = self.row("old", "running")
        queued = self.connection("/v1/chat/completions", {"model": "old", "prompt": "queued"})
        waiting = self.row("old", "queued")
        second_router = Router({"models": {name: b.entry for name, b in self.router.backends.items()}},
                               self.router.mdir, self.router.cards, "fixture", self.router.log_dir)
        self.assertNotEqual(ruby_ops.snapshot(second_router)["generations"], self.snapshot()["generations"])
        with self.assertRaises(ValueError):
            ruby_ops.action(second_router, {"action": "cancel", "id": waiting["id"]})
        ruby_ops.action(self.router, {"action": "cancel", "id": waiting["id"]})
        with queued.getresponse() as response:
            self.assertEqual(response.status, 409)
            self.assertEqual(response.getheader("X-Ruby-Request-ID"), waiting["id"])
            self.assertEqual(json.load(response)["error"]["ruby_code"], "request_cancelled")
        with self.assertRaises(ValueError):
            ruby_ops.action(self.router, {"action": "cancel", "id": waiting["id"]})
        self.assertEqual(self.chat("side")[0], 200)
        ruby_ops.action(self.router, {"action": "cancel", "id": active["id"]})
        with pending.getresponse() as response:
            self.assertEqual(response.status, 409)
            self.assertEqual(response.getheader("X-Ruby-Request-ID"), active["id"])
            response.read()
        self.assertEqual(self.chat("old")[0], 200)
        self.wait(lambda: self.snapshot()["requests_total"] == 0)
        view = self.snapshot()
        self.assertEqual(view["requests"], [])
        self.assertEqual(view["models"]["old"]["inflight"], 0)
        self.assertNotIn("planted-fixture-secret", json.dumps(view))
        self.assertFalse(any(body.get("prompt") == "queued" for _, body, _ in self.incoming))

    def test_stream_cancel_keeps_other_session_and_cannot_be_replayed(self):
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold_stream"})
        with pending.getresponse() as response:
            self.assertEqual(response.read(11), b"data: one\n\n")
            request_id = response.getheader("X-Ruby-Request-ID")
            self.assertEqual(self.chat("side")[0], 200)
            ruby_ops.action(self.router, {"action": "cancel", "id": request_id})
            with self.assertRaises(http.client.IncompleteRead):
                response.read()
        self.wait(lambda: self.snapshot()["models"]["old"]["inflight"] == 0)
        self.assertEqual(self.chat("old")[0], 200)
        self.assertEqual(self.launches.count("old"), 1)
        with self.assertRaises(ValueError):
            ruby_ops.action(self.router, {"action": "cancel", "id": request_id})

    def test_promotion_ageing_and_queue_limit(self):
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold"})
        self.assertTrue(self.entered.wait(3))
        first = self.connection("/v1/chat/completions", {"model": "old", "prompt": "first"})
        first_id = self.row("old", "queued")["id"]
        second = self.connection("/v1/chat/completions", {"model": "old", "prompt": "second"})
        second_id = self.wait(lambda: next((r["id"] for r in self.snapshot()["requests"]
                                           if r["state"] == "queued" and r["id"] != first_id), None))
        self.assertEqual(self.chat("old")[0], 429)
        ruby_ops.action(self.router, {"action": "promote", "id": second_id})
        with self.router.cond:
            a, b = (self.router.ops.requests[id_] for id_ in (first_id, second_id))
            a.created -= ruby_ops.AGE_STEP_S * 2
            backend = self.router.backends["old"]
            # Compare rank without letting real requests race with the assertion.
            with patch.object(backend, "inflight", 0):
                self.assertTrue(self.router.ops.eligible(a, backend))
                self.assertFalse(self.router.ops.eligible(b, backend))
            a.created += ruby_ops.AGE_STEP_S * 2
        self.resume.set()
        for conn in (pending, first, second):
            with conn.getresponse() as response:
                self.assertEqual(response.status, 200)
                response.read()
        self.assertEqual([j["prompt"] for _, j, _ in self.incoming], ["hold", "second", "first"])

    def test_reads_do_not_wait_for_a_slot_or_fill_the_queue(self):
        # ruby top, bench and doctor poll /metrics, /slots and /v1/diag while a reply is being written.
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold"})
        self.assertTrue(self.entered.wait(3))
        for _ in range(3):
            conn = http.client.HTTPConnection("127.0.0.1", self.front.server_port, timeout=2)
            self.addCleanup(conn.close)
            conn.request("GET", "/metrics?model=old", headers={"Authorization": "Bearer fixture-key"})
            with conn.getresponse() as response:
                self.assertEqual(response.status, 200)
                response.read()
        self.assertFalse([r for r in self.snapshot()["requests"] if r["state"] == "queued"])
        waiting = self.connection("/v1/chat/completions", {"model": "old", "prompt": "next"})
        self.row("old", "queued")
        self.resume.set()
        for conn in (pending, waiting):
            with conn.getresponse() as response:
                self.assertEqual(response.status, 200)
                response.read()

    def test_switch_drain_timeout_then_failed_load_restores_saved_launch(self):
        generation = self.snapshot()["generations"]["old"]
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold"})
        self.assertTrue(self.entered.wait(3))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.switch("old", "new", generation)
        outcome = self.switch("old", "new")
        self.assertEqual((outcome["outcome"], outcome["code"]), ("blocked", "drain_timeout"))
        self.assertEqual(self.snapshot()["models"]["old"]["state"], "ready")
        self.resume.set()
        with pending.getresponse() as response:
            self.assertEqual(response.status, 200)
            response.read()
        self.wait(lambda: self.snapshot()["models"]["old"]["inflight"] == 0)
        self.failed_launches.add("new")
        old_generation = self.snapshot()["generations"]["old"]
        outcome = self.switch("old", "new")
        self.assertEqual((outcome["outcome"], outcome["mode"]), ("restored", "replace"))
        self.assertEqual(self.launches, ["old", "new", "old"])
        self.assertEqual(self.snapshot()["default"], "old")
        self.assertNotIn("secret", json.dumps(outcome))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.switch("old", "new", old_generation)
        self.failed_launches.clear()
        outcome = self.switch("old", "new")
        self.assertEqual((outcome["outcome"], outcome["mode"]), ("switched", "replace"))
        self.assertEqual(json.loads(self.chat()[2])["model"], "new")

    def test_alongside_and_existing_target(self):
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold"})
        self.assertTrue(self.entered.wait(3))
        old = self.snapshot()["generations"]["old"]
        outcome = self.switch("old", "side")
        self.assertEqual(outcome["mode"], "alongside")
        self.assertEqual(json.loads(self.chat()[2])["model"], "side")
        self.assertEqual(self.snapshot()["models"]["old"]["inflight"], 1)
        self.assertEqual(self.switch("side", "old")["outcome"], "switched")
        with self.assertRaises(ValueError):
            self.switch("old", "side", old)
        self.resume.set()
        with pending.getresponse() as response:
            response.read()

    def test_default_reloads_after_exit_on_next_new_request_without_replay(self):
        self.assertEqual(self.chat("old")[0], 200)
        backend = self.router.backends["old"]
        generation = self.snapshot()["generations"]["old"]

        def crash(_handler):
            backend.proc.returncode = 1

        self.upstream["old"].on_crash = crash
        self.assertEqual(self.chat("old", prompt="crash")[0], 502)
        self.assertEqual(self.launches, ["old"])
        self.assertEqual(self.chat("old", prompt="new request")[0], 200)
        self.assertEqual(self.launches, ["old", "old"])
        self.assertNotEqual(self.snapshot()["generations"]["old"], generation)
        self.assertEqual([body["prompt"] for _, body, _ in self.incoming], ["ok", "crash", "new request"])
        backend.proc.returncode = 2
        self.assertEqual(self.chat("old")[0], 200)
        backend.proc.returncode = 3
        self.assertEqual(self.chat("old")[0], 503)
        self.assertEqual(self.snapshot()["models"]["old"]["state"], "quarantined")
        self.assertEqual(self.launches, ["old", "old", "old"])

    def test_console_recovery_defaults_to_manual(self):
        self.router.ops = ruby_ops.Operations(self.router.order, console_managed=True)
        self.assertFalse(self.snapshot()["auto_restart"])
        self.assertEqual(self.chat("old")[0], 200)
        self.router.backends["old"].proc.returncode = 1
        self.assertEqual(self.chat("old")[0], 503)
        self.assertEqual(self.launches, ["old"])

    def test_dead_process_opt_in_backoff_and_quarantine(self):
        with patch.dict(os.environ, {"RUBY_AUTO_RESTART": "0"}):
            self.router.ops = ruby_ops.Operations(self.router.order)
        self.assertEqual(self.chat("old")[0], 200)
        original = self.snapshot()["generations"]["old"]
        b = self.router.backends["old"]
        b.proc.returncode = 1
        status, _, data = self.chat("old")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(data)["error"]["ruby_code"], "backend_exited")
        self.assertNotEqual(self.snapshot()["generations"]["old"], original)
        self.assertEqual(self.launches, ["old"])
        with patch.dict(os.environ, {"RUBY_AUTO_RESTART": "1"}):
            bounded = ruby_ops.Operations(self.router.order, console_managed=True)
        self.assertTrue(bounded.auto_restart)
        self.assertFalse(bounded.restart_immediately)
        self.router.ops.auto_restart = bounded.auto_restart
        self.assertEqual(self.chat("old")[0], 503)
        with self.router.cond:
            b.retry_at = 0
        self.assertEqual(self.chat("old")[0], 200)
        b.proc.returncode = 2
        self.assertEqual(self.chat("old")[0], 503)
        with self.router.cond:
            b.retry_at = 0
        self.failed_launches.add("old")
        self.assertEqual(self.chat("old")[0], 503)
        self.assertEqual(self.snapshot()["models"]["old"]["state"], "quarantined")
        self.failed_launches.clear()
        self.assertEqual(self.chat("old")[0], 503)
        self.assertEqual(self.post("/ruby/load", {"model": "old"})[0], 200)
        self.assertEqual(self.chat("old")[0], 200)

    def test_fim_contract_and_normal_auth(self):
        path = "/infill"
        request = {"input_prefix": "  a\n", "input_suffix": "", "n_predict": 4, "stop": ["X"]}
        self.assertEqual(self.post(path, request, key=False)[0], 401)
        self.assertEqual(self.incoming, [])
        status, _, data = self.post(path, request)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["content"], "")
        self.assertTrue(json.loads(data)["stop"])
        self.assertEqual(self.incoming[-1], ("/v1/completions",
                         {"prompt": "  a\n", "suffix": "", "max_tokens": 4, "stop": ["X"]}, None))
        status, headers, data = self.post(path, dict(request, stream=True, stop=[]))
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["Content-Type"])
        native = [json.loads(line[5:]) for line in data.splitlines() if line.startswith(b"data:")]
        self.assertEqual([f["stop"] for f in native], [False, True])
        self.assertEqual(native[0]["content"], "X")
        for path in ("/fim/completions", "/v1/fim/completions"):
            status, _, data = self.post(path, {"prompt": "", "suffix": "suffix", "stream": True})
            self.assertEqual(status, 200)
            self.assertTrue(data.rstrip().endswith(b"data: [DONE]"))
        self.assertEqual(self.post("/infill", {"input_prefix": "x"})[0], 400)
        status, headers, data = self.post("/infill", dict(request, model="unsupported", stream=True))
        self.assertEqual(status, 400)
        self.assertEqual(headers["X-Ruby-Error-Code"], "unsupported_fim")
        self.assertEqual(json.loads(data)["error"]["code"], "unsupported_fim")

    def test_cancel_while_cold_start_is_waiting_for_health(self):
        self.upstream["old"].fail_health = True
        self.router.load_timeout = 2
        conn = self.connection("/v1/chat/completions", {"model": "old", "prompt": "cold"})
        request = self.row("old", "queued")
        self.wait(lambda: self.snapshot()["models"]["old"]["state"] == "loading")
        ruby_ops.action(self.router, {"action": "cancel", "id": request["id"]})
        with conn.getresponse() as response:
            self.assertEqual(response.status, 409)
            response.read()
        self.assertEqual(self.snapshot()["models"]["old"]["state"], "loading")
        self.upstream["old"].fail_health = False
        self.wait(lambda: self.snapshot()["models"]["old"]["state"] == "ready")
        self.assertEqual(self.incoming, [])
        self.assertEqual(self.chat("old")[0], 200)

    def test_failed_health_then_failed_rollback_keeps_capacity_consistent(self):
        self.assertEqual(self.chat("old")[0], 200)
        self.upstream["new"].fail_health = True
        self.failed_launches.add("old")
        result = self.switch("old", "new")
        self.assertEqual(result["outcome"], "rollback_failed")
        self.assertEqual(result["code"], "source_restart_failed")
        self.assertEqual(self.snapshot()["default"], "old")
        self.assertIsNone(self.snapshot()["transition"])
        self.assertFalse(self.router.busy)
        self.assertEqual(self.router.reserved(), [0])
        self.assertEqual(self.chat("side")[0], 200)

    def test_switch_reservation_keeps_unrelated_live_and_rejects_competing_changes(self):
        self.assertEqual(self.chat("side")[0], 200)
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold"})
        self.assertTrue(self.entered.wait(3))
        self.router.ops.switch_timeout = 3
        result = []
        transition = threading.Thread(target=lambda: result.append(self.switch("old", "new")), daemon=True)
        transition.start()
        self.wait(lambda: self.snapshot()["transition"] == ["old", "new"])
        status, _, data = self.chat("old")
        self.assertEqual(status, 409)
        self.assertEqual(json.loads(data)["error"]["ruby_code"], "model_switching")
        self.assertEqual(self.chat("side")[0], 200)
        with self.assertRaisesRegex(ValueError, "transition"):
            self.switch("old", "side")
        self.assertEqual(self.post("/ruby/unload", {"model": "old"})[0], 409)
        self.resume.set()
        with pending.getresponse() as response:
            response.read()
        transition.join(3)
        self.assertEqual(result[0]["outcome"], "switched")
        self.assertEqual(self.snapshot()["models"]["side"]["state"], "ready")

    def test_shutdown_reaps_a_child_published_by_an_outstanding_loader(self):
        spawning = threading.Event()
        publish = threading.Event()
        stopped = threading.Event()
        child = Process()

        def delayed_spawn(backend):
            spawning.set()
            if not publish.wait(4):
                raise OSError("fixture spawn barrier timed out")
            backend.proc = child

        def stop_router():
            self.router.shutdown()
            stopped.set()

        with patch.object(self.router, "_spawn", side_effect=delayed_spawn) as spawn:
            pending = self.connection("/v1/chat/completions", {"model": "old"})
            self.assertTrue(spawning.wait(3))
            thread = threading.Thread(target=stop_router, daemon=True)
            thread.start()
            try:
                self.wait(lambda: getattr(self.router, "stopping", False) or stopped.is_set())
                self.assertFalse(stopped.is_set())
                status, _, data = self.chat("side")
                self.assertEqual(status, 503)
                self.assertEqual(json.loads(data)["error"]["ruby_code"], "router_stopping")
                self.assertEqual(self.router.load_available(self.router.backends["new"]), (503, None))
                self.assertEqual(spawn.call_count, 1)
            finally:
                publish.set()
                thread.join(3)
            self.assertTrue(stopped.is_set())
            self.assertEqual(child.poll(), 0)
            self.assertIsNone(self.router.backends["old"].proc)
            self.assertFalse(self.router.busy)
            with pending.getresponse() as response:
                self.assertEqual(response.status, 503)

    def test_shutdown_wakes_a_switch_drain_without_launching_the_target(self):
        pending = self.connection("/v1/chat/completions", {"model": "old", "prompt": "hold"})
        self.assertTrue(self.entered.wait(3))
        self.router.ops.switch_timeout = 30
        source = self.router.backends["old"].proc
        result = []
        transition = threading.Thread(target=lambda: result.append(self.switch("old", "new")), daemon=True)
        transition.start()
        self.wait(lambda: self.snapshot()["transition"] == ["old", "new"])
        shutdown = threading.Thread(target=self.router.shutdown, daemon=True)
        shutdown.start()
        try:
            shutdown.join(2)
            self.assertFalse(shutdown.is_alive())
            transition.join(2)
            self.assertEqual(result[0]["code"], "router_stopping")
            self.assertEqual(self.launches, ["old"])
            self.assertEqual(source.poll(), 0)
            self.assertEqual(self.router.reserved(), [0])
        finally:
            self.resume.set()
            pending.close()

    def test_console_routes_are_reserved_on_inference_listener(self):
        for path in ("/ruby/v1/overview", "/ruby/v1/support", "/ruby/v1/action",
                     "/ruby/v1/plan", "/ruby/v1/play", "/ruby/v1/%61ction/child?x=1"):
            with self.subTest(path=path):
                status, headers, _ = self.post(path, {"model": "old"}, Expect="100-continue")
                self.assertEqual(status, 404)
                self.assertEqual(headers["Connection"], "close")
        self.assertEqual(self.launches, [])
        self.assertEqual(self.incoming, [])
        with socket.create_connection(("127.0.0.1", self.front.server_port), timeout=3) as client:
            client.sendall(b"POST /ruby/v1/action HTTP/1.1\r\nHost: localhost\r\n"
                           b"Expect: 100-continue\r\nContent-Length: 100\r\n\r\n")
            with client.makefile("rb") as response:
                self.assertEqual(response.readline(), b"HTTP/1.1 404 Not Found\r\n")
        self.assertEqual(self.chat("old")[0], 200)
        self.assertEqual(self.post("/ruby/v1/play", {"model": "new"})[0], 404)
        self.assertEqual(self.launches, ["old"])

    def test_diagnostic_reads_require_a_ready_backend(self):
        def read(method, path):
            with closing(http.client.HTTPConnection("127.0.0.1", self.front.server_port, timeout=3)) as conn:
                conn.request(method, path, headers={"Authorization": "Bearer fixture-key"})
                with conn.getresponse() as response:
                    return response.status, response.read()

        status, data = read("GET", "/metrics?model=old")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(data)["error"]["ruby_code"], "model_not_ready")
        self.assertEqual(read("HEAD", "/metrics?model=old"), (503, b""))
        self.assertEqual(self.launches, [])
        self.assertEqual(self.chat("old")[0], 200)
        self.assertEqual(read("GET", "/metrics")[0], 200)
        self.assertEqual(read("HEAD", "/slots?model=old"), (200, b""))
        self.assertEqual(read("GET", "/metrics?model=new")[0], 503)
        self.assertEqual(read("HEAD", "/slots?model=new"), (503, b""))
        self.assertEqual(read("GET", "/ruby/v1/overview?model=old")[0], 404)
        self.assertEqual(self.launches, ["old"])
        self.assertEqual(self.snapshot()["models"]["old"]["state"], "ready")

    def test_duration_allowlist_and_explicit_strict_contract(self):
        status, headers, _ = self.chat("old")
        self.assertEqual(status, 200)
        row = self.wait(lambda: next((r for r in self.snapshot()["recent"]
                                      if r["id"] == headers["X-Ruby-Request-ID"]), None))
        self.assertEqual(row["id"], headers["X-Ruby-Request-ID"])
        self.assertGreaterEqual(row["first_byte_ms"], row["queue_ms"])
        self.assertEqual(row["timings"], {"prompt_n": 18, "prompt_ms": 31.5, "cache_n": 12,
                                         "predicted_n": 4, "predicted_ms": 20,
                                         "draft": {"max_depth": 3, "mtp": {"drafted": 16, "accepted": 10}}})
        row["timings"]["draft"]["mtp"]["drafted"] = 0
        self.assertEqual(self.snapshot()["recent"][-1]["timings"]["draft"]["mtp"]["drafted"], 16)
        strict_body = {"model": "old", "stream": True, "tools": [{"function": {"strict": True}}]}
        status, headers, _ = self.post("/v1/chat/completions", strict_body)
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Ruby-Strict-Mode"], "backend-dependent")
        count = len(self.incoming)
        status, _, data = self.post("/v1/chat/completions", strict_body, **{"X-Ruby-Require-Strict": "1"})
        self.assertEqual(status, 501)
        self.assertEqual(json.loads(data)["error"]["ruby_code"], "strict_unavailable")
        self.assertEqual(len(self.incoming), count)


class BackendKey(unittest.TestCase):
    def test_key_file_is_private_and_reaches_only_the_key_file(self):
        """An old key file others may read is replaced, and the key is in no argument or variable of the model server."""
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, ".backend-key")
            Path(path).write_text("old")
            os.chmod(path, 0o644)
            before = os.stat(path).st_ino
            keep = open(path)                        # holds the old inode, so the new file cannot reuse its number
            self.addCleanup(keep.close)
            entry = {"file": "m.gguf", "ctx": 1024, "vram": {"weights_gb": 1, "buffers_gb": 0, "kv_kib": 0}}
            cards = [{"index": 0, "label": "fixture", "vram": 16 * ruby.GB}]
            with patch.dict(os.environ, {"RUBY_BACKEND_KEY": "1", "RUBY_BACKEND_API_KEY": "planted-key"}):
                router = Router({"models": {"m": entry}}, directory, cards, "fixture", directory)
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
                self.assertNotEqual(os.stat(path).st_ino, before)
                self.assertEqual(Path(path).read_text(), "planted-key")
                b = router.backends["m"]
                b.cards = [0]
                with patch("ruby_router.subprocess.Popen") as popen:
                    router._spawn(b)
            argv, env = popen.call_args.args[0], popen.call_args.kwargs["env"]
            self.assertIn(path, argv)
            self.assertNotIn("planted-key", " ".join(argv))
            self.assertNotIn("planted-key", env.values())


if __name__ == "__main__":
    unittest.main()
