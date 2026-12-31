"""No GPU. Exercise the real router with a backend that can block before headers."""

import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ruby_router as rr
from ruby_kit import console


class Playground(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.entered = threading.Event()
        self.disconnected = threading.Event()
        self.seen = []
        test = self

        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                record = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.seen.append((self.headers, record))
                mode = record["messages"][-1]["content"]

                def wait_for_disconnect():
                    # A real backend observes the client going away and ends its
                    # side too. Some platforms only wake a blocked recv then.
                    self.connection.settimeout(5)
                    test.entered.set()
                    try:
                        if self.connection.recv(1) == b"":
                            test.disconnected.set()
                    except ConnectionResetError:
                        test.disconnected.set()

                if mode == "prefill":
                    return wait_for_disconnect()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n')
                    if mode == "stream":
                        return wait_for_disconnect()
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass

        def serve(cls, handler):
            s = cls(("127.0.0.1", 0), handler)
            threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True).start()
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)
            return s

        backend = serve(ThreadingHTTPServer, Backend)
        self.router = r = rr.Router(
            {"models": {"demo": {"file": "unused.gguf", "slots": 2}}},
            self.temp.name,
            [{"vram": 16 << 30, "index": 0, "label": "fixture"}],
            "unused",
            self.temp.name,
            console_managed=True,
        )
        b = r.backends["demo"]
        b.proc = Mock()
        b.proc.poll.return_value = None
        b.state, b.port, b.loaded_at = "ready", backend.server_port, time.time()
        handler = type(
            "Handler",
            (rr.Handler,),
            dict(
                router=r,
                api_key="test",
                console_enabled=True,
                models_admin_key=None,
                models_admin_enabled=False,
            ),
        )
        api = serve(rr.Server, handler)
        self.web = console.start(r, api, handler, 0, simulated=True, read=lambda _: {})
        self.addCleanup(self.web.server_close)
        self.addCleanup(self.web.shutdown)

    def post(self, route, body):
        c = http.client.HTTPConnection("127.0.0.1", self.web.server_port, timeout=4)
        try:
            c.request(
                "POST",
                "/ruby/v1/" + route,
                json.dumps(body),
                {
                    "Content-Type": "application/json",
                    "Origin": "http://127.0.0.1:%s" % self.web.server_port,
                    "Authorization": "Bearer test",
                },
            )
            res = c.getresponse()
            return res.status, res.read()
        finally:
            c.close()

    def ticket(self):
        code, body = self.post("turn", {})
        self.assertEqual(code, 200, body)
        return json.loads(body)["ticket"]

    def play(self, ticket, message):
        return self.post(
            "play",
            dict(
                model="demo",
                stream=True,
                ticket=ticket,
                messages=[
                    dict(role="user", content="first"),
                    dict(role="assistant", content="previous"),
                    dict(role="user", content=message),
                ],
            ),
        )

    def test_one_use_and_transcript(self):
        ticket = self.ticket()
        self.assertIn(b"[DONE]", self.play(ticket, "hello")[1])
        headers, record = self.seen[0]
        self.assertEqual(len(record["messages"]), 3)
        self.assertNotIn("ticket", record)
        self.assertNotIn("X-Ruby-Play", headers)
        self.assertNotIn(ticket, str(headers))
        self.assertEqual(self.play(ticket, "again")[0], 409)
        self.assertEqual(len(self.seen), 1)

    def test_stop_before_admission(self):
        ticket = self.ticket()
        self.assertEqual(self.post("stop", {"ticket": ticket})[0], 200)
        self.assertEqual(self.play(ticket, "never")[0], 409)
        self.assertFalse(self.seen)

    def stop_at(self, mode):
        ticket = self.ticket()
        result = []
        client = threading.Thread(target=lambda: result.append(self.play(ticket, mode)), daemon=True)
        client.start()
        try:
            self.assertTrue(self.entered.wait(3))
            self.assertEqual(self.post("stop", {"ticket": "0" * 64})[0], 409)
            self.assertIn(b"[DONE]", self.play(self.ticket(), "other")[1])
            self.assertEqual(self.post("stop", {"ticket": ticket})[0], 200)
            self.assertTrue(self.disconnected.wait(2))
            client.join(2)
            self.assertFalse(client.is_alive())
            self.assertTrue(result)
            self.assertNotIn(b"[DONE]", result[0][1])
            with self.router.cond:
                self.assertTrue(self.router.cond.wait_for(lambda: not self.router.ops.requests, timeout=2))
                self.assertEqual(self.router.backends["demo"].inflight, 0)
                self.assertEqual(
                    sorted(q["state"] for q in self.router.ops.recent), ["cancelled", "finished"]
                )
        finally:
            client.join(3)

    def test_stop_prefill(self):
        self.stop_at("prefill")

    def test_stop_decode(self):
        self.stop_at("stream")


if __name__ == "__main__":
    unittest.main()
