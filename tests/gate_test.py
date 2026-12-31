"""The release checks themselves: a crashed, cut-off or incomplete run must never count as a pass. CPU only, no model."""
from contextlib import redirect_stdout
import http.server
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


class Producers(unittest.TestCase):
    def verdict(self, script):
        with tempfile.TemporaryDirectory() as out:
            # finish() lists containers: a stand-in keeps this test off the docker daemon
            run = subprocess.run(["bash", "-c", 'docker() { :; }; OUT=$1; T=$1; . "$2"; checks X.end "$OUT/x.txt" "" bash -c "$3"; res X.later PASS ok; finish',
                                  "_", out, str(ROOT / "tests/lib.sh"), script], capture_output=True, text=True, timeout=30)
            return run.returncode, run.stdout

    def test_a_complete_run_passes(self):
        code, text = self.verdict("echo note; echo 'PASS X.a fine'; echo 'PASS X.b fine'")
        self.assertEqual(code, 0, text)
        self.assertIn("GATE PASS", text)
        self.assertEqual(text.count("PASS   X."), 3, text)

    def test_a_run_that_did_not_end_fails(self):
        for script, why in (("echo 'PASS X.a fine'; exit 124", "exit 124"), ("echo 'PASS X.a fine'; exit 1", "exit 1"),
                            ("echo 'PASS X.a fine'; kill -9 $$", "exit 137"), ("true", "no results"), ("exit 3", "no results"),
                            ("echo 'FAIL X.a bad'; exit 124", "exit 124")):
            with self.subTest(script=script):
                code, text = self.verdict(script)
                self.assertNotEqual(code, 0, text)
                self.assertIn("GATE FAIL", text)
                self.assertIn("FAIL   X.end: ", text)
                self.assertIn(why, text)

    def test_a_reported_failure_is_counted_once(self):
        code, text = self.verdict("echo 'FAIL X.a bad'; exit 1")
        self.assertNotEqual(code, 0)
        self.assertIn("GATE FAIL: 1 failed", text)

    def test_no_result_is_read_through_a_pipe(self):
        for name in ("release.sh", "full.sh", "split.sh"):
            text = (ROOT / "tests" / name).read_text().replace("\\\n", " ")
            self.assertNotRegex(text, r"\|\s*while read -r st", name)


class ToolsMerge(unittest.TestCase):
    def setUp(self):
        run = subprocess.run([sys.executable, "-I", str(ROOT / "tests/tools.py"), "0", os.devnull, "--list"], capture_output=True, text=True, check=True)
        fields = ("kind", "case", "temp", "seed", "think", "stream")
        self.rows = [dict(zip(fields, k), probs=[]) for k in json.loads(run.stdout)]

    def merge(self, *parts, prev="0"):
        with tempfile.TemporaryDirectory() as d:
            names = []
            for i, rows in enumerate(parts):
                names.append(os.path.join(d, "%d.json" % i))
                Path(names[-1]).write_text(json.dumps(rows))
            return subprocess.run([sys.executable, "-I", str(ROOT / "tests/tools_merge.py"), "D.x", ",".join(names), prev],
                                  capture_output=True, text=True).stdout

    def test_every_case_once(self):
        self.assertEqual(len(self.rows), 286)
        self.assertTrue(self.merge(self.rows[::2], self.rows[1::2]).startswith("PASS D.x 286 of 286"))

    def test_missing_extra_and_repeated(self):
        same = [dict(self.rows[0], kind="same")] * 4
        for rows, word in ((self.rows[2:], "2 missing"), (self.rows[2:] + same, "2 missing"), (self.rows + self.rows[:1], "1 run twice"),
                           (self.rows[1:] + self.rows[1:2], "1 missing"), (self.rows + [dict(self.rows[0], case="other")], "1 unknown")):
            text = self.merge(rows)
            self.assertTrue(text.startswith("FAIL"), text)
            self.assertIn(word, text)

    def test_more_failures_than_before(self):
        rows = [dict(r, probs=["x"]) if i < 3 else r for i, r in enumerate(self.rows)]
        self.assertTrue(self.merge(rows, prev="3").startswith("PASS"))
        self.assertTrue(self.merge(rows, prev="2").startswith("FAIL"))


class Agent(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    main, fault = 0, None

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if self.path == "/tokenize":
            return self.wfile.write(json.dumps({"tokens": list(body["content"].encode())}).encode())
        if self.path == "/detokenize":
            return self.wfile.write(json.dumps({"content": bytes(body["tokens"]).decode()}).encode())
        text, n = "abcdefghij" * 12, 120
        if body["messages"][0]["content"].startswith("You are a coding"):
            type(self).main += 1
            solo = self.main > 1
            if solo and self.fault == "cut":
                n = 30
            if solo and self.fault == "short":   # ends properly, but holds less than the shared reply did
                text, n = text[:30], 30
            if solo and self.fault == "longer":
                text, n = text + "and more", 128
        for i in range(n):
            self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": text[i]}}]}) + "\n\n").encode())
            time.sleep(0.004)   # the bench measures gaps between pieces
        if not (n < len(text)):
            self.wfile.write(b"data: [DONE]\n\n")


class AgentSlots(unittest.TestCase):
    def run_bench(self, fault):
        Agent.main, Agent.fault = 0, fault
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Agent)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.txt").write_text("text to read " * 2000)
            return subprocess.run([sys.executable, "-I", str(ROOT / "bench/agent_slots.py"), "http://127.0.0.1:%d" % server.server_port, "--doc", d,
                                   "--main", "100", "--sub", "100", "--turns", "1", "--main-max", "400"], capture_output=True, text=True, timeout=60)

    def test_solo_must_be_complete_and_hold_the_shared_reply(self):
        for fault, ok in ((None, True), ("longer", True), ("cut", False), ("short", False)):
            with self.subTest(fault=fault):
                run = self.run_bench(fault)
                self.assertEqual(run.returncode == 0, ok, run.stdout + run.stderr)
                self.assertEqual("AGENT PASS" in run.stdout, ok, run.stdout + run.stderr)


class Bench6(unittest.TestCase):
    def digest(self, call_id, argument):
        reply = {"choices": [{"message": {"content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "f", "arguments": argument}}]}}],
                 "timings": {"predicted_per_second": 1, "predicted_n": 1}}
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "o.json")
            with patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(json.dumps(reply).encode())), \
                    patch.object(sys, "argv", ["bench6.py", "http://unused", "x", out]), redirect_stdout(io.StringIO()):
                runpy.run_path(str(ROOT / "bench/bench6.py"))
            row = json.loads(Path(out).read_text())["tool#2"]
            return row["sha"], row["reply"]

    def test_made_up_ids_do_not_change_the_reply(self):
        a, b, c = self.digest("call_1", "{}"), self.digest("call_2", "{}"), self.digest("call_1", '{"x": 1}')
        self.assertNotEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertNotEqual(a[1], c[1])


class ImageContext(unittest.TestCase):
    def test_python_caches_stay_out_of_the_image(self):
        """2.2.4: "!scripts/ruby_kit" came after "**/__pycache__", so a tree the tests had run in put its caches in the image."""
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".dockerignore")) as f:
            rules = [x.strip() for x in f if x.strip() and not x.startswith("#")]
        self.assertGreater(rules.index("**/__pycache__"), max(i for i, x in enumerate(rules) if x.startswith("!")))


class Vision(unittest.TestCase):
    def lines(self, text):
        reply = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
        with tempfile.TemporaryDirectory() as d:
            log = io.StringIO()
            with patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(reply)), redirect_stdout(log), \
                    patch.object(sys, "argv", ["vision.py", "0", os.path.join(d, "o.json"), str(ROOT / "tests/img")]):
                runpy.run_path(str(ROOT / "tests/vision.py"))
            return log.getvalue()

    def test_every_picture_case_reports_its_result(self):   # full.sh takes a log without results for a crash
        good, bad = self.lines("A red circle."), self.lines("")
        self.assertEqual((good.count("PASS E."), good.count("FAIL")), (4, 0), good)
        self.assertEqual((bad.count("PASS"), bad.count("FAIL E.")), (0, 4), bad)


if __name__ == "__main__":
    unittest.main()
