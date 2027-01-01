"""Small faults of the command-line tools found in a read of 2.2.4. No GPU and no model."""
import hashlib
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ruby
from profile224_test import gguf, model_file


class KitFixes(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = self.dir / "fixture.gguf"
        model_file(self.model)

    def cli(self, *args):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "ruby.py"), *map(str, args), "--models-dir", self.dir],
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def entry(self, name):
        return json.loads((self.dir / "ruby-models.json").read_text())["models"][name]

    def test_doctor_fix_drops_both_names_of_a_missing_head(self):
        head = self.dir / "mtp-chosen.gguf"
        gguf(head, {"general.architecture": "qwen35", "qwen35.embedding_length": 32}, ["blk.2.nextn.eh_proj.weight"])
        self.assertEqual(self.cli("library", "register", self.model, "--name", "custom", "--mtp-head", head)[0], 0)
        self.assertEqual(self.entry("custom").get("mtp_file"), head.name)
        head.unlink()
        self.cli("doctor", "--vram", "32", "--url", "http://127.0.0.1:9", "--fix", "--yes")
        e = self.entry("custom")
        self.assertFalse(e.get("mtp_head") or e.get("mtp_file"))
        self.assertNotIn("--mtp-file", ruby.server_args(e, str(self.dir))[0])

    def test_profile_import_keeps_the_numbers_it_checked(self):
        for settings in ({"ctx": "8192", "slots": 1}, {"ctx": 8192, "slots": "2"}, {"ctx": 8192.0, "slots": 2.0}):
            settings = dict({"kv": "f16", "mtp": 0, "split": False}, **settings)
            profile = self.dir / "p.json"
            profile.write_text(json.dumps({"ruby_profile": 1, "settings": settings, "model": {
                "file": self.model.name, "arch": "qwen35", "size_bytes": self.model.stat().st_size}}))
            code, out = self.cli("profile", "import", profile, "--name", "p", "--yes", "--vram", "32")
            self.assertEqual(code, 0, out)
            e = self.entry("p")
            self.assertEqual((type(e["ctx"]), e["ctx"], type(e["slots"])), (int, 8192, int))
            (self.dir / "ruby-models.json").unlink()

    def test_add_and_vram_say_what_they_want(self):
        for args, word in ((("add", "mine", self.model.name, "--env", "G9_KV_HOST"), "NAME=VALUE"),
                           (("list", "--vram", "abc"), "--vram")):
            code, out = self.cli(*args)
            self.assertNotEqual(code, 0)
            self.assertNotIn("Traceback", out)
            self.assertIn(word, out)

    def test_download_does_not_pause_once_the_file_is_whole(self):
        data, drops = os.urandom(4096), [0]

        class Files(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                start = int(self.headers["Range"][6:-1]) if self.headers.get("Range") else 0
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                if drops[0]:
                    drops[0] -= 1
                    self.wfile.write(data[start:start + 512])
                    self.wfile.flush()
                    self.connection.close()
                    return
                self.wfile.write(data[start:])

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Files)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        f = {"repo": "a/b", "revision": "main", "path": "x.gguf", "name": "x.gguf", "size": len(data),
             "sha256": hashlib.sha256(data).hexdigest()}
        for dropped, pauses in ((0, []), (2, [2, 4])):
            drops[0], slept = dropped, []
            with patch.dict(os.environ, {"RUBY_HF_ENDPOINT": "http://127.0.0.1:%d" % srv.server_port}), \
                    patch.object(ruby.time, "sleep", slept.append):
                ruby.download(f, str(self.dir / ("x%d.gguf" % dropped)), quiet=True)
            self.assertEqual(slept, pauses)


if __name__ == "__main__":
    unittest.main()
