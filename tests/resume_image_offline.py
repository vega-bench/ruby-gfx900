"""Offline regression. Optional argument is a reviewed older tests directory."""
import contextlib
import io
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from unittest.mock import patch

here = Path(__file__).resolve().parent
tests = Path(sys.argv[1]) if len(sys.argv) > 1 else here


def simulate(mode):
    seen = set()
    def urlopen(req, timeout):
        if isinstance(req, str):
            return io.BytesIO(b'[{},{}]')
        body = json.loads(req.data)
        msgs = body["messages"]
        key = json.dumps(msgs)
        text = " ".join(re.findall(r"is (\w+-\d+)\.", key)) if isinstance(msgs[0]["content"], str) else ""
        n = 10001 + int(re.search(r"Ledger \d+-(\d+)", key)[1]) if text else 12000
        if len(msgs) > 1:
            n += 500
        cached = n - 1 if key in seen or len(msgs) > 1 else 0
        seen.add(key)
        if mode == "network":
            raise OSError("simulated disconnect")
        choice = {"message": {"content": "" if mode == "empty" else text or "picture"},
                  "finish_reason": "length" if mode == "partial" else "stop"}
        return io.BytesIO(json.dumps({"choices": [choice], "usage": {"prompt_tokens": n},
                                     "timings": {"cache_n": cached}}).encode())
    output = io.StringIO()
    args = ["resume_image.py", "0", str(here / "img"), "--lines", "60", "--seed", "234567"]
    if mode == "parallel":
        args += ["--workers", "2", "--pool", "4"]
    rc = 0
    with patch("urllib.request.urlopen", urlopen), patch.object(sys, "argv", args), contextlib.redirect_stdout(output):
        try:
            runpy.run_path(str(tests / "resume_image.py"), run_name="__main__")
        except SystemExit as exc:
            rc = exc.code
    return rc, output.getvalue()


# Exercise the actual shell verdict block with no server, timeout or GPU.
script = (tests / "full.sh").read_text()
start = script.index("    ", script.index("SLOTS=2 G9_CHAT_RESUME_MB=8192"))
block = script[start:script.index("  else res I.resimg.start", start)]


def accepted(text, rc):
    shell = '''
    T=$1; OUT=$2; PORT=0; failed=0; passed=0
    timeout() { printf '%s' "$transcript"; return "$status"; }
    res() { if [[ $2 == PASS ]]; then passed=1; else failed=1; fi; }
    transcript=$3; status=$4
    ''' + block + '''
    (( passed && !failed ))
    '''
    import tempfile
    with tempfile.TemporaryDirectory() as out:
        return subprocess.run(["bash", "-c", shell, "fixture", str(tests), out, text, str(rc)],
                              capture_output=True).returncode == 0


rc, good = simulate("valid")
assert rc == 0 and accepted(good, 0), good
partial = good.splitlines(True)[0]
network_rc, msg = simulate("network")
assert "FAIL I.resimg.requests" in msg
print("disconnect rc", network_rc, "partial timeout accepted", accepted(partial, 124), flush=True)
assert network_rc != 0 and not accepted(partial, 124)
for bad, status in [("", 0), (partial, 0), (good, 124), (good, 1), (good + partial, 0),
                    (good.replace("PASS", "FAIL", 1), 0), (good[:-1], 0), (good + "???\n", 0), (good.replace("all 4", "all 1"), 0)]:
    assert not accepted(bad, status)
for mode in ("empty", "partial"):
    assert simulate(mode)[0] != 0
assert simulate("parallel")[0] == 0
print("PASS image resume offline")
