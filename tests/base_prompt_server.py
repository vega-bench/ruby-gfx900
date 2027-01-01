#!/usr/bin/env python3
"""Base prompts (--base-cache) on a running card: a new chat with a known system prompt reads only its own words.

  tests/base_prompt_server.py SERVER_BINARY MODEL.gguf [server options ...]        (standard library only; about 2 minutes)

Starts the server four times on --port 18099 with a new directory for the files. The system prompt is made from this repository's
docs (about 3,000 tokens; BASE_CHARS=38000 in the environment: 11,800, for the times). Greedy replies; "same reply" means the same
text and exactly the same logprobs, the chosen token's and the five likeliest ones' at every step. Checked:
  counter-check   without --base-cache the second chat is read whole, after other clients had both slots
  ram             with it, only the chat's own words are read, and the reply is the one of the counter-check
  changed         one other word early in the system prompt: read from the start, not taken from the kept one
  disk            after a restart the first chat comes from the file, same reply
  damaged         a damaged file is not used: read whole, same reply
"""
import glob, json, os, pathlib, re, shutil, subprocess, sys, tempfile, time, urllib.request

PORT = 18099
ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = "\n".join((ROOT / "docs" / f).read_text() for f in ("troubleshooting.md", "faq.md", "clients.md"))
CHARS = int(os.environ.get("BASE_CHARS", 10000))
BASE = "You are a helpful assistant for this software. Answer in one short sentence.\n\n" + DOC[:CHARS]
OTHER = ["You sort words. " + " ".join(f"{w}{i}" for i in range(min(200, CHARS // 20))) for w in ("ash", "elm", "oak", "fir")]
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
fails = 0


def check(ok, what):
    global fails
    print("PASS" if ok else "FAIL", what, flush=True)
    fails += not ok


class Server:
    def __init__(self, args, log):
        self.log = open(log, "w+")
        self.p = subprocess.Popen(args, stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
                break
            except OSError:
                if self.p.poll() is not None or time.time() - t0 > 300:
                    raise SystemExit("the server did not start:\n" + "\n".join(open(log).read().splitlines()[-15:]))
                time.sleep(0.3)

    def lines(self):
        self.log.flush()
        return open(self.log.name).read()

    def ask(self, system, user, n=40):
        """reply and its logprobs, seconds to its first token, tokens of the prompt, tokens reused"""
        body = {"model": "x", "stream": True, "temperature": 0, "max_tokens": n, "tools": TOOLS, "logprobs": True, "top_logprobs": 5,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        seen = len(re.findall(r": prompt \d+ \(\d+ reused", self.lines()))
        t0, first, out, probs = time.time(), None, [], []
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                for c in json.loads(line[6:]).get("choices", []):
                    probs += (c.get("logprobs") or {}).get("content") or []
                    d = {k: v for k, v in c["delta"].items() if k != "role" and v}
                    if d and first is None:
                        first = time.time() - t0
                    if d:
                        out.append(json.dumps([d.get("content"), d.get("reasoning_content")]))
        m = re.findall(r": prompt (\d+) \((\d+) reused", self.lines())[seen]
        text = "".join(x or "" for o in out for x in json.loads(o))
        return (text, probs), first or time.time() - t0, int(m[0]), int(m[1])

    def crowd(self):   # other clients take every slot, twice
        for o in OTHER:
            self.ask(o, "Sort them.", 4)

    def stop(self):
        self.p.terminate()
        self.p.wait(60)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    tmp = tempfile.mkdtemp(prefix="g9-base-")
    plain = sys.argv[1:] + ["--port", str(PORT), "--slots", "2", "--sys-checkpoint"]
    kept = plain + ["--base-cache", "2048", "--base-dir", tmp + "/base"]
    q1, q2 = "Which port does the server use?", "How do I keep chats warm?"
    s = None
    try:
        s = Server(plain, tmp + "/plain.log")
        s.ask(BASE, q1)
        s.crowd()
        want, t_cold, n, used = s.ask(BASE, q2)
        print(f"     read whole: {n} tokens, first token after {t_cold:.2f} s")
        check(used < 100, f"counter-check: without --base-cache the prompt is read again ({used} reused)")
        s.stop()

        s = Server(kept, tmp + "/kept.log")
        s.ask(BASE, q1)
        s.crowd()
        got, t, n, used = s.ask(BASE, q2)
        print(f"     from RAM: {n - used} tokens read, first token after {t:.2f} s")
        check(n - used < 100 and "host RAM, a base prompt" in s.lines(), "ram: only the chat's own words are read")
        check(got == want and len(want[0]) > 10 and len(want[1]) > 5, "ram: same reply as read whole")
        _, _, n, used = s.ask(BASE.replace("one short sentence", "two short sentences"), q2)
        check(used < 100, f"changed: another system prompt is read ({used} of {n} reused)")
        s.stop()

        s = Server(kept, tmp + "/disk.log")
        got, t, n, used = s.ask(BASE, q2)
        print(f"     from the disk: {n - used} tokens read, first token after {t:.2f} s")
        check(n - used < 100 and "the disk, a base prompt" in s.lines(), "disk: found after a restart")
        check(got == want, "disk: same reply")
        s.stop()

        for f in glob.glob(tmp + "/base/*.base"):
            with open(f, "r+b") as h:
                h.seek(-1000, 2)
                b = h.read(1)
                h.seek(-1000, 2)
                h.write(bytes([b[0] ^ 1]))
        s = Server(kept, tmp + "/bad.log")
        got, _, n, used = s.ask(BASE, q2)
        check(used < 100 and "damaged" in s.lines() and got == want, "damaged: the file is not used, same reply")
    finally:
        if s and s.p.poll() is None:
            s.stop()
        shutil.rmtree(tmp)
    print(f"SERVER-FAILS={fails}")
    sys.exit(fails != 0)


main()
