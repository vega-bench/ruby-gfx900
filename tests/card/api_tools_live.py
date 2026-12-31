#!/usr/bin/env python3
"""api_tools_live.py --quant q4|q5 --tree DIR [--only NAMES] [--dry-run]: the API features and the ruby tools against a real server and model.

One warm server, two slots, MTP 4, an API key, every opt-in API feature on. What the CPU test server (tests/testbed) cannot show: real
text through the four APIs, streamed and not; cancelling while the card works; two chats that must not see each other's cache; tool
calls the model makes itself; the tools and the real Codex client on a live server. One card, through gpuq. No speed is judged.
--testbed BIN runs the same checks on the CPU test server with scripted replies: it tests this file, not the engine."""
import argparse, http.client, json, os, secrets, socket, subprocess, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import card

SWITCHES = {"G9_RESPONSES_STATE": 1, "G9_RESPONSES_COMPACT": 1, "G9_RESPONSES_WS": 1, "G9_STRICT_TOOLS": 1, "G9_TOOL_BATCH": 1}
CODEX = card.LLMS / "gfx906-engine/scratch/api81-clients"
SAY = "Reply with exactly these three words and nothing else: ruby works fine"
COUNT = "Count from 1 to 400, one number per line."
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}
ASK = "Call the forecast tool for Oslo, 3 days."
CALL = "<tool_call>\n<function=forecast>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
CHECKS = []


class NotRun(Exception):
    pass


def check(f):
    CHECKS.append((f.__name__.replace("_", "-"), f))
    return f


def need(ok, why):
    if not ok:
        raise AssertionError(why)


class Ctx:
    def __init__(self, s, key, tree, out, model, testbed):
        self.s, self.key, self.tree, self.out, self.model, self.testbed = s, key, tree, out, model, testbed

    def call(self, path, body=None, key=None, timeout=240):
        """(status, text)"""
        h = {"Content-Type": "application/json", "Authorization": "Bearer " + (self.key if key is None else key)}
        r = urllib.request.Request("http://127.0.0.1:%d%s" % (self.s.port, path), None if body is None else json.dumps(body).encode(), h)
        try:
            with card.OPEN.open(r, timeout=timeout) as x:
                return x.status, x.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")

    def ok(self, path, body=None):
        st, t = self.call(path, body)
        need(st == 200, "%s: HTTP %d %s" % (path, st, t[:200]))
        return t

    def tool(self, *args, timeout=300):
        env = {**os.environ, "RUBY_API_KEY": self.key, "HOME": str(self.out / "home"), "XDG_CONFIG_HOME": "", "RUBY_URL": "http://127.0.0.1:%d" % self.s.port}
        p = subprocess.run([sys.executable, "-B", str(self.tree / "scripts/ruby.py"), *map(str, args)], env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
        need(p.returncode == 0, "ruby %s: exit %d, %s" % (args[0], p.returncode, (p.stderr or p.stdout)[-300:]))
        need(self.key not in p.stdout + p.stderr, "ruby %s printed the API key" % args[0])
        return p.stdout


def shapes(prompt, n, model="ruby", tool=False):
    """the same request for the four APIs: name -> (path, streaming path, body, text of a reply, text of a stream event)"""
    off = {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0}
    chat = {"model": model, "max_tokens": n, "messages": [{"role": "user", "content": prompt}], **off}
    resp = {"model": model, "max_output_tokens": n, "input": prompt, "store": False, **off}
    gem = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": n, "temperature": 0, "thinkingConfig": {"thinkingBudget": 0}}}
    mess = dict(chat)
    if tool:
        d = "The weather forecast for a city"
        chat = dict(chat, tools=[{"type": "function", "function": {"name": "forecast", "description": d, "parameters": SCHEMA}}])
        mess = dict(mess, tools=[{"name": "forecast", "description": d, "input_schema": SCHEMA}])
        resp = dict(resp, tools=[{"type": "function", "name": "forecast", "description": d, "parameters": SCHEMA}])
        gem = dict(gem, tools=[{"functionDeclarations": [{"name": "forecast", "description": d, "parameters": SCHEMA}]}])
    parts = lambda r: [p for c in r.get("candidates") or [] for p in c.get("content", {}).get("parts") or []]
    gt = lambda r: "".join(p.get("text", "") for p in parts(r) if not p.get("thought"))
    return {
        "chat": ("/v1/chat/completions",) * 2 + (chat, lambda r: r["choices"][0]["message"].get("content") or "",
                 lambda e: ((e.get("choices") or [{}])[0].get("delta") or {}).get("content") or "",
                 lambda r: [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in r["choices"][0]["message"].get("tool_calls") or []]),
        "messages": ("/v1/messages",) * 2 + (mess, lambda r: "".join(b.get("text", "") for b in r["content"]),
                     lambda e: e["delta"].get("text", "") if e.get("type") == "content_block_delta" else "",
                     lambda r: [(b["name"], b["input"]) for b in r["content"] if b["type"] == "tool_use"]),
        "responses": ("/v1/responses",) * 2 + (resp, lambda r: "".join(c.get("text", "") for i in r["output"] if i["type"] == "message" for c in i["content"]),
                      lambda e: e["delta"] if e.get("type") == "response.output_text.delta" else "",
                      lambda r: [(i["name"], json.loads(i["arguments"])) for i in r["output"] if i["type"] == "function_call"]),
        "gemini": ("/v1beta/models/%s:generateContent" % model, "/v1beta/models/%s:streamGenerateContent?alt=sse" % model, gem, gt, gt,
                   lambda r: [(p["functionCall"]["name"], p["functionCall"]["args"]) for p in parts(r) if "functionCall" in p])}


def stream(c, path, body, stop_after=None):
    """the events of a streamed reply; with stop_after the connection is dropped after so many"""
    conn = http.client.HTTPConnection("127.0.0.1", c.s.port, timeout=240)
    b = body if path.startswith("/v1beta") else dict(body, stream=True)
    conn.request("POST", path, json.dumps(b), {"Content-Type": "application/json", "Authorization": "Bearer " + c.key})
    r, got = conn.getresponse(), []
    need(r.status == 200, "%s: HTTP %d" % (path, r.status))
    for line in r:
        if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
            got.append(json.loads(line[6:]))
            if stop_after and len(got) >= stop_after:
                conn.sock and conn.sock.shutdown(socket.SHUT_RDWR)
                break
    r.close()
    conn.close()
    return got


def slots(c):
    return [x["is_processing"] for x in json.loads(c.ok("/slots"))]


@check
def auth(c):
    for name, (path, _, body, *_rest) in shapes(SAY, 16).items():
        for key in ("wrong", ""):
            st, _t = c.call(path, body, key)
            need(st == 401, "%s with %s key: HTTP %d" % (name, "a wrong" if key else "no", st))
    c.ok("/v1/models")


@check
def four_apis(c):
    texts = {}
    for name, (path, spath, body, text, event, _calls) in shapes(SAY, 32).items():
        whole = text(json.loads(c.ok(path, body)))
        streamed = "".join(event(e) for e in stream(c, spath, body))
        need(whole == streamed, "%s: streamed %r, whole %r" % (name, streamed[:80], whole[:80]))
        texts[name] = whole.strip()
    need(len(set(texts.values())) == 1 and "ruby works fine" in texts["chat"].lower(), "the APIs disagree: %r" % texts)


@check
def tool_calls(c):
    for name, (path, _s, body, _t, _e, calls) in shapes(ASK, 200, tool=True).items():
        got = calls(json.loads(c.ok(path, body)))
        need(got == [("forecast", {"city": "Oslo", "days": 3})], "%s: %r" % (name, got))


@check
def strict_tools(c):
    st = dict(SCHEMA, additionalProperties=False)
    for name, (path, spath, body, _t, _e, calls) in shapes(ASK, 200, tool=True).items():
        if name not in ("chat", "responses"):
            continue
        t = body["tools"][0]
        t = {**t, "function": {**t["function"], "strict": True, "parameters": st}} if name == "chat" else {**t, "strict": True, "parameters": st}
        got = calls(json.loads(c.ok(path, dict(body, tools=[t]))))
        need(got == [("forecast", {"city": "Oslo", "days": 3})], "%s: %r" % (name, got))
    need("strict is not enforced" not in c.s.text(), "the server did not enforce strict")


@check
def parallel_calls(c):
    """two calls in one reply when allowed, both together with G9_TOOL_BATCH; one when parallel_tool_calls is false"""
    ask = "Call the forecast tool twice in this reply, both calls at once: Oslo for 3 days and Bergen for 2 days."
    both = [("forecast", {"city": "Oslo", "days": 3}), ("forecast", {"city": "Bergen", "days": 2})]
    for name, (path, spath, body, _t, _e, calls) in shapes(ask, 400, tool=True).items():
        if name not in ("chat", "responses"):
            continue
        got = calls(json.loads(c.ok(path, dict(body, parallel_tool_calls=True))))
        need(got == both, "%s, allowed: %r" % (name, got))
        got = calls(json.loads(c.ok(path, dict(body, parallel_tool_calls=False))))
        need(got == both[:1], "%s, not allowed: %r" % (name, got))
        if name == "chat":
            seen = [t["index"] for e in stream(c, spath, dict(body, parallel_tool_calls=True)) for t in ((e.get("choices") or [{}])[0].get("delta") or {}).get("tool_calls") or []]
            need(sorted(set(seen)) == [0, 1], "streamed: %r" % seen)


@check
def schema_with_tools(c):
    """a schema for the answer beside tools: the model still calls the tool when asked to, and otherwise answers in the form"""
    tools = [{"type": "function", "function": {"name": "forecast", "description": "Weather forecast for a city", "parameters": SCHEMA}}]
    rf = {"type": "json_schema", "json_schema": {"name": "sum", "schema": {"type": "object", "properties": {"sum": {"type": "integer"}}, "required": ["sum"], "additionalProperties": False}}}
    for ask, call in ((ASK, True), ("What is 17 + 25?", False)):
        if c.testbed: raise NotRun("schema beside tools (tests/testbed/suite.py covers it)")
        st, t = c.call("/v1/chat/completions", {"messages": [{"role": "user", "content": ask}], "tools": tools, "response_format": rf, "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}})
        need(st == 200, "HTTP %d %s" % (st, t[:200])); m = json.loads(t)["choices"][0]["message"]
        if call: need([x["function"]["name"] for x in m.get("tool_calls") or []] == ["forecast"], "no call: %r" % m)
        else: need(json.loads(m["content"]) == {"sum": 42}, "answer: %r" % m["content"])


@check
def draft_timings(c):
    r = json.loads(c.ok("/v1/chat/completions", shapes(COUNT, 200)["chat"][2]))
    d = r["timings"].get("draft")
    need(d and any(isinstance(v, dict) and v.get("accepted", 0) > 0 for v in d.values()), "timings.draft: %r" % d)


@check
def cancelling(c):
    for name, (_p, spath, body, _t, event, _c) in shapes(COUNT, 1500).items():
        with ThreadPoolExecutor(1) as pool:         # the other slot must not notice
            p, _s, b, text, *_x = shapes(SAY, 32)["chat"]
            other = pool.submit(lambda: text(json.loads(c.ok(p, b))))
            got = stream(c, spath, body, 12)
            t0 = time.time()
            need("ruby works fine" in other.result().lower(), name + ": the other chat's reply changed")
        need(got, name + ": nothing was streamed")
        while any(slots(c)):
            need(time.time() - t0 < 15, name + ": the slot still works 15 s after the client left")
            time.sleep(0.05)


@check
def cache_isolation(c):
    pad = " ".join("Item %d is stored on shelf %d." % (i, i * 7 % 31) for i in range(150))
    def turn(msgs):
        r = json.loads(c.ok("/v1/chat/completions", {"model": "ruby", "max_tokens": 40, "temperature": 0, "messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}))
        return r["choices"][0]["message"]["content"], (r.get("timings") or {}).get("cache_n", 0)      # usage names them only with X-Ruby-Session
    words = ("heron", "walnut")
    def chat(word):
        m = [{"role": "user", "content": "%s The code word of this chat is %s. Reply with OK." % (pad, word)}]
        m.append({"role": "assistant", "content": turn(m)[0]})
        m.append({"role": "user", "content": "What is the code word of this chat? One word."})
        return turn(m)
    for rnd in range(3):
        with ThreadPoolExecutor(2) as pool:
            for w, (text, cached) in zip(words, pool.map(chat, words)):
                other = words[words[0] == w]
                need(w in text.lower() and other not in text.lower(), "round %d: %s's chat said %r" % (rnd, w, text))
                need(cached > 0 or c.testbed, "round %d: the second turn read nothing from the cache" % rnd)
    text, _n = turn([{"role": "user", "content": pad + " What is the code word of this chat? If none was given, say NONE."}])
    need(not any(w in text.lower() for w in words), "a new chat knows an old one's word: %r" % text)


@check
def smoke_modules(c):
    names = ["codex"] + sorted(p.name[6:-9] for p in (c.tree / "tests").glob("api81_*_smoke.py"))
    ws = c.tree / "build/bin/g9-responses-ws-test"
    skipped = []
    if "ws" in names and not ws.is_file():
        names.remove("ws")
        skipped = ["ws (no %s)" % ws.name]
    if "compact" in names and "G9_RESPONSES_COMPACT=1 has no effect" in c.s.text():
        names.remove("compact")
        skipped.append("compact (this build has no OpenSSL)")
    bad = []
    for n in names:
        p = subprocess.run([sys.executable, "-B", str(c.tree / "tests/api81_smoke.py"), "--features", n, str(c.s.port)], env={**os.environ, "RUBY_API_KEY": c.key},
                           capture_output=True, text=True, timeout=300)
        if p.returncode:
            bad.append("%s: %s" % (n, (p.stderr or p.stdout).strip()[-300:]))
    need(not bad, "; ".join(bad))
    if skipped:
        raise NotRun("smoke module " + ", ".join(skipped))


@check
def ruby_tools(c):
    (c.out / "home").mkdir(exist_ok=True)
    json.loads(c.tool("doctor", "--server-only", "--json"))
    c.tool("bench", "--runs", 1, "--tokens", 100, "--yes")
    c.tool("inspect", c.model, "--vram", 32)
    f = c.out / "talk.json"
    f.write_text(json.dumps({"model": "ruby", "max_tokens": 16, "messages": [{"role": "user", "content": SAY}]}))
    c.tool("transcript", "save", "card", f)
    need("card" in c.tool("transcript", "list"), "transcript list does not show what was saved")
    c.tool("transcript", "restore", "card", "--yes")


@check
def real_codex(c):
    exe = CODEX / "npm/codex/vendor/x86_64-unknown-linux-musl/bin/codex"
    if c.testbed or not exe.is_file():
        raise NotRun("the Codex client" + (" (tests/testbed/clients.sh covers it on the test server)" if c.testbed else ": not in %s" % CODEX))
    home = c.out / "codex"
    (home / "work").mkdir(parents=True)
    c.tool("client", "codex", "--path", home / "config.toml", "--yes")
    def codex(*args):
        cmd = ["docker", "run", "--rm", "--pull=never", "--network=host", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "%d:%d" % (os.getuid(), os.getgid()),
               "--tmpfs", "/tmp:exec,mode=1777", "-v", "/usr:/usr:ro", "-v", "%s:/clients:ro" % CODEX, "-v", "%s:/h" % home, "-w", "/h/work", "-e", "HOME=/h", "-e", "CODEX_HOME=/h",
               "-e", "PATH=/usr/bin", "-e", "RUBY_API_KEY", "ubuntu:24.04", "/clients/" + str(exe.relative_to(CODEX)), "exec", "--skip-git-repo-check", "--json",
               "--dangerously-bypass-approvals-and-sandbox", *args]
        return subprocess.run(cmd, env={**os.environ, "RUBY_API_KEY": c.key}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=400)
    p = codex("Create a file named hello.txt that holds exactly the line: ruby works. Then read it back and stop.")
    (c.out / "codex.jsonl").write_text(p.stdout)
    f = home / "work/hello.txt"
    need(p.returncode == 0 and f.is_file() and f.read_text().strip() == "ruby works", "exit %d, hello.txt %s; %s" % (
        p.returncode, repr(f.read_text()[:60]) if f.is_file() else "missing", p.stderr[-200:]))
    # an answer in a fixed form (--output-schema): Codex still has to use its shell to know the number
    (home / "work/notes.txt").write_text("alpha\nbeta\ngamma\ndelta\nepsilon\n")
    (home / "schema.json").write_text(json.dumps({"type": "object", "properties": {"file": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["file", "lines"], "additionalProperties": False}))
    p = codex("--output-schema", "/h/schema.json", "-o", "/h/answer.json", "How many lines does notes.txt have? Run wc -l notes.txt to find out.")
    (c.out / "codex-schema.jsonl").write_text(p.stdout)
    text = (home / "answer.json").read_text() if (home / "answer.json").is_file() else ""
    try: got = json.loads(text)
    except ValueError: got = None
    need(p.returncode == 0 and isinstance(got, dict) and sorted(got) == ["file", "lines"] and got["lines"] == 5 and "command_execution" in p.stdout, "--output-schema: exit %d, %r; %s" % (p.returncode, text[:120], p.stderr[-200:]))


class Testbed:
    """the CPU test server in place of card.Server, with the replies a model would give"""
    def __init__(self, a, out, key_file):
        with socket.socket() as x, socket.socket() as y:
            x.bind(("127.0.0.1", 0)), y.bind(("127.0.0.1", 0))
            self.port, self.control = x.getsockname()[1], y.getsockname()[1]
        self.log = out / "testbed.log"
        self.f = open(self.log, "wb")
        self.p = subprocess.Popen([a.testbed, str(card.MODEL[a.quant]), "--control-port", str(self.control), "--port", str(self.port), "--slots", "2", "--ctx", "32768",
                                   "--mtp", "0", "--alias", "ruby", "--api-key-file", str(key_file)], env={**os.environ, **{k: str(v) for k, v in SWITCHES.items()}}, stdout=self.f, stderr=subprocess.STDOUT)

    def script(self, **x):
        r = urllib.request.Request("http://127.0.0.1:%d/script" % self.control, json.dumps({"times": 0, **x}).encode(), {"Content-Type": "application/json"})
        card.OPEN.open(r, timeout=5).read()

    def __enter__(self):
        for _ in range(200):
            try:
                card.OPEN.open("http://127.0.0.1:%d/health" % self.port, timeout=2).read()
                break
            except OSError:
                time.sleep(0.05)
        self.script(match=SAY, text="ruby works fine")
        self.script(match=ASK, text=CALL)
        self.script(match=COUNT, text="\n".join(map(str, range(1, 401))), delay_ms=5)
        self.script(match="say NONE", text="NONE")
        for w in ("heron", "walnut"):
            self.script(match="The code word of this chat is " + w, text=w)
        return self

    def __exit__(self, *_):
        self.p.terminate()
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.f.close()

    def text(self):
        return self.log.read_text(errors="replace")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", choices=("q4", "q5"), default="q4")
    ap.add_argument("--only", help="names, with commas: " + ", ".join(n for n, _ in CHECKS))
    ap.add_argument("--testbed", help="the CPU test server's binary")
    ap.add_argument("--break", dest="broken", help=argparse.SUPPRESS)      # selftest: change what the server says
    card.add_args(ap)
    a = ap.parse_args()
    only = a.only.split(",") if a.only else [n for n, _ in CHECKS]
    if set(only) - {n for n, _ in CHECKS}:
        ap.error("no such check")
    build = None if a.testbed else card.Build(a, ["g9-server"])
    tree = (a.tree or card.HERE.parent.parent).resolve()
    if not (tree / "tests/api81_smoke.py").is_file() or not (tree / "scripts/ruby.py").is_file():
        sys.exit("%s has no API tests or no ruby tools: use private/post222-api or later" % tree)
    ident = {"testbed": a.testbed, "sha256": card.sha256(a.testbed)} if a.testbed else build.identity()
    print("%s: %s\n%s" % (a.quant, ", ".join(only), ident))
    if a.dry_run:
        return 0
    if not a.testbed:
        card.one_card(a)
    out = card.new_out("api-tools-%s" % a.quant)
    key, kf = secrets.token_hex(24), out / "key"
    kf.touch(0o600)
    kf.write_text(key)
    bad, open_, notes = [], [], []
    try:
        srv = Testbed(a, out, kf) if a.testbed else card.Server(build, out, "server", card.MODEL[a.quant], ["--ctx", 65536, "--slots", 2, "--mtp", 4, "--mtp-file", card.HEAD, "--alias", "ruby",
                                                                "--api-key-file", kf], {"G9_TUNE": "", **SWITCHES}, observe=False, key=key)
        with srv as s:
            c = Ctx(s, key, tree, out, card.MODEL[a.quant], bool(a.testbed))
            if a.broken:
                s.script(match=a.broken, text="heron walnut", times=1000)
            for name, f in CHECKS:
                if name not in only:
                    open_.append(name)
                    continue
                t = time.time()
                try:
                    f(c)
                    notes.append("%s: ok, %.0f s" % (name, time.time() - t))
                except NotRun as e:
                    open_.append(str(e))
                except (AssertionError, OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, subprocess.TimeoutExpired, http.client.HTTPException) as e:
                    bad.append("%s: %s: %s" % (name, type(e).__name__, str(e).replace(key, "KEY")))
                if s.p.poll() is not None:
                    raise card.Stall("the server ended during " + name)
            if key in s.text():
                bad.append("the API key is in the server's log")
            if m := card.BAD_LOG.search(s.text()):
                bad.append("the server log says %r" % m[0])
    except card.Stall as e:
        bad.append(str(e))
    finally:
        kf.unlink()
    return card.finish(out, bad, open_, notes, {"quant": a.quant, "build": ident})


if __name__ == "__main__":
    sys.exit(main())
