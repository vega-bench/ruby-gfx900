# harness_unit.py: Ruby-Harness (harness) without a GPU or a real server. Unit checks (redaction, tool
# schemas, templates, --root) and runs against an in-process stub server for each server shape: a plain v1.1.8 Ruby,
# g9-server with /v1/diag and n_ctx, the ruby serve router with embeddings and reranking, an embed-only server, an
# Ollama-like server and Anthropic's Messages API; plus modules (tools, commands, the four hooks), prompt files, the
# config files, the project trust gate and @file attachments (documents, pictures, video frames, the vision
# check). Prints "PASS|FAIL A.harness.<check>".
#
# What runs: RH_CMD (a command, e.g. "/venv/bin/ruby-harness"), else a ruby-harness.pyz built here from the package.
import getpass, shutil, http.server, json, os, re, shlex, socket, socketserver, subprocess, sys, tempfile, threading
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "harness")
sys.path.insert(0, PKG)
from ruby_harness import core, issue, tools   # noqa: E402
sys.path.insert(0, HERE)
import attach_fixtures as fx   # noqa: E402
def chk(name, ok, info=""): print("%s A.harness.%s %s" % ("PASS" if ok else "FAIL", name, str(info)[:160].replace("\n", " | ")), flush=True)

def approval_checks():
    import io
    from contextlib import redirect_stdout
    from unittest.mock import Mock, patch

    for label, rewrite, allow in (("long", False, False), ("rewritten", True, True)):
        h = core.Harness({"url": "unused"})
        tools.register(h)
        command = "sample " + "word " * 90 + "end"
        effective = command + "\nsecond line\x1b" if rewrite else command
        if rewrite:
            h.on("before_tool", lambda *_: {"args": {"command": effective}})
        run = h.tools["run_command"]["fn"] = Mock(return_value="ok")
        output, prompts = io.StringIO(), []

        def answer(question):
            prompts.append((output.getvalue(), run.call_count))
            return allow

        call = {"function": {"name": "run_command", "arguments": json.dumps({"command": command})}}
        with redirect_stdout(output), patch.object(tools, "ask_yes", answer):
            result = h.run_tool(call)
        shown = len(prompts) == 1 and prompts[0][1] == 0 and json.dumps(effective) in prompts[0][0]
        honored = (result == "ok" and run.call_count == 1 and run.call_args.kwargs == {"command": effective}
                   if allow else result.startswith("denied:") and not run.called)
        yield label, shown and honored


approval = list(approval_checks())
for label, ok in approval:
    chk("approval." + label, ok)
if sys.argv[1:] == ["--approval-only"]:
    sys.exit(0 if all(ok for _, ok in approval) else 1)

work = tempfile.mkdtemp()
if os.environ.get("RH_CMD"): CMD = shlex.split(os.environ["RH_CMD"])
else:
    pyz = os.path.join(work, "ruby-harness.pyz")
    subprocess.run([sys.executable, os.path.join(PKG, "build_pyz.py"), pyz], check=True, capture_output=True)
    CMD = [sys.executable, "-I", pyz]

# ---- units
user, host = getpass.getuser(), socket.gethostname()
src = ("Authorization: Bearer sk-abcdef1234567890 and api_key=hunter2 \"api_key\": \"zzz\" HF_TOKEN=hf_abcdefghijk\n"
       "model /home/%s/models/q.gguf and %s/x and C:\\Users\\%s\\y\n" % (user, os.path.expanduser("~"), user) +
       "user %s on %s at 192.168.1.50:8080 or fe80::1ff:fe23:4567:890a; keep 127.0.0.1 ::1 0.0.0.0 12:30:45 v1.1.8 std::string\n" % (user, host))
out, counts = issue.redact(src)
leaks = [s for s in ("sk-abcdef", "hunter2", "zzz", "hf_abcdefghijk", "192.168.1.50", "fe80::1ff", "/home/" + user, "C:\\Users\\" + user) if s in out]
chk("redact.keys-paths-ips", not leaks, "leaked %s" % leaks if leaks else counts)
chk("redact.user-host", (len(user) < 3 or re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(user), out) is None) and host not in out, out.splitlines()[2])
kept = [s for s in ("127.0.0.1", "::1", "0.0.0.0", "12:30:45", "v1.1.8", "std::string") if s not in out]
chk("redact.keeps-harmless", not kept, "removed %s" % kept)
h = core.Harness({"url": "x"}); tools.register(h)
f = h.tools["edit_file"]["schema"]["function"]
chk("tool-schema", f["parameters"]["required"] == ["path", "old", "new"] and "exactly once" in f["description"]
    and h.tools["list_dir"]["schema"]["function"]["parameters"]["required"] == [] and h.tools["read_file"]["safe"]
    and not h.tools["write_file"]["safe"], f["parameters"])
def typed(n: int, x: float = 1.0, flag: bool = False):
    """Do a thing.
    n: how many"""
chk("tool-schema.types", core.schema_of(typed)["function"]["parameters"]["properties"]["n"] == {"type": "integer", "description": "how many"}
    and core.schema_of(typed)["function"]["parameters"]["required"] == ["n"], core.schema_of(typed))
chk("template", core.expand("A $1 B ${2:-two} C $@ D ${@:-none}", 'x "y z"') == "A x B y z C x y z D x y z"
    and core.expand("${1:-dflt} $ARGUMENTS", "") == "dflt", core.expand("A $1 B ${2:-two} C $@", 'x "y z"'))
with tempfile.TemporaryDirectory() as d:
    os.makedirs(os.path.join(d, "in"))
    with open(os.path.join(d, "in", "f.txt"), "w") as fh: fh.write("a\nb\nb\n")
    h = core.Harness({"url": "x", "root": os.path.join(d, "in")}); tools.register(h)
    try: h.tools["read_file"]["fn"]("../secret"); ok = False
    except PermissionError: ok = True
    try: h.tools["edit_file"]["fn"]("f.txt", "b\n", "c\n"); ok2 = False
    except ValueError: ok2 = True
    h.tools["edit_file"]["fn"]("f.txt", "a\n", "A\n")
    with open(os.path.join(d, "in", "f.txt")) as fh: body = fh.read()
    chk("root-and-edit", ok and ok2 and body == "A\nb\nb\n" and "run_command" not in h.tools, (ok, ok2, body))
    try: h.resolve(os.path.join(d, "elsewhere")); ok3 = False
    except PermissionError: ok3 = True
    chk("root.absolute-path", ok3)

# ---- the stub server
SHAPE, LAST = {}, {}
def sse(handler, chunks, events=False):
    handler.send_response(200); handler.send_header("Content-Type", "text/event-stream"); handler.end_headers()
    handler.wfile.write(b": keep-alive\n\n")
    for ch in chunks: handler.wfile.write((("event: %s\n" % ch["type"]) if events else "").encode() + b"data: " + json.dumps(ch).encode() + b"\n\n")
    if not events: handler.wfile.write(b"data: [DONE]\n\n")

def answer(msgs, tools, model):   # (text or None, tool call or None) from the conversation, OpenAI-shaped
    user = [m for m in msgs if m["role"] == "user" and not (isinstance(m["content"], list) and m["content"] and m["content"][0].get("type") == "tool_result")][-1]["content"]
    text = user if isinstance(user, str) else " ".join(p.get("text", "") for p in user)
    m = re.match(r"CALL:(\w+):(.*)", text)
    if m and not SHAPE.get("after_tool"): return None, (m.group(1), m.group(2))
    if SHAPE.get("after_tool"): return "done: " + SHAPE["after_tool"][:80], None
    if text == "TOOLS?": return "tools: " + ",".join(tools), None
    if text == "SYSTEM?": return "system: " + ("BLUEFIN" if "BLUEFIN" in SHAPE["system"] else "plain") + (" HOOKED" if "HOOKED" in SHAPE["system"] else ""), None
    if not isinstance(user, str): return "images: %d" % sum(p.get("type") in ("image_url", "image") for p in user), None
    return "echo: " + text + " | model " + model, None

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        LAST["headers"] = dict(self.headers)
        if SHAPE.get("key") and self.headers.get("Authorization") != "Bearer " + SHAPE["key"]: return self.reply(401, {"error": {"message": "invalid api key"}})
        if self.path == "/v1/models": return self.reply(200, {"object": "list", "data": SHAPE["models"]})
        if self.path == "/health": return self.reply(200, {"status": "ok"})
        if self.path == "/v1/diag" and SHAPE.get("diag"): return self.reply(200, SHAPE["diag"])
        self.reply(404, {"error": {"message": "not found"}})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        LAST["headers"] = dict(self.headers)
        if self.path == "/v1/embeddings":
            if not SHAPE.get("embed"): return self.reply(501, {"error": {"message": "embeddings are not enabled", "type": "not_supported_error"}})
            inp = body["input"] if isinstance(body["input"], list) else [body["input"]]
            vec = lambda t: [float("alpha" in t), float("beta" in t), 0.1]
            return self.reply(200, {"data": [{"index": i, "embedding": vec(t)} for i, t in enumerate(inp)]})
        if self.path == "/v1/rerank":
            if not SHAPE.get("rerank"): return self.reply(501, {"error": {"message": "reranking is not enabled", "type": "not_supported_error"}})
            LAST["rerank"] = True
            return self.reply(200, {"results": [{"index": i, "relevance_score": 1.0 / (i + 1)} for i in range(min(body["top_n"], len(body["documents"])))]})
        LAST["body"] = body
        if self.path == "/v1/messages": return self.anthropic(body)
        msgs, tools = body["messages"], [t["function"]["name"] for t in body.get("tools", [])]
        if SHAPE.get("novision") and "image_url" in json.dumps(msgs[-1]):
            return self.reply(400, {"error": {"message": "image input is not supported by this model", "type": "invalid_request_error"}})
        SHAPE["system"] = msgs[0]["content"]
        SHAPE["after_tool"] = msgs[-1]["content"] if msgs[-1]["role"] == "tool" else None
        text, call = answer(msgs, tools, body["model"])
        if call: delta, fin = {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": call[0], "arguments": call[1]}}]}, "tool_calls"
        else: delta, fin = {"content": text}, "stop"
        first = [{"choices": [{"index": 0, "delta": {SHAPE.get("reasoning_key", "reasoning_content"): "pondering"}, "finish_reason": None}]}] if SHAPE.get("reason") else []
        last = {"choices": [{"index": 0, "delta": {}, "finish_reason": fin}], "usage": {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57}}
        if SHAPE.get("timings"): last["timings"] = {"prompt_n": 20, "cache_n": 30, "predicted_n": 7, "predicted_per_second": 88.8, "draft_accepted_per_cycle": 1.7}
        sse(self, first + [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}, last])
    def anthropic(self, body):
        if self.headers.get("x-api-key") != "ant-key" or not self.headers.get("anthropic-version"):
            return self.reply(401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
        msgs = body["messages"]
        SHAPE["system"] = body.get("system", "")
        last = msgs[-1]["content"]
        tr = last[0] if isinstance(last, list) and last and last[0].get("type") == "tool_result" else None
        SHAPE["after_tool"] = tr["content"] if tr else None
        if tr: LAST["signature_back"] = any(b.get("signature") == "sig1" for b in msgs[-2]["content"])
        text, call = answer(msgs, [t["name"] for t in body.get("tools", [])], body["model"])
        ev = [{"type": "message_start", "message": {"usage": {"input_tokens": 40, "cache_read_input_tokens": 10}}}]
        i = 0
        if body.get("thinking"):
            ev += [{"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                   {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "pondering"}},
                   {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig1"}},
                   {"type": "content_block_stop", "index": 0}]
            i = 1
        if call:
            ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": "tu1", "name": call[0], "input": {}}},
                   {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": call[1]}}]
        else:
            ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                   {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": text}}]
        ev += [{"type": "content_block_stop", "index": i}, {"type": "message_delta", "delta": {"stop_reason": "tool_use" if call else "end_turn"},
               "usage": {"output_tokens": 7}}, {"type": "message_stop"}]
        sse(self, ev, events=True)

srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d" % srv.server_address[1]
home = os.path.join(work, "cfg"); state = os.path.join(work, "state"); proj = os.path.join(work, "proj")
for p in (os.path.join(home, "modules"), os.path.join(home, "prompts"), proj): os.makedirs(p)
def write(path, text):
    with open(path, "w", encoding="utf-8") as fh: fh.write(text)
write(os.path.join(home, "modules", "num.py"), '''
def register(h):
    @h.tool(safe=True)
    def secret_number():
        """Return the secret number."""
        return "4242"

    @h.command("shout", "TEXT send it in capitals")
    def shout(h, args): return args.upper()

    def before_tool(h, name, args):
        if name == "read_file" and args.get("path") == "forbidden.txt": return {"block": "blocked: forbidden.txt is off limits"}
        if name == "read_file" and args.get("path") == "alias.txt": return {"args": {"path": "notes.md"}}
    def after_tool(h, name, args, result):
        if name == "secret_number": return result + " checked"
    def before_request(h, req):
        if h.cfg.get("hook_system"): req["messages"][0] = dict(req["messages"][0], content=req["messages"][0]["content"] + " HOOKED")
    def on_reply(h, msg, stats): return ["mod-extra"]
    for e, f in (("before_tool", before_tool), ("after_tool", after_tool), ("before_request", before_request), ("on_reply", on_reply)): h.on(e, f)
''')
write(os.path.join(home, "prompts", "greet.md"), "---\ndescription: greet someone\n---\nSay hi to $1 ${2:-twice}\n")
write(os.path.join(proj, "notes.md"), "alpha is the first letter\n\n" + "filler line\n" * 200 + "beta comes second\n")
with open(os.path.join(proj, "pic.png"), "wb") as fh: fh.write(b"\x89PNG\r\n\x1a\nfake")
ENV = dict(os.environ, NO_COLOR="1", PYTHONIOENCODING="utf-8", RUBY_HARNESS_HOME=home, RUBY_HARNESS_STATE=state)
for k in ("RUBY_URL", "API_KEY"): ENV.pop(k, None)

def run(*args, stdin="", cwd=proj, url=True, env=None):
    r = subprocess.run(CMD + (["--url", URL] if url else []) + list(args), input=stdin, capture_output=True, text=True,
                       encoding="utf-8", cwd=cwd, env=env or ENV, timeout=60)
    return r.stdout + r.stderr, r.returncode

PLAIN = {"models": [{"id": "Qwen4.gguf", "object": "model", "owned_by": "ruby"}]}   # v1.1.8: no n_ctx, no diag, no timings
G9 = {"models": [{"id": "Qwen4.gguf", "object": "model", "owned_by": "ruby", "n_ctx": 32768}], "timings": True,
      "diag": {"ruby": {"version": "2.0.0", "commit": "abc"}, "model": {"file": "Qwen4.gguf", "arch": "qwen35", "quant": "UD-Q4_K_XL", "size_bytes": 2**34},
               "server": {"ctx": 32768, "slots": 1}, "system": {"kernel": "6.8", "rocm": "6.4"},
               "gpus": [{"index": 0, "name": "MI50", "vram_total": 2**35, "vram_used": 2**34, "sclk_mhz": 1400, "sclk_top_mhz": 1725,
                         "power_cap_w": 126, "power_cap_start_w": 190, "edge_c": 80, "busy_percent": 99}],
               "throttle": {"active": True, "events": 3, "seconds_ago": 2, "last": "gpu0 throttled: 1400 MHz"},
               "log": ["g9-server: loading /home/%s/models/Qwen4.gguf" % user, "warning: from 192.168.1.50 with Bearer sk-secret12345678",
                       "g9-server: ready on %s" % host]}}

SHAPE.clear(); SHAPE.update(PLAIN)
o, rc = run("-p", "hello")
chk("plain.answer", rc == 0 and "echo: hello | model Qwen4.gguf" in o and "tok/s" in o and "TTFT" in o and "throttled" not in o and "mod-extra" in o, o)
chk("plain.think-template", LAST["body"].get("chat_template_kwargs") == {"enable_thinking": False}, LAST["body"].get("chat_template_kwargs"))
o, rc = run("-p", "TOOLS?")
chk("plain.tools", "list_dir,read_file,search,write_file,edit_file,run_command,secret_number" in o and "retrieve" not in o, o)
o, rc = run("-p", "CALL:secret_number:{}")
chk("module.tool-after-hook", "⚙ secret_number" in o and "↳ 4242 checked" in o and "done: 4242 checked" in o, o)
o, rc = run("-p", 'CALL:read_file:{"path": "forbidden.txt"}')
chk("module.before-tool-block", "↳ blocked" in o and "done: blocked: forbidden.txt is off limits" in o, o)
o, rc = run("-p", 'CALL:read_file:{"path": "alias.txt"}')
chk("module.before-tool-rewrite", "done: alpha is the first letter" in o, o)
write(os.path.join(home, "config.json"), json.dumps({"hook_system": True}))
o, rc = run("-p", "SYSTEM?")
chk("module.before-request", "system: plain HOOKED" in o, o)
os.remove(os.path.join(home, "config.json"))
o, rc = run(stdin="/shout quiet please\n/quit\n")
chk("module.command", "echo: QUIET PLEASE" in o, o[-300:])
o, rc = run("-p", 'CALL:retrieve:{"query": "alpha"}')
chk("plain.no-retrieve", "there is no tool called retrieve" in o, o)
write(os.path.join(proj, "AGENTS.md"), "The project codename is BLUEFIN.\n")
o, rc = run("-p", "SYSTEM?")
chk("agents-md", "system: BLUEFIN" in o, o)
os.remove(os.path.join(proj, "AGENTS.md"))
o, rc = run("-p", "look at @pic.png please")
chk("image", "images: 1" in o and "attached pic.png" in o, o)
o, rc = run("--root", proj, "-p", "TOOLS?")
chk("root.no-run", "tools: " in o and "run_command" not in o, o)
o, rc = run("--root", proj, "-p", 'CALL:read_file:{"path": "../x"}')
chk("root.confined", "outside --root" in o, o)
o, rc = run("--root", proj, "--allow-run", "-p", "TOOLS?")
chk("root.allow-run", "run_command" in o, o)
o, rc = run(stdin='CALL:edit_file:{"path": "notes.md", "old": "beta comes second", "new": "gamma comes second"}\ny\n/quit\n')
with open(os.path.join(proj, "notes.md")) as fh: body = fh.read()
chk("edit-with-diff", "-beta comes second" in o and "+gamma comes second" in o and "gamma" in body, o[-300:])
o, rc = run("-p", 'CALL:edit_file:{"path": "notes.md", "old": "gamma", "new": "delta"}')
with open(os.path.join(proj, "notes.md")) as fh: body = fh.read()
chk("edit-denied-in-p", "↳ denied" in o and "gamma" in body, o)
o, rc = run("-p", 'CALL:run_command:{"command":"touch denial-canary.txt"}')
chk("run-denied-in-p", "denied" in o and not os.path.lexists(os.path.join(proj,"denial-canary.txt")),o)

o, rc = run(stdin="/greet Bob\n/help\n/quit\n")
chk("prompt-file", "echo: Say hi to Bob twice" in o and "greet someone" in o and "/shout" in o, o[-300:])
o, rc = run(stdin="first question\n/quit\n")
o, rc = run("--continue", stdin="/undo\nsecond\n/quit\n")
chk("session.continue-undo", "(resumed" in o and "(dropped: first question)" in o and "echo: second" in o, o[-300:])
o, rc = run(stdin="/resume\n1\n/retry\n/quit\n")
chk("session.resume-retry", "(resumed" in o and o.count("echo: second") >= 1, o[-300:])
o, rc = run("--no-session", stdin="/model\n/model nope\n/quit\n")
chk("model.single", "● Qwen4.gguf" in o and "one model here" in o and "no chat model nope" in o, o[-300:])

# the two example modules, as a user would install them
ex_home = os.path.join(work, "cfg-examples"); os.makedirs(os.path.join(ex_home, "modules"))
import shutil
for m in ("guard.py", "clock.py"): shutil.copy(os.path.join(PKG, "modules", m), os.path.join(ex_home, "modules"))
EXENV = dict(ENV, RUBY_HARNESS_HOME=ex_home)
o, rc = run("--no-session", stdin='CALL:run_command:{"command": "rm -rf /tmp/nothing-here"}\n/quit\n', env=EXENV)
chk("example.guard-first", "blocked by guard.py" in o and "allow run_command?" not in o, o[-300:])
o, rc = run("-p", "CALL:now:{}", env=EXENV)
chk("example.clock-tool", "⚙ now" in o and re.search(r"done: \w+day \d{4}-\d\d-\d\d", o), o[-200:])
o, rc = run("--no-session", stdin="hello\n/tokens\n/quit\n", env=EXENV)
chk("example.clock-command", "1 replies: 50 prompt tokens, 7 generated" in o, o[-200:])

# config: the user file, then a project file behind the trust gate; flags and env win
write(os.path.join(home, "config.json"), json.dumps({"url": URL + "/v1/", "api_key": "$RH_TEST_KEY"}))
SHAPE["key"] = "k-123"
o, rc = run("-p", "hello", url=False, env=dict(ENV, RH_TEST_KEY="k-123"))
chk("config.user-file", rc == 0 and "echo: hello" in o, o)
o, rc = run("-p", "hello", url=False)
chk("config.key-401", rc == 2 and "401" in o and "k-123" not in o, o)
SHAPE["key"] = None
os.makedirs(os.path.join(proj, ".ruby-harness", "modules"))
write(os.path.join(proj, ".ruby-harness", "config.json"), json.dumps({"model": "from-project"}))
write(os.path.join(proj, ".ruby-harness", "modules", "p.py"), "def register(h):\n    h.on('on_reply', lambda h, m, s: ['project-module'])\n")
o, rc = run("-p", "hello", url=False)
chk("trust.not-in-p", "model Qwen4.gguf" in o and "project-module" not in o, o)
o, rc = run("--trust", "-p", "hello", url=False)
chk("trust.flag", "model from-project" in o and "project-module" in o, o)
o, rc = run("-p", "hello", url=False)
chk("trust.flag-once", "model Qwen4.gguf" in o, o)   # --trust is for one run; the y/N answer is what is remembered
o, rc = run("--model", "flag-wins", "-p", "hello", url=False)
chk("config.flag-wins", "model flag-wins" in o, o)
os.rename(os.path.join(proj, ".ruby-harness"), os.path.join(work, "proj-ruby-harness"))
os.remove(os.path.join(home, "config.json"))

SHAPE.clear(); SHAPE.update(G9)
o, rc = run("-p", "hello")
chk("g9.speed-line", "7 tok · 88.8 tok/s · TTFT" in o and "prompt 50 (30 cached)" in o and "MTP 1.7/cycle" in o and "ctx 57/32.8K" in o and "throttled" in o, o)
o, rc = run("--think", "-p", "hello")
chk("g9.think-on", LAST["body"].get("chat_template_kwargs") == {"enable_thinking": True}, LAST["body"].get("chat_template_kwargs"))
issue_dir = os.path.join(work, "issue"); os.makedirs(issue_dir)
o, rc = run("--no-session", stdin="hello\n/note garbage after 3k tokens\n/issue\nit broke at %s\n\ny\ny\n/quit\n" % host, cwd=issue_dir)
files = [f for f in os.listdir(issue_dir) if f.startswith("ruby-issue-")]
text = open(os.path.join(issue_dir, files[0]), encoding="utf-8").read() if files else ""
leak = [s for s in ("sk-secret", "192.168.1.50", "/home/" + user, host) if s in text]
chk("issue.saved", files and "garbage after 3k tokens" in text and "UD-Q4_K_XL" in text and "throttled 3 times" in text
    and "it broke at <host>" in text and "## Conversation" in text, (files, text[:200]))
chk("issue.redacted", files and not leak and "<ip>" in text and "Bearer <redacted>" in text, "leaked %s" % leak if leak else "ok")
SHAPE["diag"] = None
o, rc = run("--issue", stdin="server gone\n\nn\n", cwd=issue_dir)
chk("issue.no-diag-not-saved", "server diagnostics: not available" in o and "(not saved)" in o, o[-200:])

ROUTER = {"models": [{"id": "qwen3-embedding", "meta": {"kind": "embedding"}, "ruby": {"state": "ready"}},
                     {"id": "qwen3-reranker", "meta": {"kind": "rerank"}, "ruby": {"state": "unloaded"}},
                     {"id": "qwen38", "ruby": {"state": "unloaded"}}, {"id": "qwen4", "ruby": {"state": "ready"}, "n_ctx": 131072}],
          "embed": True, "rerank": True}
SHAPE.clear(); SHAPE.update(ROUTER)
o, rc = run("--no-session", stdin="hi\n/model\n/model qwen38\nhi again\n/quit\n")
chk("router.model", "model qwen4" in o and "qwen38 (unloaded)" in o and "the first request loads it" in o and "model qwen38" in o.split("the first request")[1], o[-300:])
LAST.clear()
o, rc = run("-p", 'CALL:retrieve:{"query": "alpha"}')
chk("rag.retrieve-rerank", "⚙ retrieve" in o and "notes.md:1" in o and LAST.get("rerank"), o[-300:])
SHAPE["rerank"] = False
o, rc = run("-p", 'CALL:retrieve:{"query": "beta"}')
chk("rag.rerank-501", "⚙ retrieve" in o and "notes.md" in o and "error" not in o.split("⚙ retrieve")[1].split("\n")[1], o[-300:])
o, rc = run(stdin="/index\n/quit\n")
chk("rag.index", "indexed" in o and "chunks" in o, o[-200:])
SHAPE.clear(); SHAPE.update({"models": [{"id": "e", "meta": {"kind": "embedding"}}], "embed": True})
o, rc = run("-p", "hi")
chk("embed-only", rc == 2 and "no chat model" in o, o)
SHAPE.clear(); SHAPE.update({"models": [{"id": "Qwen4.gguf"}, {"id": "emb", "meta": {"kind": "embedding", "n_embd": 3}}], "embed": True})
o, rc = run("-p", "TOOLS?")
chk("g9-embed.retrieve-on", "retrieve" in o and "model Qwen4.gguf" not in o, o)

# @file attachments: documents inline, pictures, video frames, the vision check (G9 here: n_ctx 32768, /v1/diag)
att = os.path.join(proj, "att"); os.makedirs(att)
write(os.path.join(att, "a.py"), "print('hello attach')\n")
write(os.path.join(att, "page.html"), "<html><head><style>x{color:red}</style></head><body><h1>Title</h1><script>bad()</script><p>Para ONE</p></body></html>")
fx.docx(os.path.join(att, "w.docx"), ["The DOCX word is", "ORCHID"])
fx.xlsx(os.path.join(att, "s.xlsx"), "Prices", [["apple", 42], ["pear", 7]])
fx.pptx(os.path.join(att, "p.pptx"), ["first slide", "second slide"])
write(os.path.join(att, "big.txt"), "lorem ipsum dolor " * 20000)
with open(os.path.join(att, "blob.bin"), "wb") as fh: fh.write(b"\x00\x01binary" * 100)
def last_user():
    return [m for m in LAST["body"]["messages"] if m["role"] == "user"][-1]["content"]
def parts(kind): c_ = last_user(); return [p for p in c_ if p.get("type") == kind] if isinstance(c_, list) else []
SHAPE.clear(); SHAPE.update(G9); SHAPE["diag"] = dict(G9["diag"], throttle={})
o, rc = run("-p", "read @att/a.py @att/page.html @att/w.docx @att/s.xlsx, and @att/p.pptx.")
u = last_user()
chk("attach.documents", isinstance(u, str) and "print('hello attach')" in u and "Para ONE" in u and "Title" in u and "bad()" not in u
    and "color:red" not in u and "The DOCX word is\nORCHID" in u and "## Prices\napple\t42\npear\t7" in u and "## Slide 2\nsecond slide" in u
    and u.count("<file name=") == 5, u[-300:] if isinstance(u, str) else u)
o, rc = run("-p", "summarize @att/big.txt")
u = last_user()
chk("attach.too-long", "more than fits" in o and "is cut" in u and len(u) < 32768 * 1.75 + 500, (len(u), o[-200:]))
o, rc = run("-p", "what is @att/blob.bin")
chk("attach.binary", "cannot attach att/blob.bin" in o and last_user() == "what is @att/blob.bin", o[-200:])
o, rc = run("-p", "who is @someone and what is @att/missing.txt")
chk("attach.not-files", last_user() == "who is @someone and what is @att/missing.txt" and "cannot attach" not in o, o[-200:])
SHAPE["diag"] = dict(SHAPE["diag"], server={"ctx": 32768, "slots": 1, "mmproj": "mmproj-BF16.gguf"})
o, rc = run("-p", "look at @pic.png")
chk("attach.image-vision", len(parts("image_url")) == 1 and parts("image_url")[0]["image_url"]["url"].startswith("data:image/png;base64,")
    and "[picture pic.png]" in json.dumps(last_user()), o[-200:])
SHAPE["diag"] = dict(SHAPE["diag"], server={"ctx": 32768, "slots": 1, "mmproj": ""})
o, rc = run("-p", "look at @pic.png")
chk("attach.no-vision-ruby", "left out" in o and last_user() == "look at @pic.png", o[-200:])
SHAPE.clear(); SHAPE.update(PLAIN); SHAPE["novision"] = True
o, rc = run("--no-session", stdin="look at @pic.png\nand now @pic.png\n/quit\n")
chk("attach.refused-learns", "may have no vision" in o and "left out" in o.split("may have no vision")[1] and "echo: and now @pic.png" in o, o[-300:])
SHAPE.clear(); SHAPE.update({"models": [{"id": "llava", "capabilities": ["completion", "vision"]}]})
o, rc = run("-p", "look at @pic.png")
chk("attach.vision-capability", len(parts("image_url")) == 1, o[-200:])
try:
    from PIL import Image
    Image.new("RGB", (4000, 3000), (200, 30, 30)).save(os.path.join(att, "huge.png"))
    o, rc = run("-p", "look at @att/huge.png")
    url = parts("image_url")[0]["image_url"]["url"] if parts("image_url") else ""
    chk("attach.pillow-downscale", ("downscaled to 1280x960" in o and url.startswith("data:image/jpeg"))   # the harness's Python has Pillow
        or ("downscaled" not in o and url.startswith("data:image/png")), o[-200:])                       # or not: sent as it is
except ImportError: print("SKIP A.harness.attach.pillow-downscale (no Pillow here)")
if fx.video(os.path.join(att, "long.mkv"), ("red", "blue"), 10, subtitles="HELLO SUBTITLE"):
    fx.video(os.path.join(att, "short.mp4"), ("green",), 3)
    o, rc = run("-p", "watch @att/long.mkv")
    stamps = [float(p["text"][1:-9]) for p in parts("text") if re.fullmatch(r"<[\d.]+ seconds>", p["text"])]
    seq = [p["type"] for p in last_user()]
    chk("attach.video-frames", len(parts("image_url")) == 8 and len(stamps) == 8 and stamps == sorted(stamps) and stamps[0] > 0
        and seq[2:6] == ["text", "image_url", "text", "image_url"] and "HELLO SUBTITLE" in json.dumps(last_user()), (stamps, o[-150:]))
    o, rc = run("--frames", "2", "-p", "watch @att/short.mp4")
    stamps = [p["text"] for p in parts("text") if re.fullmatch(r"<[\d.]+ seconds>", p["text"])]
    chk("attach.video-evenly-n", stamps == ["<0.8 seconds>", "<2.2 seconds>"], stamps)   # 3 s, 2 frames: the middles of the two halves
    o, rc = run("-p", "watch @att/short.mp4")
    chk("attach.video-1fps-under-n", len(parts("image_url")) == 3, len(parts("image_url")))
    SHAPE["models"] = [{"id": "omni", "capabilities": ["vision", "video"]}]
    o, rc = run("-p", "watch @att/short.mp4")
    chk("attach.video-native", len(parts("video_url")) == 1 and parts("video_url")[0]["video_url"]["url"].startswith("data:video/mp4;base64,")
        and not parts("image_url") and "max_frames" not in parts("video_url")[0]["video_url"], o[-200:])
    SHAPE["models"] = [{"id": "Qwen4.gguf", "owned_by": "ruby", "meta": {"vision": True, "video": True, "video_fps": 2.0, "video_max_frames": 64}}]
    o, rc = run("--frames", "16", "-p", "watch @att/short.mp4")
    chk("attach.video-native-ruby-meta", len(parts("video_url")) == 1 and parts("video_url")[0]["video_url"].get("max_frames") == 16, o[-200:])
    SHAPE["models"] = [{"id": "Qwen4.gguf", "owned_by": "ruby", "meta": {"vision": True, "video": False}}]
    o, rc = run("-p", "watch @att/short.mp4")
    chk("attach.video-ruby-frames-fallback", not parts("video_url") and len(parts("image_url")) == 3, o[-200:])
    SHAPE["models"] = [{"id": "Qwen4.gguf", "owned_by": "ruby", "meta": {"vision": False}}]
    o, rc = run("-p", "look at @pic.png")
    chk("attach.ruby-meta-no-vision", "left out" in o and not parts("image_url"), o[-200:])
else: print("SKIP A.harness.attach.video-* (no ffmpeg here)")
fx.pdf(os.path.join(att, "doc.pdf"), "The PDF word is TULIP")
if shutil.which("pdftotext"):
    SHAPE.clear(); SHAPE.update(PLAIN)
    o, rc = run("-p", "read @att/doc.pdf")
    chk("attach.pdf", "The PDF word is TULIP" in last_user(), o[-200:])
else: print("SKIP A.harness.attach.pdf (no pdftotext here)")
empty = os.path.join(work, "empty-bin"); os.makedirs(empty, exist_ok=True)
SHAPE.clear(); SHAPE.update(PLAIN)
fx.video(os.path.join(att, "v.mp4"), ("red",), 1) or open(os.path.join(att, "v.mp4"), "wb").close()
o, rc = run("-p", "read @att/doc.pdf and @att/v.mp4", env=dict(ENV, PATH=empty))
try: import pypdf; has_pypdf = True   # noqa: F401
except ImportError: has_pypdf = False
chk("attach.no-tools", ("TULIP" in json.dumps(last_user()) if has_pypdf else "needs pdftotext" in o) and "needs ffmpeg" in o and rc == 0, o[-300:])
SHAPE.clear(); SHAPE.update(ROUTER)
o, rc = run("-p", "summarize @att/big.txt")
chk("attach.too-long-rag-hint", "/index att lets retrieve search all of it" in o or "more than fits" not in o, o[-200:])

# other servers: an Ollama-like one (no thinking switch, "reasoning" deltas), think_format by hand, Anthropic
SHAPE.clear(); SHAPE.update({"models": [{"id": "qwen3:8b", "object": "model", "owned_by": "library"}], "reason": True, "reasoning_key": "reasoning"})
o, rc = run("--think", "-p", "hello")
body = LAST["body"]
chk("ollama.no-switch", "echo: hello | model qwen3:8b" in o and "pondering" in o and not any(k in body for k in ("chat_template_kwargs", "reasoning", "reasoning_effort"))
    and "reasoning_content" not in json.dumps(body["messages"]), o)
o, rc = run("--no-session", stdin="/think\n/quit\n")
chk("ollama.think-command", "no thinking switch" in o, o[-200:])
o, rc = run("--think-format", "openai", "--think", "-p", "hello")
chk("think-format.openai", LAST["body"].get("reasoning_effort") == "medium", LAST["body"].keys())
o, rc = run("--think-format", "openrouter", "-p", "hello")
chk("think-format.openrouter", LAST["body"].get("reasoning") == {"enabled": False}, LAST["body"].keys())
SHAPE.clear(); SHAPE.update({"models": [{"id": "claude-x", "type": "model", "display_name": "Claude X"}]})
o, rc = run("--provider", "anthropic", "--api-key", "ant-key", "-p", "hello")
chk("anthropic.answer", rc == 0 and "echo: hello | model claude-x" in o and "prompt 50 (" not in o and "tok/s" in o, o)
chk("anthropic.request", LAST["body"]["system"].startswith("You are") and LAST["body"]["messages"][0]["role"] == "user"
    and LAST["body"]["tools"][0]["input_schema"]["type"] == "object", LAST["body"].keys())
o, rc = run("--provider", "anthropic", "--api-key", "ant-key", "--think", "-p", 'CALL:read_file:{"path": "notes.md"}')
chk("anthropic.tool-thinking", "⚙ read_file" in o and "done: alpha" in o and "pondering" in o and LAST.get("signature_back"), o[-300:])
o, rc = run("--provider", "anthropic", "--api-key", "ant-key", "-p", "look at @pic.png please")
chk("anthropic.image", "images: 1" in o, o)
o, rc = run("--provider", "anthropic", "--api-key", "wrong", "-p", "hello")
chk("anthropic.bad-key", rc == 2 and "401" in o, o)
o, rc = run("--provider", "nope", "-p", "hello")
chk("provider.unknown", rc == 2 and "no provider nope" in o, o)

r = subprocess.run(CMD + ["--url", "http://127.0.0.1:9", "--issue"], input="down\n\ny\n", capture_output=True,
                   text=True, encoding="utf-8", cwd=issue_dir, env=ENV, timeout=60)
o = r.stdout + r.stderr
chk("issue.server-down", "cannot reach" in o and "server diagnostics: not available" in o and "saved" in o, o[-200:])
r = subprocess.run(CMD + ["--url", "http://127.0.0.1:9", "-p", "hi"], capture_output=True, text=True, encoding="utf-8", env=ENV, timeout=60)
chk("server-down", r.returncode == 2 and "cannot reach" in r.stderr, r.stderr)
r = subprocess.run(CMD + ["--version"], capture_output=True, text=True, env=ENV, timeout=60)
chk("version", r.stdout.startswith("ruby-harness 2."), r.stdout)
srv.shutdown()
