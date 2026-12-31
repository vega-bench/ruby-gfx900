"""The harness: the conversation and its tool loop, sessions, and the module API.

A module is a .py file with register(h). Through h it can add
    @h.tool(safe=False, preview=None)        a tool: the docstring describes it ("name: text" lines describe the
                                             arguments), the type hints give the schema; safe=True runs without asking
    @h.command("name", "help")               a /name command: f(h, args) -> None, or text to send as a message
    h.add_provider("name", Class)            a backend (see providers.py for the interface)
    h.on("before_request", f)                f(h, req): change req (model, messages, tools, think) before it is sent
    h.on("before_tool", f)                   f(h, name, args) -> None, {"block": "reason"} or {"args": {...}}
    h.on("after_tool", f)                    f(h, name, args, result) -> None or a new result
    h.on("on_reply", f)                      f(h, msg, stats) -> None or a list of extra speed-line parts
    h.on("connect", f)                       f(h): after the server answered /v1/models (h.models, h.ruby, ...)
    h.on("user_message", f)                  f(h, msg) -> None or a new message: what you typed, before it is sent
    Hooks run in the order they were added; the built-in approval (y/N) runs after all of them, so a before_tool hook
    sees every call first and the approval shows the arguments as rewritten.
    h.banner_rows.append((label, text))      a line beside the gem
The built-in features (tools, approval, retrieve, /issue, Ruby's extras) are modules of this same API.
"""
import hashlib, http.client, importlib.util, inspect, json, os, re, shlex, sys, time, urllib.error, urllib.request

from .ui import CYAN, DIM, PALE, PINK, ask_yes, c, kilo, speed_line

HOME = os.path.expanduser("~")
CONFIG = os.environ.get("RUBY_HARNESS_HOME") or os.path.join(HOME, ".config", "ruby-harness")
STATE = os.environ.get("RUBY_HARNESS_STATE") or os.path.join(HOME, ".local", "state", "ruby-harness")
TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


class ServerError(Exception):
    def __init__(self, msg, code=0):
        super().__init__(msg)
        self.code = code


def http(url, path, body=None, headers=None, timeout=900):
    hd = {"Content-Type": "application/json"}
    hd.update(headers or {})
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode() if body is not None else None, hd)
    try: return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            err = json.load(e).get("error")
            msg = err.get("message") if isinstance(err, dict) else err
        except Exception: msg = e.reason
        raise ServerError("the server said %d: %s" % (e.code, msg), e.code)
    except (urllib.error.URLError, OSError) as e:
        raise ServerError("cannot reach %s (%s).\nIs the server running? Check --url, RUBY_URL or the config file." % (url, getattr(e, "reason", e)))


def sse(resp):
    """(event, data) from a server-sent event stream, ("done", None) for its [DONE]; ': ...' keep-alive lines are skipped.
    A provider must see [DONE] or its API's own last event: a stream that only stops was cut off (cut_off)."""
    event, lines = None, iter(resp)
    while True:
        try: line = next(lines, None)
        except (OSError, http.client.HTTPException) as e: raise cut_off(str(e) or type(e).__name__)
        if line is None: return
        line = line.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("event:"): event = line[6:].strip()
        elif line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]": yield "done", None; return
            if data:
                try: d = json.loads(data)
                except ValueError: raise cut_off("a damaged line")
                yield event, d
            event = None


def cut_off(why="the connection closed early"):
    return ServerError("the reply was interrupted (%s). Nothing was kept or run: ask again, or /retry." % why)


def schema_of(fn, name=None):
    params = inspect.signature(fn).parameters
    lines = (inspect.getdoc(fn) or "").splitlines()
    arg = lambda l: re.match(r"\s*(\w+):\s+(.*)", l)
    argdoc = {m.group(1): m.group(2) for m in map(arg, lines) if m and m.group(1) in params}
    desc = " ".join(l.strip() for l in lines if not (arg(l) and arg(l).group(1) in params)).strip() or fn.__name__
    props = {n: {"type": TYPES.get(p.annotation, "string"), "description": argdoc.get(n, n)} for n, p in params.items()}
    required = [n for n, p in params.items() if p.default is inspect.Parameter.empty]
    return {"type": "function", "function": {"name": name or fn.__name__, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


def expand(body, argline):
    """A prompt template, pi's syntax: $1 $2 ..., $@ / $ARGUMENTS (all), ${1:-default}, ${@:-default}."""
    a = shlex.split(argline)
    def one(m):
        key, default = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), None)
        v = " ".join(a) if key in ("@", "ARGUMENTS") else (a[int(key) - 1] if 0 < int(key) <= len(a) else "")
        return v or (default or "")
    return re.sub(r"\$\{(\d+|@):-([^}]*)\}|\$(\d+|@|ARGUMENTS)", one, body).strip()


def old_slug(path): return re.sub(r"[^A-Za-z0-9]+", "-", os.path.abspath(path)).strip("-")[-80:]   # before 2.2.4: two folders could share it
def slug(path): return "%s-%s" % (old_slug(path)[-60:].strip("-"), hashlib.sha256(os.path.abspath(path).encode("utf-8", "surrogateescape")).hexdigest()[:12])


class Harness:
    def __init__(self, cfg):
        self.cfg = cfg
        self.url, self.key, self.model, self.think = cfg["url"], cfg.get("api_key"), cfg.get("model"), bool(cfg.get("think"))
        self.root = os.path.realpath(cfg["root"]) if cfg.get("root") else None
        self.interactive = True
        self.tools, self.commands, self.providers, self.hooks, self.hooks_last, self.prompts = {}, {}, {}, {}, {}, {}
        self.models, self.messages, self.notes, self.banner_rows, self.context_files = [], [], [], [], []
        self.provider, self.ruby, self.last_stats, self.ctx, self.session = None, False, None, 0, None

    # ---- the module API
    def tool(self, fn=None, safe=False, preview=None, name=None):
        def add(f):
            self.tools[name or f.__name__] = {"fn": f, "schema": schema_of(f, name), "safe": safe, "preview": preview}
            return f
        return add(fn) if fn else add

    def command(self, name, help=""):
        def add(f):
            self.commands[name] = (f, help)
            return f
        return add

    def on(self, event, fn, last=False):   # last=True: after every hook without it (the built-in approval uses it)
        hooks, n_last = self.hooks.setdefault(event, []), self.hooks_last.get(event, 0)
        hooks.insert(len(hooks) if last else len(hooks) - n_last, fn)
        if last: self.hooks_last[event] = n_last + 1
        return fn

    def add_provider(self, name, cls): self.providers[name] = cls

    def emit(self, event, *args):
        return [r for f in self.hooks.get(event, []) for r in [f(self, *args)] if r is not None]

    def get(self, path, timeout=10):   # GET a JSON route of the server; None when it has none
        try: return json.load(http(self.url, path, headers=self.provider.headers(), timeout=timeout))
        except (ServerError, ValueError): return None

    def resolve(self, path):   # a path for the file tools: under --root when one is set
        p = os.path.realpath(os.path.join(self.root or ".", os.path.expanduser(path)))
        if self.root and os.path.commonpath([p, self.root]) != self.root: raise PermissionError("%s is outside --root %s" % (path, self.root))
        return p

    def load_modules(self, folder):
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if not name.endswith(".py"): continue
            try:
                spec = importlib.util.spec_from_file_location("ruby_harness_module_" + name[:-3], os.path.join(folder, name))
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                mod.register(self)
            except Exception as e: print(c(PINK, "module %s: %s: %s" % (name, type(e).__name__, e)))

    def load_prompts(self, folder):   # NAME.md -> /NAME; front matter "description: ..."
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if not name.endswith(".md"): continue
            with open(os.path.join(folder, name), encoding="utf-8") as f: text = f.read()
            meta = {}
            if text.startswith("---\n") and "\n---\n" in text:
                head, text = text[4:].split("\n---\n", 1)
                meta = dict(l.split(":", 1) for l in head.splitlines() if ":" in l)
            self.prompts[name[:-3]] = (meta.get("description", "").strip().strip('"') or text.strip().splitlines()[0][:60], text)

    # ---- the server
    def connect(self):
        name = self.cfg.get("provider") or ("anthropic" if "anthropic.com" in self.url else "openai")
        if name not in self.providers: raise ServerError("no provider %s (have: %s)" % (name, ", ".join(self.providers)))
        self.provider = self.providers[name](self)
        self.models = self.provider.models()
        self.ruby = any(m.get("owned_by") == "ruby" or "ruby" in m for m in self.models)
        chat = self.chat_models()
        if not self.model:
            if not chat: raise ServerError("%s has no chat model (only embedding or reranking models)" % self.url)
            self.model = sorted(chat, key=lambda m: (m.get("ruby") or {}).get("state", "ready") != "ready")[0]["id"]
            if len(chat) > 5 and not self.ruby: print(c(DIM, "(%d models here; using %s: pick one with --model or /model)" % (len(chat), self.model)))
        self.ctx = next((m.get("n_ctx") for m in chat if m["id"] == self.model), 0) or 0
        self.emit("connect")

    def chat_models(self): return [m for m in self.models if not (m.get("meta") or {}).get("kind")]

    # ---- the conversation
    def system_prompt(self):
        # One-shot requests without an explicit root use relative paths. A random
        # working directory in the system prompt can change tool syntax and cache keys.
        folder = self.root or (os.getcwd() if self.interactive or not self.ruby else ".")
        base = ("You are a helpful assistant in a terminal chat%s. You have tools for the files in the current folder (%s); "
                "use them when they help, then answer briefly.") % (", running locally on the Ruby inference engine" if self.ruby else "",
                                                                    folder)
        if self.cfg.get("system"):
            with open(self.cfg["system"], encoding="utf-8") as f: base = f.read()
        here, dirs = os.path.abspath(self.root or os.getcwd()), []
        while True:
            dirs.insert(0, here)
            if os.path.dirname(here) == here: break
            here = os.path.dirname(here)
        self.context_files = []
        for d in [CONFIG] + dirs:   # AGENTS.md (else CLAUDE.md) from the config folder, then / ... the working folder
            f = next((os.path.join(d, n) for n in ("AGENTS.md", "CLAUDE.md") if os.path.isfile(os.path.join(d, n))), None)
            if f and f not in self.context_files: self.context_files.append(f)
        extra = ""
        for f in self.context_files:
            with open(f, encoding="utf-8", errors="replace") as fh: extra += "\n\n# Instructions from %s\n%s" % (f, fh.read()[:20000])
        return base + extra

    def user_message(self, text):   # user_message hooks turn "@file" into attachments (attach.py)
        msg = {"role": "user", "content": text}
        for f in self.hooks.get("user_message", []): msg = f(self, msg) or msg
        return msg

    def reply(self):
        """One streamed reply: thinking (dimmed) and text printed as they come, then the speed line."""
        req = {"model": self.model, "messages": list(self.messages), "tools": [t["schema"] for t in self.tools.values()], "think": self.think}
        self.emit("before_request", req)
        mode, t0 = [None], time.time()
        def out(kind, text):
            if mode[0] != kind: print("\n" if mode[0] else "", end="")
            mode[0] = kind
            print(c(DIM, text) if kind == "think" else text, end="", flush=True)
        msg, st = self.provider.chat(req, out)
        if mode[0]: print()
        st["ttft"] = st["t_first"] - t0 if st.get("t_first") else None
        st["gen_s"] = time.time() - (st.get("t_first") or t0)
        self.last_stats = st
        print(speed_line(st, self.ctx, [p for r in self.emit("on_reply", msg, st) for p in r]))
        return msg

    def run_tool(self, call):
        name, raw = call["function"]["name"], call["function"]["arguments"] or "{}"
        # Interactive commands have a separate preview immediately before confirmation.
        summary = "" if self.interactive and name == "run_command" else " " + c(PALE, raw[:300])
        print(c(CYAN, "  ⚙ %s" % name) + summary)
        t = self.tools.get(name)
        if not t: return "error: there is no tool called %s" % name
        try: args = json.loads(raw)
        except json.JSONDecodeError as e: return "error: the arguments are not valid JSON (%s)" % e
        if not isinstance(args, dict): return "error: the arguments must be a JSON object"
        for hook in self.hooks.get("before_tool", []):   # one at a time: the first block stops the rest (and the y/N)
            r = hook(self, name, args) or {}
            if r.get("block"):
                print(c(DIM, "    ↳ %s" % r["block"].split(":", 1)[0]))
                return r["block"]
            args = r.get("args", args)
        try: result = str(t["fn"](**args))
        except Exception as e: result = "error: %s: %s" % (type(e).__name__, e)
        for r in self.emit("after_tool", name, args, result): result = str(r)
        lines = result.splitlines() or [""]
        print(c(DIM, "    ↳ %s%s" % (lines[0][:100], "  (+%d lines)" % (len(lines) - 1) if len(lines) > 1 else "")))
        return result

    def answer(self):
        """Reply, run the tools the model asks for, and repeat until it answers in text."""
        for _ in range(int(self.cfg.get("max_steps", 20))):
            msg = self.reply()
            self.messages.append(msg)
            if not msg.get("tool_calls"):
                self.save()
                return msg.get("content") or ""
            cut = self.last_stats.get("finish") in ("length", "max_tokens", "content_filter")   # its arguments may be half there
            if cut: print(c(PINK, "  (the reply hit its length limit: its tool calls were not run)"))
            for call in msg["tool_calls"]:
                self.messages.append({"role": "tool", "tool_call_id": call["id"], "content":
                                      "error: not run, the reply was cut off at its length limit. Send the call again, shorter." if cut else self.run_tool(call)})
        print(c(PINK, "(stopped after %s tool rounds)" % self.cfg.get("max_steps", 20)))
        return None

    # ---- sessions: one JSONL file a conversation, STATE/sessions/<folder>/<time>.jsonl
    def session_dir(self): return os.path.join(STATE, "sessions", slug(os.getcwd()))

    def new_session(self):
        self.session = None if self.cfg.get("no_session") else os.path.join(self.session_dir(), time.strftime("%Y%m%d-%H%M%S.jsonl"))

    def save(self):
        if not self.session: return
        os.makedirs(os.path.dirname(self.session), exist_ok=True)
        with open(self.session, "w", encoding="utf-8") as f:
            f.write(json.dumps({"cwd": os.getcwd(), "model": self.model}) + "\n")
            f.writelines(json.dumps(m) + "\n" for m in self.messages[1:])

    def load(self, path):
        with open(path, encoding="utf-8") as f: rows = [json.loads(l) for l in f if l.strip()]
        self.messages[1:] = rows[1:]
        if not self.cfg.get("no_session"): self.session = path
        print(c(DIM, "(resumed %s: %d messages)" % (os.path.basename(path), len(rows) - 1)))

    def sessions(self):
        """this folder's saved conversations, newest first. The ones from before 2.2.4 lie in a folder that others may share, so
        each file's own record of its folder decides."""
        def ours(p):
            try:
                with open(p, encoding="utf-8") as f: return json.loads(f.readline()).get("cwd") == os.getcwd()
            except (OSError, ValueError, AttributeError): return False
        dirs = (self.session_dir(), os.path.join(STATE, "sessions", old_slug(os.getcwd())))
        files = [os.path.join(d, f) for d in dirs if os.path.isdir(d) for f in os.listdir(d) if f.endswith(".jsonl")]
        return sorted(filter(ours, files), key=os.path.basename, reverse=True)


# ---- the core commands (a module like the others)
def register(h):
    @h.command("think", "thinking on or off")
    def think(h, args):
        if not h.provider.can_think: return print(c(DIM, "(this server has no thinking switch; set think_format in the config)"))
        h.think = not h.think
        print(c(DIM, "(thinking %s)" % ("on" if h.think else "off")))

    @h.command("model", "[NAME] list the chat models, or switch")
    def model(h, args):
        try: h.models = h.provider.models() or h.models
        except ServerError as e: print(c(PINK, str(e)))
        chats = h.chat_models()
        if not args:
            for m in chats:
                state = " (%s)" % m["ruby"]["state"] if isinstance(m.get("ruby"), dict) else ""
                print(c(CYAN if m["id"] == h.model else DIM, "  %s %s%s" % ("●" if m["id"] == h.model else " ", m["id"], state)))
            if len(chats) < 2: print(c(DIM, "  (one model here; `ruby serve` serves several and loads them on demand)"))
        elif args not in [m["id"] for m in chats]: print(c(PINK, "no chat model %s here (/model lists them)" % args))
        else:
            m = next(m for m in chats if m["id"] == args)
            h.model, h.ctx = args, m.get("n_ctx") or 0
            for x in h.messages:   # another model's thinking means nothing to this one
                x.pop("reasoning_content", None); x.pop("anthropic_thinking", None)
            loads = (m.get("ruby") or {}).get("state", "ready") != "ready"
            print(c(DIM, "(model %s%s)" % (args, "; the first request loads it" if loads else "")))

    @h.command("reset", "start a new conversation")
    def reset(h, args):
        h.messages[1:] = []
        h.new_session()
        print(c(DIM, "(new conversation)"))

    def last_user(h): return max((i for i, m in enumerate(h.messages) if m["role"] == "user"), default=None)

    @h.command("undo", "drop the last question and its answer")
    def undo(h, args):
        i = last_user(h)
        if i is None: return print(c(DIM, "(nothing to undo)"))
        print(c(DIM, "(dropped: %s)" % str(h.messages[i]["content"])[:60]))
        del h.messages[i:]
        h.save()

    @h.command("retry", "ask the last question again")
    def retry(h, args):
        i = last_user(h)
        if i is None: return print(c(DIM, "(nothing to retry)"))
        del h.messages[i + 1:]
        h.answer()

    @h.command("resume", "pick a saved conversation of this folder")
    def resume(h, args):
        files = h.sessions()[:10]
        for i, f in enumerate(files, 1):
            with open(f, encoding="utf-8") as fh: first = next((json.loads(l).get("content") for l in fh if '"role": "user"' in l), "")
            print(c(DIM, "  %d  %s  %s" % (i, os.path.basename(f)[:15], str(first)[:60])))
        if not files: return print(c(DIM, "(no saved conversation in this folder)"))
        pick = input("  number: ").strip()
        if pick.isdigit() and 1 <= int(pick) <= len(files): h.load(files[int(pick) - 1])

    @h.command("help", "this list")
    def help_(h, args):
        for n, (_, text) in sorted(h.commands.items()): print(c(DIM, "  /%-10s %s" % (n, text)))
        for n, (text, _) in sorted(h.prompts.items()): print(c(DIM, "  /%-10s %s (prompt file)" % (n, text)))
        print(c(DIM, "  /quit       leave (also Ctrl-D); Ctrl-C stops a reply"))
