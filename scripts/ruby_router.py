#!/usr/bin/env python3
"""ruby serve: one OpenAI-compatible endpoint for many models (Python standard library only).

Every model recorded in ruby-models.json (`ruby pull`, `ruby add`) is served under its name. A request's "model" picks
the model; its g9-server is started on demand on 127.0.0.1 and the request (streaming included) is passed through.
When a model doesn't fit next to the ones loaded, the least recently used idle ones are unloaded first. Which models
fit together is planned from the measured VRAM numbers in the manifest (weights, buffers, KV a token), card by card;
g9-server's own fit check still runs on every load.

  GET  /v1/models          every recorded model (with "ruby": {"state", "cards", ...})
  GET  /health, GET /      the router's state ({"status": "ok", "models": {name: state}})
  POST any path            routed by the JSON body's "model" (OpenAI, Anthropic and Ollama bodies all carry one);
                           without one: the only loaded model, else the first recorded one
  GET  other paths         passed to the most recently used loaded model (?model=NAME picks one)
  POST /ruby/load, /ruby/unload {"model": NAME}    load or unload by hand
  GET  /ruby/status        the cards and what is reserved on them
  POST /v1/embeddings, /v1/rerank (/rerank, /reranking, /v1/reranking)   routed to the embedding / reranker models
                           (type embed / rerank: g9-server --embed / --rerank); without "model", the only one of that
                           type. They stay loaded beside a chat model when they fit and unload after RUBY_EMBED_IDLE_MIN
                           idle minutes (default 15). No such model recorded: 501 not_supported_error.

Settings (env): API_KEY (clients must send "Authorization: Bearer KEY" or "x-api-key: KEY"), RUBY_BACKEND_PORT
(first backend port, default 39100), RUBY_LOAD_TIMEOUT (s, default 900), RUBY_QUEUE_TIMEOUT (s a request waits for
busy models to free the cards, default 600), RUBY_REQUEST_TIMEOUT (s of silence from a backend, default 3600),
RUBY_SINGLE_RESIDENT (one worker at a time, default off; see docs/single-resident.md),
RUBY_LOG_DIR (backend logs, default /tmp/ruby-serve), RUBY_DEFAULT_MODEL.
"""
from contextlib import closing
import hmac
import http.client
import http.server
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

import ruby
import ruby_models_api
import ruby_ops

EMBED_PATHS = {"/v1/embeddings", "/embeddings"}
RERANK_PATHS = {"/v1/rerank", "/rerank", "/v1/reranking", "/reranking"}
CHAT_PATHS = {"/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/v1/messages",
              "/api/chat", "/api/generate"}
CONSOLE_ROUTES = {"library", "overview", "support", "action", "plan", "play",
                  "turn", "stop", "install", "profiles", "doctor"}
WANT = {"embed": "an embedding", "rerank": "a reranker", "chat": "a chat"}
# The Gemini API names its model in the path. google-genai for Python uses /v1 for the calls when it is given only a base_url
GEMINI = re.compile(r"/v1(?:beta)?/models/([^/:]{1,256})(:[A-Za-z]+)?$")
GEMINI_V1 = re.compile(r"/v1/models/[^/:]{1,256}:(generateContent|streamGenerateContent|countTokens)$")


def is_gemini(path):
    return path.startswith("/v1beta/") or bool(GEMINI_V1.match(path))


KEYED = ("G9_RESPONSES_STATE", "G9_RESPONSES_COMPACT", "G9_RESPONSES_WS")
SNAPSHOT = {"/ruby/v1/capabilities", "/ruby/v1/slots", "/ruby/v1/cache", "/ruby/v1/telemetry", "/ruby/v1/scheduler"}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "host", "authorization", "x-api-key", "x-goog-api-key",
       "x-ruby-model-admin-key", "x-ruby-request-id", "x-ruby-strict-mode", "x-ruby-require-strict",
       "x-ruby-error-code", "x-ruby-remedy", "x-ruby-play"}


def console_route(path):
    prefix = "/ruby/v1/"
    decoded = urllib.parse.unquote(path)
    return decoded.startswith(prefix) and decoded[len(prefix):].partition("/")[0] in CONSOLE_ROUTES


def log(msg):
    print("ruby serve: " + msg, file=sys.stderr, flush=True)


class LoadError(Exception):
    def __init__(self, msg, status=503):
        super().__init__(msg)
        self.status = status


class Backend:
    def __init__(self, name, entry, port):
        self.name, self.entry, self.port = name, entry, port
        self.state = "unloaded"           # unloaded | loading | ready | stopping | failed
        self.proc = None
        self.inflight = 0
        self.last_used = 0.0
        self.cards = []
        self.need = 0.0                   # GB reserved on each of self.cards
        self.error = None
        self.failed_at = 0.0
        self.loaded_at = 0.0
        self.n_ctx = None                 # the context a slot has, as its running server reports it
        self.log_path = None
        self.recovery_failures = 0
        self.retry_at = 0.0
        self.failure_code = None

    def info(self):
        e = self.entry
        return {"state": self.state, "type": e.get("type", "chat"), "quant": e.get("quant"), "title": e.get("title"), "cards": self.cards,
                "vram_gb_est": round(self.need, 1) if self.cards else None, "inflight": self.inflight,
                "ctx": e.get("ctx"), "slots": e.get("slots", 1), "split": bool(e.get("split")), "error": "backend launch failed" if self.error else None}

    def context(self):
        """{"n_ctx": tokens a request can use}, as g9-server's own model list has it: the running server's figure, else the
        recorded one. {} while an automatic context is not known yet."""
        e = self.entry
        n = (self.n_ctx if self.state == "ready" else None) or e.get("ctx" if e.get("type", "chat") == "chat" else "embed_ctx")
        return {"n_ctx": n} if isinstance(n, int) and n > 0 else {}


class Router:
    def __init__(self, reg, mdir, cards, server_bin, log_dir, idle_unload_s=0, *, console_managed=False):
        self.mdir, self.cards, self.server_bin, self.log_dir = mdir, cards, server_bin, log_dir
        self.registry_path = ruby.registry_path(mdir)
        self.play_turns = None
        self.idle_unload_s = idle_unload_s
        self.cond = threading.Condition()
        self.stopping = False
        self.shutdown_lock = threading.Lock()
        self.busy = False                 # a load or unload is under way (one at a time)
        self.backends = {}
        self.alias = {}
        port = int(os.environ.get("RUBY_BACKEND_PORT", "39100"))
        lower = [n.lower() for n in reg["models"]]
        for name, e in reg["models"].items():
            port = self._free_port(port)
            self.backends[name] = Backend(name, e, port)
            port += 1
            # two names that differ in case only: each answers to its exact spelling, the lower-case form to neither
            self.alias[name.lower()] = name if lower.count(name.lower()) == 1 else None
            for a in [e.get("model"), e.get("title"), os.path.basename(e["file"])]:
                if a:
                    self.alias.setdefault(a.lower(), name)
        self.order = list(reg["models"])
        self.ops = ruby_ops.Operations(self.order, console_managed=console_managed)
        chat = [n for n in self.order if self.typ(n) == "chat"]
        self.default = os.environ.get("RUBY_DEFAULT_MODEL") or (chat[0] if chat else None)
        self.embed_idle_s = float(os.environ.get("RUBY_EMBED_IDLE_MIN", "15")) * 60
        self.parent_hip = [x for x in (os.environ.get("HIP_VISIBLE_DEVICES") or "").split(",") if x.strip()]
        self.load_timeout = float(os.environ.get("RUBY_LOAD_TIMEOUT", "900"))
        self.queue_timeout = float(os.environ.get("RUBY_QUEUE_TIMEOUT", "600"))
        os.makedirs(log_dir, exist_ok=True)
        # RUBY_BACKEND_KEY=1: the model servers get a private API key (key file, never in argv or logs) and the
        # router sends it on every backend request. Clients still authenticate to the router; the keyed features
        # (X-Ruby-Session prompt cache, Responses history/compaction) then work behind ruby serve. Off by default:
        # 2.2.4 starts its model servers without a key.
        self.backend_key = None
        self.backend_key_file = None
        if os.environ.get("RUBY_BACKEND_KEY") == "1":
            self.backend_key = os.environ.get("RUBY_BACKEND_API_KEY") or secrets.token_hex(32)
            self.backend_key_file = os.path.join(log_dir, ".backend-key")
            try:
                os.unlink(self.backend_key_file)     # an old file may be readable by others
            except FileNotFoundError:
                pass
            with os.fdopen(os.open(self.backend_key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as kf:
                kf.write(self.backend_key)

    @staticmethod
    def _free_port(p):
        while True:
            s = socket.socket()
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                p += 1
            finally:
                s.close()

    # ------------------------------------------------------------------------------------------------- names, fit

    def typ(self, name):
        return self.backends[name].entry.get("type", "chat")

    def of_type(self, want):
        """the model for a request of this type without a "model": the only one, else the most recently used loaded
        one, else the first recorded (chat: RUBY_DEFAULT_MODEL first)."""
        names = [n for n in self.order if self.typ(n) == want]
        if want == "chat" and self.ops.selected in names:
            return self.ops.selected
        if want == "chat" and os.environ.get("RUBY_DEFAULT_MODEL") in names:
            return os.environ["RUBY_DEFAULT_MODEL"]
        ready = sorted((self.backends[n] for n in names if self.backends[n].state == "ready"), key=lambda b: -b.last_used)
        if len(names) == 1 or not ready:
            return names[0] if names else None
        return ready[0].name

    def idle_limit(self, b):
        if "idle_unload_min" in b.entry:
            return float(b.entry["idle_unload_min"]) * 60
        return self.embed_idle_s if self.typ(b.name) != "chat" else self.idle_unload_s

    def resolve(self, model):
        if not model:
            return self.of_type("chat")
        if not isinstance(model, str):
            return None
        for m in (model, model[:-7]) if model.lower().endswith(":latest") else (model,):   # Ollama clients add :latest
            if m in self.backends:
                return m
            if m.lower() in self.alias:
                return self.alias[m.lower()]
        return None

    def need_gb(self, b):
        e = b.entry
        ctx = e.get("ctx") or ruby.AUTO_CTX
        kv, split = e.get("kv"), bool(e.get("split"))
        one = ruby.need_gb(e["vram"], ctx, kv, split)
        n = ruby.need_gb(e["vram"], ctx, kv, split, e.get("slots", 1))
        if not self.cards:
            return n
        most = max(ruby.usable_gb(c) for c in self.cards)
        # g9-server lowers an unset context to what fits: never more than a card. The estimate runs 2 to 4 GB high, so
        # extra slots alone never refuse a model that fits with one: it gets a whole card and g9-server's own check decides.
        return min(n, most) if not e.get("ctx") or one <= most else n

    def reserved(self, skip=()):
        r = [0.0] * len(self.cards)
        for b in self.backends.values():
            if (b.state in ("loading", "ready", "stopping") or b.proc) and b not in skip:
                for c in b.cards:
                    r[c] += b.need
        return r

    def place(self, b, skip=()):
        """(cards, need a card) for b with the backends in skip unloaded, or None."""
        need = self.need_gb(b)
        r = self.reserved(skip)
        free = [(ruby.usable_gb(c) - r[c["index"]], c["index"]) for c in self.cards]
        fits = sorted((f, i) for f, i in free if f >= need)
        if b.entry.get("split"):
            if len(fits) < 2:
                return None
            two = sorted(fits, reverse=True)[:2]     # the two emptiest cards; far = the first, home = the second
            return [two[0][1], two[1][1]], need
        if not fits:
            return None
        return [fits[0][1]], need                    # best fit: the fullest card it fits on

    def victims(self, b):
        """the least recently used idle models to unload so b fits, or None if unloading every idle one isn't enough."""
        idle = sorted((x for x in self.backends.values() if x.state == "ready" and x.inflight == 0 and x is not b
                       and not self.ops.blocked(x.name)),
                      key=lambda x: x.last_used)
        out = []
        for v in idle:
            out.append(v)
            if self.place(b, out):
                # drop any that turned out not to be needed (an earlier one on a card b doesn't use)
                for w in list(out[:-1]):
                    trial = [x for x in out if x is not w]
                    if self.place(b, trial):
                        out = trial
                return out
        return None

    def could_ever_fit(self, b):
        return self.place(b, list(self.backends.values())) is not None

    # --------------------------------------------------------------------------------------------- load / unload

    def _reserve_load(self, b, placement):
        b.cards, b.need = placement
        b.state, b.error = "loading", None
        self.ops.rotate(b.name)
        self.busy = True

    def _record_failure(self, b, code):
        b.failure_code = code
        b.recovery_failures += 1
        b.retry_at = time.monotonic() + min(30, 2 ** min(b.recovery_failures, 5))
        b.state = "quarantined" if b.recovery_failures >= 3 else "failed"

    def _recovery_error(self, b, message, remedy):
        if b.failure_code == "backend_file_missing":
            return ruby_ops.RequestError(503, b.failure_code, "The backend failed to load: no such file.",
                                         "Check the registered model files and server executable, then reload the model.")
        return ruby_ops.RequestError(503, b.failure_code or "backend_failed", message, remedy)

    def _check_exit(self, b):
        """Reap a dead process by identity under cond, preserving outstanding request leases."""
        if b.state != "ready" or not b.proc or b.proc.poll() is None:
            return False
        log("%s: its g9-server exited (code %s); see %s" % (b.name, b.proc.returncode, b.log_path))
        if time.time() - b.loaded_at >= 300:
            b.recovery_failures = 0
        b.cards, b.proc, b.n_ctx = [], None, None
        b.failed_at = time.time()
        self.ops.rotate(b.name)
        self._record_failure(b, "backend_exited")
        self.cond.notify_all()
        return True

    def _admission_result(self, b):
        """Immediate result if admission cannot or need not start. Caller holds cond."""
        if self.stopping:
            return 503, None
        self._check_exit(b)
        info = ruby_models_api.record(self, b)
        if self.ops.blocked(b.name):
            return 409, None
        if info["state"] == "ready":
            return 200, info
        if self.busy or b.state in ("loading", "stopping") or b.inflight or b.proc:
            return 409, None
        if b.state == "failed" and time.time() - b.failed_at < 10:
            return 503, None
        return None

    def load_available(self, b):
        """Load an operator-configured backend using only spare capacity."""
        with self.cond:
            result = self._admission_result(b)
            if result is not None:
                return result

        # File metadata can be slow on a mounted volume. Keep inference free to acquire.
        available = not (b.entry.get("args") or b.entry.get("env")) and ruby_models_api.local_files(self, b)
        with self.cond:
            result = self._admission_result(b)
            if result is not None:
                return result
            if not available:
                return 501, None
            placement = self.place(b, (b,))
            if placement is None:
                return 409, None
            b.recovery_failures = 0
            self._reserve_load(b, placement)
        # _start owns completion and wakes any inference waiter. It never evicts.
        self._start(b)
        with self.cond:
            info = ruby_models_api.record(self, b)
            return (200, info) if info["state"] == "ready" else (503, None)

    def acquire(self, name, req=None, *, ready_only=False):
        """Lease a ready backend. Inference can load or evict unless ready_only is set."""
        b = self.backends[name]
        # RUBY_QUEUE_TIMEOUT counts the wait for capacity. The time this model itself takes to load, whoever asked for it,
        # comes out of RUBY_LOAD_TIMEOUT instead.
        deadline = time.monotonic() + self.queue_timeout
        load_left = self.load_timeout
        loading_own_model = False
        while True:
            act = None
            with self.cond:
                if self.stopping:
                    raise ruby_ops.RequestError(503, "router_stopping", "The Ruby router is stopping.",
                                                "Reconnect after the router has restarted.")
                if req is not None and req.cancelled:
                    raise ruby_ops.RequestError(409, "request_cancelled", "This request was cancelled.",
                                                "Send a new request if the result is still needed.")
                if self.ops.blocked(name):
                    raise ruby_ops.RequestError(409, "model_switching", "This model is switching.",
                                                "Wait for the switch to finish and retry.")
                self._check_exit(b)
                if ready_only and b.state != "ready":
                    raise ruby_ops.RequestError(503, "model_not_ready", "The requested model is not ready.",
                                                "Check the model state or explicitly load it before reading diagnostics.")
                eligible = self.ops.eligible(req, b)
                if eligible and b.state == "ready":
                    b.inflight += 1
                    b.last_used = time.time()
                    if req is not None:
                        req.state = "running"
                        req.generation = self.ops.generations[name]
                        if self.ops.collect_timings:
                            req.queue_ms = round((time.monotonic() - req.created) * 1000, 3)
                    return b
                if b.state in ("failed", "quarantined"):
                    exited = b.failure_code == "backend_exited"
                    if req is not None and (b.state == "quarantined" or (exited and not self.ops.auto_restart)):
                        raise self._recovery_error(b, "The model backend requires operator recovery.",
                                                   "Check the saved launch and ask the operator to reload the model.")
                    immediate = exited and self.ops.restart_immediately
                    backing_off = req is not None and not immediate and time.monotonic() < b.retry_at
                    if b.proc or loading_own_model or backing_off:
                        raise self._recovery_error(b, "The model backend failed or is waiting to recover.",
                                                   "Wait for recovery or ask the operator to check the saved launch.")
                if not eligible or b.state in ("loading", "stopping", "ready") or self.busy or b.inflight:
                    pass
                elif not self.could_ever_fit(b):
                    raise LoadError("%s does not fit these cards even with every other model unloaded (about %.1f GB "
                                    "a card; cards: %s)" % (name, self.need_gb(b), ", ".join(c["label"] for c in self.cards)), 507)
                else:
                    pl = self.place(b)
                    if pl:
                        if req is None:
                            b.recovery_failures = 0
                        self._reserve_load(b, pl)
                        act = ("load", b)
                    else:
                        vs = self.victims(b)
                        if vs:
                            for v in vs:
                                v.state = "stopping"
                            self.busy = True
                            act = ("evict", vs)
                if act is None:
                    began, loading = time.monotonic(), b.state == "loading"
                    remaining = deadline - began + (load_left if loading else 0)
                    if remaining <= 0:
                        raise ruby_ops.RequestError(503, "model_busy", "Timed out waiting for model capacity.",
                                                    "Wait for other requests to finish and retry.")
                    self.cond.wait(min(remaining, 1.0))
                    if loading:
                        spent = min(load_left, time.monotonic() - began)
                        load_left -= spent
                        deadline += spent
                    continue
            # outside the lock
            if act[0] == "evict":
                try:
                    cards = {i for v in act[1] for i in v.cards}
                    before, gone = self._vram(cards), sum(v.need * len(v.cards) for v in act[1])
                    for v in act[1]:
                        log("unloading %s (least recently used) to make room for %s" % (v.name, name))
                        self._stop(v, settle=False)   # nothing loads before all are gone: busy is set
                    self._settle(cards, before, gone)
                except (OSError, subprocess.SubprocessError):
                    raise ruby_ops.RequestError(503, "unload_failed", "Could not stop a backend.",
                                                "Ask the operator to check the backend process.") from None
                finally:
                    with self.cond:
                        for v in act[1]:
                            if v.state == "stopping":
                                v.state = "ready"
                        self.busy = False
                        self.cond.notify_all()
            else:
                loading_own_model = True
                if req is None:
                    began = time.monotonic()
                    self._start(b)
                    deadline += time.monotonic() - began
                else:
                    try:
                        threading.Thread(target=self._start, args=(b,), daemon=True).start()
                    except RuntimeError:
                        with self.cond:
                            b.state, b.cards, b.need = "unloaded", [], 0.0
                            self.busy = False
                            self.cond.notify_all()
                        raise ruby_ops.RequestError(503, "backend_start_failed", "Could not start the backend loader.",
                                                    "Retry or ask the operator to check the router.") from None

    def release(self, b):
        with self.cond:
            b.inflight -= 1
            b.last_used = time.time()
            self.cond.notify_all()

    def _spawn(self, b):
        e = b.entry
        args, env_extra = ruby.server_args(e, self.mdir, host="127.0.0.1", port=b.port)
        argv = shlex.split(self.server_bin) + args + (["--alias", b.name] if self.typ(b.name) == "chat" else [])
        if self.backend_key and "--api-key" not in argv and "--api-key-file" not in argv:
            argv += ["--api-key-file", self.backend_key_file]
        env = dict(os.environ)
        env.pop("G9_VRAM_LIMIT_GB", None)            # the router plans the cards; a ballast per process would stack
        env.pop("API_KEY", None)
        env.update(env_extra)
        env.pop("RUBY_MODEL_ADMIN_KEY", None)
        env.pop("RUBY_BACKEND_API_KEY", None)
        # The key is checked here, not in the model servers, and a server refuses to start with these and no key.
        # With a backend key the server has one, so keep the HTTP ones; WebSocket needs an Upgrade tunnel the router
        # does not provide.
        for k in KEYED:
            if env.pop(k, None) == "1":
                if self.backend_key and k != "G9_RESPONSES_WS":
                    env[k] = "1"
                else:
                    log("%s has no effect behind ruby serve (docs/api.md)" % k)
        if all(self.cards[c].get("hip_env") is not None for c in b.cards):
            # the card's number among every GPU this process's ROCR_VISIBLE_DEVICES shows (a display Radeon counts)
            cards = [str(self.cards[c]["hip_env"]) for c in b.cards]
        else:                                        # RUBY_HIP_MAP=0: 2.1.2 (gfx906 indices)
            cards = [self.parent_hip[c] if c < len(self.parent_hip) else str(c) for c in b.cards]
        env["HIP_VISIBLE_DEVICES"] = ",".join(cards)
        if e.get("split") and "G9_SPLIT" not in env_extra:
            env.pop("G9_SPLIT", None)                # server_args left it out: a tensor or row split
        b.log_path = os.path.join(self.log_dir, "%s.log" % b.name.replace("/", "_"))
        log("loading %s on card%s %s (about %.1f GB a card of %s planned): %s" % (
            b.name, "s" if len(b.cards) > 1 else "", ",".join(map(str, b.cards)), b.need,
            "/".join("%.1f" % ruby.usable_gb(self.cards[c]) for c in b.cards), " ".join(argv)))
        with open(b.log_path, "ab") as lf:
            lf.write(("\n==== %s %s\n" % (time.strftime("%F %T"), " ".join(argv))).encode())
            lf.flush()
            b.proc = subprocess.Popen(argv, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      start_new_session=True)

    def _start(self, b, *, release_busy=True):
        try:
            self._start_reserved(b)
        finally:
            with self.cond:
                if not self.stopping and b.state == "loading":
                    self._record_failure(b, "backend_start_failed")
                    if b.proc:
                        b.state = "quarantined"
                    else:
                        b.cards, b.need = [], 0.0
                if release_busy:
                    self.busy = False
                self.cond.notify_all()

    def _start_reserved(self, b):
        with self.cond:
            if self.stopping:
                return
        t0 = time.monotonic()
        err = None
        try:
            self._spawn(b)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as ex:
            err = "could not start %s: %s" % (self.server_bin, ex)
        while err is None:
            with self.cond:
                if self.stopping:
                    return
            if b.proc.poll() is not None:
                err = "g9-server exited with code %s while loading:\n%s" % (b.proc.returncode, self._tail(b))
                break
            remaining = self.load_timeout - (time.monotonic() - t0)
            if remaining <= 0:
                err = "not up after %.3g s:\n%s" % (self.load_timeout, self._tail(b))
                break
            try:
                with closing(http.client.HTTPConnection("127.0.0.1", b.port, timeout=min(5, remaining))) as c:
                    c.request("GET", "/health")
                    r = c.getresponse()
                    r.read(65536)
                    if r.status == 200:
                        break
            except (OSError, http.client.HTTPException):
                pass
            with self.cond:
                self.cond.wait_for(lambda: self.stopping,
                                   timeout=min(0.5, max(0, self.load_timeout - (time.monotonic() - t0))))
        with self.cond:
            if self.stopping:
                return
        n_ctx = None if err else self._server_ctx(b)
        if not err and b.proc.poll() is not None:
            err = "backend exited after its health check"
        if err:
            try:
                self._kill(b)
            except (OSError, subprocess.SubprocessError):
                log("%s: could not stop failed backend; retaining its reservation" % b.name)
        with self.cond:
            if self.stopping:
                return
            b.n_ctx = n_ctx
            if err:
                b.error, b.failed_at = err, time.time()
                code = "backend_file_missing" if "no such file" in err.lower() else "backend_start_failed"
                self._record_failure(b, code)
                if b.proc and b.proc.poll() is None:
                    b.state = "quarantined"
                else:
                    b.cards, b.proc = [], None
                log("%s failed to load: %s" % (b.name, err))
            else:
                b.state, b.loaded_at, b.last_used = "ready", time.time(), time.time()
                b.failure_code = None
                log("%s ready in %.0f s (port %d)" % (b.name, time.monotonic() - t0, b.port))

    def _server_ctx(self, b):
        """the context the started server really has (it lowers one that doesn't fit), or None if it doesn't say"""
        try:
            c = http.client.HTTPConnection("127.0.0.1", b.port, timeout=5)
            try:
                hdrs = {"Authorization": "Bearer " + self.backend_key} if self.backend_key else {}
                c.request("GET", "/v1/models", headers=hdrs)
                r = c.getresponse()
                d = json.loads(r.read(1 << 20))["data"][0]
            finally:
                c.close()
            n = d.get("n_ctx") or (d.get("meta") or {}).get("n_ctx")
            return n if r.status == 200 and type(n) is int and n > 0 else None
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError):
            return None

    def _tail(self, b, n=15):
        if not b.log_path:
            return "(no log)"
        try:
            with open(b.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 8192))
                lines = f.read().decode(errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except OSError:
            return "(no log)"

    def _kill(self, b):
        p = b.proc
        if not p or p.poll() is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except OSError:
            p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                p.kill()
            p.wait(10)

    def _vram(self, cards):
        """bytes in use on those cards, None when a card does not say."""
        total = 0
        try:
            for i in cards:
                with open(self.cards[i]["sysfs"] + "/mem_info_vram_used") as f:
                    total += int(f.read())
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return None
        return total if cards else None

    def _settle(self, cards, before, gone):
        """waits until the driver has handed back the VRAM of backends that ended: before is what the cards held while they ran,
        gone the GB they had reserved. Done when most of it is back and no more comes, or when nothing has moved for a second."""
        now = self._vram(cards) if before is not None else None
        if now is None:
            time.sleep(1.0)
            return
        start = still = time.monotonic()
        while time.monotonic() - start < 15:
            time.sleep(0.05)
            v = self._vram(cards)
            if v is None:
                return
            if v != now:
                now, still = v, time.monotonic()
            if time.monotonic() - still >= (0.2 if before - now >= gone * 0.6e9 else 1.0):
                return
        log("the VRAM of an unloaded model was not back after 15 s")

    def _stop(self, b, settle=True):
        cards, gone = list(b.cards), b.need * len(b.cards)
        before = self._vram(cards) if settle else None
        self._kill(b)
        if settle:
            self._settle(cards, before, gone)
        with self.cond:
            b.state, b.cards, b.proc, b.need = "unloaded", [], None, 0.0
            b.failure_code = None
            self.ops.rotate(b.name)
            self.cond.notify_all()
        log("%s unloaded" % b.name)

    def unload(self, name, wait_s=60):
        b = self.backends[name]
        deadline = time.time() + wait_s
        with self.cond:
            if self.ops.blocked(name):
                raise LoadError("%s is switching" % name, 409)
            while not self.stopping and (b.state == "loading" or self.busy or b.inflight):
                if time.time() > deadline:
                    raise LoadError("%s is busy" % name, 409)
                self.cond.wait(1.0)
            if self.stopping:
                raise LoadError("The Ruby router is stopping.", 503)
            if b.state != "ready" and not b.proc:
                if b.state in ("failed", "quarantined"):
                    b.state, b.failure_code, b.recovery_failures = "unloaded", None, 0
                    self.ops.rotate(name)
                return False
            previous = b.state
            b.state = "stopping"
            self.busy = True
        log("unloading %s (asked)" % name)
        try:
            self._stop(b)
        except (OSError, subprocess.SubprocessError):
            raise LoadError("Could not stop the backend; check its process.", 503) from None
        finally:
            with self.cond:
                if b.state == "stopping":
                    b.state = previous
                self.busy = False
                self.cond.notify_all()
        return True

    def switch_model(self, model, target, generation):
        """Select a saved chat launch. A replacement may only evict the explicitly selected source."""
        ops = self.ops
        with self.cond:
            if self.stopping:
                raise ValueError("the router is stopping")
            if model == target or model not in self.backends or target not in self.backends:
                raise ValueError("switch requires two distinct registered models")
            if any(self.typ(name) != "chat" for name in (model, target)):
                raise ValueError("switch requires chat models")
            source, dest = self.backends[model], self.backends[target]
            self._check_exit(source)
            self._check_exit(dest)
            if generation != ops.generations[model]:
                raise ValueError("stale model generation")
            if self.busy or ops.transition or dest.state in ("loading", "stopping"):
                raise ValueError("a model transition is already in progress")
            if source.state != "ready" or (ops.selected is not None and model != ops.selected):
                raise ValueError("the source is no longer the selected ready model")

            def result(outcome, *, mode=None, code=None):
                return {"action": "switch", "outcome": outcome, "mode": mode, "code": code,
                        "model": model, "target": target, "default": self.default,
                        "generations": {name: ops.generations[name] for name in (model, target)}}

            def select(mode):
                self.default = ops.selected = target
                ops.rotate(model)
                return result("switched", mode=mode)

            if dest.state == "ready":
                return select("alongside")
            if dest.inflight or dest.proc:
                return result("blocked", code="target_busy")
            placement = self.place(dest)
            replace = placement is None
            if replace:
                placement = self.place(dest, (source,))
                if placement is None:
                    return result("blocked", code="insufficient_capacity")
            ops.transition = (model, target)
            self.busy = True
            self.cond.notify_all()

        mode = "replace" if replace else "alongside"
        try:
            if replace:
                with self.cond:
                    deadline = time.monotonic() + ops.switch_timeout
                    while source.inflight and not self.stopping:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return result("blocked", mode=mode, code="drain_timeout")
                        self.cond.wait(remaining)
                    if self.stopping:
                        return result("blocked", mode=mode, code="router_stopping")
                    if self._check_exit(source) or source.state != "ready":
                        return result("failed", mode=mode, code="source_exited")
                    previous = (list(source.cards), source.need)
                    source.state = "stopping"
                try:
                    self._stop(source)
                except (OSError, subprocess.SubprocessError):
                    with self.cond:
                        source.state = "ready"
                        self._check_exit(source)
                        return result("failed", mode=mode, code="source_stop_failed")
            with self.cond:
                if self.stopping:
                    return result("blocked", mode=mode, code="router_stopping")
                dest.recovery_failures = 0
                self._reserve_load(dest, placement)
            self._start(dest, release_busy=False)
            with self.cond:
                if self.stopping:
                    return result("blocked", mode=mode, code="router_stopping")
                self._check_exit(dest)
                if dest.state == "ready":
                    return select(mode)
                if not replace:
                    return result("failed", mode=mode, code="target_start_failed")
                # Retain the transition reservation through rollback. If the failed target
                # could not be stopped, restarting on occupied cards would exceed capacity.
                if dest.proc and any(card in dest.cards for card in previous[0]):
                    return result("rollback_failed", mode=mode, code="target_stop_failed")
                source.recovery_failures = 0
                self._reserve_load(source, previous)
            self._start(source, release_busy=False)
            with self.cond:
                if self.stopping:
                    return result("blocked", mode=mode, code="router_stopping")
                self._check_exit(source)
                recovered = source.state == "ready"
                return result("restored" if recovered else "rollback_failed", mode=mode,
                              code="target_start_failed" if recovered else "source_restart_failed")
        finally:
            with self.cond:
                ops.transition = None
                self.busy = False
                self.cond.notify_all()

    def housekeeping(self):
        while True:
            time.sleep(10)
            todo = []
            with self.cond:
                if self.stopping:
                    return
                for b in self.backends.values():
                    if self._check_exit(b):
                        continue
                    if (not self.ops.blocked(b.name) and self.idle_limit(b) and b.state == "ready" and b.inflight == 0 and not self.busy and
                          time.time() - b.last_used > self.idle_limit(b)):
                        todo.append(b.name)
            for n in todo:
                try:
                    log("%s idle for %.0f min" % (n, self.idle_limit(self.backends[n]) / 60))
                    self.unload(n, wait_s=0)
                except LoadError:
                    pass

    def shutdown(self):
        with self.shutdown_lock:
            with self.cond:
                self.stopping = True
                self.cond.notify_all()
                # A lifecycle operation owns this reservation before spawning, even
                # if its worker has yet to run. Reap only after it can no longer publish.
                self.cond.wait_for(lambda: not self.busy)
            for b in self.backends.values():
                if b.proc:
                    try:
                        self._kill(b)
                    except (OSError, subprocess.SubprocessError):
                        log("%s: could not reap backend during shutdown" % b.name)
                        continue
                with self.cond:
                    b.state, b.proc, b.cards, b.need = "unloaded", None, [], 0.0

    def ollama_tag(self, n):
        """an Ollama /api/tags entry for a recorded model, from the registry (no backend needed)."""
        e = self.backends[n].entry
        size = 0
        for f in e.get("files", [e["file"]]):
            try:
                size += os.path.getsize(ruby.model_path(self.mdir, f))
            except OSError:
                pass
        try:
            mt = os.path.getmtime(ruby.model_path(self.mdir, e["file"]))
        except OSError:
            mt = time.time()
        arch = e.get("arch") or ""
        return {"name": n, "model": n, "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(mt)), "size": size,
                "digest": "", "details": {"parent_model": "", "format": "gguf", "family": arch, "families": [arch],
                                          "parameter_size": "", "quantization_level": e.get("quant") or ""}}

    def status(self):
        r = self.reserved()
        return {"cards": [{"index": c["index"], "label": c["label"], "usable_gb": round(ruby.usable_gb(c), 1),
                           "reserved_gb": round(r[c["index"]], 1)} for c in self.cards],
                "models": {n: b.info() for n, b in self.backends.items()}, "default": self.default}


def available_mib(meminfo="/proc/meminfo", cgroup_proc="/proc/self/cgroup", cgroup_root="/sys/fs/cgroup"):
    """Conservative Linux headroom, including a visible cgroup v2 memory cap."""
    try:
        available = int(Path(meminfo).read_text().split("MemAvailable:")[1].split()[0]) // 1024
        root = Path(cgroup_root)
        if (root / "cgroup.controllers").exists():
            v2 = next((line[3:] for line in Path(cgroup_proc).read_text().splitlines()
                       if line.startswith("0::")), None)
            if v2 is None:
                return 0
            relative = v2.lstrip("/")
            if ".." in Path(relative).parts:
                return 0
            group = root / relative
            if not group.is_dir():
                # Containers with --cgroupns=host report a host-relative path while mounting their own subtree at root.
                group = root
            while group != root.parent:
                limit = group / "memory.max"
                if limit.exists() and (cap := limit.read_text().strip()) != "max":
                    used = int((group / "memory.current").read_text())
                    available = min(available, (int(cap) - used) // 2**20)
                group = group.parent
        return max(0, available)
    except (OSError, ValueError, IndexError):
        return 0


class SingleResidentRouter(Router):
    """Serialize transitions, never inference or release. A failed switch never reroutes the request."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transition = threading.Lock()
        self.current = self.last = None
        for b in self.backends.values():
            limit = b.entry.get("min_available_mib", 0)
            if type(limit) is not int or limit < 0:
                ruby.die("invalid min_available_mib for %s: %r (want a nonnegative integer)" % (b.name, limit))

    def status(self):
        with self.cond:
            return dict(super().status(), switch=self.current, last_switch=self.last)

    def _set_phase(self, phase):
        with self.cond:
            self.current = dict(self.current, phase=phase)

    def unload(self, name, wait_s=60):
        start = time.monotonic()
        if not self.transition.acquire(timeout=wait_s):
            raise LoadError("switch in progress", 409)
        try:
            return super().unload(name, max(0, wait_s - (time.monotonic() - start)))
        finally:
            self.transition.release()

    def check_memory(self, b):
        limit = b.entry.get("min_available_mib", 0)
        if limit and available_mib() < limit:
            raise LoadError("insufficient host memory headroom")

    def acquire(self, name, req=None, *, ready_only=False):
        if ready_only:
            return super().acquire(name, req, ready_only=True)
        start = time.monotonic()
        if not self.transition.acquire(timeout=self.queue_timeout):
            raise LoadError("switch queue timeout")
        try:
            with self.cond:
                target = self.backends[name]
                for b in self.backends.values():
                    if b.state == "ready" and b.proc and b.proc.poll() is not None:
                        log("%s: its g9-server exited (code %s); see %s" % (b.name, b.proc.returncode, b.log_path))
                        b.state, b.cards, b.proc, b.need = "unloaded", [], None, 0.0
                if target.state == "ready":
                    target.inflight += 1
                    target.last_used = time.time()
                    if req is not None:
                        req.state = "running"
                        req.generation = self.ops.generations[name]
                    return target
                if target.state == "failed" and time.time() - target.failed_at < 10:
                    raise LoadError("%s failed to load: %s" % (name, target.error) if target.error
                                    else "worker cooling down after failed start")
                source = next((b.name for b in self.backends.values()
                               if b.state == "ready"), None)
                self.current = dict(source=source, target=name, phase="checking")
            return self._switch(target, source, start, req)
        finally:
            self.transition.release()

    def _switch(self, target, source, start, req=None):
        name = target.name
        outcome = "failed"
        try:
            if not self.could_ever_fit(target):
                raise LoadError("model does not fit these cards", 507)
            if source:
                self._set_phase("draining")
                super().unload(source, max(0, self.queue_timeout - (time.monotonic() - start)))
            self._set_phase("loading")
            started = False
            try:
                self.check_memory(target)
                started = True
                result = super().acquire(name, req)
            except (LoadError, ruby_ops.RequestError):
                if source:
                    self._set_phase("restoring")
                    try:
                        self.check_memory(self.backends[source])
                        self.release(super().acquire(source))
                        outcome = "restored"
                    except (LoadError, ruby_ops.RequestError):
                        log("could not restore " + source)
                    if started:
                        with self.cond:
                            if target.state == "failed":
                                target.failed_at = time.time()
                raise
            outcome = "ready"
            return result
        finally:
            with self.cond:
                self.last = dict(source=source, target=name, outcome=outcome,
                                 seconds=round(time.monotonic() - start, 3))
                self.current = None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ruby-serve/1"
    router = None
    api_key = None
    models_admin_key = None
    models_admin_enabled = False
    request_timeout = 3600.0
    max_body = 100 << 20  # match cpp-httplib in g9-server

    def handle_one_request(self):
        self.reply_request_id = None
        try:
            super().handle_one_request()
        except ConnectionError:
            self.close_connection = True

    def log_message(self, fmt, *a):
        if os.environ.get("RUBY_ACCESS_LOG"):
            sys.stderr.write("ruby serve: %s %s\n" % (self.address_string(), fmt % a))

    # ---------------------------------------------------------------------------------------------------- replies

    def send_json(self, status, obj, *, no_store=False, error_info=None):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        if self.reply_request_id:
            self.send_header("X-Ruby-Request-ID", self.reply_request_id)
        if error_info:
            self.send_header("X-Ruby-Error-Code", error_info[0])
            self.send_header("X-Ruby-Remedy", error_info[1])
        if self.close_connection:
            self.send_header("Connection", "close")
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def error(self, status, msg, typ="invalid_request_error"):
        self.send_json(status, {"error": {"message": msg, "type": typ, "code": status}})

    def operational_error(self, error, request_id=None):
        request_id = request_id or secrets.token_hex(16)
        self.reply_request_id = request_id
        gemini = is_gemini(urllib.parse.urlsplit(self.path).path)
        detail = {"message": str(error), "code": error.status, "ruby_code": error.code,
                  "request_id": request_id, "remedy": error.remedy}
        if gemini:
            detail["status"] = {400: "INVALID_ARGUMENT", 413: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 404: "NOT_FOUND",
                                429: "RESOURCE_EXHAUSTED", 501: "UNIMPLEMENTED"}.get(error.status, "UNAVAILABLE")
        else:
            detail["type"] = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error",
                              413: "invalid_request_error", 429: "rate_limit_error",
                              501: "not_supported_error"}.get(error.status, "server_error")
        self.send_json(error.status, {"error": detail}, error_info=(error.code, error.remedy))

    def load_error(self, error, request_id=None):
        if error.status == 507:
            problem = ruby_ops.RequestError(507, "model_does_not_fit", "The model does not fit the available capacity.",
                                            "Choose a smaller model, context, or compatible split.")
        else:
            problem = ruby_ops.RequestError(error.status, "model_busy" if error.status == 409 else "backend_failed",
                                            "The model could not complete its lifecycle operation.",
                                            "Wait for active requests or ask the operator to check the saved launch.")
        return self.operational_error(problem, request_id)

    def authorized(self):
        if not self.api_key:
            return True
        a = self.headers.get("Authorization", "")
        k = a[7:] if a.startswith("Bearer ") else self.headers.get("x-api-key", "")
        if is_gemini(urllib.parse.urlsplit(self.path).path):    # the header Google's SDKs send, there only
            k = self.headers.get("x-goog-api-key", k)
        return hmac.compare_digest(k.encode(), self.api_key.encode())

    def reject_body(self, status, msg, typ="invalid_request_error"):
        # Unread bytes must never become another request on this connection.
        self.close_connection = True
        code, remedy = {
            401: ("unauthorized", "Supply a valid API key."),
            413: ("body_too_large", "Reduce the request body or attachments."),
        }.get(status, ("invalid_request", "Check the request body and HTTP framing."))
        self.operational_error(ruby_ops.RequestError(status, code, msg, remedy))
        return False

    def accept_body(self):
        if not self.authorized():
            return self.reject_body(401, "invalid API key", "authentication_error")
        lengths = self.headers.get_all("Content-Length", [])
        encodings = self.headers.get_all("Transfer-Encoding", [])
        if encodings:
            if lengths or len(encodings) != 1 or encodings[0].strip().lower() != "chunked":
                return self.reject_body(400, "invalid request framing")
            self.body_length = None
        else:
            raw = lengths[0].strip() if lengths else "0"
            if len(lengths) > 1 or not raw.isascii() or not raw.isdecimal():
                return self.reject_body(400, "invalid content length")
            raw = raw.lstrip("0") or "0"
            if len(raw) > len(str(self.max_body)) or int(raw) > self.max_body:
                return self.reject_body(413, "request body too large")
            self.body_length = int(raw)
        return True

    def handle_expect_100(self):
        path = urllib.parse.urlsplit(self.path).path
        if console_route(path) or ruby_models_api.model_route(path):
            return True         # the final answer takes the place of "100 Continue"
        if self.command in ("POST", "PUT", "DELETE") and not self.accept_body():
            return False
        return super().handle_expect_100()

    def read_body(self):
        def exact(n):
            data = self.rfile.read(n)
            if len(data) != n:
                raise ValueError
            return data

        if self.body_length is not None:
            return exact(self.body_length)
        out = bytearray()
        while True:
            line = self.rfile.readline(8192)
            digits = line[:-2].split(b";", 1)[0].strip()
            if not line.endswith(b"\r\n") or not digits or digits.strip(b"0123456789abcdefABCDEF"):
                raise ValueError
            size = int(digits, 16)
            if size > self.max_body - len(out):
                raise OverflowError
            if not size:
                # Discard trailers up to a bounded final empty line.
                remaining = 65536
                while remaining:
                    line = self.rfile.readline(remaining)
                    if line == b"\r\n":
                        return out
                    if not line.endswith(b"\r\n") or b":" not in line:
                        raise ValueError
                    remaining -= len(line)
                raise ValueError
            out.extend(exact(size))
            if exact(2) != b"\r\n":
                raise ValueError

    def gemini_error(self, status, msg):
        self.send_json(status, {"error": {"code": status, "status": {401: "UNAUTHENTICATED", 404: "NOT_FOUND"}.get(status, "INVALID_ARGUMENT"), "message": msg}})

    def gemini_model(self, n):
        ctx = self.router.backends[n].context().get("n_ctx") or ruby.AUTO_CTX
        return {"name": "models/" + n, "displayName": n, "baseModelId": n, "inputTokenLimit": ctx, "outputTokenLimit": ctx,
                "supportedGenerationMethods": ["generateContent", "streamGenerateContent", "countTokens"]}

    def gemini(self, u, body):
        """/v1beta/...: the list and a model's entry are answered here (nothing is loaded for them), the rest by its server"""
        if not self.authorized():
            return self.gemini_error(401, "invalid or missing API key")
        chat = [n for n in self.router.order if self.router.typ(n) == "chat"]
        if u.path == "/v1beta/models" and self.command in ("GET", "HEAD"):
            return self.send_json(200, {"models": [self.gemini_model(n) for n in chat]})
        m = GEMINI.match(u.path)
        n = self.router.resolve(urllib.parse.unquote(m.group(1))) if m else None
        if n not in chat:
            return self.gemini_error(404, "no such model or Gemini endpoint; models: " + ", ".join(chat))
        if not m.group(2) and self.command in ("GET", "HEAD"):
            return self.send_json(200, self.gemini_model(n))
        self.path = "/v1beta/models/%s%s%s" % (urllib.parse.quote(n, safe=""), m.group(2) or "", "?" + u.query if u.query else "")
        self.proxy(n, body)

    # ---------------------------------------------------------------------------------------------------- routes

    def console_not_found(self):
        # The inference port never consumes console payloads or forwards them upstream.
        self.close_connection = True
        return self.send_json(404, {"error": {"message": "No such endpoint.",
                                              "type": "not_found_error", "code": 404}}, no_store=True)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        if console_route(u.path):
            return self.console_not_found()
        # API81 management owns this subtree. Never forward it to a backend.
        if ruby_models_api.model_route(u.path):
            return ruby_models_api.serve(self, u)
        R = self.router
        if is_gemini(u.path):
            return self.gemini(u, b"")
        if u.path in ("/", "/health"):
            return self.send_json(200, {"status": "ok", "models": {n: b.state for n, b in R.backends.items()}})
        if not self.authorized():
            return self.operational_error(ruby_ops.RequestError(
                401, "unauthorized", "Invalid API key.", "Supply a valid API key."))
        if u.path in ("/v1/models", "/models"):
            data = [dict({"id": n, "object": "model", "created": int(R.backends[n].loaded_at or time.time()),
                          "owned_by": "ruby", "ruby": R.backends[n].info()}, **R.backends[n].context(),
                         **({"meta": {"kind": ruby.KIND[R.typ(n)]}} if R.typ(n) != "chat" else {})) for n in R.order]
            return self.send_json(200, {"object": "list", "data": data})
        if u.path.startswith("/v1/models/"):
            n = R.resolve(urllib.parse.unquote(u.path[len("/v1/models/"):]))
            if not n:
                return self.error(404, "no such model")
            return self.send_json(200, dict({"id": n, "object": "model", "created": int(time.time()), "owned_by": "ruby",
                                             "ruby": R.backends[n].info()}, **R.backends[n].context()))
        if u.path == "/ruby/status":
            return self.send_json(200, R.status())
        if u.path in ("/api/tags", "/api/version") and ruby.switch("RUBY_SERVE_OLLAMA"):
            # Ollama clients ask these first, before any model is loaded (RUBY_SERVE_OLLAMA=0: passed to a loaded model)
            if u.path == "/api/version":
                return self.send_json(200, {"version": "0.13.0"})
            return self.send_json(200, {"models": [R.ollama_tag(n) for n in R.order]})
        q = urllib.parse.parse_qs(u.query)
        if "model" in q:
            n = R.resolve(q["model"][0])
        else:
            live = sorted((b for b in R.backends.values() if b.state == "ready"), key=lambda b: -b.last_used)
            n = live[0].name if live else None
        if not n:
            return self.error(503, "no model is loaded; send a request with \"model\" first, or ?model=NAME")
        if u.path in SNAPSHOT and u.query:
            self.path = u.path                   # native snapshots refuse query parameters; ?model= only picked the backend
        self.proxy(n, b"")

    def do_DELETE(self):
        self.do_POST()

    def do_PUT(self):
        self.do_POST()

    def do_POST(self):
        u = urllib.parse.urlsplit(self.path)
        if console_route(u.path):
            return self.console_not_found()
        # API81 management owns this subtree and checks its own requests. Never forward it to a backend.
        if ruby_models_api.model_route(u.path):
            return ruby_models_api.serve(self, u)
        if not self.accept_body():
            return
        R = self.router
        try:
            body = self.read_body()
        except OverflowError:
            return self.reject_body(413, "request body too large")
        except (ValueError, OSError):
            return self.reject_body(400, "could not read the request body")
        if is_gemini(u.path):
            return self.gemini(u, body)
        model, j = None, None
        if body:
            try:
                j = json.loads(body)
                if isinstance(j, dict):
                    model = j.get("model")
                    if not model and u.path.startswith("/api/") and ruby.switch("RUBY_SERVE_OLLAMA"):
                        model = j.get("name")         # Ollama's older field (/api/show, /api/pull ...)
            except (ValueError, RecursionError):
                pass
        if model is not None and not isinstance(model, str):
            return self.operational_error(ruby_ops.RequestError(
                400, "invalid_model", "The model field must be a string.", "Choose an ID from /v1/models."))
        fim = u.path in ruby_ops.FIM_ALIASES
        if fim:
            if self.command != "POST":
                return self.operational_error(ruby_ops.RequestError(
                    405, "unsupported_method", "FIM requires POST.", "Send a JSON POST request."))
            try:
                body = ruby_ops.fim_body(u.path, j)
            except ValueError as e:
                return self.operational_error(ruby_ops.RequestError(
                    400, "invalid_fim", str(e), "Check the editor's FIM request fields."))
        if u.path in ("/ruby/load", "/ruby/unload"):
            if self.models_admin_enabled or getattr(self, "console_enabled", False):
                key = self.headers.get("X-Ruby-Model-Admin-Key", "")
                if not self.models_admin_enabled or not hmac.compare_digest(key.encode(), self.models_admin_key.encode()):
                    return self.error(403, "model administration requires a separate admin key", "permission_error")
            if not isinstance(model, str) or not model.strip():
                return self.operational_error(ruby_ops.RequestError(
                    400, "invalid_model", "Name the model to load or unload.", "Send {\"model\": \"NAME\"} with an ID from /v1/models."))
            n = R.resolve(model)
            if not n:
                return self.error(404, "no such model %r" % model)
            try:
                if u.path == "/ruby/load":
                    b = R.acquire(n)
                    R.release(b)
                    return self.send_json(200, {"model": n, "state": b.state, "cards": b.cards})
                done = R.unload(n)
                return self.send_json(200, {"model": n, "unloaded": done})
            except ruby_ops.RequestError as e:
                return self.operational_error(e)
            except LoadError as e:
                return self.load_error(e)
        if u.path in EMBED_PATHS:
            want = "embed"
        elif u.path in RERANK_PATHS:
            want = "rerank"
        else:
            want = "chat" if fim or u.path in CHAT_PATHS else None
        if want in ("embed", "rerank") and not any(R.typ(x) == want for x in R.order):
            return self.operational_error(ruby_ops.RequestError(
                501, "unsupported_model_type", "%s are not enabled: no %s model is recorded."
                % ("Embeddings" if want == "embed" else "Reranking", ruby.KIND[want]),
                "Register a compatible model with ruby add or ruby pull."))
        n = R.resolve(model) if model else R.of_type(want or "chat")
        if not n:
            return self.operational_error(ruby_ops.RequestError(
                404, "model_not_found", "The requested model is not served here.", "Choose an ID from /v1/models."))
        if want and R.typ(n) != want:
            return self.operational_error(ruby_ops.RequestError(
                400, "unsupported_model_type", "The selected model is %s model. This endpoint needs %s model." % (WANT[R.typ(n)], WANT[want]),
                "Choose a compatible model from /v1/models."))
        strict = ruby_ops.strict_requested(j)
        j = None                                     # the parsed copy of a long prompt is not needed while the reply runs
        if fim:
            self.path = "/v1/completions"
        if strict or u.path == "/infill":
            self.proxy(n, body, native_fim=u.path == "/infill", strict=strict)
        else:
            self.proxy(n, body)

    # ---------------------------------------------------------------------------------------------------- proxy

    def proxy(self, name, body, *, native_fim=False, strict=False):
        if self.command == "POST" and self.headers.get("X-Ruby-Require-Strict") == "1":
            return self.operational_error(ruby_ops.RequestError(
                501, "strict_unavailable", "The router cannot certify strict schema enforcement for this backend.",
                "Use a deployment with verified enforcement, or explicitly accept best-effort behavior."))
        R = self.router
        req = None
        b = None
        sent = False
        up = None

        def cancelled():
            with R.cond:
                return req.cancelled

        def error_for_cancel():
            return ruby_ops.RequestError(409, "request_cancelled", "This request was cancelled.",
                                         "Send a new request if the result is still needed.")

        def headers(response, length=None, data=b""):
            nonlocal sent
            sent = True
            self.send_response(response.status, response.reason)
            for k, v in response.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("X-Ruby-Request-ID", req.id)
            if strict:
                self.send_header("X-Ruby-Strict-Mode", "backend-dependent")
            if response.status >= 400:
                code, remedy = ruby_ops.backend_error(response.status, data)
                self.send_header("X-Ruby-Error-Code", code)
                self.send_header("X-Ruby-Remedy", remedy)
            if length is None:
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("X-Accel-Buffering", "no")
            else:
                self.send_header("Content-Length", str(length))
            self.end_headers()

        try:
            reading = self.command in ("GET", "HEAD")   # /metrics, /slots, /v1/diag: what ruby top, bench and doctor poll
            req = R.ops.begin(R, name, reading)
            if R.play_turns and self.headers.get("X-Ruby-Play"):
                R.play_turns.bind(self.headers["X-Ruby-Play"], req)
            b = R.acquire(name, req, ready_only=reading)
            up = http.client.HTTPConnection("127.0.0.1", b.port, timeout=self.request_timeout)
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            hdr["Content-Length"] = str(len(body))
            if R.backend_key:
                hdr["Authorization"] = "Bearer " + R.backend_key
            if native_fim:
                hdr = {k: v for k, v in hdr.items() if k.lower() != "accept-encoding"}
            up.connect()
            # The response's socket file keeps this transport alive even when http.client
            # detaches it for a backend that sends Connection: close.
            with R.cond:
                if req.cancelled:
                    raise error_for_cancel()
                req.upstream = up.sock
            up.request(self.command, self.path, body=body if (body or self.command != "GET") else None, headers=hdr)
            with up.getresponse() as response:
                if R.ops.collect_timings:
                    with R.cond:
                        req.first_byte_ms = round((time.monotonic() - req.created) * 1000, 3)
                if cancelled():
                    raise error_for_cancel()
                native = native_fim and response.status == 200
                length = response.getheader("Content-Length")
                if self.command == "HEAD" or response.status in (204, 304):
                    headers(response, length or 0)
                    return
                if length is not None and response.getheader("Transfer-Encoding") is None:
                    data = response.read()
                    if native:
                        data = json.dumps(ruby_ops.native_fim_result(data)).encode()
                    timings = (ruby_ops.chat_timings(data) if R.ops.collect_timings and response.status == 200 and
                               urllib.parse.urlsplit(self.path).path in ("/v1/chat/completions", "/chat/completions") else {})
                    with R.cond:
                        if req.cancelled:
                            raise error_for_cancel()
                        req.state = "responding"
                        req.timings = timings
                    headers(response, len(data), data)
                    self.wfile.write(data)
                    return
                with R.cond:
                    if req.cancelled:
                        raise error_for_cancel()
                    req.downstream = self.connection
                headers(response)
                chunks = ruby_ops.native_fim_stream(response) if native else iter(lambda: response.read1(65536), b"")
                observe = None
                if (R.ops.collect_timings and response.status == 200 and
                        urllib.parse.urlsplit(self.path).path in ("/v1/chat/completions", "/chat/completions")):
                    observe = ruby_ops.StreamTimings()
                for chunk in chunks:
                    if observe:
                        observe.feed(chunk, req, R.cond)
                    if cancelled():
                        raise error_for_cancel()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                with R.cond:
                    if req.cancelled:
                        raise error_for_cancel()
                    req.state = "responding"
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except ruby_ops.RequestError as e:
            if sent:
                self.close_connection = True
            else:
                self.operational_error(e, req.id if req else None)
        except LoadError as e:
            self.load_error(e, req.id if req else None)
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError, RecursionError) as e:
            if b is not None:
                with R.cond:
                    R._check_exit(b)
            if sent:
                self.close_connection = True
            else:
                if req and cancelled():
                    error = error_for_cancel()
                elif isinstance(e, socket.timeout):
                    error = ruby_ops.RequestError(504, "backend_timeout", "The backend did not respond in time.",
                                                  "Check backend status and the request size before starting a new request.")
                else:
                    error = ruby_ops.RequestError(502, "backend_unavailable", "The model backend did not return a complete response.",
                                                  "Check backend status before starting a new request.")
                try:
                    self.operational_error(error, req.id if req else None)
                except OSError:
                    self.close_connection = True
        finally:
            with R.cond:
                if req is not None:
                    req.state = "responding"
                    req.upstream = None
                    req.downstream = None
            if up is not None:
                up.close()
            if req is not None:
                R.ops.finish(R, req, b)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(a):
    mdir = ruby.models_dir(a.models_dir)
    rpath = ruby.registry_path(mdir, a.registry)
    reg = ruby.load_registry(rpath)
    if not reg["models"] and not getattr(a, "console_port", 0):
        ruby.die("no models recorded in %s: run `ruby pull MODEL` (or `ruby add NAME FILE`) first" % rpath)
    for n, e in reg["models"].items():
        if not os.path.isfile(ruby.model_path(mdir, e["file"])):
            log("warning: %s: %s is missing" % (n, ruby.model_path(mdir, e["file"])))
    cards = ruby.detect_cards(a.vram)
    if not cards:
        ruby.die("no gfx906 GPU found (in Docker: --device=/dev/kfd --device=/dev/dri)")
    key = os.environ.get("API_KEY")
    kf = os.environ.get("API_KEY_FILE")
    if kf:
        with open(kf) as f:
            key = f.read().strip()
    router = SingleResidentRouter if ruby.switch("RUBY_SINGLE_RESIDENT", False) else Router
    R = router(reg, mdir, cards, a.server_bin, os.environ.get("RUBY_LOG_DIR", "/tmp/ruby-serve"),
               a.idle_unload * 60, console_managed=bool(getattr(a, "console_port", None)))
    R.registry_path = rpath
    Handler.router, Handler.api_key = R, key or None
    Handler.models_admin_key = os.environ.get("RUBY_MODEL_ADMIN_KEY")
    Handler.models_admin_enabled = ruby_models_api.admin_enabled(
        Handler.api_key, Handler.models_admin_key, os.environ.get("RUBY_MODEL_ADMIN") == "1")
    Handler.request_timeout = float(os.environ.get("RUBY_REQUEST_TIMEOUT", "3600"))
    srv = Server((a.host, a.port), Handler)
    console = None
    Handler.console_enabled = bool(getattr(a, "console_port", 0))
    if Handler.console_enabled:
        from ruby_kit.console import start
        console = start(R, srv, Handler, a.console_port)
        log("console listening at http://127.0.0.1:%d/" % console.server_port)

    def stop(*_):
        log("stopping")
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    threading.Thread(target=R.housekeeping, daemon=True).start()
    log("%d model%s from %s on %s: %s" % (len(R.order), "s" if len(R.order) > 1 else "", rpath,
        ", ".join("card %d %s" % (c["index"], c["label"]) for c in cards), ", ".join(R.order)))
    for n in a.preload:
        rn = R.resolve(n)
        if not rn:
            ruby.die("--preload %s: not recorded" % n)
        def pre(rn=rn):
            try:
                R.release(R.acquire(rn))
            except (LoadError, ruby_ops.RequestError) as e:
                log("--preload %s: %s" % (rn, e))
        threading.Thread(target=pre, daemon=True).start()
    log("listening on http://%s:%d/v1 (default model %s)%s" % (a.host, a.port, R.default, ", API key required" if key else ""))
    try:
        srv.serve_forever()
    finally:
        if console:
            console.shutdown()
            console.server_close()
        R.shutdown()
        log("stopped")
    return 0
