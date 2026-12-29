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
import http.client
import http.server
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

import ruby

EMBED_PATHS = {"/v1/embeddings", "/embeddings"}
RERANK_PATHS = {"/v1/rerank", "/rerank", "/v1/reranking", "/reranking"}
CHAT_PATHS = {"/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/v1/messages",
              "/v1/responses", "/v1/responses/input_tokens", "/api/chat", "/api/generate"}
WANT = {"embed": "an embedding", "rerank": "a reranker", "chat": "a chat"}
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "host", "authorization", "x-api-key"}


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
        self.log_path = None

    def info(self):
        e = self.entry
        return {"state": self.state, "type": e.get("type", "chat"), "quant": e.get("quant"), "title": e.get("title"), "cards": self.cards,
                "vram_gb_est": round(self.need, 1) if self.cards else None, "inflight": self.inflight,
                "ctx": e.get("ctx"), "split": bool(e.get("split")), "error": self.error}


class Router:
    def __init__(self, reg, mdir, cards, server_bin, log_dir, idle_unload_s=0):
        self.mdir, self.cards, self.server_bin, self.log_dir = mdir, cards, server_bin, log_dir
        self.idle_unload_s = idle_unload_s
        self.cond = threading.Condition()
        self.busy = False                 # a load or unload is under way (one at a time)
        self.backends = {}
        self.alias = {}
        port = int(os.environ.get("RUBY_BACKEND_PORT", "39100"))
        for name, e in reg["models"].items():
            port = self._free_port(port)
            self.backends[name] = Backend(name, e, port)
            port += 1
            self.alias[name.lower()] = name
            for a in [e.get("model"), e.get("title"), os.path.basename(e["file"])]:
                if a:
                    self.alias.setdefault(a.lower(), name)
        self.order = list(reg["models"])
        chat = [n for n in self.order if self.typ(n) == "chat"]
        self.default = os.environ.get("RUBY_DEFAULT_MODEL") or (chat[0] if chat else None)
        self.embed_idle_s = float(os.environ.get("RUBY_EMBED_IDLE_MIN", "15")) * 60
        self.parent_hip = [x for x in (os.environ.get("HIP_VISIBLE_DEVICES") or "").split(",") if x.strip()]
        self.load_timeout = float(os.environ.get("RUBY_LOAD_TIMEOUT", "900"))
        self.queue_timeout = float(os.environ.get("RUBY_QUEUE_TIMEOUT", "600"))
        os.makedirs(log_dir, exist_ok=True)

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
        m = model.lower()
        if m in self.alias:
            return self.alias[m]
        if m.endswith(":latest") and m[:-7] in self.alias:   # Ollama clients add :latest
            return self.alias[m[:-7]]
        return None

    def need_gb(self, b):
        e = b.entry
        ctx = e.get("ctx") or ruby.AUTO_CTX
        n = ruby.need_gb(e["vram"], ctx, e.get("kv"), bool(e.get("split")))
        if not e.get("ctx"):              # g9-server lowers an unset context to what fits: never more than a card
            n = min(n, max(ruby.usable_gb(c) for c in self.cards) if self.cards else n)
        return n

    def reserved(self, skip=()):
        r = [0.0] * len(self.cards)
        for b in self.backends.values():
            if b.state in ("loading", "ready", "stopping") and b not in skip:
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
        idle = sorted((x for x in self.backends.values() if x.state == "ready" and x.inflight == 0 and x is not b),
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

    def acquire(self, name):
        """the ready backend for name, with a request counted on it; loads (and unloads others) as needed."""
        b = self.backends[name]
        deadline = time.time() + self.queue_timeout + self.load_timeout
        while True:
            act = None
            with self.cond:
                if b.state == "ready" and b.proc and b.proc.poll() is not None:
                    log("%s: its g9-server exited (code %s); see %s" % (name, b.proc.returncode, b.log_path))
                    b.state, b.cards, b.proc = "unloaded", [], None
                if b.state == "ready":
                    b.inflight += 1
                    b.last_used = time.time()
                    return b
                if b.state == "failed" and time.time() - b.failed_at < 10:
                    raise LoadError("%s failed to load: %s" % (name, b.error))
                if b.state in ("loading", "stopping") or self.busy:
                    pass
                elif not self.could_ever_fit(b):
                    raise LoadError("%s does not fit these cards even with every other model unloaded (about %.1f GB "
                                    "a card; cards: %s)" % (name, self.need_gb(b), ", ".join(c["label"] for c in self.cards)), 507)
                else:
                    pl = self.place(b)
                    if pl:
                        b.cards, b.need = pl
                        b.state, b.error = "loading", None
                        self.busy = True
                        act = ("load", b)
                    else:
                        vs = self.victims(b)
                        if vs:
                            for v in vs:
                                v.state = "stopping"
                            self.busy = True
                            act = ("evict", vs)
                if act is None:
                    if time.time() > deadline:
                        raise LoadError("timed out waiting for the cards (other models busy) to load %s" % name)
                    self.cond.wait(1.0)
                    continue
            # outside the lock
            if act[0] == "evict":
                for v in act[1]:
                    log("unloading %s (least recently used, idle %.0f s) to make room for %s" % (v.name, time.time() - v.last_used, name))
                    self._stop(v)
                with self.cond:
                    self.busy = False
                    self.cond.notify_all()
            else:
                self._start(b)

    def release(self, b):
        with self.cond:
            b.inflight -= 1
            b.last_used = time.time()
            self.cond.notify_all()

    def _start(self, b):
        e = b.entry
        args, env_extra = ruby.server_args(e, self.mdir, host="127.0.0.1", port=b.port)
        argv = shlex.split(self.server_bin) + args + (["--alias", b.name] if self.typ(b.name) == "chat" else [])
        env = dict(os.environ)
        env.pop("G9_VRAM_LIMIT_GB", None)            # the router plans the cards; a ballast per process would stack
        env.pop("API_KEY", None)
        env.update(env_extra)
        if all(self.cards[c].get("hip_env") is not None for c in b.cards):
            # the card's number among every GPU this process's ROCR_VISIBLE_DEVICES shows (a display Radeon counts)
            cards = [str(self.cards[c]["hip_env"]) for c in b.cards]
        else:                                        # RUBY_HIP_MAP=0: 2.1.2 (gfx906 indices)
            cards = [self.parent_hip[c] if c < len(self.parent_hip) else str(c) for c in b.cards]
        env["HIP_VISIBLE_DEVICES"] = ",".join(cards)
        if e.get("split"):
            env["G9_SPLIT"] = env_extra.get("G9_SPLIT", "1,0")
        b.log_path = os.path.join(self.log_dir, "%s.log" % b.name.replace("/", "_"))
        log("loading %s on card%s %s (about %.1f GB a card of %s planned): %s" % (
            b.name, "s" if len(b.cards) > 1 else "", ",".join(map(str, b.cards)), b.need,
            "/".join("%.1f" % ruby.usable_gb(self.cards[c]) for c in b.cards), " ".join(argv)))
        t0 = time.time()
        err = None
        try:
            lf = open(b.log_path, "ab")
            lf.write(("\n==== %s %s\n" % (time.strftime("%F %T"), " ".join(argv))).encode())
            lf.flush()
            b.proc = subprocess.Popen(argv, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                      start_new_session=True)
            lf.close()
        except OSError as ex:
            err = "could not start %s: %s" % (self.server_bin, ex)
        while err is None:
            if b.proc.poll() is not None:
                err = "g9-server exited with code %s while loading:\n%s" % (b.proc.returncode, self._tail(b))
                break
            if time.time() - t0 > self.load_timeout:
                err = "not up after %.0f s:\n%s" % (self.load_timeout, self._tail(b))
                self._kill(b)
                break
            try:
                c = http.client.HTTPConnection("127.0.0.1", b.port, timeout=5)
                c.request("GET", "/health")
                r = c.getresponse()
                r.read()
                c.close()
                if r.status == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.5)
        with self.cond:
            if err:
                b.state, b.error, b.failed_at, b.cards, b.proc = "failed", err, time.time(), [], None
                log("%s failed to load: %s" % (b.name, err))
            else:
                b.state, b.loaded_at, b.last_used = "ready", time.time(), time.time()
                log("%s ready in %.0f s (port %d)" % (b.name, time.time() - t0, b.port))
            self.busy = False
            self.cond.notify_all()

    def _tail(self, b, n=15):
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

    def _stop(self, b):
        self._kill(b)
        time.sleep(1.0)                    # let the driver hand the VRAM back
        with self.cond:
            b.state, b.cards, b.proc, b.need = "unloaded", [], None, 0.0
            self.cond.notify_all()
        log("%s unloaded" % b.name)

    def unload(self, name, wait_s=60):
        b = self.backends[name]
        deadline = time.time() + wait_s
        with self.cond:
            while b.state == "loading" or self.busy or (b.state == "ready" and b.inflight > 0):
                if time.time() > deadline:
                    raise LoadError("%s is busy" % name, 409)
                self.cond.wait(1.0)
            if b.state != "ready":
                if b.state == "failed":
                    b.state = "unloaded"
                return False
            b.state = "stopping"
            self.busy = True
        log("unloading %s (asked)" % name)
        self._stop(b)
        with self.cond:
            self.busy = False
            self.cond.notify_all()
        return True

    def housekeeping(self):
        while True:
            time.sleep(10)
            todo = []
            with self.cond:
                for b in self.backends.values():
                    if b.state == "ready" and b.proc and b.proc.poll() is not None:
                        log("%s: its g9-server exited (code %s); see %s" % (b.name, b.proc.returncode, b.log_path))
                        b.state, b.cards, b.proc = "unloaded", [], None
                        self.cond.notify_all()
                    elif (self.idle_limit(b) and b.state == "ready" and b.inflight == 0 and not self.busy and
                          time.time() - b.last_used > self.idle_limit(b)):
                        todo.append(b.name)
            for n in todo:
                try:
                    log("%s idle for %.0f min" % (n, self.idle_limit(self.backends[n]) / 60))
                    self.unload(n, wait_s=0)
                except LoadError:
                    pass

    def shutdown(self):
        for b in self.backends.values():
            if b.proc:
                self._kill(b)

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

    def __init__(self, *args):
        super().__init__(*args)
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

    def acquire(self, name):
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
                    return target
                if target.state == "failed" and time.time() - target.failed_at < 10:
                    raise LoadError("%s failed to load: %s" % (name, target.error) if target.error
                                    else "worker cooling down after failed start")
                source = next((b.name for b in self.backends.values()
                               if b.state == "ready"), None)
                self.current = dict(source=source, target=name, phase="checking")
            return self._switch(target, source, start)
        finally:
            self.transition.release()

    def _switch(self, target, source, start):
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
                result = super().acquire(name)
            except LoadError:
                if source:
                    self._set_phase("restoring")
                    try:
                        self.check_memory(self.backends[source])
                        self.release(super().acquire(source))
                        outcome = "restored"
                    except LoadError:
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
    request_timeout = 3600.0
    max_body = 100 << 20  # match cpp-httplib in g9-server

    def log_message(self, fmt, *a):
        if os.environ.get("RUBY_ACCESS_LOG"):
            sys.stderr.write("ruby serve: %s %s\n" % (self.address_string(), fmt % a))

    # ---------------------------------------------------------------------------------------------------- replies

    def send_json(self, status, obj):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def error(self, status, msg, typ="invalid_request_error"):
        self.send_json(status, {"error": {"message": msg, "type": typ, "code": status}})

    def authorized(self):
        if not self.api_key:
            return True
        a = self.headers.get("Authorization", "")
        k = a[7:] if a.startswith("Bearer ") else self.headers.get("x-api-key", "")
        import hmac
        return hmac.compare_digest(k.encode(), self.api_key.encode())

    def reject_body(self, status, msg, typ="invalid_request_error"):
        # Unread bytes must never become another request on this connection.
        self.close_connection = True
        self.error(status, msg, typ)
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

    # ---------------------------------------------------------------------------------------------------- routes

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        R = self.router
        if u.path in ("/", "/health"):
            return self.send_json(200, {"status": "ok", "models": {n: b.state for n, b in R.backends.items()}})
        if not self.authorized():
            return self.error(401, "invalid API key", "authentication_error")
        if u.path in ("/v1/models", "/models"):
            data = [dict({"id": n, "object": "model", "created": int(R.backends[n].loaded_at or time.time()),
                          "owned_by": "ruby", "ruby": R.backends[n].info()},
                         **({"meta": {"kind": ruby.KIND[R.typ(n)]}} if R.typ(n) != "chat" else {})) for n in R.order]
            return self.send_json(200, {"object": "list", "data": data})
        if u.path.startswith("/v1/models/"):
            n = R.resolve(urllib.parse.unquote(u.path[len("/v1/models/"):]))
            if not n:
                return self.error(404, "no such model")
            return self.send_json(200, {"id": n, "object": "model", "created": int(time.time()), "owned_by": "ruby",
                                        "ruby": R.backends[n].info()})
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
        self.proxy(n, b"")

    def do_DELETE(self):
        self.do_POST()

    def do_PUT(self):
        self.do_POST()

    def do_POST(self):
        if not self.accept_body():
            return
        u = urllib.parse.urlsplit(self.path)
        R = self.router
        try:
            body = self.read_body()
        except OverflowError:
            return self.reject_body(413, "request body too large")
        except (ValueError, OSError):
            return self.reject_body(400, "could not read the request body")
        model = None
        if body:
            try:
                j = json.loads(body)
                if isinstance(j, dict):
                    model = j.get("model")
                    if not model and u.path.startswith("/api/") and ruby.switch("RUBY_SERVE_OLLAMA"):
                        model = j.get("name")         # Ollama's older field (/api/show, /api/pull ...)
            except ValueError:
                pass
        if u.path in ("/ruby/load", "/ruby/unload"):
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
            except LoadError as e:
                return self.error(e.status, str(e), "server_error")
        want = "embed" if u.path in EMBED_PATHS else "rerank" if u.path in RERANK_PATHS else             "chat" if u.path in CHAT_PATHS else None
        if want in ("embed", "rerank") and not any(R.typ(x) == want for x in R.order):
            return self.error(501, "%s are not enabled: no %s model is recorded (ruby pull %s, or ruby add NAME FILE --type %s)"
                              % ("embeddings" if want == "embed" else "reranking", ruby.KIND[want],
                                 "qwen3-embedding" if want == "embed" else "qwen3-reranker", want), "not_supported_error")
        n = R.resolve(model) if model else R.of_type(want or "chat")
        if not n:
            return self.error(404, "model %r is not served here; models: %s" % (model, ", ".join(R.order)), "not_found_error")
        if want and R.typ(n) != want:
            return self.error(400, "%s is %s model; %s needs %s model (%s)" % (
                n, WANT[R.typ(n)], u.path, WANT[want], ", ".join(x for x in R.order if R.typ(x) == want) or "none recorded"))
        self.proxy(n, body)

    # ---------------------------------------------------------------------------------------------------- proxy

    def proxy(self, name, body):
        R = self.router
        try:
            b = R.acquire(name)
        except LoadError as e:
            return self.error(e.status, str(e), "server_error")
        up = None
        try:
            up = http.client.HTTPConnection("127.0.0.1", b.port, timeout=self.request_timeout)
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            hdr["Content-Length"] = str(len(body))
            try:
                up.request(self.command, self.path, body=body if (body or self.command != "GET") else None, headers=hdr)
                r = up.getresponse()
            except (OSError, http.client.HTTPException) as e:
                return self.error(502, "%s: no answer from its g9-server (%s)" % (name, e), "server_error")
            self.send_response(r.status, r.reason)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            length = r.getheader("Content-Length")
            if length is not None and r.getheader("Transfer-Encoding") is None:
                data = r.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
                return
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True      # the client hung up: closing the upstream stops the generation
        except socket.timeout:
            self.close_connection = True
            log("%s: no data for %.0f s; request dropped" % (name, self.request_timeout))
        finally:
            if up:
                up.close()
            R.release(b)


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(a):
    mdir = ruby.models_dir(a.models_dir)
    rpath = ruby.registry_path(mdir, a.registry)
    reg = ruby.load_registry(rpath)
    if not reg["models"]:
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
    R = router(reg, mdir, cards, a.server_bin, os.environ.get("RUBY_LOG_DIR", "/tmp/ruby-serve"), a.idle_unload * 60)
    Handler.router, Handler.api_key = R, key or None
    Handler.request_timeout = float(os.environ.get("RUBY_REQUEST_TIMEOUT", "3600"))
    srv = Server((a.host, a.port), Handler)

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
            except LoadError as e:
                log("--preload %s: %s" % (rn, e))
        threading.Thread(target=pre, daemon=True).start()
    log("listening on http://%s:%d/v1 (default model %s)%s" % (a.host, a.port, R.default, ", API key required" if key else ""))
    try:
        srv.serve_forever()
    finally:
        R.shutdown()
        log("stopped")
    return 0
