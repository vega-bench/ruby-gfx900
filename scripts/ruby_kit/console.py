"""An optional, loopback-only console. The inference listener does not serve these routes."""
import hmac
import http.client
import http.server
import json
import os
import secrets
from pathlib import Path
import threading

from .monitor import Monitor, report
from .playground import Turns

ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/app.css": ("app.css", "text/css"), "/gem.svg": ("gem.svg", "image/svg+xml"),
          "/install.js": ("install.js", "text/javascript"), "/profiles.js": ("profiles.js", "text/javascript"),
          "/playground.js": ("playground.js", "text/javascript")}
ROOT = Path(__file__).with_name("web")


def matches(sent, expected):
    return bool(expected and sent and hmac.compare_digest(sent.encode(), expected.encode()))


class Console(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # no secrets or prompts in logs

    def headers_for(self, status, kind, size=None):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def reply(self, code, data):
        body = json.dumps(data, allow_nan=False).encode()
        self.headers_for(code, "application/json", len(body))
        self.wfile.write(body)

    def fail(self, code, tag, message):
        self.reply(code, {"error": {"code": tag, "message": message}})

    def guard(self, post=False):
        host = self.headers.get("Host")
        if host not in self.server.hosts or self.headers.get("Origin", "http://" + str(host)) != "http://" + str(host):
            self.fail(403, "origin", "Open the console on its own loopback address.")
            return False
        if post and (self.headers.get("Origin") != "http://" + host or self.headers.get_content_type() != "application/json"):
            self.fail(403, "origin", "Actions require same-origin JSON.")
            return False
        if not post and self.path in ASSETS:
            return True
        if not matches(self.headers.get("Authorization"), "Bearer " + self.server.key):
            self.fail(401, "unauthorised", "Connect using the Ruby server API key.")
            return False
        return True

    def admin(self):
        return matches(self.headers.get("X-Ruby-Model-Admin-Key"), self.server.admin)

    def do_GET(self):
        if not self.guard():
            return
        if self.path in ASSETS:
            name, typ = ASSETS[self.path]
            body = (ROOT / name).read_bytes()
            self.headers_for(200, typ, len(body))
            self.wfile.write(body)
        elif self.path == "/ruby/v1/overview":
            view = dict(self.server.monitor.snapshot(), version=self.server.version, inference_port=self.server.endpoint[1],
                        admin=self.admin(), controls=bool(self.server.admin), source=self.server.source)
            if self.admin():
                import ruby_ops
                view["ops"] = ruby_ops.snapshot(self.server.router)
            self.reply(200, view)
        elif self.path == "/ruby/v1/support":
            self.reply(200, report(self.server.monitor.snapshot()))
        else:
            self.fail(404, "not_found", "Unknown console route.")

    def do_POST(self):
        if not self.guard(True):
            return
        try:
            if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
                raise ValueError
            n = int(self.headers["Content-Length"])
            if not 0 < n <= (6 << 20 if self.path == "/ruby/v1/play" else 16384):
                return self.fail(413, "size", "Request exceeds the console size limit.")
            body = json.loads(self.rfile.read(n), parse_constant=lambda _: None)
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, RecursionError, OSError):
            return self.fail(400, "invalid_request", "Expected a JSON object.")
        if self.path == "/ruby/v1/turn" and body == {}:
            ticket = self.server.router.play_turns.reserve()
            if not ticket:
                return self.fail(429, "busy", "Too many outstanding turns. Try again in a minute.")
            return self.reply(200, {"ticket": ticket})
        if self.path == "/ruby/v1/stop":
            if (set(body) != {"ticket"} or not isinstance(body["ticket"], str)
                    or not self.server.router.play_turns.finish(body["ticket"], stop=True)):
                return self.fail(409, "stale", "This turn is no longer active.")
            return self.reply(200, {"stopped": True})
        if self.path in ("/ruby/v1/install", "/ruby/v1/profiles", "/ruby/v1/doctor"):
            if not self.admin():
                return self.fail(403, "forbidden", "Connect with the separate model admin key.")
            if self.path == "/ruby/v1/install":
                from .console_install import handle
            elif self.path == "/ruby/v1/profiles":
                from .console_profiles import handle
            else:
                from .console_doctor import handle
            status, result = handle(self.server, body)
            return self.reply(status, result)
        if self.path == "/ruby/v1/library":
            if not self.admin():
                return self.fail(403, "forbidden", "File inspection requires the model admin key.")
            model = body.get("model")
            router = self.server.router
            if set(body) != {"model"} or not isinstance(model, str) or model not in router.backends:
                return self.fail(400, "invalid_model", "Select a registered model.")
            if not self.server.inspection.acquire(blocking=False):
                return self.fail(409, "busy", "A file check is in progress.")
            try:
                import ruby
                from . import library
                from .common import KitError
                row = library.inventory(router.mdir, {model: router.backends[model].entry}, ruby)[0]
                # File names, model metadata, diagnostic text and paths stay on the host.
                files = [{k: f[k] for k in ("role", "status", "bytes")} for f in row["files"]]
                return self.reply(200, {"files": files, "storage_bytes": row["storage_bytes"],
                                        "problems": len(row["problems"])})
            except (KitError, OSError, ValueError, KeyError, TypeError, OverflowError, IndexError):
                return self.fail(422, "inspection_failed", "Check the files on the host with ruby library list.")
            finally:
                self.server.inspection.release()
        if self.path == "/ruby/v1/action":
            if not self.admin():
                return self.fail(403, "forbidden", "Connect with the separate model admin key.")
            import ruby_ops
            try:
                result = ruby_ops.action(self.server.router, body)
            except (ValueError, RuntimeError, KeyError, TypeError):
                return self.fail(409, "conflict", "The operation could not complete. Refresh and check model state.")
            return self.reply(200, result)
        if self.path == "/ruby/v1/plan":
            from .plan224 import plan
            try:
                if (not isinstance(body.get("cards"), list) or not 1 <= len(body["cards"]) <= 2 or
                        any(type(x) not in (int, float) or not 0 < x <= 512 for x in body["cards"])):
                    raise ValueError
                if "registered" in body:
                    if not self.admin():
                        return self.fail(403, "forbidden", "Reading a registered GGUF requires the model admin key.")
                    name, router = body["registered"], self.server.router
                    if not isinstance(name, str) or name not in router.backends or router.typ(name) != "chat":
                        raise ValueError
                    if not self.server.inspection.acquire(blocking=False):
                        return self.fail(409, "busy", "A file check is in progress.")
                    try:
                        import ruby
                        from .configure import registered_preview
                        from .common import KitError
                        from .gguf import GGUFError
                        result = registered_preview(ruby, router.mdir, router.backends[name].entry, body)
                    except (KitError, GGUFError, OSError, IndexError):
                        return self.fail(422, "inspection_failed", "Check the model files and selected layout with ruby configure on the host.")
                    finally:
                        self.server.inspection.release()
                    return self.reply(200, result)
                return self.reply(200, plan(body))
            except (ValueError, TypeError, KeyError, OverflowError, ArithmeticError, AttributeError):
                return self.fail(400, "invalid_plan", "Check the model, layout and memory budget.")
        if self.path == "/ruby/v1/play":
            return self.play(body)
        self.fail(404, "not_found", "Unknown console route.")

    def play(self, body):
        # Only this fixed route on our own listener. No client-supplied destinations or headers.
        ticket = body.pop("ticket", None)
        allowed = {"model", "messages", "max_tokens", "temperature", "tools", "response_format", "stream"}
        if (set(body) - allowed or not isinstance(body.get("model"), str)
                or body["model"] not in self.server.router.backends or self.server.router.typ(body["model"]) != "chat"):
            return self.fail(400, "invalid_chat", "Select a registered chat model.")
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.server.key}
        turns = self.server.router.play_turns
        if ticket is not None:
            nonce = isinstance(ticket, str) and turns.claim(ticket)
            if not nonce:
                return self.fail(409, "stale", "This turn expired or was already used.")
            headers["X-Ruby-Play"] = nonce
        h = http.client.HTTPConnection(*self.server.endpoint, timeout=300)
        sent = False
        try:
            h.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
            res = h.getresponse()
            typ = "text/event-stream" if res.getheader("Content-Type", "").startswith("text/event-stream") else "application/json"
            self.headers_for(res.status, typ)
            sent = True
            while True:
                data = res.read1(65536)
                if not data:
                    break
                self.wfile.write(data)
        except (OSError, http.client.HTTPException):
            if not sent:
                self.fail(502, "unavailable", "The router did not respond.")
        finally:
            h.close()
            if ticket:
                turns.finish(ticket, stop=True)


def start(router, inference, handler, port, *, read=None, simulated=False):
    if not handler.api_key:
        raise ValueError("Set API_KEY or API_KEY_FILE to enable the console")
    host, api_port = inference.server_address[:2]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Console)
    srv.endpoint = ("127.0.0.1" if host == "0.0.0.0" else host, api_port)
    srv.hosts = {"%s:%s" % (h, srv.server_port) for h in ("127.0.0.1", "localhost")}
    router.ops.collect_timings = True
    router.play_turns = Turns(router)
    srv.management_lock = threading.Lock()
    srv.profile_key = secrets.token_bytes(32)
    srv.inspection = threading.Lock()
    srv.router, srv.key = router, handler.api_key
    srv.admin = handler.models_admin_key if handler.models_admin_enabled else None
    srv.monitor = Monitor(router, **({"read": read} if read else {}))
    srv.source = "simulation" if simulated else "router"
    srv.version = os.getenv("RUBY_VERSION", "2.2.4")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
