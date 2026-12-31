"""Protected model inventory and admission for ruby serve."""
import hmac
import os
import urllib.parse

import ruby

ROOT = "/ruby/v1/models"
KINDS = {"chat": "chat", **ruby.KIND}


def canonical_route(path):
    return path == ROOT or path.startswith(ROOT + "/")


def model_route(path):
    return canonical_route(path) or ("%" in path and canonical_route(urllib.parse.unquote(path)))


def admin_enabled(api_key, admin_key, opt_in):
    return bool(opt_in and api_key and admin_key and
                not hmac.compare_digest(api_key.encode(), admin_key.encode()))


def record(router, backend):
    entry = backend.entry
    kind = router.typ(backend.name)
    state = backend.state
    if state == "ready" and backend.proc and backend.proc.poll() is not None:
        state = "unloaded"
    ctx = entry.get("ctx" if kind == "chat" else "embed_ctx")
    return {"id": backend.name, "kind": KINDS[kind], "state": state,
            "context_tokens": ctx if type(ctx) is int and ctx > 0 else None}


def local_files(router, backend):
    entry = backend.entry
    files = [entry["file"], *entry.get("files", [])]
    files.extend(entry[key] for key in ("mmproj", "mtp_head") if entry.get(key))
    return all(os.path.isfile(ruby.model_path(router.mdir, file)) for file in files)


def serve(handler, url):
    def reply(status, data):
        return handler.send_json(status, data, no_store=True)

    def error(status, message, kind="invalid_request_error"):
        return reply(status, {"error": {"message": message, "type": kind, "code": status}})

    # Management accepts no payloads. Close on a framed body without consuming it.
    body = (handler.headers.get_all("Content-Length", []) not in ([], ["0"]) or
            "Transfer-Encoding" in handler.headers)
    if body:
        handler.close_connection = True
    if not handler.api_key or not handler.authorized():
        return error(401, "a configured API key is required", "authentication_error")
    if "?" in handler.path or body:
        return error(400, "model routes do not accept a query or request body")
    if not canonical_route(url.path):
        return error(404, "no such model endpoint", "not_found_error")

    router = handler.router
    enabled = handler.models_admin_enabled
    if handler.command in ("GET", "HEAD") and url.path == ROOT:
        with router.cond:
            data = [record(router, router.backends[name]) for name in router.order]
        return reply(200, {"schema_version": 1, "data": data, "lifecycle": {"load": enabled, "unload": False}})

    target = url.path[len(ROOT) + 1:]
    if handler.command == "POST":
        if not enabled:
            return error(501, "model lifecycle administration is disabled", "not_supported_error")
        keys = handler.headers.get_all("X-Ruby-Model-Admin-Key", [])
        if len(keys) != 1 or not hmac.compare_digest(keys[0].encode(), handler.models_admin_key.encode()):
            return error(403, "a separate model admin key is required", "permission_error")
        target, sep, action = target.rpartition("/")
        if not sep or action not in ("load", "unload"):
            return error(404, "no such model action", "not_found_error")
    elif handler.command in ("GET", "HEAD"):
        action = None
    else:
        return error(405, "unsupported model request method")

    try:
        name = urllib.parse.unquote(target, errors="strict")
    except UnicodeError:
        return error(400, "model ID must be UTF-8")
    backend = router.backends.get(name)
    if not backend:
        return error(404, "no such model", "not_found_error")
    if action == "unload":
        return error(501, "safe unload is unavailable", "not_supported_error")
    if action == "load":
        status, model = router.load_available(backend)
        if status == 409:
            return error(409, "model transition busy or insufficient spare capacity")
        if status == 501:
            return error(501, "model is not configured for local admission", "not_supported_error")
        if status == 503:
            return error(503, "configured model did not start", "server_error")
    else:
        with router.cond:
            model = record(router, backend)
    return reply(200, {"schema_version": 1, "model": model})
