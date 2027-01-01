"""Router operations. Only call the public functions behind local admin authentication."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import os
import secrets
import socket
import time


MAX_SNAPSHOT = 256
AGE_STEP_S = 5


class RequestError(Exception):
    def __init__(self, status, code, message, remedy):
        super().__init__(message)
        self.status, self.code, self.remedy = status, code, remedy


@dataclass
class Request:
    id: str
    model: str
    generation: str
    created: float
    state: str = "queued"
    priority: int = 0
    upstream: object = field(default=None, repr=False)
    downstream: object = field(default=None, repr=False)
    cancelled: bool = False
    reading: bool = False   # a GET or HEAD: it reads a ready model and never waits for a slot
    queue_ms: float = None
    first_byte_ms: float = None
    first_token_ms: float = None
    timings: dict = field(default_factory=dict)


class Operations:
    """Mutable fields are protected by the router's condition."""
    def __init__(self, names, *, console_managed=False):
        self.requests = {}
        self.collect_timings = False
        self.recent = deque(maxlen=128)
        self.generations = {name: secrets.token_hex(16) for name in names}
        self.queue_enabled = os.environ.get("RUBY_ADMISSION_QUEUE") == "1"
        self.queue_limit = max(0, int(os.environ.get("RUBY_ADMISSION_QUEUE_LIMIT", "64")))
        self.switch_timeout = max(0, float(os.environ.get("RUBY_SWITCH_DRAIN_TIMEOUT", "60")))
        recovery = os.environ.get("RUBY_AUTO_RESTART")
        # Existing inference-only launches reload on the next request after an exit.
        self.restart_immediately = recovery is None and not console_managed
        self.auto_restart = recovery == "1" or self.restart_immediately
        self.transition = None
        self.selected = None

    def rotate(self, name):
        self.generations[name] = secrets.token_hex(16)

    def blocked(self, name):
        return self.transition is not None and name in self.transition

    def begin(self, router, name, reading=False):
        with router.cond:
            req = Request(secrets.token_hex(16), name, self.generations[name], time.monotonic(), reading=reading)
            if self.queue_enabled and not reading:
                cap = max(1, int(router.backends[name].entry.get("slots") or 1))
                waiting = sum(r.state == "queued" and r.model == name and not r.cancelled and not r.reading
                              for r in self.requests.values())
                free = max(0, cap - router.backends[name].inflight)
                if waiting >= self.queue_limit + free:
                    raise RequestError(429, "queue_full", "The model request queue is full.",
                                       "Wait for a request to finish and retry.")
            self.requests[req.id] = req
            return req

    def eligible(self, req, backend):
        if not self.queue_enabled or req is None or req.reading:
            return True
        if backend.inflight >= max(1, int(backend.entry.get("slots") or 1)):
            return False
        now = time.monotonic()

        def rank(r):
            return (r.priority + int((now - r.created) / AGE_STEP_S), -r.created)

        waiting = (r for r in self.requests.values()
                   if r.model == req.model and r.state == "queued" and not r.cancelled and not r.reading)
        return max(waiting, key=rank, default=None) is req

    def finish(self, router, req, backend):
        with router.cond:
            self.requests.pop(req.id, None)
            if self.collect_timings:
                row = request_row(req, time.monotonic())
                row["state"] = "cancelled" if req.cancelled else "finished"
                self.recent.append(row)
            if backend is not None:
                router.release(backend)
            router.cond.notify_all()


def request_row(req, now):
    return {"id": req.id, "model": req.model, "generation": req.generation,
            "state": "cancelling" if req.cancelled else req.state,
            "age_s": round(now - req.created, 3), "priority": req.priority,
            "queue_ms": req.queue_ms, "first_byte_ms": req.first_byte_ms,
            "first_token_ms": req.first_token_ms, "timings": deepcopy(req.timings)}


def snapshot(router):
    """Return bounded operational metadata. Never include payloads, paths, logs or upstream errors."""
    with router.cond:
        ops = router.ops
        now = time.monotonic()
        requests = []
        # Insertion order is admission order, so waiting work remains visible during a busy period.
        for req in ops.requests.values():
            if len(requests) == MAX_SNAPSHOT:
                break
            requests.append(request_row(req, now))
        models = {}
        for name, backend in router.backends.items():
            state = backend.state
            if state == "ready" and backend.proc and backend.proc.poll() is not None:
                state = "crashed"
            models[name] = {"state": state, "inflight": backend.inflight,
                            "recovery_failures": backend.recovery_failures}
        return {"schema_version": 1, "requests": requests, "requests_total": len(ops.requests),
                "recent": deepcopy(list(ops.recent)),
                "generations": dict(ops.generations), "models": models, "default": router.default,
                "selected": ops.selected, "queue_enabled": ops.queue_enabled, "auto_restart": ops.auto_restart,
                "transition": list(ops.transition) if ops.transition else None}


def action(router, payload):
    """Execute an already-authorized action. Invalid or stale inputs raise ValueError."""
    if not isinstance(payload, dict):
        raise ValueError("expected an action object")
    verb = payload.get("action")
    if verb == "switch":
        if payload.keys() != {"action", "model", "target", "generation"}:
            raise ValueError("switch requires model, target and generation")
        model, target, generation = (payload[k] for k in ("model", "target", "generation"))
        if not all(isinstance(v, str) and v for v in (model, target, generation)):
            raise ValueError("invalid switch inputs")
        return router.switch_model(model, target, generation)
    if verb not in ("cancel", "promote") or payload.keys() != {"action", "id"}:
        raise ValueError("expected cancel or promote with id")
    request_id = payload["id"]
    if not isinstance(request_id, str) or len(request_id) != 32:
        raise ValueError("invalid request ID")
    with router.cond:
        req = router.ops.requests.get(request_id)
        if req is None or req.cancelled or req.state == "responding":
            raise ValueError("stale request ID")
        if verb == "promote":
            if not router.ops.queue_enabled or req.state != "queued":
                raise ValueError("promotion requires an enabled queue and a queued request")
            req.priority = 1
            router.cond.notify_all()
            return {"action": verb, "id": req.id, "state": req.state, "priority": req.priority}
        req.cancelled = True
        # Shutdown the exact connected socket while holding the lock. Leave ownership/close
        # to its proxy thread. Close alone cannot interrupt a concurrent buffered read.
        for transport in (req.upstream, req.downstream):
            if transport is not None:
                try:
                    transport.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        router.cond.notify_all()
        return {"action": verb, "id": req.id, "state": "cancelling"}


def chat_timings(data):
    """Read only native, bounded, numeric chat timings for the console."""
    if len(data) > 2 * 1024 * 1024:
        return {}
    try:
        obj = json.loads(data)
    except (ValueError, RecursionError):
        return {}

    def pick(value, counts=(), durations=()):
        if not isinstance(value, dict):
            return {}
        out = {k: value[k] for k in counts
               if type(value.get(k)) is int and 0 <= value[k] <= 2**53 - 1}
        for key in durations:
            n = value.get(key)
            if type(n) in (int, float) and 0 <= n <= 2**53 - 1 and math.isfinite(n):
                out[key] = n
        return out

    timings = obj.get("timings") if isinstance(obj, dict) else None
    out = pick(timings, ("prompt_n", "cache_n", "predicted_n"), ("prompt_ms", "predicted_ms"))
    draft = timings.get("draft") if isinstance(timings, dict) else None
    draft_data = pick(draft, ("max_depth",))
    mtp = pick(draft.get("mtp") if isinstance(draft, dict) else None, ("drafted", "accepted"))
    if mtp:
        draft_data["mtp"] = mtp
    if draft_data:
        out["draft"] = draft_data
    return out


class StreamTimings:
    """Observe complete SSE lines without delaying forwarding or retaining any message text."""
    def __init__(self):
        self.partial = b""
        self.skip = False

    def feed(self, chunk, req, condition):
        lines = (self.partial + chunk).split(b"\n")
        self.partial = lines.pop()
        for line in lines:
            if self.skip:
                self.skip = False
                continue
            if not line.startswith(b"data:") or len(line) > 65536:
                continue
            if req.first_token_ms is not None and b'"timings"' not in line:
                continue
            raw = line[5:].strip()
            try:
                event = json.loads(raw)
                choices = event.get("choices")
                delta = choices[0].get("delta") if choices else None
                output = delta and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls"))
                timings = chat_timings(raw) if "timings" in event else None
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError, IndexError):
                continue
            with condition:
                if output and req.first_token_ms is None:
                    req.first_token_ms = round((time.monotonic() - req.created) * 1000, 3)
                if timings:
                    req.timings = timings
        if len(self.partial) > 65536:
            self.skip = True
            self.partial = b""


FIM_ALIASES = {"/infill", "/fim/completions", "/v1/fim/completions"}


def fim_body(path, obj):
    if not isinstance(obj, dict):
        raise ValueError("FIM needs a JSON object with a prefix and suffix.")
    if path == "/infill":
        prefix, suffix = obj.get("input_prefix"), obj.get("input_suffix")
    else:
        prefix, suffix = obj.get("prompt", obj.get("prefix")), obj.get("suffix")
    if not isinstance(prefix, str) or not isinstance(suffix, str):
        raise ValueError("FIM requires string prefix and suffix fields. Empty strings are allowed.")
    if type(obj.get("stream", False)) is not bool:
        raise ValueError("The stream option must be true or false.")
    if obj.get("input_extra"):
        raise ValueError("The loaded FIM interface accepts one prefix and one suffix.")
    out = dict(obj, prompt=prefix, suffix=suffix)
    for key in ("input_prefix", "input_suffix", "input_extra", "prefix"):
        out.pop(key, None)
    if path == "/infill" and "n_predict" in out:
        out.setdefault("max_tokens", out.pop("n_predict"))
    return json.dumps(out, ensure_ascii=True).encode()


def native_fim_result(data):
    """Translate an OpenAI completion or SSE event to the llama.vim native shape."""
    obj = json.loads(data)
    if "error" in obj:
        return {"error": obj["error"]}
    if not obj["choices"]:
        return None
    choice = obj["choices"][0]
    reason = choice["finish_reason"]
    return {"content": choice["text"], "stop": reason is not None,
            "stopped_limit": reason == "length", "stopped_word": reason == "stop"}


def native_fim_stream(response):
    for line in response:
        if line.startswith(b":"):
            yield line.rstrip(b"\r\n") + b"\n\n"
        elif line.startswith(b"data:"):
            event = line[5:].strip()
            if event == b"[DONE]":
                return
            obj = native_fim_result(event)
            if obj is not None:
                yield b"data: " + json.dumps(obj).encode() + b"\n\n"


def strict_requested(obj):
    if not isinstance(obj, dict):
        return False
    response_format = obj.get("response_format")
    text = obj.get("text")
    schemas = [response_format.get("json_schema") if isinstance(response_format, dict) else None,
               text.get("format") if isinstance(text, dict) else None]
    def required(schema):
        return isinstance(schema, dict) and schema.get("strict") is True

    if any(map(required, schemas)):
        return True
    tools = obj.get("tools")
    return isinstance(tools, list) and any(required(tool) or required(tool.get("function"))
                                           for tool in tools if isinstance(tool, dict))


def backend_error(status, data):
    """Metadata for errors while retaining the upstream protocol's original body."""
    code, remedy = {
        400: ("invalid_request", "Check the request fields and model capabilities."),
        401: ("unauthorized", "Check the backend authentication configuration."),
        404: ("unsupported_endpoint", "Use an endpoint supported by the selected model."),
        413: ("body_too_large", "Reduce the request body or attachments."),
        429: ("model_busy", "Wait for capacity and retry."),
        501: ("unsupported", "Choose a compatible model or request option."),
        503: ("backend_unavailable", "Check model status before starting a new request."),
    }.get(status, ("backend_failed", "Check model status and the request before trying again."))
    if status == 400 and len(data) <= 65536:
        try:
            detail = json.loads(data).get("error", {})
            if detail.get("code") == "context_length_exceeded":
                return "context_too_large", "Shorten the prompt or choose a larger context."
            if detail.get("code") == "unsupported_fim":
                return "unsupported_fim", "Select a model that supports fill-in-the-middle."
        except (ValueError, AttributeError, RecursionError):
            pass
    return code, remedy
