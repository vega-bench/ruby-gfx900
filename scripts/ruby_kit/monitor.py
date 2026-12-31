"""Bounded snapshots shared by ruby top and the optional router console."""
import collections
import concurrent.futures
import http.client
import json
import math
import threading
import time

from .common import parse_metrics


def counter(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def probe(port):
    """Read a READY child directly. Going through router.acquire could load or pin it."""
    def get(path):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=0.75)
        try:
            c.request("GET", path)
            r = c.getresponse()
            data = r.read((1 << 20) + 1)
            if r.status == 200 and len(data) <= 1 << 20:
                return data.decode()
        finally:
            c.close()
        return ""

    out = {}
    try:
        m = parse_metrics(get("/metrics"))
        for field, key in {
                "read": "llamacpp:prompt_tokens_total", "generated": "llamacpp:tokens_predicted_total",
                "reused": "ruby_prompt_tokens_reused_total", "running": "llamacpp:requests_processing",
                "waiting": "llamacpp:requests_deferred", "finished": "ruby_requests_total",
                "errors": "ruby_request_errors_total"}.items():
            out[field] = counter(m.get(key))
        diag = json.loads(get("/v1/diag") or "{}")
        out["mtp"] = counter(diag.get("server", {}).get("mtp"))
        out["sensors"] = [{k: counter(g.get(k)) for k in (
            "vram_total", "vram_used", "busy_percent", "sclk_mhz", "edge_c", "power_cap_w")}
            for g in diag.get("gpus", [])[:16] if isinstance(g, dict)]
    except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError, RecursionError):
        out["partial"] = True
    return out


def advice(row):
    notes = []
    if row.get("state") == "quarantined":
        notes.append("Repeated backend failures. Check the saved launch before manually reloading this model.")
    if row.get("state") == "failed":
        notes.append("Load failed. Check local files, context and free memory with ruby doctor.")
    if row.get("state") != "ready":
        return notes
    if row.get("generated") is None:
        notes.append("No decode counters reported for this backend.")
    if row.get("requested_mtp") and row.get("mtp") == 0:
        notes.append("Drafting was requested but the server reports depth zero. Check the head and layout.")
    if row.get("waiting"):
        notes.append("Requests are waiting for a slot. Check active generations before increasing slots.")
    if row.get("reused") == 0 and (row.get("finished") or 0) > 1:
        notes.append("No cached tokens reported yet. Check for a shared prompt prefix and a stable session.")
    return notes


class Monitor:
    """One on-demand sample per interval. Never hold router locks across I/O."""
    def __init__(self, router, read=probe, clock=time.monotonic, interval=1.0):
        self.router, self.read, self.clock, self.interval = router, read, clock, interval
        self.lock = threading.Lock()
        self.last = -math.inf
        self.prev = {}
        self.cached = None

    def snapshot(self):
        with self.lock:
            now = self.clock()
            if now - self.last >= self.interval:
                self.cached = self._collect(now)
                self.last = now
            return self.cached

    def _collect(self, now):
        r = self.router
        with r.cond:
            status = r.status()
            cards = [dict(c, capacity_bytes=r.cards[i]["vram"]) for i, c in enumerate(status["cards"])]
            rows, live = [], {}
            for name, b in r.backends.items():
                info = status["models"][name]
                gen = b.loaded_at
                row = {k: info.get(k) for k in ("state", "type", "quant", "slots", "inflight", "vram_gb_est")}
                row.update(id=name, cards=list(b.cards), ctx=b.context().get("n_ctx"),
                           family=b.entry.get("model") or b.entry.get("arch"),
                           vision=bool(b.entry.get("mmproj")), requested_mtp=counter(b.entry.get("mtp")),
                           generation=gen, decode_tps=None, prefill_tps=None)
                spec = b.entry.get("vram") or {}
                # configure --save records admission coefficients already multiplied by slots
                # and adjusted for the layout. They cannot be reused as raw allocation facts.
                row["configured_fit"] = bool(spec.get("fit"))
                if row["configured_fit"]:
                    spec = {}
                row["weights_gib"] = (round(spec["weights_gb"] * 1e9 / 2**30, 3)
                                      if counter(spec.get("weights_gb")) is not None else None)
                facts = {}
                if counter(spec.get("buffers_gb")) is not None:
                    facts["work_gib"] = spec["buffers_gb"] * 1e9 / 2**30
                if counter(spec.get("kv_kib")) is not None:
                    facts["kv_kib"] = spec["kv_kib"]
                if counter(b.entry.get("host_ram_gb")) is not None:
                    facts["host_base_gib"] = b.entry["host_ram_gb"] * 1e9 / 2**30
                if b.entry.get("mtp_head") or b.entry.get("mtp_file"):
                    facts["draft"] = "external"
                row["facts"] = facts
                if b.state == "ready":
                    if b.proc and b.proc.poll() is None:
                        live[name] = (b.port, b.proc, gen)
                    else:
                        row["state"] = "offline"
                rows.append(row)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = dict(zip(live, pool.map(self.read, (v[0] for v in live.values()))))
        current = {}
        for row in rows:
            name = row["id"]
            if name in live:
                port, proc, gen = live[name]
                with r.cond:
                    b = r.backends[name]
                    same = b.proc is proc and b.loaded_at == gen and b.state == "ready" and proc.poll() is None
                if same:
                    sample = dict(results[name])
                    sensors = sample.pop("sensors", [])
                    # Backends enumerate their visible devices locally. Never sum shared card readings.
                    if len(sensors) == len(row["cards"]):
                        for card, sensor in zip(row["cards"], sensors):
                            cards[card].setdefault("sensor", sensor)
                    row.update(sample)
                    key = (name, gen)
                    old, history = self.prev.get(key, ({}, collections.deque(maxlen=90)))
                    dt = now - self.last
                    if 0 < dt <= max(10, self.interval * 3):
                        for field, source in (("decode_tps", "generated"), ("prefill_tps", "read")):
                            a, b = old.get(source), row.get(source)
                            if None not in (a, b) and b >= a:
                                row[field] = round((b - a) / dt, 1)
                    else:
                        history.clear()
                    history.append([round(time.time(), 2), row["decode_tps"], row["prefill_tps"]])
                    current[key] = (sample, history)
                    row["history"] = list(history)
                else:
                    row["state"] = "changed"
            row["advice"] = advice(row)
        self.prev = current
        return dict(schema_version=1, observed_at=time.time(), source="router", models=rows, cards=cards,
                    default=status.get("default"), interval_s=self.interval)


def report(snapshot):
    """Only fixed labels and numeric fields leave the machine. No paths, names, logs or text."""
    def numbers(obj, keys):
        return {k: counter(obj.get(k)) for k in keys}
    models = []
    for model in snapshot.get("models", []):
        record = numbers(model, ("slots", "ctx", "mtp", "inflight", "running", "waiting", "errors", "finished",
                                 "generated", "read", "reused", "prefill_tps", "decode_tps"))
        state = model.get("state")
        record["state"] = state if state in ("unloaded", "loading", "ready", "failed", "stopping", "draining", "offline", "quarantined", "changed") else "unknown"
        record["card_count"] = len(model.get("cards", []))
        models.append(record)
    return {"schema_version": 1, "models": models, "cards": [
        numbers(card, ("capacity_bytes", "reserved_gb", "usable_gb")) for card in snapshot.get("cards", [])]}
