"""ruby bench: a short speed test through a running server, with a result to paste into a GitHub discussion."""
import random
import statistics
import threading
import time
import urllib.parse

from .common import GB, KitError, Server, add_server_args, clean, confirm, num, parse_metrics, write_file

CODE = '''def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            name, _, value = line.strip().partition("=")
            if name:
                rows.append((name, value))
    return rows


def total(rows):
    s = 0
    for name, value in rows:
        try:
            s += int(value)
        except ValueError:
            print("skipped", name)
    return s


def largest(rows):
    best = None
    for name, value in rows:
        if value.isdigit() and (best is None or int(value) > int(best[1])):
            best = (name, value)
    return best


def report(path):
    rows = load(path)
    print("rows", len(rows))
    print("total", total(rows))
    print("largest", largest(rows))
'''
TASKS = (("prose", "Write a plain account, about 500 words long, of how a suspension bridge is built, from the survey to the opening day."),
         ("code", "Write a Python module with a class LRUCache (get, put, delete, resize, items, a hit counter), docstrings and unit tests. Code only."),
         ("edit", "Rename the function total to sum_values everywhere, and give every function a one-line docstring. Reply with the whole file, code only.\n\n" + CODE))
WORDS = ("river stone market engine paper window garden signal copper morning ladder winter harbour yellow carpet village number silver "
         "bottle corner forest letter bridge summer pencil island candle machine blanket station feather mountain orange cabinet").split()


class Watch(threading.Thread):
    """the cards' temperature and clock while the test runs (GET /v1/diag every two seconds)."""

    def __init__(self, S, path):
        super().__init__(daemon=True)
        self.S, self.path, self.done, self.peak = S, path, threading.Event(), {}

    def run(self):
        while not self.done.wait(2):
            try:
                for i, g in enumerate(gpus(self.S.json(self.path))):
                    if g["edge"] is not None:
                        self.peak[i] = max(self.peak.get(i, 0), g["edge"])
            except KitError:
                pass


def gpus(d):
    out = []
    for g in (d.get("gpus") if isinstance(d, dict) and isinstance(d.get("gpus"), list) else [])[:16]:
        if isinstance(g, dict):
            pos = [x if x is not None and x > 0 else None for x in (num(g, "vram_total"), num(g, "power_cap_w"), num(g, "edge_c"), num(g, "vram_used"))]
            out.append({"name": clean(g.get("name") or "gfx906 card", 60), "vram": pos[0], "cap": pos[1], "edge": pos[2], "used": pos[3]})
    return out


def nonce():
    return "%08x" % random.getrandbits(32)


def ask(S, model, text, n):
    """one request on its own words (the nonce comes first, so no slot can reuse a prompt): its timings."""
    body = {"model": model, "messages": [{"role": "user", "content": "[%s] %s" % (nonce(), text)}], "max_tokens": n, "temperature": 0,
            "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    r = S.json("/v1/chat/completions", body, timeout=900)
    t = r.get("timings") if isinstance(r, dict) else None
    keys = ("prompt_n", "prompt_ms", "cache_n", "predicted_n", "predicted_ms", "predicted_per_second")
    v = {x: num(t, x) for x in keys} if isinstance(t, dict) else {}
    if not v or None in (v["prompt_n"], v["prompt_ms"], v["predicted_n"], v["predicted_per_second"]):
        raise KitError("the reply has no timings: is this a Ruby server?")
    v["drafts"] = num(t, "draft_accepted_per_cycle")
    return v


def running(S):
    m = parse_metrics(S.text("/metrics"))
    return int(m.get("llamacpp:requests_processing", 0) + m.get("llamacpp:requests_deferred", 0))


def measure(S, model, runs, tokens, ctx, say):
    """{test: [speed]}, and what makes a figure doubtful."""
    out, doubts, drafts = {}, [], []
    ask(S, model, "Say hello.", 8)                          # the first request after a start is not typical
    for name, text in TASKS:
        for i in range(runs):
            v = ask(S, model, text, tokens)
            out.setdefault(name, []).append(v["predicted_per_second"])
            if v["drafts"] is not None:
                drafts.append(v["drafts"])
            if v["predicted_n"] < 64:
                doubts.append("%s wrote only %d tokens" % (name, v["predicted_n"]))
            say("  %-14s run %d: %.1f tok/s (%d tokens)" % (name, i + 1, v["predicted_per_second"], v["predicted_n"]))
    for want in (2048, 8192):
        if want + 1024 > ctx:
            continue
        name = "read %dK" % (want // 1024)
        for i in range(runs):
            v = ask(S, model, "Count the words below and reply with a number only.\n" + " ".join(random.choices(WORDS, k=int(want / 1.05))), 4)
            out.setdefault(name, []).append(v["prompt_n"] / max(v["prompt_ms"], 0.001) * 1000)
            if (v["cache_n"] or 0) > 64:
                doubts.append("%s reused %d tokens" % (name, v["cache_n"]))
            say("  %-14s run %d: %.0f tok/s (%d tokens)" % (name, i + 1, out[name][-1], v["prompt_n"]))
    return out, sorted(set(doubts)), drafts


def field(d, a, b, most=80):
    x = d.get(a) if isinstance(d, dict) else None
    x = x.get(b) if isinstance(x, dict) else None
    return clean(x, most).replace("`", "'").replace("|", "/") if x not in (None, "") else "?"


def markdown(before, after, peak, res, doubts, drafts, runs, tokens):
    """the block of discussion 2 (Card, Power cap, Cooling, ...) and a table. No host name, path, address or serial number."""
    g0, g1 = gpus(before), gpus(after)
    used = [i for i, g in enumerate(g0) if (g["used"] or 0) > 2 * GB] or list(range(len(g0)))
    cards = ", ".join("%s %.0f GB" % (g0[i]["name"], g0[i]["vram"] / 2**30) if g0[i]["vram"] else g0[i]["name"] for i in used) or "?"
    caps = ", ".join("%.0f W" % g0[i]["cap"] if g0[i]["cap"] else "?" for i in used) or "?"
    temps = ", ".join("%s C at the start, %s C at most" % tuple("%.0f" % x if x else "?" for x in (
        g0[i]["edge"], max([y for y in (peak.get(i), g0[i]["edge"], g1[i]["edge"] if i < len(g1) else None) if y] or [0]))) for i in used) or "?"
    ev = num(after, "throttle", "events", default=0) - num(before, "throttle", "events", default=0)
    s = before.get("server") if isinstance(before.get("server"), dict) else {}
    setup = "--ctx %s, %s slot%s, %s KV%s, MTP %s%s" % (field(before, "server", "ctx"), field(before, "server", "slots"), "" if s.get("slots") == 1 else "s",
                                                      field(before, "server", "kv"), " in host memory" if s.get("kv_host") else "", field(before, "server", "mtp"),
                                                      ", split %s" % field(before, "server", "split") if s.get("split") else "")
    out = ["```", "Card: " + cards, "Power cap: " + caps, "Cooling: (fill in)", "Temperature: %s (edge)%s" % (temps, "; the card slowed itself down %d times" % ev if ev > 0 else ""),
           "ROCm / Docker: ROCm %s, kernel %s" % (field(before, "system", "rocm"), field(before, "system", "kernel")),
           "Ruby commit: %s (version %s)" % (field(before, "ruby", "commit"), field(before, "ruby", "version")),
           "Model file: %s (%s)" % (field(before, "model", "file", 120), field(before, "model", "quant")), "Settings: " + setup,
           "llama.cpp build: not run", "Output: ruby bench, below", "```", "", "| Test | Median | Lowest to highest |", "|---|---|---|"]
    for name, v in res.items():
        kind, d = ("prompt reading, %s" % name[5:], 0) if name.startswith("read") else ("decode, " + name, 1)
        out.append("| %s | %.*f tok/s | %.*f to %.*f |" % (kind, d, statistics.median(v), d, min(v), d, max(v)))
    out += ["", "`ruby bench`: %d runs each, one request at a time through the HTTP server, greedy, thinking off, up to %d tokens a reply, nothing reused "
            "from earlier prompts%s. These are server figures; the numbers of `models/*/bench.sh` come from g9-gen and are not the same test." % (
                runs, tokens, ", %.2f drafted tokens accepted a cycle" % statistics.mean(drafts) if drafts else "")]
    if doubts:
        out.append("Doubtful: " + "; ".join(doubts) + ".")
    return "\n".join(out) + "\n"


def run(a, rb):
    S = Server(a.url, a.key_env)
    model, ctx, _, n = S.model(a.model)
    path = "/v1/diag" + ("?model=" + urllib.parse.quote(model) if n > 1 or a.model else "")
    busy = running(S)
    if busy:
        raise KitError("the server is working on %d request%s; a speed test now would measure both. Try again when it is idle" % (busy, "s" if busy > 1 else ""))
    print("This sends %d requests to %s. They take a slot, so a conversation kept there is read again on its next turn." % (1 + a.runs * 5, S.url))
    if not confirm("Start?", a.yes):
        return 1
    before = S.json(path)
    ctx = int(num(before, "server", "ctx", default=ctx or 4096))
    w = Watch(S, path)
    w.start()
    t0 = time.time()
    try:
        res, doubts, drafts = measure(S, model, a.runs, a.tokens, ctx, print)
    finally:
        w.done.set()
    w.join(5)
    if running(S):
        doubts.append("another request ran at the end")
    text = markdown(before, S.json(path), w.peak, res, doubts, drafts, a.runs, a.tokens)
    print("\n%.0f s. Fill in the cooling and paste this:\n" % (time.time() - t0))
    print(text)
    if a.out:
        old = write_file(a.out, text, 0o644)
        print("Wrote %s%s" % (a.out, "; the old one is %s" % old if old else ""))
    return 0


def add(sub, common):
    p = sub.add_parser("bench", help="a short speed test of a running server, ready to paste into a discussion")
    add_server_args(p)
    p.add_argument("--model", help="the model's name when the server has several")
    p.add_argument("--runs", type=int, choices=range(1, 11), default=3, metavar="N", help="runs a test (default 3)")
    p.add_argument("--tokens", type=int, choices=range(64, 2049), default=400, metavar="N", help="most tokens a reply (default 400)")
    p.add_argument("--out", metavar="FILE", help="also write the result to a file")
    p.add_argument("--yes", action="store_true", help="do not ask")
