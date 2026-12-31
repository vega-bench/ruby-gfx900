"""ruby top: what a server is doing now, in the terminal, from /metrics, /slots and /v1/diag."""
import sys
import time

from .common import GB, KitError, Server, add_server_args, clean, k, num, parse_metrics


def sample(S):
    out = {"at": time.monotonic(), "m": parse_metrics(S.text("/metrics")), "slots": [], "diag": {}}
    for key, path in (("slots", "/slots"), ("diag", "/v1/diag")):
        try:
            v = S.json(path)
            if isinstance(v, type(out[key])):
                out[key] = v
        except KitError:
            pass
    return out


def bar(part, whole, width=20):
    n = int(round(width * min(1, max(0, part / whole)))) if whole else 0
    return "[" + "#" * n + "." * (width - n) + "]"


def rate(now, before, dt):
    return max(0, now - before) / dt if dt > 0 else 0


def lines(cur, old):
    m, d, dt = cur["m"], cur["diag"], cur["at"] - old["at"]
    server = d.get("server") if isinstance(d.get("server"), dict) else {}
    model = d.get("model") if isinstance(d.get("model"), dict) else {}
    out = ["%s  %s of context, %d slot(s), MTP %s" % (clean(model.get("file") or "Ruby", 70), k(int(m.get("ruby_ctx_tokens", 0))),
                                                    m.get("ruby_slots", len(cur["slots"]) or 1), clean(server.get("mtp", "?"), 20))]
    for i, g in enumerate((d.get("gpus") if isinstance(d.get("gpus"), list) else [])[:16]):
        used, total = num(g, "vram_used", default=0), num(g, "vram_total", default=0)
        out.append("card %d %s %5.1f/%.1f GB  busy %3d %%  %4d MHz  %3d C  cap %d W" % (
            num(g, "index", default=i), bar(used, total), used / GB, total / GB, num(g, "busy_percent", default=0), num(g, "sclk_mhz", default=0),
            num(g, "edge_c", default=0), num(g, "power_cap_w", default=0)))
    if num(d, "throttle", "seconds_ago", default=-1) >= 0:
        out.append("the card last slowed itself down %d s ago (%d times so far)" % (num(d, "throttle", "seconds_ago"), num(d, "throttle", "events", default=0)))
    out.append("requests: %d running, %d waiting, %d done, %d failed" % tuple(m.get(x, 0) for x in (
        "llamacpp:requests_processing", "llamacpp:requests_deferred", "ruby_requests_total", "ruby_request_errors_total")))
    out.append("tokens so far: %d read, %d reused, %d written" % tuple(m.get(x, 0) for x in (
        "llamacpp:prompt_tokens_total", "ruby_prompt_tokens_reused_total", "llamacpp:tokens_predicted_total")))
    was = {num(s, "id"): s for s in old["slots"] if isinstance(s, dict)}
    if cur["slots"]:
        out += ["", "SLOT  STATE    PROMPT             REUSED   WRITTEN   SPEED"]
    total = 0
    for s in cur["slots"][:64]:
        if not isinstance(s, dict):
            continue
        i, p = num(s, "id", default=0), was.get(num(s, "id"), {})
        n, read, prompt, cache = (num(s, *x, default=0) for x in (("next_token", 0, "n_decoded"), ("n_prompt_tokens_processed",), ("n_prompt_tokens",), ("n_prompt_tokens_cache",)))
        same = p.get("is_processing") is True and p.get("id_task") == s.get("id_task")
        if s.get("is_processing") is not True:
            out.append("%4d  idle" % i)
            continue
        if n > 0:
            v = rate(n, num(p, "next_token", 0, "n_decoded", default=0), dt) if same else None
            total += v or 0
            state, speed = "writing", "%.1f tok/s" % v if v is not None else "..."
        else:
            v = rate(read, num(p, "n_prompt_tokens_processed", default=0), dt) if same else None
            state, speed = "reading", "%.0f tok/s" % v if v is not None else "..."
        out.append("%4d  %-7s  %7d/%-9d %7d  %8d   %s" % (i, state, read, prompt, cache, n, speed))
    if not cur["slots"]:
        out.append("(this model runs one request at a time and reports no slots)")
    elif total:
        out.append("writing now: %.1f tok/s in all" % total)
    return out


def summary(snapshot, model=None):
    out = ["MODEL                         STATE          ACTIVE       READ    DECODE   REUSED"]
    def val(x):
        return "%.1f" % x if type(x) in (float, int) else "—"
    for row in snapshot.get("models", []):
        if model and row["id"] != model:
            continue
        out.append("%-29s %-13s %6s %10s %9s %8s" % (clean(row["id"], 29), clean(row["state"], 13),
                   row["inflight"], val(row.get("prefill_tps")), val(row.get("decode_tps")), val(row.get("reused"))))
        out.extend("  " + clean(t, 160) for t in row.get("advice", []))
    if model and len(out) == 1:
        raise KitError("no such model in the console inventory")
    return out + ["Read and decode in tok/s. Reused is the cumulative token count."]


def run(a, rb):
    S = Server(a.url, a.key_env)
    multi = a.all or a.model
    def read():
        return S.json("/ruby/v1/overview") if multi else sample(S)

    def render(cur, old):
        return summary(cur, a.model) if multi else lines(cur, old)
    old = read()
    if a.once:
        time.sleep(a.interval)
        print("\n".join(render(read(), old)))
        return 0
    if not sys.stdout.isatty():
        raise KitError("not a terminal: use --once")
    try:
        while True:
            time.sleep(a.interval)
            try:
                cur = read()
                text = render(cur, old)
                old = cur
            except KitError as e:
                text = [str(e), "trying again ..."]
            print("\x1b[H" + "".join(x + "\x1b[K\n" for x in ["ruby top  %s  %s  (Ctrl-C to leave)" % (S.url, time.strftime("%H:%M:%S"))] + text) + "\x1b[J",
                  end="", flush=True)
    except KeyboardInterrupt:
        print()
        return 0


def seconds(s):
    v = float(s)
    if not 0.2 <= v <= 60:
        raise ValueError(s)
    return v


def add(sub, common):
    p = sub.add_parser("top", help="what a server is doing now: slots, speeds, VRAM, temperature")
    add_server_args(p)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--model", help="select one model from --url pointing to the Ruby console")
    group.add_argument("--all", action="store_true", help="monitor all models with --url pointing to the Ruby console")
    p.add_argument("--interval", type=seconds, default=1.0, metavar="S", help="seconds between readings (default 1)")
    p.add_argument("--once", action="store_true", help="print one reading and stop")
