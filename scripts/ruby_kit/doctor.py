"""ruby doctor: check this machine, the models folder and a running server; say what to change, and fix what is safe to."""
import json
import os
import re
import shutil

from . import fit, planner
from .common import GB, KitError, Server, add_server_args, card_live, clean, confirm, k, num, parse_metrics, write_file

RANK = {"FAIL": 0, "WARN": 1, "note": 2, "ok": 3}


class Report:
    def __init__(self):
        self.rows, self.fixes = [], []

    def add(self, area, level, text, advice=None):
        self.rows.append({"area": area, "level": level, "text": clean(text, 400), "advice": advice})

    def fix(self, text, do):
        """a safe change ruby doctor --fix offers: do() changes the registry in memory."""
        self.fixes.append((text, do))


# --------------------------------------------------------------------------------------------------------- the machine

def machine(R, rb, vram, root=""):
    if os.name != "posix" and not vram:
        R.add("machine", "note", "not a Linux machine: only the server checks run here")
        return []
    kfd = root + "/dev/kfd"
    if vram:
        pass
    elif not os.path.exists(kfd):
        R.add("machine", "FAIL", "/dev/kfd is not there: the amdgpu driver is not loaded, or this container has no GPU",
              "on the host: load amdgpu. In Docker: add --device=/dev/kfd --device=/dev/dri")
    elif not os.access(kfd, os.R_OK | os.W_OK):
        R.add("machine", "FAIL", "/dev/kfd is there but this user may not open it",
              "sudo usermod -aG render,video $USER, then log in again. In Docker: --group-add video --group-add $(getent group render | cut -d: -f3)")
    else:
        R.add("machine", "ok", "/dev/kfd can be opened")
    cards = rb.detect_cards(vram)
    if not cards:
        R.add("machine", "FAIL", "no gfx906 card found (MI50, MI60, Radeon VII)", "check lspci, and ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES")
    for c in cards:
        live, n = card_live(c), "card %d" % c["index"]
        if not rb.card_class(c["vram"]):
            R.add("machine", "WARN", "%s has %.0f GB; Ruby's tested models need 16 GB or more" % (n, c["vram"] / 2**30))
        bits = ["%.0f GB" % (c["vram"] / 2**30)]
        if live["used"] is not None:
            bits.append("%.1f GB in use" % (live["used"] / GB))
        if live["cap_w"]:
            bits.append("cap %.0f W" % live["cap_w"])
        if live["edge_c"] is not None:
            bits.append("%.0f C" % live["edge_c"])
        R.add("machine", "ok", "%s: %s" % (n, ", ".join(bits)))
        if live["cap_w"] and live["cap_default_w"] and live["cap_w"] < 0.7 * live["cap_default_w"]:
            R.add("machine", "note", "%s is capped at %.0f W of %.0f W: expect lower speeds than the published ones" % (n, live["cap_w"], live["cap_default_w"]))
        hot = max(live["edge_c"] or 0, (live["junction_c"] or 0) - 10)
        if hot >= 90:
            R.add("machine", "WARN", "%s is hot (%.0f C edge, %.0f C junction): it will slow down" % (n, live["edge_c"] or 0, live["junction_c"] or 0),
                  "these cards have no fan of their own: they need forced air through the shroud")
        if len(cards) > 1 and live["bar"] and live["bar"] < 0.9 * c["vram"]:
            R.add("machine", "note", "%s shows only %.0f GB of its memory to the PCIe bus: two-card splits copy through system memory" % (n, live["bar"] / 2**30),
                  "turn on Above 4G Decoding and Resizable BAR in the BIOS if it has them (docs/multi-gpu.md)")
    own = sorted(v for v in os.environ if v.startswith("G9_"))
    if own:
        R.add("machine", "note", "set in this shell, so a server started here gets them: " + ", ".join(own[:12]))
    return cards


# ------------------------------------------------------------------------------------------------------ the models folder

def folder(R, rb, a, cards):
    mdir = rb.models_dir(a.models_dir)
    rpath = rb.registry_path(mdir, a.registry)
    if not os.path.isdir(mdir):
        R.add("models", "note", "no models folder at %s yet" % mdir, "ruby pull makes it; --models-dir or RUBY_MODELS names another")
        return None, rpath
    try:
        free = shutil.disk_usage(mdir).free
        R.add("models", "WARN" if free < 5 * GB else "ok", "%s: %s free" % (mdir, rb.human(free)))
    except OSError:
        pass
    left = [f for f in sorted(os.listdir(mdir)) if f.endswith((".part", ".bad", ".too-big", ".old"))]
    for f in left[:10]:
        R.add("models", "note", "%s (%s) is left from a download" % (f, rb.human(os.path.getsize(os.path.join(mdir, f)))),
              "ruby pull resumes it" if f.endswith(".part") else "not used by Ruby; delete it yourself if you do not want it")
    if not os.path.isfile(rpath):
        R.add("models", "note", "no recorded models (%s is not there)" % rpath, "ruby pull MODEL, or ruby configure FILE --save NAME")
        return None, rpath
    try:
        with open(rpath) as f:
            reg = json.load(f)
        entries = reg["models"]
        if not isinstance(entries, dict) or not all(isinstance(e, dict) and isinstance(e.get("file"), str) for e in entries.values()):
            raise ValueError("entries without a file")
    except (ValueError, KeyError, TypeError) as e:
        R.add("models", "FAIL", "%s cannot be read: %s" % (rpath, e), "fix the JSON, or move the file away and run ruby pull again")
        return None, rpath
    for name, e in sorted(entries.items()):
        entry(R, rb, mdir, cards, name, e)
    return reg, rpath


def entry(R, rb, mdir, cards, name, e):
    who = "model %s" % clean(name, 60)
    p = rb.model_path(mdir, e["file"])
    if not os.path.isfile(p):
        R.add(who, "FAIL", "%s is missing" % e["file"], "ruby pull %s, or ruby remove %s" % (e["model"], name) if e.get("model") else "ruby remove %s" % name)
        return
    for key in ("mmproj", "mtp_head"):
        if e.get(key) and not os.path.isfile(rb.model_path(mdir, e[key])):
            f = e[key]
            R.add(who, "WARN" if key == "mtp_head" else "FAIL", "%s (%s) is missing%s" % (f, "vision projector" if key == "mmproj" else "MTP head",
                  ": the server would not start" if key == "mmproj" else ": the built-in head is used"), "ruby pull again, or --fix to serve it without")

            def drop(key=key, f=f):
                e[key] = None
                if key == "mtp_head":
                    del e[key]
                    if e.get("mtp_file") == f:   # `library register --mtp-head` writes both; the launch reads this one
                        del e["mtp_file"]
                e["files"] = [x for x in e.get("files", []) if x != f]
            R.fix("%s: serve it without %s" % (name, f), drop)
    if e.get("type", "chat") != "chat":
        R.add(who, "ok", "%s model %s" % (e["type"], e["file"]))
        return
    try:
        L = planner.Loaded(p, lookup=(e.get("env") or {}).get("G9_PLE"))
        L.need_chat()
    except KitError as x:
        R.add(who, "FAIL", str(x))
        return
    env = e.get("env") or {}
    kv, slots, ctx = e.get("kv") or "f16", e.get("slots") or 1, e.get("ctx")
    host = str(env.get("G9_KV_HOST", "0")) not in ("0", "") and getattr(L.c, "qwen4", False) and not e.get("split")
    if not cards:
        R.add(who, "ok", "%s reads well (no card here to fit it on)" % e["file"])
        return
    try:
        f = planner.ways(L, cards, kv=kv, mtp=str(e.get("mtp", 1)) != "0", slots=slots, split=bool(e.get("split")), kv_host=host)[0]
    except KitError as x:
        R.add(who, "FAIL", str(x), "ruby configure %s --save %s" % (e["file"], name))
        return
    if f.max_ctx < fit.MIN_CTX:
        R.add(who, "FAIL", "%s does not fit this way (%s, %s KV)" % (e["file"], "split" if f.split else "one card", kv),
              "ruby configure %s --save %s" % (e["file"], name))
        return
    if ctx and ctx > f.max_ctx:
        R.add(who, "FAIL", "context %d does not fit: the most is %d (%s, %s KV, %d slot%s)" % (
            ctx, f.max_ctx, "split" if f.split else "one card", kv, slots, "s" if slots > 1 else ""), "--fix lowers it; ruby configure finds another layout")

        def lower(mx=f.max_ctx):
            e["ctx"], e["vram"] = mx, planner.registry_vram(f, mx, rb.need_gb)
        R.fix("%s: context %d -> %d" % (name, ctx, f.max_ctx), lower)
    else:
        R.add(who, "ok", "%s: %s of context, most that fits %s (%s, %s KV%s)" % (
            e["file"], k(ctx) if ctx else "automatic", k(f.max_ctx), "split" if f.split else "one card", kv, ", MTP" if f.mtp else ""))
        if (e.get("vram") or {}).get("estimate"):
            R.add(who, "note", "its VRAM need is a guess from the file size, so ruby serve may place it wrongly", "--fix records the real figures")
            R.fix("%s: record the real VRAM figures" % name,
                  lambda: e.update(vram=planner.registry_vram(f, ctx or min(rb.AUTO_CTX, f.max_ctx), rb.need_gb)))
    if L.head_note:
        R.add(who, "WARN", L.head_note)
    ram = rb.mem_total_gb()
    if L.host_ram and ram and ram < L.host_ram / GB + 4:
        R.add(who, "WARN", "it keeps %.1f GB in system memory and this machine has %.0f GB: prompts will wait for the disk" % (L.host_ram / GB, ram))


# ----------------------------------------------------------------------------------------------------------- the server

LOG = ((r"does not fit", "WARN", "lower --ctx, or run ruby configure for a layout that fits"),
       (r"out of memory|hipErrorOutOfMemory", "FAIL", "another program holds VRAM, or the context is too long: ruby configure --free-now"),
       (r"no MTP head", "note", "speculative decoding is off; this file has no head"),
       (r"listening on .* with no --api-key", "WARN", "add --api-key-file (Docker: API_KEY) when other machines can reach the port"),
       (r"GPU reset|HSA_STATUS_ERROR|segmentation|hang", "FAIL", "look at dmesg on the host; report it with /v1/diag's output"),
       (r"movable|memlock", "note", "Docker: --ulimit memlock=-1"))


def server(R, S, asked):
    try:
        S.json("/health")
    except KitError as e:
        R.add("server", "FAIL" if asked else "note", str(e), "is it still loading? docker ps shows the container, docker logs its messages; --url names another address")
        return
    try:
        models = S.json("/v1/models")
    except KitError as e:
        R.add("server", "FAIL", str(e))
        return
    rows = models.get("data") if isinstance(models, dict) else None
    if isinstance(rows, list) and any(isinstance(m, dict) and isinstance(m.get("ruby"), dict) for m in rows):
        router(R, rows)
    try:
        d = S.json("/v1/diag")
    except KitError as e:
        st = getattr(e, "status", None)
        R.add("server", "note", "no /v1/diag here (%s): only basic checks were possible" % ("no model is loaded" if st == 503 else "not Ruby, or older than 2.1" if st == 404 else e))
        return
    if not isinstance(d, dict):
        d = {}
    diag(R, d)
    try:
        m = parse_metrics(S.text("/metrics"))
        n, bad = m.get("ruby_requests_total"), m.get("ruby_request_errors_total", 0)
        if n and bad:
            R.add("server", "WARN" if bad > 0.05 * n else "note", "%d of %d requests ended in an error" % (bad, n), "docker logs names each one")
        if m.get("llamacpp:requests_deferred"):
            R.add("server", "note", "%d requests are waiting for a slot" % m["llamacpp:requests_deferred"], "--slots N (Docker: SLOTS) decodes several at once")
    except KitError:
        pass


def router(R, rows):
    for m in rows[:50]:
        r = m.get("ruby") if isinstance(m, dict) else None
        if isinstance(r, dict):
            R.add("server", "FAIL" if r.get("error") else "ok", "ruby serve: %s is %s%s" % (
                clean(m.get("id"), 60), clean(r.get("state"), 20), ": " + clean(r["error"], 200) if r.get("error") else ""))


def diag(R, d):
    def get(a, b):
        x = d.get(a)
        return x.get(b) if isinstance(x, dict) else None

    ctx, slots, mtp = num(d, "server", "ctx", default=0), num(d, "server", "slots", default=1), get("server", "mtp")
    R.add("server", "ok", "Ruby %s (%s): %s, %s of context, %d slot%s, %s KV, MTP %s" % (
        clean(get("ruby", "version") or "?", 30), clean(get("ruby", "commit") or "no commit", 20), clean(get("model", "file") or "?", 100), k(int(ctx)), slots,
        "s" if slots != 1 else "", clean(get("server", "kv") or "?", 10), clean(mtp, 40)))
    if 0 < ctx < 16384:
        R.add("server", "WARN", "the context is only %d tokens: coding agents overflow it" % ctx, "ruby configure shows the longest that fits; --kv q8_0 nearly doubles it")
    for i, g in enumerate(d.get("gpus") if isinstance(d.get("gpus"), list) else []):
        used, total = num(g, "vram_used"), num(g, "vram_total")
        cap, start, edge = (x if x is not None and x > 0 else None for x in (num(g, "power_cap_w"), num(g, "power_cap_start_w"), num(g, "edge_c")))
        n = "card %d" % num(g, "index", default=i)
        R.add("server", "ok", "%s: %s, %s, %s" % (n, "%.1f of %.1f GB used" % (used / GB, total / GB) if used is not None and total else "VRAM ?",
                                                "cap %.0f W" % cap if cap else "cap ?", "%.0f C" % edge if edge is not None else "temperature ?"))
        if used and total and total - used < 0.15 * GB:
            R.add("server", "WARN", "%s has almost no VRAM left" % n, "lower the context by a few thousand tokens")
        if cap and start and cap < start:
            R.add("server", "note", "%s's power cap went from %.0f W to %.0f W since the server started" % (n, start, cap))
    if get("throttle", "active") or num(d, "throttle", "events", default=0):
        R.add("server", "WARN", "the card has slowed itself down %d time%s%s" % (num(d, "throttle", "events", default=1), "" if num(d, "throttle", "events") == 1 else "s",
              ", and is doing so now" if get("throttle", "active") else ""), "cooling: these cards need forced air")
    log = d.get("log")
    lines = log if isinstance(log, list) else str(log or "").splitlines()
    for pat, level, advice in LOG:
        hits = [x for x in lines[-200:] if isinstance(x, str) and re.search(pat, x[:2000], re.I)]
        if hits:
            R.add("server log", level, "%s%s" % (clean(hits[-1], 200), " (%d times)" % len(hits) if len(hits) > 1 else ""), advice)


# ------------------------------------------------------------------------------------------------------------------ run

def run(a, rb):
    R = Report()
    S = Server(a.url, a.key_env)
    if a.support:
        from .monitor import report
        data = report(S.json("/ruby/v1/overview"))
        text = json.dumps(data, indent=2, allow_nan=False)
        if a.support == "-":
            print(text)
        else:
            with open(a.support, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as dest:
                dest.write(text + "\n")
            print("Saved a local report. Review it before sharing.")
        return 0
    reg = rpath = None
    if not a.server_only:
        cards = machine(R, rb, a.vram)
        reg, rpath = folder(R, rb, a, cards)
    server(R, S, bool(a.url) or a.server_only)
    worst = min((RANK[r["level"]] for r in R.rows), default=3)
    if a.json:
        print(json.dumps({"checks": R.rows, "fixes": [t for t, _ in R.fixes]}, indent=2))
        return int(worst == 0)
    area, order = None, [r["area"] for r in R.rows]
    for r in sorted(R.rows, key=lambda r: order.index(r["area"])):
        if r["area"] != area:
            area = r["area"]
            print(area)
        print("  %-4s %s" % (r["level"], r["text"]))
        if r["advice"] and r["level"] != "ok":
            print("       -> " + r["advice"])
    n = {x: sum(r["level"] == x for r in R.rows) for x in RANK}
    print("\n%d failed, %d warnings, %d notes, %d ok" % (n["FAIL"], n["WARN"], n["note"], n["ok"]))
    if R.fixes:
        print("\nRuby can fix these in %s:" % rpath)
        for t, _ in R.fixes:
            print("  - " + clean(t))
        if not a.fix:
            print("Run ruby doctor --fix to do it (it asks first and keeps a copy).")
        elif confirm("Do it?", a.yes):
            with rb.registry_lock(rpath):
                with open(rpath) as f:
                    if json.load(f) != reg:
                        raise KitError("%s was changed by another command in the meantime: nothing was written, run this again" % rpath)
                for _, do in R.fixes:
                    do()
                old = write_file(rpath, json.dumps(reg, indent=2) + "\n", 0o644)
            print("Done. The old file is %s; restart ruby serve to use the new one." % old)
            return 0
    elif a.fix:
        print("Nothing here that --fix can change.")
    return int(worst == 0)


def add(sub, common):
    p = sub.add_parser("doctor", help="check this machine, the models folder and a running server, and offer fixes")
    add_server_args(p)
    p.add_argument("--server-only", action="store_true", help="only the server (for one on another machine)")
    p.add_argument("--fix", action="store_true", help="offer to fix what is safe in ruby-models.json (a copy is kept)")
    p.add_argument("--yes", action="store_true", help="do not ask")
    p.add_argument("--json", action="store_true")
    p.add_argument("--support", nargs="?", const="-", metavar="FILE",
                   help="preview a redacted console report or save to a new file. Use the console --url")
    common(p)
