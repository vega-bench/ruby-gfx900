#!/usr/bin/env python3
"""ruby: model management for Ruby (Python standard library only).

  ruby pull MODEL [--dry-run] [--quant Q] [--ctx N] [--no-vision] [--vram 32,32] [--offline] [--force]
        pick the best tested quant of MODEL for the GPUs in this machine, download it from Hugging Face (resumable,
        sha256 checked), record it in the models folder's ruby-models.json and print the server command
  ruby list                local models, what fits these GPUs, and what `ruby pull` would pick
  ruby add NAME FILE [...] record a GGUF of your own (a fine-tune) so `ruby serve` can serve it
  ruby serve [--port P]    one OpenAI-compatible endpoint for every recorded model (see ruby_router.py)
  ruby catalog | inspect | configure | doctor | client | bench | top | transcript | profile
                           the tools in ruby_kit/ (docs/utilities.md)

Models folder: --models-dir, else $RUBY_MODELS, else /models (in the image), else ~/models.
Docs: docs/models.md.
"""
import argparse
import contextlib
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
GB = 1e9
TIERS = ["2x32", "1x32", "8x16", "4x16", "3x16", "2x16", "1x16"]   # tried in this order: biggest 32 GB, then widest 16 GB
SPLITS = {"layer": "G9_SPLIT", "row": "G9_RSPLIT", "tensor": "G9_TSPLIT"}
KV_ENV = {"nemochonk": "G9_KV", "glimmer": "G9_GL_KV"}             # families whose KV cache type can also use rotor4
GFX906_IDS = {"0x66a0", "0x66a1", "0x66a2", "0x66a3", "0x66a7", "0x66af"}   # MI50, MI60, Radeon VII, Radeon Pro VII
# gfx900 (Vega 10) for an engine built with -DGPU_TARGETS=gfx900: MI25 (0x6860), WX 9100 / MI25 flashed to it (0x6861),
# other Vega 10 boards (0x6862-0x686f, RX Vega 56 / 64 0x687f). The "gfx906" flag below means "a card this engine runs on".
GFX900_IDS = {"0x%04x" % d for d in range(0x6860, 0x6870)} | {"0x687f"}
GFX906_IDS = GFX906_IDS | GFX900_IDS
AUTO_CTX = 32768                                  # g9-server's default context, lowered to what fits when not given
IMAGE = "ghcr.io/vega-bench/ruby-gfx900:latest"
DOCKER_RUN = ("docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \\\n"
              "  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \\\n")


def die(msg, code=1):
    print("ruby: " + msg, file=sys.stderr)
    sys.exit(code)


def switch(name, default=True):
    """an on/off setting (env): 0 / off / no / false is off. The audit2-install fixes are on by default; each one's
    switch at 0 gives 2.1.2's behaviour."""
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() not in ("0", "off", "no", "false")


# ---------------------------------------------------------------------------------------------------------------- manifest

def manifest_path():
    for p in (os.environ.get("RUBY_MANIFEST"), os.path.join(HERE, "manifest.json"),
              os.path.join(HERE, "..", "models", "manifest.json")):
        if p and os.path.isfile(p):
            return p
    die("manifest.json not found (set RUBY_MANIFEST)")


def load_manifest():
    with open(manifest_path()) as f:
        return json.load(f)


def resolve_model(man, name):
    """manifest key for a model name or alias (case-insensitive), or None."""
    n = name.lower().strip()
    for key, m in man["models"].items():
        if n == key.lower() or n in [a.lower() for a in m.get("aliases", [])] or n == m.get("title", "").lower():
            return key
    return None


# ------------------------------------------------------------------------------------------------------------------- GPUs

def _read(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return None


def sysfs_cards(root="/sys/class/drm"):
    """AMD GPUs from sysfs in PCI order (works in a container without ROCm): [{pci, vram, uuid, gfx906, device}]."""
    out = []
    try:
        names = sorted(n for n in os.listdir(root) if n.startswith("card") and n[4:].isdigit())
    except OSError:
        return out
    for n in names:
        d = os.path.join(root, n, "device")
        if _read(os.path.join(d, "vendor")) != "0x1002":
            continue
        vram = _read(os.path.join(d, "mem_info_vram_total"))
        if not vram:
            continue
        dev = _read(os.path.join(d, "device")) or "?"
        uid = _read(os.path.join(d, "unique_id"))
        out.append({"pci": os.path.basename(os.path.realpath(d)), "vram": int(vram), "device": dev,
                    "uuid": "GPU-" + uid if uid else None, "gfx906": dev in GFX906_IDS, "sysfs": d})
    out.sort(key=lambda c: c["pci"])
    return out


def kfd_gpu_order(root="/sys/class/kfd/kfd/topology/nodes"):
    """PCI addresses of the GPUs in KFD node order, which is the order HIP and ROCR_VISIBLE_DEVICES number them in
    (every GPU ROCm sees, gfx906 or not), or None when the topology can't be read. Visible in a container too."""
    try:
        nodes = sorted(int(n) for n in os.listdir(root) if n.isdigit())
    except OSError:
        return None
    out = []
    for n in nodes:
        props = {}
        for line in (_read(os.path.join(root, str(n), "properties")) or "").splitlines():
            k, _, v = line.partition(" ")
            props[k] = v.strip()
        if props.get("simd_count", "0") == "0":
            continue                                    # a CPU node
        try:
            loc, dom = int(props.get("location_id", "0")), int(props.get("domain", "0"))
        except ValueError:
            return None
        out.append("%04x:%02x:%02x.%x" % (dom, loc >> 8, (loc >> 3) & 0x1f, loc & 7))
    return out or None


def rocm_smi_cards():
    """fallback when sysfs has nothing: rocm-smi's VRAM totals (no PCI order guarantee, no device ids)."""
    try:
        r = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True, timeout=30)
        j = json.loads(r.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    out = []
    for k in sorted(j):
        v = j[k].get("VRAM Total Memory (B)")
        if v:
            out.append({"pci": k, "vram": int(v), "device": "?", "uuid": None, "gfx906": True, "sysfs": None})
    return out


def env_pairs(items):
    """['K=V', ...] of --env -> {K: V}."""
    for x in items:
        if "=" not in x or x.startswith("="):
            die("--env wants NAME=VALUE; got %r" % x)
    return dict(x.split("=", 1) for x in items)


def parse_vram(spec):
    """'32' / '16,16' / '2x16' / '32,16' -> list of GB per card."""
    spec = spec.strip().lower()
    try:
        if "x" in spec:
            n, g = spec.split("x", 1)
            return [float(g)] * int(n)
        return [float(x) for x in spec.split(",") if x.strip()]
    except ValueError:
        die("--vram wants gigabytes a card, such as 32, 16,16 or 2x16; got %r" % spec)


def detect_cards(vram_override=None):
    """the gfx906 cards Ruby can use: [{index, vram (bytes), label}]. index is the HIP device index (after
    ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES). --vram / RUBY_VRAM replace detection (planning for another machine,
    tests); G9_VRAM_LIMIT_GB caps every card as g9-server does."""
    spec = vram_override or os.environ.get("RUBY_VRAM")
    if spec:
        cards = [{"vram": int(g * 2**30), "label": "%g GB (given)" % g, "uuid": None} for g in parse_vram(spec)]
        for i, c in enumerate(cards):
            c["kfd"] = c["hip_env"] = c["hip"] = i
    elif switch("RUBY_HIP_MAP"):
        cards = visible_gfx906(sysfs_cards() or rocm_smi_cards())
        for c in cards:
            c["label"] = "%.0f GB (%s)" % (c["vram"] / 2**30, c["pci"])
    else:                                               # RUBY_HIP_MAP=0: 2.1.2 (indices count gfx906 cards only)
        found = sysfs_cards() or rocm_smi_cards()
        other = [c for c in found if not c["gfx906"]]
        cards = [c for c in found if c["gfx906"]]
        for c in other:
            print("ruby: ignoring AMD GPU %s (device %s, not gfx906)" % (c["pci"], c["device"]), file=sys.stderr)
        rocr = os.environ.get("ROCR_VISIBLE_DEVICES")
        if rocr:
            want = [x.strip() for x in rocr.split(",") if x.strip()]
            pick = []
            for w in want:
                m = [c for c in cards if c["uuid"] == w] if w.startswith("GPU-") else \
                    ([cards[int(w)]] if w.isdigit() and int(w) < len(cards) else [])
                pick += m
            cards = pick
        hip = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
        if hip:
            idx = [int(x) for x in hip.split(",") if x.strip().isdigit()]
            cards = [cards[i] for i in idx if i < len(cards)]
        for c in cards:
            c["label"] = "%.0f GB (%s)" % (c["vram"] / 2**30, c["pci"])
    lim = os.environ.get("G9_VRAM_LIMIT_GB")
    if lim:
        for c in cards:
            if float(lim) * 2**30 < c["vram"]:
                c["vram"] = int(float(lim) * 2**30)
                c["label"] += ", capped at %s GB by G9_VRAM_LIMIT_GB" % lim
    for i, c in enumerate(cards):
        c["index"] = i
    return cards


def visible_gfx906(found, order=None):
    """the gfx906 cards of found, with ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES applied as ROCm applies them: their
    numbers count every GPU ROCm sees (a display Radeon or an APU too), in KFD order. Each card gets kfd (its device
    number when nothing is hidden, as in a fresh container), hip_env (the HIP_VISIBLE_DEVICES value that picks it under
    this process's ROCR_VISIBLE_DEVICES) and hip (its device number in this process)."""
    order = kfd_gpu_order() if order is None else order
    by_pci = {c["pci"]: c for c in found}
    if order and all(c["pci"] in order for c in found):
        base = [by_pci.get(p) or {"pci": p, "vram": 0, "device": "?", "uuid": None, "gfx906": False, "sysfs": None}
                for p in order]
    else:
        base = list(found)                              # no KFD topology: PCI order, every AMD GPU
    for i, c in enumerate(base):
        c["kfd"] = i
        if not c["gfx906"] and c.get("sysfs"):
            print("ruby: ignoring AMD GPU %s (device %s, not gfx906)" % (c["pci"], c["device"]), file=sys.stderr)
    vis = base
    rocr = os.environ.get("ROCR_VISIBLE_DEVICES")
    if rocr:
        vis = []
        for w in [x.strip() for x in rocr.split(",") if x.strip()]:
            if w.startswith("GPU-"):
                vis += [c for c in base if c["uuid"] == w]
            elif w.isdigit() and int(w) < len(base):
                vis.append(base[int(w)])
    for i, c in enumerate(vis):
        c["hip_env"] = i
    hip = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if hip:
        idx = [int(x) for x in hip.split(",") if x.strip().isdigit()]
        vis = [vis[i] for i in idx if i < len(vis)]
    for i, c in enumerate(vis):
        c["hip"] = i
    return [c for c in vis if c["gfx906"] and c["vram"]]


def devices_env(cards, idx, key="kfd"):
    """the HIP_VISIBLE_DEVICES value that shows a server the cards idx (gfx906 indices) as its devices 0, 1, ..., or
    None when they already are (the common case: no other AMD GPU, the first card(s) picked)."""
    if not switch("RUBY_HIP_MAP"):
        return None
    devs = [cards[i].get(key) for i in sorted(idx)]
    if any(d is None for d in devs) or devs == list(range(len(devs))):
        return None
    return ",".join(str(d) for d in devs)


def card_class(vram):
    """16 or 32 (GB class of a card), or 0 for smaller cards."""
    g = vram / 2**30
    return 32 if g >= 30 else 16 if g >= 15.5 else 0


def machine_tiers(cards):
    """the tiers this machine satisfies, biggest first."""
    cls = sorted((card_class(c["vram"]) for c in cards), reverse=True)
    out = []
    for t in TIERS:
        n, g = int(t[0]), int(t[2:])
        if len(cls) >= n and all(x >= g for x in cls[:n]):
            out.append(t)
    return out


def layout_env(kind, n, copies):
    """the variables that split a model over n cards (the server's devices 0, 1, ...), or run copies of it over n each."""
    if not kind:
        return {}
    if copies > 1:
        return {"G9_CARDS": ";".join(",".join(str(c * n + i) for i in range(n)) for c in range(copies))}
    return {SPLITS[kind]: "1,0" if kind == "layer" and n == 2 else ",".join(map(str, range(n)))}


def usable_gb(card):
    return card["vram"] / GB - 0.2     # what the fit check sees free on an idle card, less a little room


# ----------------------------------------------------------------------------------------------------------- VRAM estimate

def kv_gb(vram, ctx, kv):
    # GGUF fits already use the actual TQ4 layout. The 0.265 factor only
    # decodes planner.registry_vram's stored fit, with slots already included.
    # A manifest or generic estimate has no TQ4 measurement to discount.
    scale = {"q8_0": 0.53, "rotor4": 0.28, "tq4": 0.265 if vram.get("fit") else 1.0}.get(kv, 1.0)
    return ctx * vram["kv_kib"] * 1024 * scale / GB


def need_gb(vram, ctx, kv, split=False, slots=1):
    """estimated VRAM a card for a model at a context (split: True = 2, or N cards). From the fit check's numbers in
    the manifest; an estimate, the engine's own fit check decides. Every slot has a KV cache for the whole context;
    figures marked "fit" (`ruby configure`) count their slots already."""
    cache = kv_gb(vram, ctx, kv) * (1 if vram.get("fit") else max(1, slots or 1))
    n = 2 if split is True else (max(1, int(split)) if split else 1)
    if n > 1:
        return vram["weights_gb"] / n + vram["buffers_gb"] + cache / n + 0.3
    return vram["weights_gb"] + vram["buffers_gb"] + cache + 0.3


def max_ctx_est(vram, cap_gb, kv, split=False):
    n = 2 if split is True else (max(1, int(split)) if split else 1)
    free = cap_gb - need_gb(vram, 0, kv, split)
    per = kv_gb(vram, 1, kv) / n
    return max(0, int(free / per) // 1024 * 1024) if per > 0 else 0


def generic_vram(path_size, arch):
    """for a GGUF the manifest doesn't know: weights about the file size, the biggest buffers and KV of its family."""
    b, kv = {"qwen4": (2.4, 26), "inkling": (4.1, 32)}.get(arch, (3.8, 68))
    return {"weights_gb": round(path_size / GB * 1.05 + 0.4, 1), "buffers_gb": b, "kv_kib": kv, "estimate": True}


# ------------------------------------------------------------------------------------------------------------- registry

def models_dir(arg=None):
    for p in (arg, os.environ.get("RUBY_MODELS")):
        if p:
            return os.path.abspath(os.path.expanduser(p))
    return "/models" if os.path.isdir("/models") else os.path.expanduser("~/models")


def registry_path(mdir, arg=None):
    return os.path.abspath(os.path.expanduser(arg or os.environ.get("RUBY_REGISTRY") or os.path.join(mdir, "ruby-models.json")))


def load_registry(path):
    try:
        with open(path) as f:
            r = json.load(f)
    except FileNotFoundError:
        r = {}
    except ValueError as e:
        die("%s is not valid JSON (%s); fix or move it" % (path, e))
    r.setdefault("version", 1)
    r.setdefault("models", {})
    r.setdefault("verified", {})
    return r


@contextlib.contextmanager
def registry_lock(path):
    """one writer of the registry at a time, across processes and containers that share the folder. Hold it for a reload, one
    change and the save; never during a download or a question."""
    path = os.path.realpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # read-only where that is enough to lock: the file may belong to root (a container made it)
    fd = os.open(path + ".lock", (os.O_RDWR if os.name == "nt" else os.O_RDONLY) | os.O_CREAT, 0o644)
    try:
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                    break
                except OSError:                      # LK_LOCK gives up after 10 tries, one a second
                    continue
        else:
            import fcntl
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            except OSError as e:
                raise OSError(e.errno, "this folder does not support file locks, so Ruby cannot change the model list safely "
                                       "(RUBY_REGISTRY can name a file on another disk)", path) from None
        yield
    finally:
        os.close(fd)                                 # releases the lock


def save_registry(path, reg):
    """replace the registry in one step. Callers hold registry_lock."""
    path = os.path.realpath(path)
    mode = os.stat(path).st_mode & 0o777 if os.path.exists(path) else 0o644
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".ruby-models-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(reg, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        if os.name == "posix":
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def update_registry(path, change):
    """apply change(registry) to the file as it is now, so another command's entries stay. Returns the new registry."""
    with registry_lock(path):
        reg = load_registry(path)
        change(reg)
        save_registry(path, reg)
    return reg


def model_path(mdir, p):
    return p if os.path.isabs(p) else os.path.join(mdir, p)


# ---------------------------------------------------------------------------------------------------------------- planning

def plan_pull(man, key, cards, quant=None, ctx=None, vision=True, kv=None, mtp_head=True):
    """what `ruby pull` would do: the tier, quant, files, context, KV and layout, and why. Raises ValueError when
    nothing fits."""
    m = man["models"][key]
    tiers = machine_tiers(cards)
    if not cards:
        raise ValueError("no gfx906 GPU found (use --vram 32 to plan for another machine)")
    if not tiers:
        raise ValueError("the GPUs here have under 16 GB; Ruby needs a 16 or 32 GB gfx906 card")
    tier = None
    for t in tiers:
        if t in m["tiers"] and (quant or m["tiers"][t].get("quant")):
            tier = t
            break
    if tier is None:
        why = m["tiers"].get(tiers[0], {}).get("why", "no tested quant fits")
        raise ValueError("%s does not fit this machine (%s): %s" % (m["title"], tiers[0].replace("x", " x ") + " GB", why))
    t = m["tiers"][tier]
    q = quant or t["quant"]
    if q not in m["quants"]:
        raise ValueError("%s has no quant %s; tested: %s" % (m["title"], q, ", ".join(m["quants"])))
    qd = m["quants"][q]
    kv = kv or t.get("kv", "f16")
    if kv == "rotor4" and m.get("arch") not in KV_ENV:
        raise ValueError("--kv rotor4 is for Muse Glimmer and NemoChonk; %s takes f16 or q8_0" % m["title"])
    c = ctx or t.get("ctx")
    by_size = sorted(cards, key=lambda c_: -c_["vram"])
    kind = "layer" if t.get("split") is True else t.get("split")
    n, copies = (t.get("cards", 2), t.get("replicas", 1)) if kind else (1, 1)
    env, vram = dict(t.get("env", {})), dict(qd["vram"])
    vram.update({k: t[k] for k in ("buffers_gb", "kv_kib") if k in t})
    vram["weights_gb"] = round(vram["weights_gb"] + t.get("add_weights_gb", 0), 1)

    def fits(v, k):
        return need_gb(v, c or 4096, kv, k) <= min(usable_gb(x) for x in by_size[:k])
    if quant and quant != t["quant"]:                       # a quant of the user's: check it, split if it needs to
        if fits(qd["vram"], 1):
            kind, n, copies, env, vram = None, 1, 1, {}, dict(qd["vram"])
        elif not kind or not fits(vram, n):
            if m.get("arch") in ("qwen", "qwen4") and len(cards) >= 2 and fits(qd["vram"], 2):
                kind, n, copies, env, vram = "layer", 2, 1, {}, dict(qd["vram"])
            else:
                raise ValueError("%s %s does not fit (about %.1f GB with a %d-token context; %.1f GB on the card)"
                                 % (m["title"], q, need_gb(qd["vram"], c or 4096, kv), c or 4096, usable_gb(by_size[0])))
    split = bool(kind)
    biggest = by_size[:n * copies]
    cap = min(usable_gb(x) for x in biggest)
    env.update(layout_env(kind, n, copies))
    elastic = vram.get("elastic")
    mx = max(c or 0, AUTO_CTX) if elastic else max_ctx_est(vram, cap, kv, n)
    if c and not elastic and need_gb(vram, c, kv, n) > cap:
        raise ValueError("--ctx %d does not fit %s %s here (about %d fits by the estimate); leave --ctx out and Ruby "
                         "picks the most that fits" % (c, m["title"], q, mx))
    files = []
    repo, rev = qd.get("repo", m["repo"]), qd.get("revision", m["revision"])
    for f in qd["files"]:
        files.append(dict(f, name=os.path.basename(f["path"]), repo=repo, revision=rev))
    mm = None
    if vision and m.get("mmproj"):
        mm = dict(m["mmproj"], repo=m["mmproj"].get("repo", m["repo"]), revision=m["mmproj"].get("revision", m["revision"]))
        mm.setdefault("name", os.path.basename(mm["path"]))
        files.append(mm)
    slots = 1
    typ = m.get("type", "chat")
    mtp = m.get("mtp", 1) if typ == "chat" else 0
    head, head_note = None, None                    # a separate MTP head GGUF, next to the model (g9-server loads mtp-*.gguf)
    dflash = m.get("dflash")
    if typ == "chat" and (m.get("mtp_head") or dflash):
        h = m.get("mtp_head") or dflash
        if not mtp_head and dflash:
            head_note = "not downloaded (--no-mtp-head): no DFlash-2 drafts"
        elif not mtp_head:
            head_note = ("not downloaded (--no-mtp-head): the model's built-in head is used (a head file already in the "
                         "folder is still loaded; g9-server --mtp-file none turns it off)")
        elif h.get("placeholder"):
            head_note = "not downloadable yet (the manifest entry is a placeholder); the model's built-in head is used"
        else:
            head = dict(h, repo=h.get("repo", m["repo"]), revision=h.get("revision", m["revision"]), mtp_head=True)
            head.setdefault("name", os.path.basename(head["path"]))
            files.append(head)
            head_note = h.get("why", "the newer MTP head, loaded from the model's folder")
            mtp = "auto"                            # g9-server picks the head's depth / gap (mtp-file branch)
    if mtp == 1 and switch("RUBY_MTP_AUTO"):         # as the image does: a head file's depth, else 1 (Qwen4: 2 + the controller)
        mtp = "auto"
    est = need_gb(vram, c or min(AUTO_CTX, mx), kv, n)
    return {"key": key, "title": m["title"], "type": typ, "tier": tier, "machine_tier": tiers[0], "quant": q, "qd": qd,
            "why": t["why"] if q == t["quant"] else "your --quant %s" % q,
            "ctx": c, "max_ctx": mx, "kv": kv, "split": split, "cards": [x["index"] for x in biggest],
            "kind": kind, "copies": copies, "env": env, "vram": vram, "dflash": bool(dflash),
            "files": files, "mmproj": mm["name"] if mm else None, "slots": slots, "mtp": mtp,
            "mtp_head": head["name"] if head else None, "mtp_head_note": head_note,
            "est_gb": est, "cap_gb": cap, "host_ram_gb": t.get("host_ram_gb", qd.get("host_ram_gb", m.get("host_ram_gb", 0))),
            "arch": m.get("arch", "qwen"), "slots_max": m.get("slots_max", 1), "notes": m.get("notes", "")}


def registry_entry(plan):
    first = [f for f in plan["files"] if f["name"] != plan["mmproj"] and not f.get("mtp_head")][0]
    e = {"title": plan["title"], "model": plan["key"], "type": plan["type"], "quant": plan["quant"], "arch": plan["arch"],
         "file": first["name"], "mmproj": plan["mmproj"], "ctx": plan["ctx"], "kv": plan["kv"],
         "slots": plan["slots"], "mtp": plan["mtp"], "split": plan["split"], "vram": plan.get("vram", plan["qd"]["vram"]),
         "host_ram_gb": plan["host_ram_gb"], "source": "%s@%s" % (first["repo"], first["revision"][:12]),
         "files": [f["name"] for f in plan["files"]]}
    if plan.get("env") and plan["env"] != {"G9_SPLIT": "1,0"}:
        e["env"] = dict(plan["env"])
    if plan.get("mtp_head"):
        e["dflash" if plan.get("dflash") else "mtp_head"] = plan["mtp_head"]
    if plan["type"] != "chat":                      # --ctx of an embedding / reranker model is its --embed-ctx
        e["embed_ctx"], e["ctx"] = plan["ctx"], None
        for k in ("mmproj", "kv", "slots", "mtp", "split", "mtp_head"):
            e.pop(k, None)
    return e


def entry_mtp(e):
    """the --mtp value for a chat entry. A `ruby pull` entry's mtp 1 is the old default (2.0 to 2.1.2 recorded 1 for every
    model without the separate head file): served as auto, as the Docker image does, so a head file in the folder gets
    its own depth and Qwen4 gets depth 2 with the speculation controller instead of a fixed 1. RUBY_MTP_AUTO=0: as
    recorded. Explicit depths from `ruby add --mtp N` and imported profiles are kept."""
    m = e.get("mtp", 1)
    if m == 1 and e.get("source") not in ("added", "profile") and switch("RUBY_MTP_AUTO"):
        return "auto"
    return m


EMBED_FLAG = {"embed": "--embed", "rerank": "--rerank"}
KIND = {"embed": "embedding", "rerank": "rerank"}     # g9-server's /v1/models meta.kind


def explicit_mtp_arg(args):
    return any(arg == "--mtp-file" or arg.startswith("--mtp-file=") for arg in args)


def server_args(e, mdir, host="0.0.0.0", port=8080):
    """g9-server arguments and extra environment for a registry entry. An embedding or reranker model runs in
    g9-server's no-chat mode: `g9-server --embed EMB.gguf | --rerank RR.gguf [--embed-ctx N]` (no --alias, --mtp...)."""
    typ = e.get("type", "chat")
    if typ != "chat":
        a = [EMBED_FLAG[typ], model_path(mdir, e["file"]), "--host", host, "--port", str(port)]
        if e.get("embed_ctx"):
            a += ["--embed-ctx", str(e["embed_ctx"])]
        return a + [str(x) for x in e.get("args", [])], dict(e.get("env", {}))
    a = [model_path(mdir, e["file"]), "--host", host, "--port", str(port), "--mtp", str(entry_mtp(e))]
    if e.get("ctx"):
        a += ["--ctx", str(e["ctx"])]
    if e.get("kv") in ("q8_0", "tq4", "rotor4"):
        if e.get("kv") == "rotor4" and e.get("arch") in KV_ENV:
            pass
        else:
            a += ["--kv", e["kv"]]
    if e.get("slots", 1) > 1:
        a += ["--slots", str(e["slots"])]
    if e.get("mmproj"):
        a += ["--mmproj", model_path(mdir, e["mmproj"])]
    extra = [str(x) for x in e.get("args", [])]
    if e.get("dflash") and "--dflash" not in extra:
        a += ["--dflash", model_path(mdir, e["dflash"])]
    if e.get("mtp_file") and not explicit_mtp_arg(extra):
        a += ["--mtp-file", model_path(mdir, e["mtp_file"])]
    a += extra
    env = dict(e.get("env", {}))
    if e.get("kv") == "rotor4" and e.get("arch") in KV_ENV:
        env.setdefault(KV_ENV[e["arch"]], "rotor4")
    if e.get("split"):
        layer_split(env)
    return a, env


def layer_split(env):
    """a two-card model's order of cards, unless the entry asks for the tensor or row split (the engine takes one of the three)"""
    if not any(str(env.get(k) or "0") != "0" for k in ("G9_TSPLIT", "G9_RSPLIT")):
        env.setdefault("G9_SPLIT", "1,0")


def docker_mtp_file(mdir, host_dir, head):
    """Translate a local head to the mount. ARGS itself cannot quote whitespace."""
    root = os.path.realpath(mdir)
    path = os.path.realpath(model_path(mdir, head))
    if os.path.commonpath((root, path)) != root or not os.path.isfile(path):
        raise ValueError("The MTP head must be a file inside the mounted models directory. Use the native launch for this path.")
    relative = os.path.relpath(path, root).replace(os.sep, "/")
    if ":" in mdir or any(ord(char) < 32 for char in mdir + relative):
        raise ValueError("The models directory or MTP head path cannot be rendered as a Docker mount. Use the native launch.")
    if any(char.isspace() for char in relative):
        if ":" in relative:
            raise ValueError("Docker cannot bind this MTP head path. Use the native launch.")
        container_path = "/ruby-mtp-head.gguf"
        mount = host_dir + "/" + shlex.quote(relative + ":" + container_path + ":ro")
        return container_path, " -v " + mount
    return "/models/" + relative, ""


def docker_command(e, name, mdir="/models", devs=None):
    """the `docker run` line for an entry: the models folder mounted at /models, files named relative to it, the card
    picked with HIP_VISIBLE_DEVICES when it isn't device 0, the entry's env, and --ulimit memlock=-1 for the settings
    that pin host memory. RUBY_DOCKER_CMD=0: 2.1.2's line (always ~/models, no env, no card)."""
    if not switch("RUBY_DOCKER_CMD"):
        return docker_command_212(e, name)
    q = shlex.quote
    host_dir = "~/models" if mdir in ("/models", os.path.expanduser("~/models")) else q(mdir)

    def rel(p):                                     # a path as the container sees it
        if not os.path.isabs(p):
            return p
        if os.path.dirname(p) == mdir:
            return os.path.basename(p)
        return p                                    # elsewhere on the host: mount it yourself (printed as is)

    env = dict(e.get("env", {}))
    if e.get("split"):
        layer_split(env)
    if devs:
        env.setdefault("HIP_VISIBLE_DEVICES", devs)
    pin = any(str(env.get(k, "0")) not in ("0", "") for k in ("G9_KV_HOST", "G9_PLE_LOCK"))
    s = DOCKER_RUN + ("  --ulimit memlock=-1 \\\n" if pin else "")
    s += "  -p 127.0.0.1:8080:8080 -v %s:/models" % host_dir
    if e.get("type", "chat") != "chat":
        s += "".join(" -e %s=%s" % (k, q(str(v))) for k, v in env.items())
        return (s + " %s \\\n  g9-server %s %s --host 0.0.0.0 --port 8080%s"
                % (IMAGE, EMBED_FLAG[e["type"]], q("/models/" + rel(e["file"]) if not os.path.isabs(rel(e["file"])) else e["file"]),
                   " --embed-ctx %d" % e["embed_ctx"] if e.get("embed_ctx") else ""))
    extra = [str(arg) for arg in e.get("args", [])]
    if e.get("mtp_file") and not explicit_mtp_arg(extra):
        head, mount = docker_mtp_file(mdir, host_dir, e["mtp_file"])
        s += mount
        extra += ["--mtp-file", head]
    s += " -e MODEL=%s" % q(rel(e["file"]))
    if e.get("ctx"):
        s += " -e CTX=%d" % e["ctx"]
    if e.get("kv") in ("q8_0", "tq4"):
        s += " -e KV=" + e["kv"]
    s += " -e MTP=%s" % entry_mtp(e)               # printed even when auto (the image default), as in 2.1.2
    if e.get("slots", 1) > 1:
        s += " -e SLOTS=%d" % e["slots"]
    if e.get("mmproj"):
        s += " \\\n  -e MMPROJ=%s" % q(rel(e["mmproj"]))
    if env:
        s += " \\\n " + "".join(" -e %s=%s" % (k, q(str(v))) for k, v in env.items())
    if extra:
        s += " -e ARGS=%s" % q(" ".join(extra))
    s += " -e ALIAS=%s %s" % (q(name), IMAGE)
    return s


def docker_command_212(e, name):
    if e.get("type", "chat") != "chat":
        f = e["file"] if os.path.isabs(e["file"]) else "/models/" + e["file"]
        return (DOCKER_RUN + "  -p 127.0.0.1:8080:8080 -v ~/models:/models %s \\\n  g9-server %s %s --host 0.0.0.0 --port 8080%s"
                % (IMAGE, EMBED_FLAG[e["type"]], f, " --embed-ctx %d" % e["embed_ctx"] if e.get("embed_ctx") else ""))
    if e.get("mtp_file"):
        raise ValueError("Enable RUBY_DOCKER_CMD to render an explicit MTP head for Docker, or use the native launch.")
    s = DOCKER_RUN + "  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=%s" % e["file"]
    if e.get("ctx"):
        s += " -e CTX=%d" % e["ctx"]
    if e.get("kv") in ("q8_0", "tq4"):
        s += " -e KV=" + e["kv"]
    if e.get("mtp", 1) != 1:
        s += " -e MTP=%s" % e.get("mtp", 1)
    if e.get("mmproj"):
        s += " \\\n  -e MMPROJ=%s" % e["mmproj"]
    if e.get("split"):
        s += " -e G9_SPLIT=1,0"
    s += " -e ALIAS=%s %s" % (name, IMAGE)
    return s


# -------------------------------------------------------------------------------------------------------------- download

class _StripAuthRedirect(urllib.request.HTTPRedirectHandler):
    """follow redirects (Hugging Face sends LFS files to a CDN) without carrying the token to another host."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def endpoint():
    return (os.environ.get("RUBY_HF_ENDPOINT") or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def file_url(f):
    return "%s/%s/resolve/%s/%s" % (endpoint(), f["repo"], f["revision"], urllib.parse.quote(f["path"]))


def human(b):
    return "%.1f GB" % (b / GB) if b >= 1e8 else "%.1f MB" % (b / 1e6)


def sha256_file(path, size=None, label=None):
    h = hashlib.sha256()
    done, t0, last = 0, time.time(), 0
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
            done += len(b)
            if label and size and time.time() - last > 5:
                last = time.time()
                print("  checking %s: %d %%" % (label, done * 100 // size), file=sys.stderr, flush=True)
    return h.hexdigest()


def download(f, dest, quiet=False):
    """download f (manifest file) to dest, resuming dest.part, then check size and sha256. Raises RuntimeError."""
    url, part, size = file_url(f), dest + ".part", f["size"]
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    opener = urllib.request.build_opener(_StripAuthRedirect())
    host = urllib.parse.urlsplit(url).netloc
    delay = 2
    for attempt in range(1, 11):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.replace(part, part + ".too-big")
            have = 0
        if have == size:
            break
        hdr = {"User-Agent": "ruby-pull/1"}
        if have:
            hdr["Range"] = "bytes=%d-" % have
        if tok and urllib.parse.urlsplit(url).netloc == host:
            hdr["Authorization"] = "Bearer " + tok
        try:
            with opener.open(urllib.request.Request(url, headers=hdr), timeout=60) as r:
                mode = "ab"
                if have and r.status != 206:      # the server ignored the range: start over
                    have, mode = 0, "wb"
                with open(part, mode) as out:
                    t0, last, got = time.time(), 0, 0
                    while True:
                        b = r.read(8 << 20)
                        if not b:
                            break
                        out.write(b)
                        got += len(b)
                        if not quiet and time.time() - last > 5:
                            last = time.time()
                            rate = got / max(1e-3, last - t0)
                            print("  %s: %s of %s, %.0f MB/s, %d min left" % (
                                f["name"], human(have + got), human(size), rate / 1e6,
                                (size - have - got) / max(rate, 1) / 60), file=sys.stderr, flush=True)
                if have + got < size:
                    print("  %s: connection dropped at %s, resuming in %d s" % (f["name"], human(have + got), delay),
                          file=sys.stderr, flush=True)
                else:
                    break                         # complete: no pause before the checksum
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:            # range past the end: the part is complete (or wrong; sha256 says)
                break
            if e.code in (401, 403):
                raise RuntimeError("%s: HTTP %d (a gated repo? set HF_TOKEN)" % (url, e.code))
            if e.code == 404:
                raise RuntimeError("%s: not found (HTTP 404)" % url)
            if attempt == 10:
                raise RuntimeError("%s: HTTP %d" % (url, e.code))
            print("  %s: HTTP %d, retrying in %d s" % (f["name"], e.code, delay), file=sys.stderr)
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if attempt == 10:
                raise RuntimeError("%s: %s" % (url, e))
            print("  %s: %s, resuming in %d s" % (f["name"], e, delay), file=sys.stderr)
        time.sleep(delay)
        delay = min(delay * 2, 60)
    got = os.path.getsize(part) if os.path.exists(part) else 0
    if got != size:
        raise RuntimeError("%s: got %d bytes, want %d" % (f["name"], got, size))
    h = sha256_file(part, size, f["name"])
    if h != f["sha256"]:
        os.replace(part, dest + ".bad")
        raise RuntimeError("%s: sha256 %s, want %s (kept as %s.bad; run ruby pull again)" % (f["name"], h, f["sha256"], dest))
    os.replace(part, dest)
    return h


# --------------------------------------------------------------------------------------------------------------- commands

def file_status(f, mdir, reg):
    p = os.path.join(mdir, f["name"])
    if not os.path.exists(p):
        part = p + ".part"
        if os.path.exists(part):
            return "partial", os.path.getsize(part)
        return "missing", 0
    st = os.stat(p)
    if st.st_size != f["size"]:
        return "different", st.st_size
    v = reg["verified"].get(f["name"])
    if v and v.get("size") == st.st_size and v.get("mtime") == int(st.st_mtime) and v.get("sha256") == f["sha256"]:
        return "verified", st.st_size
    return "present", st.st_size


def print_cards(cards):
    if not cards:
        print("GPUs: none found")
        return
    print("GPUs: %d gfx906 card%s: %s" % (len(cards), "s" if len(cards) > 1 else "", ", ".join(
        "card %d %s" % (c["index"], c["label"]) for c in cards)))


def print_plan(p, mdir, reg):
    print("Model: %s %s (picked for %s GB cards; this machine: %s)" % (
        p["title"], p["quant"], p["tier"].replace("x", " x "), p["machine_tier"].replace("x", " x ")))
    print("  why: " + p["why"])
    print("  speed on one MI50 32 GB (Ruby 2.2.2, 150 W): " + {"-": "not measured"}.get(p["qd"].get("speed", "-"), p["qd"].get("speed")))
    if p["type"] != "chat":
        print("  type: %s model (g9-server --%s; /v1/%s)" % (KIND[p["type"]], p["type"], "embeddings" if p["type"] == "embed" else "rerank"))
        print("  layout: one card (card %d); small, so ruby serve keeps it beside a chat model" % p["cards"][0])
        print("  context: %s tokens a text (--embed-ctx; capped at the model's training context)" % (p["ctx"] or 8192))
    elif p["split"]:
        kind = p.get("kind") or "layer"
        copies = p.get("copies", 1)
        if copies > 1:
            print("  layout: %d copies, each a %s split across %d cards (%s)" % (copies, kind, len(p["cards"]) // copies, p["env"].get("G9_CARDS", "")))
        else:
            var = SPLITS.get(kind, "G9_SPLIT")
            print("  layout: %s split across cards %s (%s=%s)" % (kind, ",".join(map(str, p["cards"])), var, p.get("env", {}).get(var, "1,0")))
    else:
        print("  layout: one card (card %d)" % p["cards"][0])
    if p["type"] != "chat":
        pass
    elif p["ctx"]:
        print("  context: %d tokens (%s KV cache; estimate: about %.1f GB of %.1f GB a card, about %dK fits)" % (
            p["ctx"], p["kv"], p["est_gb"], p["cap_gb"], p["max_ctx"] // 1024))
    else:
        print("  context: up to %d tokens, lowered by the fit check to what fits (%s KV cache; estimate: about %dK)" % (
            AUTO_CTX, p["kv"], min(AUTO_CTX, p["max_ctx"]) // 1024))
    if p["type"] == "chat":
        print("  slots: 1 (%s)" % ("SLOTS=2..%d decodes that many requests together, each with the full context" % p["slots_max"]
                                   if p["slots_max"] > 1 else "this model decodes one request at a time"))
        print("  MTP: %s" % (("auto (lossless speculative decoding; g9-server sets depth and gap for the head file)" if p.get("mtp_head")
                              else "auto (lossless speculative decoding at g9-server's depth for this model)")
                             if p["mtp"] == "auto" else "depth 1 (lossless speculative decoding)" if p["mtp"] else "off (no MTP head)"))
        if p.get("mtp_head_note"):
            print("  MTP head file: %s%s" % (p["mtp_head"] + ": " if p.get("mtp_head") else "", p["mtp_head_note"]))
    if p["host_ram_gb"]:
        ram = mem_total_gb()
        print("  system RAM: about %d GB for the per-layer embeddings%s" % (
            p["host_ram_gb"], "" if not ram or ram >= p["host_ram_gb"] + 4 else
            "  WARNING: this machine has %.0f GB" % ram))
    print("Files in %s:" % mdir)
    todo = 0
    for f in p["files"]:
        st, n = file_status(f, mdir, reg)
        say = {"verified": "present, sha256 checked", "present": "present (sha256 checked on pull)",
               "partial": "partial: %s of %s, resumes" % (human(n), human(f["size"])),
               "missing": "to download", "different": "a DIFFERENT file of this name is there (%s)" % human(n)}[st]
        if st in ("partial", "missing"):
            todo += f["size"] - n
        print("  %-48s %9s  %s%s" % (f["name"], human(f["size"]), say,
                                    "  [system RAM]" if f.get("host") else "  [vision]" if f["name"] == p["mmproj"] else
                                    "  [MTP head]" if f.get("mtp_head") else ""))
    return todo


def mem_total_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / GB
    except OSError:
        pass
    return None


def print_command(e, name, mdir, cards=None, idx=None):
    """the Docker and native commands. cards / idx: the cards found and the plan's picks, to name the card when it isn't
    device 0. RUBY_DOCKER_CMD=0: 2.1.2's (native on 0.0.0.0 with no key, no card picked)."""
    fixed = switch("RUBY_DOCKER_CMD")
    a, env = server_args(e, mdir, host="127.0.0.1" if fixed else "0.0.0.0")
    if fixed and cards and idx:
        d = devices_env(cards, idx, "hip")
        if d:
            env.setdefault("HIP_VISIBLE_DEVICES", d)
    print("Server (Docker):")
    try:
        command = docker_command(e, name, mdir, devices_env(cards, idx) if fixed and cards and idx else None)
    except ValueError as error:
        print("  " + str(error))
    else:
        print("  " + command.replace("\n", "\n  "))
    print("Server (native build%s):" % (", this machine only: add --host 0.0.0.0 --api-key KEY for others" if fixed else ""))
    native = ["g9-server", *a]
    if e.get("type", "chat") == "chat":
        native += ["--alias", name]
    print("  " + " ".join([key + "=" + shlex.quote(str(value)) for key, value in env.items()] + [shlex.join(native)]))
    if e.get("type", "chat") != "chat":
        print("  (or beside a chat model: g9-server CHAT.gguf ... %s %s)" % (EMBED_FLAG[e["type"]], model_path(mdir, e["file"])))
    print("Several models on one endpoint: ruby serve (serves every model in %s)" % "ruby-models.json")


def skip_head(e, f, why):
    """the separate MTP head could not be fetched: record the model without it (its built-in head is used; ruby pull
    again fetches the head later)."""
    print("ruby: warning: the MTP head %s was not downloaded (%s); the model's built-in head is used. Run the same "
          "ruby pull again later to add it (--no-mtp-head silences this)." % (f["name"], why), file=sys.stderr)
    e.pop("mtp_head", None)
    e["files"] = [x for x in e["files"] if os.path.basename(x) != f["name"]]


def cmd_pull(args):
    man = load_manifest()
    if not args.model:
        cards = detect_cards(args.vram)
        print_cards(cards)
        for k, m in man["models"].items():
            try:
                p = plan_pull(man, k, cards)
                print("  %-12s %s %s (%s)" % (k, m["title"], p["quant"], human(sum(f["size"] for f in p["files"]))))
            except ValueError as e:
                print("  %-12s %s" % (k, e))
        print("ruby pull MODEL [--dry-run]")
        return 0
    key = resolve_model(man, args.model)
    if not key:
        die("unknown model %r; known: %s" % (args.model, ", ".join(man["models"])))
    cards = detect_cards(args.vram)
    mdir = models_dir(args.models_dir)
    rpath = registry_path(mdir, args.registry)
    reg = load_registry(rpath)
    print_cards(cards)
    try:
        p = plan_pull(man, key, cards, args.quant, args.ctx, not args.no_vision, args.kv, not args.no_mtp_head)
    except ValueError as e:
        die(str(e))
    name = args.name or key
    todo = print_plan(p, mdir, reg)
    if todo:
        try:
            free = shutil.disk_usage(mdir if os.path.isdir(mdir) else os.path.dirname(mdir)).free
            print("Download: %s (%s free in %s)" % (human(todo), human(free), mdir))
        except OSError:
            free = None
            print("Download: %s" % human(todo))
    e = registry_entry(p)
    if os.path.dirname(rpath) != mdir:          # a registry elsewhere: record where the files are
        for k in ("file", "mmproj", "mtp_head"):
            if e.get(k):
                e[k] = os.path.join(mdir, e[k])
        e["files"] = [os.path.join(mdir, f) for f in e["files"]]
    if args.dry_run:
        print_command(e, name, mdir, cards, p["cards"])
        print("(dry run: nothing downloaded or written)")
        return 0
    if todo and free is not None and free < todo + 1e9:
        die("not enough disk space in %s: %s needed, %s free" % (mdir, human(todo), human(free)))
    os.makedirs(mdir, exist_ok=True)
    for f in p["files"]:
        dest = os.path.join(mdir, f["name"])
        st, _ = file_status(f, mdir, reg)
        if st == "different" and not args.force:
            die("%s is not the expected file (size differs); move it away, or --force to replace it" % dest)
        if st == "verified":
            continue
        if st == "present" and not args.force:
            if args.no_verify:
                continue
            h = sha256_file(dest, f["size"], f["name"])
            if h != f["sha256"]:
                if not args.force:
                    die("%s: sha256 %s, want %s; move it away, or --force to download it again" % (dest, h, f["sha256"]))
        else:
            soft = f.get("mtp_head") and switch("RUBY_HEAD_OPTIONAL")    # RUBY_HEAD_OPTIONAL=0: a head failure stops the pull
            if args.offline:
                if soft:
                    skip_head(e, f, "missing and --offline is set")
                    continue
                die("%s is missing and --offline is set" % dest)
            if st == "different":
                os.replace(dest, dest + ".old")
                print("  moved the old %s to %s.old" % (f["name"], f["name"]))
            print("Downloading %s (%s) from %s" % (f["name"], human(f["size"]), f["repo"]), flush=True)
            try:
                h = download(f, dest)
            except RuntimeError as ex:
                if soft:
                    skip_head(e, f, str(ex))
                    continue
                die(str(ex))
        stt = os.stat(dest)
        seen = {"size": stt.st_size, "mtime": int(stt.st_mtime), "sha256": f["sha256"]}
        reg = update_registry(rpath, lambda r, n=f["name"]: r["verified"].update({n: seen}))
    update_registry(rpath, lambda r: r["models"].update({name: e}))
    print("Ready: %s, recorded as %r in %s" % (p["title"], name, rpath))
    print_command(e, name, mdir, cards, p["cards"])
    return 0


def entry_fit(e, cards):
    """'1 card' / 'split' / 'no' for a registry entry on these cards (estimate)."""
    if not cards:
        return "no GPU"
    ctx = e.get("ctx") or 4096
    caps = sorted((usable_gb(c) for c in cards), reverse=True)
    if e.get("split"):
        return "split, 2 cards" if len(caps) >= 2 and need_gb(e["vram"], ctx, e.get("kv"), True) <= caps[1] else "no"
    return "1 card" if need_gb(e["vram"], ctx, e.get("kv")) <= caps[0] else "no"


def cmd_list(args):
    man = load_manifest()
    cards = detect_cards(args.vram)
    mdir = models_dir(args.models_dir)
    rpath = registry_path(mdir, args.registry)
    reg = load_registry(rpath)
    print_cards(cards)
    print("Models folder: %s" % mdir)
    used = set()
    if reg["models"]:
        print("\nRecorded models (ruby serve serves these):")
        print("  %-16s %-6s %-20s %-14s %-8s %-10s %s" % ("NAME", "TYPE", "MODEL", "QUANT", "CONTEXT", "FITS HERE", "FILES"))
        for n, e in sorted(reg["models"].items()):
            fs = e.get("files", [e["file"]])
            used.update(os.path.basename(f) for f in fs)
            miss = [f for f in fs if not os.path.exists(model_path(mdir, f))]
            print("  %-16s %-6s %-20s %-14s %-8s %-10s %s" % (n, e.get("type", "chat"), e.get("title", "?"), e.get("quant", "?"),
                  e.get("ctx") or e.get("embed_ctx") or "auto", entry_fit(e, cards), "ok" if not miss else "MISSING " + ", ".join(miss)))
    other = []
    if os.path.isdir(mdir):
        for f in sorted(os.listdir(mdir)):
            if f.endswith(".gguf") and f not in used and not f.startswith(("mmproj", "mtp-")) and "-00002-of-" not in f:
                other.append(f)
    if other:
        print("\nOther GGUF files (ruby add NAME FILE to serve one):")
        for f in other:
            print("  %s  %s" % (f, human(os.path.getsize(os.path.join(mdir, f)))))
    print("\nruby pull would pick, for these GPUs:")
    for k, m in man["models"].items():
        try:
            p = plan_pull(man, k, cards)
            st = [(f, file_status(f, mdir, reg)) for f in p["files"]]
            todo = sum(f["size"] - n for f, (s_, n) in st if s_ in ("missing", "partial"))
            print("  %-12s %-15s %-14s %s  %s" % (k, m["title"], p["quant"], "split" if p["split"] else "1 card",
                  "(%s to download)" % human(todo) if todo else "(files here)"))
        except ValueError as e:
            print("  %-12s %-15s does not fit: %s" % (k, m["title"], str(e).split(": ", 1)[-1]))
    return 0


def cmd_add(args):
    man = load_manifest()
    mdir = models_dir(args.models_dir)
    rpath = registry_path(mdir, args.registry)
    load_registry(rpath)                             # a damaged file is reported before anything else
    p = model_path(mdir, args.file)
    if not os.path.isfile(p):
        die("%s not found" % p)
    if args.mmproj and not os.path.isfile(model_path(mdir, args.mmproj)):
        die("%s not found" % model_path(mdir, args.mmproj))
    vram, arch, title, quant, typ = None, args.arch, os.path.basename(args.file), "?", args.type
    for k, m in man["models"].items():               # a file the manifest knows: its measured numbers
        for q, qd in m["quants"].items():
            if os.path.basename(qd["files"][0]["path"]) == os.path.basename(args.file):
                vram, arch, title, quant = qd["vram"], arch or m.get("arch"), m["title"], q
                typ = typ or m.get("type", "chat")
    typ = typ or "chat"
    if typ != "chat":
        if vram is None:
            vram = {"weights_gb": round(os.path.getsize(p) / GB * 1.05 + 0.2, 1), "buffers_gb": 1.0, "kv_kib": 0, "estimate": True}
        e = {"title": title, "type": typ, "quant": quant, "arch": arch or "qwen3", "file": args.file, "ctx": None,
             "embed_ctx": args.embed_ctx or args.ctx, "vram": vram, "files": [args.file], "source": "added"}
        if args.env:
            e["env"] = env_pairs(args.env)
        update_registry(rpath, lambda r: r["models"].update({args.name: e}))
        print("Recorded %r (%s model %s) in %s" % (args.name, KIND[typ], args.file, rpath))
        print_command(e, args.name, mdir)
        return 0
    arch = arch or ("inkling" if "inkling" in title.lower() else "qwen4" if "qwen4" in title.lower() else "qwen")
    if vram is None:
        vram = generic_vram(os.path.getsize(p), arch)
    e = {"title": title, "quant": quant, "arch": arch, "file": args.file, "mmproj": args.mmproj, "ctx": args.ctx,
         "kv": args.kv or "f16", "slots": args.slots,
         "mtp": args.mtp if args.mtp is not None else (0 if arch == "inkling" else "auto" if switch("RUBY_MTP_AUTO") else 1),
         "split": args.split, "vram": vram, "files": [args.file] + ([args.mmproj] if args.mmproj else []), "source": "added"}
    if args.env:
        e["env"] = env_pairs(args.env)
    if getattr(args, "args", None):
        e["args"] = shlex.split(args.args)
    update_registry(rpath, lambda r: r["models"].update({args.name: e}))
    print("Recorded %r (%s) in %s%s" % (args.name, args.file, rpath, " (VRAM need estimated from the file size)" if vram.get("estimate") else ""))
    print_command(e, args.name, mdir)
    return 0


def cmd_remove(args):
    mdir = models_dir(args.models_dir)
    rpath = registry_path(mdir, args.registry)


    def drop(reg):
        if args.name not in reg["models"]:
            die("%r is not recorded in %s" % (args.name, rpath))
        del reg["models"][args.name]
    update_registry(rpath, drop)
    print("Removed %r from %s (the files stay in %s)" % (args.name, rpath, mdir))
    return 0


def main(argv=None):
    try:
        sys.stdout.reconfigure(line_buffering=True)   # keep the plan and the progress lines in order in a log
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(prog="ruby", description="Ruby: models (pull, list, add, remove, serve) and tools")
    ap.add_argument("--version", action="version", version="Ruby " + os.environ.get("RUBY_VERSION", "2.2.5"))
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")

    def common(p):
        p.add_argument("--models-dir", help="models folder (default $RUBY_MODELS, /models, ~/models)")
        p.add_argument("--registry", help="the model list file (default MODELS_DIR/ruby-models.json)")
        p.add_argument("--vram", help="plan for these cards instead of the ones found: 32 | 16,16 | 2x32 (GB)")

    p = sub.add_parser("pull", help="download the best quant of a model for these GPUs")
    p.add_argument("model", nargs="?")
    p.add_argument("--dry-run", "-n", action="store_true", help="show the plan; download and write nothing")
    p.add_argument("--quant", help="a tested quant instead of the pick (e.g. UD-IQ3_XXS)")
    p.add_argument("--ctx", type=int, help="context instead of the pick")
    p.add_argument("--kv", choices=["f16", "q8_0", "rotor4"], help="KV cache type instead of the pick")
    p.add_argument("--name", help="name to serve it under (default: the model's short name)")
    p.add_argument("--no-vision", action="store_true", help="skip the vision projector")
    p.add_argument("--no-mtp-head", action="store_true", help="do not download the separate MTP head file (the built-in head is used)")
    p.add_argument("--offline", action="store_true", help="never download; use files already in the folder")
    p.add_argument("--no-verify", action="store_true", help="trust files already there by size (skip sha256)")
    p.add_argument("--force", action="store_true", help="replace files that are there but differ")
    common(p)
    p = sub.add_parser("list", help="local models, what fits, what pull would pick")
    common(p)
    p = sub.add_parser("add", help="record a GGUF of your own so ruby serve serves it")
    p.add_argument("name")
    p.add_argument("file", help="GGUF in the models folder (or a full path)")
    p.add_argument("--mmproj")
    p.add_argument("--ctx", type=int)
    p.add_argument("--kv", choices=["f16", "q8_0", "rotor4"])
    p.add_argument("--slots", type=int, default=1)
    p.add_argument("--mtp", type=int)
    p.add_argument("--split", action="store_true", help="layer split across two cards")
    p.add_argument("--arch", choices=["qwen", "qwen4", "inkling", "qwen3", "glimmer", "nemochonk"])
    p.add_argument("--type", choices=["chat", "embed", "rerank"], help="embed / rerank: an embedding or reranker model (Qwen3-Embedding, Qwen3-Reranker)")
    p.add_argument("--embed-ctx", type=int, help="embed / rerank: most tokens a text (g9-server --embed-ctx; default 8192)")
    p.add_argument("--env", action="append", help="K=V for this model's g9-server (repeatable)")
    p.add_argument("--args", help="extra g9-server arguments for this model (one shell-quoted string, e.g. \"--batch-max 4 --mtp-gap 2\")")
    common(p)
    p = sub.add_parser("remove", help="forget a recorded model (files are kept)")
    p.add_argument("name")
    common(p)
    p = sub.add_parser("serve", help="one OpenAI-compatible endpoint for every recorded model")
    common(p)
    p.add_argument("--host", default=os.environ.get("RUBY_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    p.add_argument("--preload", action="append", default=[], help="load this model at start (repeatable)")
    p.add_argument("--idle-unload", type=float, default=float(os.environ.get("RUBY_IDLE_UNLOAD_MIN", "0")),
                   help="unload a model idle this many minutes (default 0: only when the VRAM is needed)")
    p.add_argument("--console-port", type=int, default=0, help="optional authenticated loopback web console port")
    p.add_argument("--server-bin", default=os.environ.get("RUBY_SERVER_BIN", "g9-server"))
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:                                              # the tools (docs/utilities.md); the commands above work without them
        import ruby_kit
        ruby_kit.add_commands(sub, common)
    except ImportError as e:
        ruby_kit = None
        ap.epilog = "inspect, configure, doctor and the other tools are not installed (%s)" % e
    a = ap.parse_args(argv)
    if a.cmd == "pull":
        return cmd_pull(a)
    if a.cmd == "list":
        return cmd_list(a)
    if a.cmd == "add":
        return cmd_add(a)
    if a.cmd == "remove":
        return cmd_remove(a)
    if a.cmd == "serve":
        import ruby_router
        return ruby_router.serve(a)
    if a.cmd:
        return ruby_kit.run(a, sys.modules[__name__])
    ap.print_help()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
