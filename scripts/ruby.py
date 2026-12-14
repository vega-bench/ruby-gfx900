#!/usr/bin/env python3
"""ruby: model management for Ruby (Python standard library only).

  ruby pull MODEL [--dry-run] [--quant Q] [--ctx N] [--no-vision] [--vram 32,32] [--offline] [--force]
        pick the best tested quant of MODEL for the GPUs in this machine, download it from Hugging Face (resumable,
        sha256 checked), record it in the models folder's ruby-models.json and print the server command
  ruby list                local models, what fits these GPUs, and what `ruby pull` would pick
  ruby add NAME FILE [...] record a GGUF of your own (a fine-tune) so `ruby serve` can serve it
  ruby serve [--port P]    one OpenAI-compatible endpoint for every recorded model (see ruby_router.py)

Models folder: --models-dir, else $RUBY_MODELS, else /models (in the image), else ~/models.
Docs: docs/models.md.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
GB = 1e9
TIERS = ["2x32", "1x32", "2x16", "1x16"]          # tried in this order: the biggest the machine has first
GFX906_IDS = {"0x66a0", "0x66a1", "0x66a2", "0x66a3", "0x66a7", "0x66af"}   # MI50, MI60, Radeon VII, Radeon Pro VII
# gfx900 (Vega 10) for an engine built with -DGPU_TARGETS=gfx900: MI25 (0x6860), WX 9100 / MI25 flashed to it (0x6861),
# other Vega 10 boards (0x6862-0x686f, RX Vega 56 / 64 0x687f). The "gfx906" flag below means "a card this engine runs on".
GFX900_IDS = {"0x%04x" % d for d in range(0x6860, 0x6870)} | {"0x687f"}
GFX906_IDS = GFX906_IDS | GFX900_IDS
AUTO_CTX = 32768                                  # g9-server's default context, lowered to what fits when not given
IMAGE = "ghcr.io/g0ldd1/ruby-gfx906:latest"
DOCKER_RUN = ("docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video \\\n"
              "  --group-add $(getent group render | cut -d: -f3) --security-opt seccomp=unconfined \\\n")


def die(msg, code=1):
    print("ruby: " + msg, file=sys.stderr)
    sys.exit(code)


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


def parse_vram(spec):
    """'32' / '16,16' / '2x16' / '32,16' -> list of GB per card."""
    spec = spec.strip().lower()
    if "x" in spec:
        n, g = spec.split("x", 1)
        return [float(g)] * int(n)
    return [float(x) for x in spec.split(",") if x.strip()]


def detect_cards(vram_override=None):
    """the gfx906 cards Ruby can use: [{index, vram (bytes), label}]. index is the HIP device index (after
    ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES). --vram / RUBY_VRAM replace detection (planning for another machine,
    tests); G9_VRAM_LIMIT_GB caps every card as g9-server does."""
    spec = vram_override or os.environ.get("RUBY_VRAM")
    if spec:
        cards = [{"vram": int(g * 2**30), "label": "%g GB (given)" % g, "uuid": None} for g in parse_vram(spec)]
    else:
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


def usable_gb(card):
    return card["vram"] / GB - 0.2     # what the fit check sees free on an idle card, less a little room


# ----------------------------------------------------------------------------------------------------------- VRAM estimate

def kv_gb(vram, ctx, kv):
    return ctx * vram["kv_kib"] * 1024 * (0.53 if kv == "q8_0" else 1.0) / GB


def need_gb(vram, ctx, kv, split=False):
    """estimated VRAM a card for a model at a context (split: each of the two cards). From the fit check's numbers in
    the manifest; an estimate, the engine's own fit check decides."""
    if split:
        return vram["weights_gb"] / 2 + vram["buffers_gb"] + kv_gb(vram, ctx, kv) / 2 + 0.3
    return vram["weights_gb"] + vram["buffers_gb"] + kv_gb(vram, ctx, kv) + 0.3


def max_ctx_est(vram, cap_gb, kv, split=False):
    free = cap_gb - need_gb(vram, 0, kv, split)
    per = kv_gb(vram, 1, kv) / (2 if split else 1)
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


def save_registry(path, reg):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(reg, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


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
    split = bool(t.get("split"))
    c = ctx or t.get("ctx")
    n_need = 2 if split else 1
    biggest = sorted(cards, key=lambda c_: -c_["vram"])[:n_need]
    cap = min(usable_gb(x) for x in biggest)
    if quant and quant != t["quant"]:                       # a quant of the user's: check it, split if it needs to
        if need_gb(qd["vram"], c or 4096, kv) > usable_gb(biggest[0]):
            if m.get("arch") in ("qwen", "qwen4") and len(cards) >= 2 and \
                    need_gb(qd["vram"], c or 4096, kv, True) <= min(usable_gb(x) for x in sorted(cards, key=lambda c_: -c_["vram"])[:2]):
                split, n_need = True, 2
                biggest = sorted(cards, key=lambda c_: -c_["vram"])[:2]
                cap = min(usable_gb(x) for x in biggest)
            else:
                raise ValueError("%s %s does not fit (about %.1f GB with a %d-token context; %.1f GB on the card)"
                                 % (m["title"], q, need_gb(qd["vram"], c or 4096, kv), c or 4096, usable_gb(biggest[0])))
        else:
            split = False
            n_need, biggest = 1, biggest[:1]
            cap = usable_gb(biggest[0])
    mx = max_ctx_est(qd["vram"], cap, kv, split)
    if c and need_gb(qd["vram"], c, kv, split) > cap:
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
    if typ == "chat" and m.get("mtp_head"):
        h = m["mtp_head"]
        if not mtp_head:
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
    est = need_gb(qd["vram"], c or min(AUTO_CTX, mx), kv, split)
    return {"key": key, "title": m["title"], "type": typ, "tier": tier, "machine_tier": tiers[0], "quant": q, "qd": qd,
            "why": t["why"] if q == t["quant"] else "your --quant %s" % q,
            "ctx": c, "max_ctx": mx, "kv": kv, "split": split, "cards": [x["index"] for x in biggest],
            "files": files, "mmproj": mm["name"] if mm else None, "slots": slots, "mtp": mtp,
            "mtp_head": head["name"] if head else None, "mtp_head_note": head_note,
            "est_gb": est, "cap_gb": cap, "host_ram_gb": qd.get("host_ram_gb", m.get("host_ram_gb", 0)),
            "arch": m.get("arch", "qwen"), "slots_max": m.get("slots_max", 1), "notes": m.get("notes", "")}


def registry_entry(plan):
    first = [f for f in plan["files"] if f["name"] != plan["mmproj"] and not f.get("mtp_head")][0]
    e = {"title": plan["title"], "model": plan["key"], "type": plan["type"], "quant": plan["quant"], "arch": plan["arch"],
         "file": first["name"], "mmproj": plan["mmproj"], "ctx": plan["ctx"], "kv": plan["kv"],
         "slots": plan["slots"], "mtp": plan["mtp"], "split": plan["split"], "vram": plan["qd"]["vram"],
         "host_ram_gb": plan["host_ram_gb"], "source": "%s@%s" % (first["repo"], first["revision"][:12]),
         "files": [f["name"] for f in plan["files"]]}
    if plan.get("mtp_head"):
        e["mtp_head"] = plan["mtp_head"]
    if plan["type"] != "chat":                      # --ctx of an embedding / reranker model is its --embed-ctx
        e["embed_ctx"], e["ctx"] = plan["ctx"], None
        for k in ("mmproj", "kv", "slots", "mtp", "split", "mtp_head"):
            e.pop(k, None)
    return e


EMBED_FLAG = {"embed": "--embed", "rerank": "--rerank"}
KIND = {"embed": "embedding", "rerank": "rerank"}     # g9-server's /v1/models meta.kind


def server_args(e, mdir, host="0.0.0.0", port=8080):
    """g9-server arguments and extra environment for a registry entry. An embedding or reranker model runs in
    g9-server's no-chat mode: `g9-server --embed EMB.gguf | --rerank RR.gguf [--embed-ctx N]` (no --alias, --mtp...)."""
    typ = e.get("type", "chat")
    if typ != "chat":
        a = [EMBED_FLAG[typ], model_path(mdir, e["file"]), "--host", host, "--port", str(port)]
        if e.get("embed_ctx"):
            a += ["--embed-ctx", str(e["embed_ctx"])]
        return a + [str(x) for x in e.get("args", [])], dict(e.get("env", {}))
    a = [model_path(mdir, e["file"]), "--host", host, "--port", str(port), "--mtp", str(e.get("mtp", 1))]
    if e.get("ctx"):
        a += ["--ctx", str(e["ctx"])]
    if e.get("kv") == "q8_0":
        a += ["--kv", "q8_0"]
    if e.get("slots", 1) > 1:
        a += ["--slots", str(e["slots"])]
    if e.get("mmproj"):
        a += ["--mmproj", model_path(mdir, e["mmproj"])]
    a += [str(x) for x in e.get("args", [])]
    env = dict(e.get("env", {}))
    if e.get("split"):
        env.setdefault("G9_SPLIT", "1,0")
    return a, env


def docker_command(e, name):
    if e.get("type", "chat") != "chat":
        f = e["file"] if os.path.isabs(e["file"]) else "/models/" + e["file"]
        return (DOCKER_RUN + "  -p 127.0.0.1:8080:8080 -v ~/models:/models %s \\\n  g9-server %s %s --host 0.0.0.0 --port 8080%s"
                % (IMAGE, EMBED_FLAG[e["type"]], f, " --embed-ctx %d" % e["embed_ctx"] if e.get("embed_ctx") else ""))
    s = DOCKER_RUN + "  -p 127.0.0.1:8080:8080 -v ~/models:/models -e MODEL=%s" % e["file"]
    if e.get("ctx"):
        s += " -e CTX=%d" % e["ctx"]
    if e.get("kv") == "q8_0":
        s += " -e KV=q8_0"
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
    print("  speed on one MI50 32 GB: " + p["qd"].get("speed", "?"))
    if p["type"] != "chat":
        print("  type: %s model (g9-server --%s; /v1/%s)" % (KIND[p["type"]], p["type"], "embeddings" if p["type"] == "embed" else "rerank"))
        print("  layout: one card (card %d); small, so ruby serve keeps it beside a chat model" % p["cards"][0])
        print("  context: %s tokens a text (--embed-ctx; capped at the model's training context)" % (p["ctx"] or 8192))
    elif p["split"]:
        print("  layout: layer split across cards %s (G9_SPLIT=1,0, K picked by the fit check)" % ",".join(map(str, p["cards"])))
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
        print("  slots: 1 (%s)" % ("Qwen3.8 decodes up to 4 requests together: SLOTS=2..4 splits the context between them"
                                   if p["slots_max"] > 1 else "this model decodes one request at a time"))
        print("  MTP: %s" % ("auto (lossless speculative decoding; g9-server sets depth and gap for the head file)"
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


def print_command(e, name, mdir):
    a, env = server_args(e, mdir)
    print("Server (Docker):")
    print("  " + docker_command(e, name).replace("\n", "\n  "))
    print("Server (native build):")
    print("  " + " ".join(["%s=%s" % kv for kv in env.items()] + ["g9-server"] + a +
                          (["--alias", name] if e.get("type", "chat") == "chat" else [])))
    if e.get("type", "chat") != "chat":
        print("  (or beside a chat model: g9-server CHAT.gguf ... %s %s)" % (EMBED_FLAG[e["type"]], model_path(mdir, e["file"])))
    print("Several models on one endpoint: ruby serve (serves every model in %s)" % "ruby-models.json")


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
        print_command(e, name, mdir)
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
            if args.offline:
                die("%s is missing and --offline is set" % dest)
            if st == "different":
                os.replace(dest, dest + ".old")
                print("  moved the old %s to %s.old" % (f["name"], f["name"]))
            print("Downloading %s (%s) from %s" % (f["name"], human(f["size"]), f["repo"]), flush=True)
            try:
                h = download(f, dest)
            except RuntimeError as ex:
                die(str(ex))
        stt = os.stat(dest)
        reg["verified"][f["name"]] = {"size": stt.st_size, "mtime": int(stt.st_mtime), "sha256": f["sha256"]}
        save_registry(rpath, reg)
    reg["models"][name] = e
    save_registry(rpath, reg)
    print("Ready: %s, recorded as %r in %s" % (p["title"], name, rpath))
    print_command(e, name, mdir)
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
    reg = load_registry(rpath)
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
            e["env"] = dict(x.split("=", 1) for x in args.env)
        reg["models"][args.name] = e
        save_registry(rpath, reg)
        print("Recorded %r (%s model %s) in %s" % (args.name, KIND[typ], args.file, rpath))
        print_command(e, args.name, mdir)
        return 0
    arch = arch or ("inkling" if "inkling" in title.lower() else "qwen4" if "qwen4" in title.lower() else "qwen")
    if vram is None:
        vram = generic_vram(os.path.getsize(p), arch)
    e = {"title": title, "quant": quant, "arch": arch, "file": args.file, "mmproj": args.mmproj, "ctx": args.ctx,
         "kv": args.kv or "f16", "slots": args.slots, "mtp": args.mtp if args.mtp is not None else (0 if arch == "inkling" else 1),
         "split": args.split, "vram": vram, "files": [args.file] + ([args.mmproj] if args.mmproj else []), "source": "added"}
    if args.env:
        e["env"] = dict(x.split("=", 1) for x in args.env)
    reg["models"][args.name] = e
    save_registry(rpath, reg)
    print("Recorded %r (%s) in %s%s" % (args.name, args.file, rpath, " (VRAM need estimated from the file size)" if vram.get("estimate") else ""))
    print_command(e, args.name, mdir)
    return 0


def cmd_remove(args):
    mdir = models_dir(args.models_dir)
    rpath = registry_path(mdir, args.registry)
    reg = load_registry(rpath)
    if args.name not in reg["models"]:
        die("%r is not recorded in %s" % (args.name, rpath))
    del reg["models"][args.name]
    save_registry(rpath, reg)
    print("Removed %r from %s (the files stay in %s)" % (args.name, rpath, mdir))
    return 0


def main(argv=None):
    try:
        sys.stdout.reconfigure(line_buffering=True)   # keep the plan and the progress lines in order in a log
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(prog="ruby", description="Ruby model management: pull, list, add, remove, serve")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--models-dir", help="models folder (default $RUBY_MODELS, /models, ~/models)")
        p.add_argument("--registry", help="the model list file (default MODELS_DIR/ruby-models.json)")
        p.add_argument("--vram", help="plan for these cards instead of the ones found: 32 | 16,16 | 2x32 (GB)")

    p = sub.add_parser("pull", help="download the best quant of a model for these GPUs")
    p.add_argument("model", nargs="?")
    p.add_argument("--dry-run", "-n", action="store_true", help="show the plan; download and write nothing")
    p.add_argument("--quant", help="a tested quant instead of the pick (e.g. UD-IQ3_XXS)")
    p.add_argument("--ctx", type=int, help="context instead of the pick")
    p.add_argument("--kv", choices=["f16", "q8_0"], help="KV cache type instead of the pick")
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
    p.add_argument("--kv", choices=["f16", "q8_0"])
    p.add_argument("--slots", type=int, default=1)
    p.add_argument("--mtp", type=int)
    p.add_argument("--split", action="store_true", help="layer split across two cards")
    p.add_argument("--arch", choices=["qwen", "qwen4", "inkling", "qwen3"])
    p.add_argument("--type", choices=["chat", "embed", "rerank"], help="embed / rerank: an embedding or reranker model (Qwen3-Embedding, Qwen3-Reranker)")
    p.add_argument("--embed-ctx", type=int, help="embed / rerank: most tokens a text (g9-server --embed-ctx; default 8192)")
    p.add_argument("--env", action="append", help="K=V for this model's g9-server (repeatable)")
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
    p.add_argument("--server-bin", default=os.environ.get("RUBY_SERVER_BIN", "g9-server"))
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
        sys.path.insert(0, HERE)
        import ruby_router
        return ruby_router.serve(a)
    ap.print_help()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
