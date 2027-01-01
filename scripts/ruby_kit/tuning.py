"""ruby profile: a model's settings as a small data file to share. Import takes only known settings in known ranges, shows them,
and checks them with the real fit on the cards here. No commands, paths or code are read from a profile."""
import json
import os
import re
import sys

from . import fit, planner
from .common import GB, KitError, clean, confirm, k, read_small, write_file
from .configure import entry_for, mmproj_for, save_entry

# environment settings a profile may carry: (least, most, whole number, who, what). All are documented in docs/env.md and give
# the same text; none names a file, opens a port, turns a check off or changes how much VRAM the fit must count.
ENV = {
    "G9_SPEC_ADAPT": (0, 1, True, "qwen", "speculation controller"),
    "G9_NGRAM": (0, 16, True, "qwen", "prompt lookup: longest match"),
    "G9_MTP_GAP": (0, 20, False, "qwen", "MTP: draft on only above this logit gap"),
    "G9_MTP_VOCAB": (1024, 1 << 20, True, "qwen", "MTP: token ids the draft head scores"),
    "G9_DECODE_SHARE": (0, 0.95, False, None, "GPU share of running replies while a prompt is read"),
    "G9_OVERLAP": (0, 1, True, "qwen", "read prompts beside decode"),
    "G9_CHAT_RESUME_MB": (0, 1 << 17, True, "qwen", "system memory for conversations a slot lets go"),
    "G9_PCHUNK": (256, 1024, True, "qwen", "prompt reading chunk"),
    "G9_R3_MOE": (0, 3, True, "qwen4", "optional kernel"), "G9_R5_ROUTER": (0, 1, True, "qwen4", "optional kernel"),
    "G9_R6_HC": (0, 1, True, "qwen4", "optional kernel"), "G9_R8_FUSE": (0, 1, True, "qwen4", "optional kernel"),
    "G9_R9_VER": (0, 1, True, "qwen4", "optional kernel"),
}
FIELDS = {"ruby_profile", "model", "cards_gb", "settings", "env", "about"}
TQ4_LAYOUT_OVERRIDES = ("G9_RSPLIT", "G9_TSPLIT", "G9_ADAPTER", "G9_PLE")


def number(v, lo, hi, whole):
    if isinstance(v, str) and re.fullmatch(r"\d{1,9}(\.\d{1,6})?", v):
        v = float(v)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or whole and v != int(v):
        return None
    return int(v) if whole else round(float(v), 6)


def check(d):
    """a profile with only known fields, types and ranges, or KitError naming the first thing wrong."""
    def bad(why):
        raise KitError("not a profile Ruby accepts: " + clean(why, 160))

    if not isinstance(d, dict) or d.get("ruby_profile") != 1:
        bad("no \"ruby_profile\": 1")
    if set(d) - FIELDS:
        bad("unknown field %s" % sorted(set(d) - FIELDS)[0])
    m, s, env = d.get("model"), d.get("settings"), d.get("env", {})
    if not isinstance(m, dict) or set(m) != {"file", "arch", "size_bytes"}:
        bad("model wants file, arch and size_bytes")
    if not isinstance(m["file"], str) or not re.fullmatch(r"[A-Za-z0-9][\w.+-]{0,199}\.gguf", m["file"]):
        bad("model.file is not a plain GGUF file name")
    if not isinstance(m["arch"], str) or m["arch"] not in fit.FAMILY or number(m["size_bytes"], 1, 1 << 42, True) is None:
        bad("model.arch or model.size_bytes")
    if not isinstance(s, dict) or set(s) != {"ctx", "kv", "slots", "mtp", "split"}:
        bad("settings wants ctx, kv, slots, mtp and split")
    if number(s["ctx"], fit.MIN_CTX, 1 << 21, True) is None or s["kv"] not in ("f16", "q8_0", "tq4") or number(s["slots"], 1, 8, True) is None or \
            not isinstance(s["split"], bool) or not (s["mtp"] == "auto" or number(s["mtp"], 0, 8, True) is not None):
        bad("a value in settings is out of range")
    if s["kv"] == "tq4" and fit.FAMILY[m["arch"]] != "qwen":
        bad("TQ4 KV requires Qwen. Choose f16 for this model.")
    if not isinstance(env, dict):
        bad("env is not an object")
    out = {}
    for key, v in env.items():
        if key not in ENV:
            bad("the setting %s is not one a profile may carry" % key)
        n = number(v, *ENV[key][:3])
        if n is None:
            bad("%s = %r is outside %g to %g" % (key, v, ENV[key][0], ENV[key][1]))
        who = ENV[key][3]
        if who == "qwen4" and m["arch"] != "qwen4exp" or who == "qwen" and fit.FAMILY[m["arch"]] != "qwen":
            bad("%s does nothing on %s" % (key, m["arch"]))
        out[key] = "%g" % n if isinstance(n, float) else str(n)
    if out.get("G9_R5_ROUTER") == "1" and out.get("G9_R6_HC") == "1":
        bad("G9_R5_ROUTER and G9_R6_HC together can stall a long reply (docs/env.md)")
    cards = d.get("cards_gb", [])
    if not isinstance(cards, list) or len(cards) > 8 or any(number(c, 1, 128, False) is None for c in cards):
        bad("cards_gb")
    if not isinstance(d.get("about", ""), str) or len(d.get("about", "")) > 1000:
        bad("about is longer than 1000 characters")
    # The values that were checked are the ones kept: "8192" and 8192.0 become 8192, as for env above.
    s = dict(s, ctx=number(s["ctx"], fit.MIN_CTX, 1 << 21, True), slots=number(s["slots"], 1, 8, True),
             mtp=s["mtp"] if s["mtp"] == "auto" else number(s["mtp"], 0, 8, True))
    return dict(d, settings=s, env=out, cards_gb=cards, about=d.get("about", ""))


def load(path):
    try:
        d = json.loads(read_small(path, 1 << 16))
    except (ValueError, RecursionError):
        raise KitError("%s is not JSON" % path)
    return check(d)


def validate_tq4(loaded):
    c = loaded.c
    if c.family != "qwen":
        raise KitError("TQ4 KV requires Qwen. Choose f16 for this model.")
    if c.D != 256 or c.H > 8 * c.HK:
        raise KitError("TQ4 KV needs 256-wide heads and at most eight query heads per KV head. Choose f16.")


def tq4_overrides(env):
    paths_and_layout = [key for key in TQ4_LAYOUT_OVERRIDES if env.get(key)]
    memory_modes = [key for key in ("G9_KV_HOST", "G9_VISION_GPU") if env.get(key) not in (None, "", "0")]
    return paths_and_layout + memory_modes


def place(d, a, rb):
    """the profile on this machine: (Loaded, Fit, notes). KitError when the file is not here, differs, or does not fit."""
    mdir = rb.models_dir(a.models_dir)
    p = os.path.join(mdir, d["model"]["file"])
    if not os.path.isfile(p):
        raise KitError("%s is not in %s: download that file first" % (d["model"]["file"], mdir))
    L = planner.Loaded(p).need_chat()
    if L.m.arch != d["model"]["arch"] or L.m.size != d["model"]["size_bytes"]:
        raise KitError("%s here is another file than the profile's (%s, %d bytes; the profile's: %s, %d bytes)" % (
            d["model"]["file"], L.m.arch, L.m.size, d["model"]["arch"], d["model"]["size_bytes"]))
    cards = rb.detect_cards(a.vram)
    if not cards:
        raise KitError("no gfx906 card found (--vram 32 checks it for another machine)")
    s = d["settings"]
    if s["kv"] == "tq4":
        validate_tq4(L)
        if s["mtp"] not in (0, "auto") and not L.mtp:
            raise KitError("The TQ4 profile requires an MTP head. Restore the compatible head or set MTP off.")
        overrides = tq4_overrides(os.environ)
        if os.environ.get("G9_SPLIT"):
            overrides.append("G9_SPLIT")
        if overrides:
            raise KitError("Clear inherited %s before checking a portable TQ4 layout." % ", ".join(overrides))
    f, _ = planner.pick(L, cards, s["ctx"], kv=s["kv"], slots=s["slots"], split=s["split"], mtp=None if s["mtp"] == "auto" or s["mtp"] else False)
    if s["mtp"] and L.mtp and not f.mtp:
        raise KitError("with the MTP head it does not fit at %d tokens" % s["ctx"])
    return L, f


def show(d):
    s = d["settings"]
    print("%s, for %s" % (d["model"]["file"], ", ".join("%g GB" % c for c in d["cards_gb"]) or "unnamed cards"))
    print("  context %s, %s KV, %d slot%s, MTP %s, %s" % (k(s["ctx"]), s["kv"], s["slots"], "s" if s["slots"] > 1 else "", s["mtp"], "split over two cards" if s["split"] else "one card"))
    for key, v in sorted(d["env"].items()):
        print("  %s=%s  (%s)" % (key, v, ENV[key][4]))
    if d["about"]:
        print("  its author says: " + clean(d["about"], 1000))


def run(a, rb):
    mdir = rb.models_dir(a.models_dir)
    rpath = rb.registry_path(mdir, a.registry)
    if a.action == "export":
        e = rb.load_registry(rpath)["models"].get(a.what)
        if not e or e.get("type", "chat") != "chat":
            raise KitError("no recorded chat model %r in %s" % (a.what, rpath))
        L = planner.Loaded(rb.model_path(mdir, e["file"]), lookup=(e.get("env") or {}).get("G9_PLE")).need_chat()
        saved_env = e.get("env") or {}
        if e.get("kv") == "tq4":
            validate_tq4(L)
            if (tq4_overrides(saved_env) or e.get("args") or e.get("mtp_file")
                    or saved_env.get("G9_SPLIT") and not e.get("split")):
                raise KitError("TQ4 profiles require single-card or layer placement without host KV or custom launch arguments.")
        env = {x: v for x, v in saved_env.items() if x in ENV}
        left = sorted(x for x in saved_env if x not in ENV and x != "G9_SPLIT") + (["args"] if e.get("args") else [])
        ctx = e.get("ctx") or planner.pick(L, rb.detect_cards(a.vram), rb.AUTO_CTX, kv=e.get("kv"), slots=e.get("slots") or 1, split=bool(e.get("split")))[1]
        d = check({"ruby_profile": 1, "model": {"file": os.path.basename(e["file"]), "arch": L.m.arch, "size_bytes": L.m.size},
                   "cards_gb": [round(c["vram"] / 2**30) for c in rb.detect_cards(a.vram)],
                   "settings": {"ctx": ctx, "kv": e.get("kv") or "f16", "slots": e.get("slots") or 1, "mtp": rb.entry_mtp(e), "split": bool(e.get("split"))},
                   "env": env, "about": a.about or ""})
        text = json.dumps(d, indent=2) + "\n"
        if left:
            print("left out (not settings a profile may carry): " + ", ".join(left), file=sys.stderr)
        if not a.out:
            print(text, end="")
        elif not os.path.exists(a.out) or confirm("%s exists. Replace it (a copy is kept)?" % a.out, a.yes):
            write_file(a.out, text, 0o644)
            print("Wrote %s" % a.out)
        return 0
    d = load(a.what)
    show(d)
    L, f = place(d, a, rb)
    s = d["settings"]
    print("  fits here: %.1f GB of %.1f GB on the fuller card" % max((p.need(s["ctx"], f.slots) / GB, f.free[i] / GB) for i, p in f.plans.items()))
    print("  a profile is its author's word: compare speeds with ruby bench before and after")
    if a.action == "check":
        return 0
    if not a.name or not re.fullmatch(r"[A-Za-z0-9][\w.-]{0,63}", a.name):
        raise KitError("--name NAME: what ruby serve shall call it")
    reg = rb.load_registry(rpath)
    if not confirm("Record it as %r in %s%s?" % (a.name, rpath, " (replacing the one there; a copy of the file is kept)" if a.name in reg["models"] else ""), a.yes):
        return 1
    e = entry_for(L, f, s["ctx"], rb, mdir, mmproj_for(L.path, rb))
    e.update(mtp=s["mtp"], env=dict(d["env"], **e.get("env", {})), source="profile")
    save_entry(rb, rpath, reg, a.name, e)
    print("Recorded. ruby serve serves it; ruby remove %s forgets it." % a.name)
    rb.print_command(e, a.name, mdir, rb.detect_cards(a.vram), f.cards)
    return 0


def add(sub, common):
    p = sub.add_parser("profile", help="share a model's settings as data: export, check, import")
    p.add_argument("action", choices=["export", "check", "import"])
    p.add_argument("what", help="export: a recorded model's name; check / import: the profile file")
    p.add_argument("--name", help="import: the name to record it under")
    p.add_argument("--about", help="export: a line about it")
    p.add_argument("--out", metavar="FILE", help="export: write it to a file")
    p.add_argument("--yes", action="store_true", help="do not ask")
    common(p)
