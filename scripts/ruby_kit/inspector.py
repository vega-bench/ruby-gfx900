"""ruby inspect FILE: what a GGUF is, whether Ruby can run it, and how much context fits which cards."""
import collections
import json
import os

from . import fit, gguf, planner
from .common import GB, KitError, clean, k

SETS = (("one 16 GB card", [16]), ("one 32 GB card", [32]), ("two 16 GB cards", [16, 16]), ("two 32 GB cards", [32, 32]))


def fake(gbs):
    return [{"index": i, "vram": int(g * 2**30), "label": "%g GB" % g} for i, g in enumerate(gbs)]


def report(L, sets, slots=1):
    """the facts as one dict (what --json prints)."""
    m, c = L.m, L.c
    by = collections.Counter()
    for t in m.tensors:
        by[gguf.TYPES[t.type][0]] += t.nbytes
    total = sum(by.values()) or 1
    name = m.meta.get("general.name")
    r = {"file": os.path.basename(L.path), "kind": L.kind, "what": L.what, "architecture": m.arch,
         "name": clean(name, 100) if isinstance(name, str) else None, "gguf_version": m.files[0].version, "files": len(m.files),
         "missing_files": [os.path.basename(p) for p in m.missing], "size_bytes": m.size, "tensors": len(m.tensors),
         "types": {t: round(b / total, 4) for t, b in by.most_common()}, "problems": L.problems, "runs": L.kind == "chat" and not L.problems}
    if not c:
        return r
    r.update(trained_context=c.n_ctx_train, layers=getattr(c, "n_layer", None) or c.n_block, most_slots=c.slots_max,
             mtp_head="built in" if c.has_mtp and not L.head else os.path.basename(L.head.path) if L.head else None, mtp_note=clean(L.head_note) or None,
             system_ram_bytes=L.host_ram, fits=[])
    if m.missing or L.problems:
        return r
    for label, cards in sets:
        try:
            ws = planner.ways(L, cards, slots=slots)
        except KitError as e:
            r["error"] = str(e)
            break
        for f in ws:
            if len(cards) > 1 and not f.split:
                continue                                    # one of the two cards: the one-card lines say it
            p = max(f.plans.values(), key=lambda p: p.need(0, f.slots))
            r["fits"].append({"cards": label, "layout": "split" if f.split else "one card", "kv": f.kv, "mtp": f.mtp, "slots": slots,
                              "max_context": f.max_ctx if f.max_ctx >= fit.MIN_CTX else 0, "first_layer_of_second_card": f.K or None,
                              "weights_gb": round(p.weights / GB, 2), "buffers_gb": round(p.buffers(slots) / GB, 2),
                              "kv_kib_per_token": round(p.kib(slots), 1)})
    return r


def show(r):
    print("%s: %s" % (r["file"], r["what"]))
    print("  %s%s, %.1f GB%s, %d tensors, GGUF v%d" % (r["architecture"] or "no architecture", " (%s)" % r["name"] if r["name"] else "",
          r["size_bytes"] / GB, " in %d files" % r["files"] if r["files"] > 1 else "", r["tensors"], r["gguf_version"]))
    top = [(t, s) for t, s in r["types"].items() if s >= 0.005]
    print("  weights by size: " + ", ".join("%s %.0f %%" % (t, s * 100) for t, s in top[:8]))
    if "layers" in r:
        print("  %d layers, trained for %s tokens of context, up to %d request%s at once" % (
            r["layers"], r["trained_context"], r["most_slots"], "s" if r["most_slots"] > 1 else ""))
        print("  MTP head (speculative decoding): " + (r["mtp_head"] or "none"))
        if r["mtp_note"]:
            print("    " + r["mtp_note"])
        if r["system_ram_bytes"]:
            print("  system memory: %.1f GB for the n-gram table, besides the GPU" % (r["system_ram_bytes"] / GB))
    for p in r["problems"]:
        print("  PROBLEM: " + p)
    if r.get("error"):
        print("  " + r["error"])
    if not r.get("fits"):
        return
    rows = r["fits"]
    slots = rows[0]["slots"]
    kvs = list(dict.fromkeys(f["kv"] for f in rows))
    print("  most context that fits (the engine's own fit formula, idle cards%s):" % (", each of %d slots" % slots if slots > 1 else ""))
    print("    %-18s %-4s" % ("", "MTP") + "".join("%14s" % (q + " KV") for q in kvs) + "   weights + buffers a card")
    seen = []
    for f in rows:
        key = (f["cards"], f["layout"], f["mtp"])
        if key in seen:
            continue
        seen.append(key)
        cells = [next((x for x in rows if (x["cards"], x["layout"], x["mtp"]) == key and x["kv"] == q), None) for q in kvs]
        print("    %-18s %-4s" % (f["cards"], "on" if f["mtp"] else "off") +
              "".join("%14s" % (k(x["max_context"]) if x and x["max_context"] else "no") for x in cells) +
              "   %.1f + %.1f GB%s" % (f["weights_gb"], f["buffers_gb"], ", second from layer %d" % f["first_layer_of_second_card"] if f["first_layer_of_second_card"] else ""))


def run(a, rb):
    L = planner.Loaded(find(a.file, a, rb))
    if a.vram:
        cards = rb.detect_cards(a.vram)
        sets = [(", ".join("%g GB" % (c["vram"] / 2**30) for c in cards), cards)]
        sets = ([("one %g GB card" % (max(c["vram"] for c in cards) / 2**30), cards[:1] if len(cards) == 1 else [max(cards, key=lambda c: c["vram"])])] +
                ([sets[0]] if len(cards) > 1 else []))
    else:
        sets = [(n, fake(g)) for n, g in SETS]
    r = report(L, sets, a.slots)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        show(r)
    return 0 if r["runs"] or L.kind not in ("chat", "other") else 1


def find(name, a, rb):
    """a file: a path, a file in the models folder, a recorded model's name, or a manifest model whose file is there."""
    mdir = rb.models_dir(getattr(a, "models_dir", None))
    for p in (os.path.expanduser(name), os.path.join(mdir, name)):
        if os.path.isfile(p):
            return os.path.abspath(p)
    rpath = rb.registry_path(mdir, getattr(a, "registry", None))
    e = rb.load_registry(rpath)["models"].get(name) if os.path.isfile(rpath) else None
    if e and e.get("file"):
        return rb.model_path(mdir, e["file"])
    man = rb.load_manifest()
    key = rb.resolve_model(man, name)
    if key:
        m = man["models"][key]
        order = [t["quant"] for t in m["tiers"].values() if t.get("quant")] + list(m["quants"])
        for q in dict.fromkeys(order):
            p = os.path.join(mdir, os.path.basename(m["quants"][q]["files"][0]["path"]))
            if os.path.isfile(p):
                return p
        raise KitError("%s is not in %s yet: ruby pull %s" % (m["title"], mdir, key))
    raise KitError("%s: no such file, recorded model or model name (ruby list, ruby catalog)" % clean(name, 120))


def add(sub, common):
    p = sub.add_parser("inspect", help="what a GGUF is, whether Ruby runs it, how much context fits")
    p.add_argument("file", help="a GGUF, or the name of a model in the models folder")
    p.add_argument("--slots", type=int, choices=range(1, 9), default=1, metavar="N", help="requests at once (1 to 8)")
    p.add_argument("--json", action="store_true")
    common(p)
