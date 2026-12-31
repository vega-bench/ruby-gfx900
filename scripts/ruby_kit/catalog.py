"""ruby catalog [MODEL]: the tested models: quants, sizes, what fits which cards, MTP head, projector, adapters."""
import json
import os

from .common import KitError, k

CARDS = (("16 GB", 16, False), ("32 GB", 32, False), ("2 x 16 GB", 16, True), ("2 x 32 GB", 32, True))


def quant_row(rb, m, name, q, mdir):
    v, split = q["vram"], m.get("arch") in ("qwen", "qwen4")
    fits = {}
    for label, g, two in CARDS:
        if two and not split:
            continue
        cap = rb.usable_gb({"vram": g * 2**30})
        fits[label] = {kv: (lambda c: c if c >= 4096 else 0)(min(rb.max_ctx_est(v, cap, kv, two), 262144)) for kv in ("f16", "q8_0")}
    files = [os.path.basename(f["path"]) for f in q["files"]]
    return {"quant": name, "size_bytes": sum(f["size"] for f in q["files"]), "gpu_gb": round(v["weights_gb"] + v["buffers_gb"], 1), "speed": q.get("speed"),
            "max_context": fits, "estimate_from_size": bool(v.get("estimate")), "here": all(os.path.isfile(os.path.join(mdir, f)) for f in files), "files": files}


def model_row(rb, key, m, mdir):
    def extra(x):
        return x and {"file": x.get("name") or os.path.basename(x["path"]), "size_bytes": x["size"], "about": x.get("why")}

    return {"id": key, "title": m["title"], "type": m.get("type", "chat"), "names": m.get("aliases", []), "most_slots": m.get("slots_max", 1),
            "quants": [quant_row(rb, m, n, q, mdir) for n, q in m["quants"].items()],
            "picks": {t: {"quant": x.get("quant"), "why": x.get("why")} for t, x in m["tiers"].items()},
            "mtp": "separate head file" if m.get("mtp_head") else "none" if m.get("mtp") == 0 or m.get("type", "chat") != "chat" else "built in",
            "mtp_head": extra(m.get("mtp_head")), "projector": extra(m.get("mmproj")), "images": bool(m.get("mmproj") or m.get("images")), "images_note": m.get("images"),
            "lora": m.get("arch") in ("qwen", "qwen4"), "adapters": [], "repo": m["repo"]}


def run(a, rb):
    man, mdir = rb.load_manifest(), rb.models_dir(a.models_dir)
    if a.model:
        key = rb.resolve_model(man, a.model)
        if not key:
            raise KitError("no model %r; there are: %s" % (a.model, ", ".join(man["models"])))
        rows = [model_row(rb, key, man["models"][key], mdir)]
    else:
        rows = [model_row(rb, key, m, mdir) for key, m in man["models"].items()]
    if a.json:
        print(json.dumps(rows, indent=2))
        return 0
    if not a.model:
        print("%-16s %-22s %-7s %-26s %-16s %s" % ("NAME", "MODEL", "TYPE", "QUANTS", "MTP", "IMAGES"))
        for r in rows:
            q = [x["quant"] for x in r["quants"]]
            print("%-16s %-22s %-7s %-26s %-16s %s" % (r["id"], r["title"], r["type"], q[0] + (" to %s (%d)" % (q[-1], len(q)) if len(q) > 1 else ""),
                                                      "head file" if r["mtp_head"] else r["mtp"], "yes" if r["images"] else "no"))
        print("\nruby catalog NAME: its quants and what fits; ruby pull NAME: download the pick for these cards")
        return 0
    r = rows[0]
    print("%s (%s), %s" % (r["title"], r["id"], r["repo"]))
    labels = list(r["quants"][0]["max_context"]) if r["type"] == "chat" else []
    print("\n  %-15s %9s %9s  %s HERE  SPEED (Ruby 2.2.2, one MI50 32 GB at 150 W)" % ("QUANT", "DOWNLOAD", "ON GPU", "".join("%-13s" % x for x in labels)))
    for q in r["quants"]:
        def cell(c):
            return "%s / %s" % tuple(k(c[x]) if c[x] else "no" for x in ("f16", "q8_0"))
        print("  %-15s %9s %6.1f GB  %s %-5s %s" % (q["quant"], rb.human(q["size_bytes"]), q["gpu_gb"],
              "".join("%-13s" % cell(q["max_context"][x]) for x in labels), "yes" if q["here"] else "no", q["speed"] or "-"))
    if labels:
        print("  most context with an f16 / a q8_0 KV cache; an estimate from recorded figures (ruby inspect FILE gives the exact fit)")
    print("\n  ruby pull picks:")
    for t, x in r["picks"].items():
        print("    %-5s %s" % (t.replace("x", " x "), x["quant"] or "nothing: " + (x["why"] or "")))
    h, p = r["mtp_head"], r["projector"]
    print("  MTP head: " + ("%s (%s)" % (h["file"], rb.human(h["size_bytes"])) if h else r["mtp"]))
    print("  images: " + ("%s (%s), runs on the CPU" % (p["file"], rb.human(p["size_bytes"])) if p else r["images_note"] or "no"))
    if r["type"] == "chat":
        print("  requests at once: up to %d" % r["most_slots"])
        print("  LoRA adapters: " + ("yes, --adapter FILE.gguf or --lora (docs/adapters.md)" if r["lora"] else "no"))
    return 0


def add(sub, common):
    p = sub.add_parser("catalog", help="the tested models, their quants, and what fits which cards")
    p.add_argument("model", nargs="?")
    p.add_argument("--json", action="store_true")
    p.add_argument("--models-dir", help="models folder (default $RUBY_MODELS, /models, ~/models)")
