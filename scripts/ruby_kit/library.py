"""Local model inventory and offline installation previews."""

import json
import os

from . import fit, gguf, planner
from .common import GB, NAME, KitError, clean, confirm

GIB = 1 << 30


def companion(path, kind, loaded):
    """Inspect a nominated file using the same GGUF header reader as ruby inspect."""
    model = gguf.Model(path)
    if model.missing or model.short:
        raise KitError("The %s file is incomplete." % kind)
    if kind == "projector":
        if model.arch != "clip":
            raise KitError("The projector must be a vision GGUF with clip architecture.")
        tag = model.meta.get("clip.vision.projector_type", model.meta.get("clip.projector_type"))
        if tag in ("muse-glimmer", "muse-glimmer-1.5") and loaded.c.family != "glimmer":
            raise KitError("That projector is for Muse Glimmer. Select the model's vision companion.")
        if loaded.c.family == "glimmer" and tag not in ("muse-glimmer", "muse-glimmer-1.5"):
            raise KitError("Select a Muse Glimmer projector for this model.")
        out = model.by_name.get("mm.2.weight")
        width = out.ne[1] if out else model.meta.get("clip.vision.projection_dim")
        if width and width != loaded.c.E:
            raise KitError("The projector's output width differs from the model's embedding width.")
        if not tag or not model.tensors:
            raise KitError("The projector lacks vision metadata or tensors.")
    elif kind == "lookup table":
        table = model.by_name.get(fit.PLE)
        want = loaded.m.get(".embedding_length_per_layer_input", 0)
        offsets = loaded.m.meta.get(loaded.m.key(".ple.head_offsets"), [])
        sizes = loaded.m.meta.get(loaded.m.key(".ple.head_vocab_sizes"), [])
        rows = 0
        if isinstance(offsets, list) and isinstance(sizes, list):
            rows = max((off + size for off, size in zip(offsets, sizes) if type(off) is int and type(size) is int), default=0)
        if not table or table.ne[2:] != (1, 1) or (want and table.ne[0] != want) or table.ne[1] < rows:
            raise KitError("The lookup GGUF lacks a compatible per-layer embedding table.")
    elif kind == "MTP head":
        if loaded.c.family != "qwen":
            raise KitError("Separate MTP heads require a Qwen model.")
        why = fit.head_mismatch(model, loaded.m, loaded.c)
        if why:
            raise KitError("The MTP head is incompatible: " + clean(why))
    return model


def matching_catalog(rb, path):
    name = os.path.basename(path)
    for key, entry in rb.load_manifest()["models"].items():
        for quant, info in entry["quants"].items():
            if os.path.basename(info["files"][0]["path"]) == name:
                return key, quant, entry
    return None, None, {}


def companion_paths(path, entry, catalog, rb, mdir):
    expected = {}
    for key, kind in (("mmproj", "projector"), ("mtp_head", "MTP head")):
        if entry.get(key):
            expected[kind] = rb.model_path(mdir, entry[key])
        elif catalog.get(key) and not catalog[key].get("placeholder"):
            file = catalog[key]
            expected[kind] = os.path.join(os.path.dirname(path), file.get("name") or os.path.basename(file["path"]))
    table = (entry.get("env") or {}).get("G9_PLE")
    if table:
        expected["lookup table"] = rb.model_path(mdir, table)
    return expected


def audit(path, expected):
    """Inspect files without launching a backend, following the model's numbered shards."""
    model = planner.Loaded(path, lookup=expected.get("lookup table"))
    report = {"kind": model.kind, "architecture": model.m.arch, "files": [], "problems": list(model.problems)}
    for file in model.m.files:
        report["files"].append({"file": os.path.basename(file.path), "role": "weights",
                                "status": "partial" if file.short else "present", "bytes": file.size})
    for missing in model.m.missing if not ("lookup table" in expected and model.table_elsewhere()) else []:
        report["files"].append({"file": os.path.basename(missing), "role": "weights", "status": "missing", "bytes": 0})
    if model.c and (model.c.family == "qwen" and model.c.qwen4 and model.c.ple_layer >= 0
                    or "lookup table" in expected):
        if "lookup table" not in expected and fit.PLE in model.m.by_name:
            report["files"].append({"file": None, "role": "lookup table", "status": "embedded", "bytes": model.host_ram})
        elif "lookup table" not in expected:
            report["problems"].append("The per-layer lookup table is missing. Restore the required shard or specify --lookup.")
    if model.mtp and "MTP head" not in expected:
        report["files"].append({"file": os.path.basename(model.head.path) if model.head else None,
                                "role": "MTP head", "status": "present" if model.head else "embedded",
                                "bytes": model.head.size if model.head else 0})
    if model.head_note:
        report["mtp_note"] = clean(model.head_note)
    for kind, file in expected.items():
        row = {"file": os.path.basename(file), "role": kind, "status": "missing", "bytes": 0}
        report["files"].append(row)
        if not os.path.isfile(file):
            continue
        row["bytes"] = os.path.getsize(file)
        if model.c is None:
            row["status"] = "unverified"
            continue
        try:
            companion(file, kind, model)
        except KitError as error:
            row.update(status="incompatible", reason=clean(error))
        except (gguf.GGUFError, OSError):
            row.update(status="incompatible", reason="The companion GGUF is unreadable or malformed.")
        else:
            row["status"] = "present"
    paths = {os.path.realpath(file.path): file.size for file in model.m.files}
    if model.head and "MTP head" not in expected:
        paths[os.path.realpath(model.head.path)] = model.head.size
    paths.update((os.path.realpath(file), os.path.getsize(file)) for file in expected.values() if os.path.isfile(file))
    report["storage_bytes"] = sum(paths.values())
    return model, report


def inventory(mdir, models, rb, selected=None):
    result = []
    for name, entry in sorted(models.items()):
        if selected is not None and name != selected:
            continue
        path = rb.model_path(mdir, entry["file"])
        _, _, catalog = matching_catalog(rb, path)
        try:
            _, info = audit(path, companion_paths(path, entry, catalog, rb, mdir))
        except (KitError, gguf.GGUFError, OSError):
            info = {"files": [], "problems": ["The registered GGUF is missing, unreadable or malformed."],
                    "storage_bytes": None}
        result.append(dict(info, model=name))
    return result


def install_preview(a, rb, mdir, registry):
    manifest = rb.load_manifest()
    key = rb.resolve_model(manifest, a.model)
    if key is None:
        raise KitError("Choose a catalog model. See ruby catalog.")
    cards = rb.detect_cards(a.vram)
    try:
        install = rb.plan_pull(manifest, key, cards, quant=a.quant, vision=not a.no_vision, mtp_head=not a.no_mtp_head)
    except ValueError as error:
        raise KitError(str(error)) from error
    files = []
    for file in install["files"]:
        status, size = rb.file_status(file, mdir, registry)
        files.append({"file": file["name"], "status": status, "installed_bytes": size, "expected_bytes": file["size"],
                      "download_bytes": 0 if status in ("verified", "present") else
                      max(0, file["size"] - size) if status == "partial" else file["size"]})
    command = ["ruby", "pull", key, "--quant", install["quant"]]
    if a.no_vision:
        command.append("--no-vision")
    if a.no_mtp_head:
        command.append("--no-mtp-head")
    if a.vram:
        command += ["--vram", a.vram]
    return {"model": key, "quant": install["quant"], "files": files, "download_bytes": sum(f["download_bytes"] for f in files),
            "storage_bytes": sum(f["expected_bytes"] for f in files), "install_argv": command,
            "note": "Preview only. The pull command verifies model files before registering them."}


def register(a, rb, mdir, registry, registry_path):
    from .configure import save_entry

    if not a.name or not NAME.fullmatch(a.name):
        raise KitError("Use --name with a valid model ID.")
    path = rb.model_path(mdir, a.model)
    key, quant, catalog = matching_catalog(rb, path)
    requested = {role: rb.model_path(mdir, value) for role, value in
                 (("projector", a.mmproj), ("MTP head", a.mtp_head), ("lookup table", a.lookup)) if value}
    expected = companion_paths(path, {}, catalog, rb, mdir)
    if a.no_vision:
        if a.mmproj:
            raise KitError("Choose a projector or --no-vision.")
        expected.pop("projector", None)
    if a.no_mtp_head:
        if a.mtp_head:
            raise KitError("Choose a head or --no-mtp-head.")
        expected.pop("MTP head", None)
    expected.update(requested)
    model, report = audit(path, expected)
    if model.c is None and model.kind != "embed":
        raise KitError("Select a supported model GGUF.")
    if model.kind == "embed" and a.kind is None:
        raise KitError("Choose --kind embed or --kind rerank for a non-chat model.")
    if a.kind and model.kind != "embed":
        raise KitError("--kind applies to embedding or reranker models.")
    if report["problems"]:
        raise KitError("; ".join(report["problems"]))
    bad = [r for r in report["files"] if r["status"] == "incompatible" or
           r["role"] in requested and r["status"] != "present"]
    if bad:
        raise KitError("Check %s: %s" % (clean(bad[0]["file"]), bad[0].get("reason", bad[0]["status"])))
    if a.name in registry["models"] and not confirm("Replace the saved model entry and keep a backup?", a.yes):
        return None

    def local(file):
        return os.path.relpath(file, mdir) if os.path.commonpath((os.path.abspath(file), mdir)) == mdir else file

    installed = {role: local(file) for role, file in expected.items() if os.path.isfile(file)}
    e = {"file": local(path), "files": [local(f.path) for f in model.m.files], "type": a.kind or "chat",
         "title": catalog.get("title", os.path.basename(path)), "quant": quant or "?", "source": "added",
         "arch": catalog.get("arch", "qwen4" if model.m.arch == "qwen4exp" else model.c.family if model.c else "qwen3")}
    if key:
        e["model"] = key
    if model.c:
        projector = installed.get("projector")
        head = installed.get("MTP head")
        e.update(ctx=None, slots=1, kv="f16", mtp="auto" if model.mtp or head else 0,
                 split=False, mmproj=projector, host_ram_gb=model.host_ram / GB)
        if head:
            e["mtp_file"] = head
            e["mtp_head"] = head
        if installed.get("lookup table"):
            e["env"] = {"G9_PLE": os.path.abspath(rb.model_path(mdir, installed["lookup table"]))}
            table = companion(rb.model_path(mdir, installed["lookup table"]), "lookup table", model)
            e["host_ram_gb"] = table.by_name[fit.PLE].nbytes / GB
        e["vram"] = (catalog["quants"][quant]["vram"] if quant else rb.generic_vram(model.m.size - model.host_ram, e["arch"]))
    else:
        e.update(embed_ctx=None, vram={"weights_gb": model.m.size / GB * 1.05 + 0.2, "buffers_gb": 1.0,
                                      "kv_kib": 0, "estimate": True})
    e["files"] = list(dict.fromkeys(e["files"] + list(installed.values()) + ([local(model.head.path)] if model.head else [])))
    save_entry(rb, registry_path, registry, a.name, e)
    return dict(report, model=a.name, registered=True)


def run(a, rb):
    mdir = rb.models_dir(a.models_dir)
    path = rb.registry_path(mdir, a.registry)
    registry = rb.load_registry(path)
    if a.action == "install-preview":
        if not a.model:
            raise KitError("Supply a catalog model ID.")
        result = install_preview(a, rb, mdir, registry)
    elif a.action == "register":
        if not a.model:
            raise KitError("Supply a local GGUF.")
        result = register(a, rb, mdir, registry, path)
        if result is None:
            return 1
    else:
        result = {"models": inventory(mdir, registry["models"], rb, a.model)}
        if a.model and not result["models"]:
            raise KitError("No model is registered under that ID.")
    print(json.dumps(result, indent=2))
    return 0


def add(sub, common):
    p = sub.add_parser("library", help="inspect, register and preview installing local models")
    p.add_argument("action", choices=("list", "register", "install-preview"))
    p.add_argument("model", nargs="?")
    p.add_argument("--name", help="registered ID for a local file")
    p.add_argument("--kind", choices=("embed", "rerank"))
    p.add_argument("--quant")
    p.add_argument("--mmproj")
    p.add_argument("--mtp-head")
    p.add_argument("--lookup")
    p.add_argument("--no-vision", action="store_true")
    p.add_argument("--no-mtp-head", action="store_true")
    p.add_argument("--yes", action="store_true")
    common(p)
